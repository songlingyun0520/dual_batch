"""Pinned prefill history plus two independent xKV descriptor mailboxes."""
import os
import torch
import torch_npu
from m128_loader import GraphLoader
from hot8k_benchmark import Hot8kBenchmarkConfig, build_template_bank, classify_oracle, sfa_table
from npu_hot8k_selection import rewrite_topk_indices
from npu_hot8k_plan import Hot8kDevicePlanner
from npu_hot8k_promote import Hot8kPromotion

controller = None


class Channel:
    def __init__(self, io, rows):
        self.io = io
        self.capacity = rows
        self.loader = GraphLoader([[t.data_ptr() for t in pair] for pair in io.history], io.length)
        self.events = [torch.npu.ExternalEvent() for _ in io.caches]
        for event in self.events:
            event.record()
        words = 5 + 2056 * rows
        host = torch.zeros(words, dtype=torch.int64, pin_memory=True)
        host[1] = rows
        fields = host[4:-1].view(rows,2056)
        fields[:,5:8] = torch.tensor([1024,128,128])
        self.host = host
        self.device = host.to(io.device)
        self.status = torch.zeros(2, dtype=torch.int64, device=io.device)
        self.promotion = Hot8kPromotion(io.device, 'async', io.pool)
        self.addresses = torch.empty((len(io.caches),2,rows),dtype=torch.long,device=io.device)
        self.table = torch.empty((rows,80),dtype=torch.int32,device=io.device)
        self.lengths = torch.full((rows,),10240,dtype=torch.int32,device=io.device)
        self.active = torch.zeros(rows,dtype=torch.int32,device=io.device)
        self.previous = None
        torch.npu.synchronize()
        self.loader.start(host.data_ptr(),words,self.status.data_ptr(),[int(e.npu_event) for e in self.events])

    def prepare(self, slots):
        self.loader.reset()
        if self.previous == slots:
            return
        self.previous = slots
        live = [s is not None for s in slots]
        padded = [s or 0 for s in slots] + [0]*(self.capacity-len(slots))
        self.active.copy_(torch.tensor(live+[False]*(self.capacity-len(slots)),dtype=torch.int32))
        self.table.copy_(self.io.tables[padded])
        self.addresses.copy_(self.io.addresses[:,:,padded].contiguous())
        self.device[4:-1].view(self.capacity,2056)[:,0].copy_(
            torch.tensor([s+1 for s in padded],dtype=torch.long,device=self.io.device))

    def submit(self, layer, indices):
        io = self.io
        n = indices.shape[0]
        template = layer % io.bank.config.period
        rewrite_topk_indices(indices, io.selected[template], self.active)
        io.planner(indices.view(n,2048),self.device,io.layer_ids[layer:layer+1],
                   self.addresses[layer,0,:n],self.addresses[layer,1,:n],
                   io.force[template],self.active)
        self.host.copy_(self.device,non_blocking=True)
        return indices

    def wait(self, layer):
        self.events[layer].wait(torch.npu.current_stream())

    def scatter(self, layer, rows):
        self.promotion.submit(*self.io.caches[layer][:2], self.table[:rows],
                              self.device,self.status,self.active)


class Controller:
    def __init__(self, caches, capacity, length):
        assert capacity in (6, 8) and length >= 8192
        self.length, self.pool = length, capacity*64
        ordered = sorted(caches,key=lambda name:int(name.split('layers.')[1].split('.')[0]))
        self.caches = [caches[name] for name in ordered]
        self.layers = {name:i for i,name in enumerate(ordered)}
        self.by_pointer = {pair[0].data_ptr():i for i,pair in enumerate(self.caches)}
        self.device = self.caches[0][0].device
        self.history = [tuple(torch.empty((capacity,length,d),dtype=torch.bfloat16,pin_memory=True)
                              for d in (512,64)) for _ in ordered]
        self.written = [[0]*capacity for _ in ordered]
        self.owners = {}
        self.bank = build_template_bank(Hot8kBenchmarkConfig(misses=128,batch_size=capacity,input_tokens=length))
        self.selected = torch.tensor([list(x) for x in self.bank.selected],dtype=torch.int32,device=self.device)
        self.force = torch.tensor([list(x) for x in self.bank.force_miss],dtype=torch.uint8,device=self.device)
        self.layer_ids = torch.arange(len(ordered),dtype=torch.int32,device=self.device)
        self.tables = torch.tensor([sfa_table(range(i*64,(i+1)*64),self.pool,i)
                                    for i in range(capacity)],dtype=torch.int32)
        self.addresses = torch.tensor([[[t.data_ptr()+(self.pool+16*i)*128*d*2
                                         for i in range(capacity)]
                                        for t,d in zip(cache,(512,64))] for cache in self.caches])
        self.planner = Hot8kDevicePlanner()
        self.channels = [Channel(self, capacity), Channel(self, capacity // 2)]
        self.validation = None
        print('M128_HOST_BYTES',len(ordered)*capacity*length*1152,flush=True)

    def acquire(self, req, slot):
        assert slot not in self.owners
        self.owners[slot] = req
        for counts in self.written:
            counts[slot] = 0
        for channel in self.channels:
            channel.loader.bind(slot+1,str(slot))

    def release(self, req, slot):
        torch.npu.synchronize()
        assert self.owners.pop(slot) == req
        for channel in self.channels:
            channel.loader.unbind(slot+1)
        print('M128_RELEASE',slot,flush=True)

    def prepare(self, audit, cut):
        slots = tuple(s if count else None for s,count in zip(audit['slots'],audit['query_lengths']))
        for s in slots:
            if s is not None and any(row[s]!=self.length for row in self.written):
                raise RuntimeError(f'incomplete prefill for lane {s}')
        # Drain previous replay before resetting external events or changing row addresses.
        torch.npu.current_stream().synchronize()
        self.channels[0].prepare(slots[:cut] if cut else slots)
        if cut:
            self.channels[1].prepare(slots[cut:])

    def save(self, impl, kv, cos, sin, cache, md):
        layer = self.by_pointer[cache[0].data_ptr()]
        _,_,pe,latent = torch_npu.npu_kv_rmsnorm_rope_cache(
            kv.view(kv.shape[0],impl.num_kv_heads,1,576),impl.kv_a_layernorm.weight,
            cos,sin,md._prefill_slots,cache[1],cache[0],
            epsilon=impl.kv_a_layernorm.variance_epsilon,cache_mode='PA',is_output_kv=True)
        for slot,lo,hi,start in md._segments:
            size = min(hi-lo,self.length-start)
            if size<=0:
                continue
            assert self.written[layer][slot]==start and slot in self.owners
            for src,dst in zip((latent,pe),self.history[layer]):
                dst[slot,start:start+size].copy_(src.view(-1,dst.size(-1))[lo:lo+size],non_blocking=True)
            self.written[layer][slot] += size
        return None,None

    def check_bytes(self):
        torch.npu.synchronize()
        for layer,cache in enumerate(self.caches):
            template = layer % self.bank.config.period
            _,ids = classify_oracle(self.bank.selected[template], self.bank.force_miss[template])
            assert len(ids)==128
            for plane,host in zip(cache,self.history[layer]):
                # Every refill row, both planes, and the promoted hot rows.
                for lane in self.owners:
                    expected = host[lane,ids].view(torch.int16)
                    offset = self.pool+lane*16
                    actual = plane[offset].reshape(128,-1).cpu().view(torch.int16)
                    assert torch.equal(actual,expected), (layer,lane,'refill')
                    hot = plane[lane*64:lane*64+64].reshape(8192,-1)
                    actual = hot.index_select(0,torch.tensor(ids,device=self.device)).cpu().view(torch.int16)
                    assert torch.equal(actual,expected), (layer,lane,'promotion')
        return dict(layers=len(self.caches),lanes=len(self.owners),misses=128,
                    full_prompt_positions_per_lane=min(min(row) for row in self.written))
