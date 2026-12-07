"""Opt-in fixture benchmark contracts; no device allocation at import time."""
from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass
import hashlib
import random
import sys
from typing import Mapping

HOT = 8192
TOPK = REFILL = 2048
PAGE = 128
POOL_BLOCKS = 64
DEFAULT_INPUT_TOKENS = 32768
MAX_INPUT_TOKENS = 131072
MAX_BATCH_SIZE = 8
OUTPUT_TOKENS = 128
LAYERS = 61
LATENT_WIDTH = 512
ROPE_WIDTH = 64
BF16_BYTES = 2
GIB = 1 << 30
ALGORITHM = "python-mt19937-sample-v1"
FIXTURE_VERSION = "hot8k-bf16-v2-request"


@dataclass(frozen=True)
class Hot8kBenchmarkConfig:
    enabled: bool = False
    misses: int = 200
    seed: int = 20261112
    period: int = 32
    promotion: str = "async"
    batch_size: int = 1
    input_tokens: int = DEFAULT_INPUT_TOKENS
    host_layout: str = "compact"

    @classmethod
    def from_env(cls, env: Mapping[str, str]):
        raw = env.get("XKVCACHE_SFA_HOT8K_BENCH", "0").lower().strip()
        if raw not in {"0", "1", "true", "false", "yes", "no", "on", "off"}:
            raise ValueError("invalid XKVCACHE_SFA_HOT8K_BENCH")
        value = cls(raw in {"1", "true", "yes", "on"},
                    int(env.get("XKVCACHE_SFA_HOT8K_MISSES", "200")),
                    int(env.get("XKVCACHE_SFA_HOT8K_SEED", "20261112")),
                    int(env.get("XKVCACHE_SFA_HOT8K_PERIOD", "32")),
                    env.get("XKVCACHE_SFA_HOT8K_PROMOTION", "async"),
                    int(env.get("XKVCACHE_SFA_HOT8K_BATCH", "1")),
                    int(env.get("XKVCACHE_SFA_HOT8K_INPUT_TOKENS", str(DEFAULT_INPUT_TOKENS))),
                    env.get("XKVCACHE_SFA_HOT8K_HOST_LAYOUT", "compact"))
        value.validate()
        if value.enabled:
            conflicts = ("VLLM_ASCEND_KV_INTERLEAVED", "VLLM_ASCEND_DECODE_HIINDEX_MISS",
                         "VLLM_ASCEND_DECODE_HIINDEX_ONLY", "VLLM_ASCEND_DECODE_COMPACT_MISS",
                         "VLLM_ASCEND_PREFILL_KV_EXPORT", "VLLM_ASCEND_PREFILL_TOPK_EXPORT",
                         "VLLM_ASCEND_ENABLE_MLAPO")
            for key in conflicts:
                if env.get(key, "0").strip().lower() not in {"0", "false", "off", "no", ""}:
                    raise ValueError(f"hot8k conflicts with {key}")
            if env.get("VLLM_ASCEND_SFA_AB_MODE", env.get("XKVCACHE_SFA_AB_MODE", "full")) not in {"", "normal", "full"}:
                raise ValueError("hot8k conflicts with SFA AB mode")
        return value

    @property
    def pool_blocks(self):
        return 64 * self.batch_size

    @property
    def max_model_len(self):
        return self.input_tokens + OUTPUT_TOKENS

    @property
    def indexer_blocks(self):
        return required_indexer_blocks(self.max_model_len, self.batch_size)

    @property
    def host_entry_sizes(self):
        latent_bytes = LATENT_WIDTH * BF16_BYTES
        rope_bytes = ROPE_WIDTH * BF16_BYTES
        return latent_bytes, rope_bytes if self.host_layout == "compact" else latent_bytes

    def host_prompt_bytes(self, max_seq_len=None, num_layers=LAYERS):
        latent_bytes, rope_bytes = self.host_entry_sizes
        return hiindex_prompt_data_bytes(
            self.max_model_len if max_seq_len is None else max_seq_len,
            2 * num_layers, latent_bytes, rope_bytes)

    def host_data_bytes(self, configured=None, *, prompt_bytes=None):
        if prompt_bytes is None:
            prompt_bytes = self.host_prompt_bytes()
        minimum = required_host_data_bytes(prompt_bytes, self.batch_size)
        data_bytes = ((minimum + GIB - 1) // GIB) * GIB if configured is None else configured
        if data_bytes < minimum:
            raise ValueError(f"hot8k Host HiIndex pool has {data_bytes} bytes; needs at least "
                             f"{minimum} bytes per rank for batch {self.batch_size}")
        return data_bytes

    def validate(self, *, max_num_seqs=None, max_model_len=None, tp=1, pp=1, dp=1, cp=1,
                 block_size=128, sparse_c8=False, prefix_cache=False, capture_sizes=None):
        if type(tp) is not int or tp < 1:
            raise ValueError("hot8k TP size must be a positive integer")
        if type(self.batch_size) is not int or not 1 <= self.batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"hot8k capacity must be an integer in [1,{MAX_BATCH_SIZE}]")
        if self.enabled and capture_sizes and any(size not in range(1, self.batch_size + 1)
                                                   for size in capture_sizes):
            raise ValueError(f"hot8k graph capture sizes must stay within configured capacity 1..{self.batch_size}")
        if type(self.input_tokens) is not int or not HOT <= self.input_tokens <= MAX_INPUT_TOKENS:
            raise ValueError(f"XKVCACHE_SFA_HOT8K_INPUT_TOKENS must be in [{HOT},{MAX_INPUT_TOKENS}]")
        if self.enabled and max_model_len is not None and max_model_len != self.max_model_len:
            raise ValueError(f"hot8k max_model_len={max_model_len} conflicts with input capacity "
                             f"{self.input_tokens}; expected {self.max_model_len} "
                             "(set XKVCACHE_SFA_HOT8K_INPUT_TOKENS)")
        if max_num_seqs is None:
            max_num_seqs = self.batch_size
        if not 0 <= self.misses <= 200:
            raise ValueError("hot8k misses must be in [0, 200]")
        if not 1 <= self.period <= 128 or self.period & (self.period - 1):
            raise ValueError("hot8k period must be a power of two in [1, 128]")
        if self.promotion not in {"async", "sync", "off"}:
            raise ValueError("hot8k promotion must be async/sync/off")
        if self.host_layout not in {"compact", "padded"}:
            raise ValueError("XKVCACHE_SFA_HOT8K_HOST_LAYOUT must be compact or padded")
        if self.enabled and (max_num_seqs != self.batch_size
                             or (pp, dp, cp) != (1, 1, 1) or block_size != PAGE
                             or sparse_c8 or prefix_cache):
            raise ValueError("hot8k requires max_num_seqs equal to configured batch capacity, "
                             "PP/DP/CP1, BF16 indexer, page128, no prefix cache")


def required_indexer_blocks(max_model_len, batch_size):
    return 1 + batch_size * ((max_model_len + PAGE - 1) // PAGE)


def _hiindex_layer_data_bytes(max_seq_len, entry_bytes):
    # HiIndex Direct allocates each layer separately. SmallFloat in the native
    # offset allocator preserves the leading bit and three mantissa bits.
    layer_bytes = max_seq_len * entry_bytes
    alignment = 1 << max(0, layer_bytes.bit_length() - 4)
    return ((layer_bytes + alignment - 1) // alignment) * alignment


def hiindex_prompt_data_bytes(max_seq_len, logical_layers, entry_bytes, odd_entry_bytes=0):
    even_bytes = _hiindex_layer_data_bytes(max_seq_len, entry_bytes)
    odd_bytes = _hiindex_layer_data_bytes(max_seq_len, odd_entry_bytes or entry_bytes)
    pairs, unpaired = divmod(logical_layers, 2)
    return pairs * (even_bytes + odd_bytes) + unpaired * even_bytes


def required_host_data_bytes(prompt_bytes, batch_size):
    # The store admits prompts against 98% of the configured data pool.
    return (prompt_bytes * batch_size * 100 + 97) // 98


@dataclass
class TemplateBank:
    selected: list[array]
    force_miss: list[bytearray]
    config: Hot8kBenchmarkConfig

    def manifest(self):
        digest = hashlib.sha256()
        for selected, force in zip(self.selected, self.force_miss):
            little = array("i", selected)
            if sys.byteorder != "little":
                little.byteswap()
            digest.update(little.tobytes())
            digest.update(force)
        return {**asdict(self.config), "algorithm": ALGORITHM, "bank_sha256": digest.hexdigest(),
                "fixture_version": FIXTURE_VERSION, "source": "fixture",
                "layer_offset": "physical_layer % period"}


def build_template_bank(config: Hot8kBenchmarkConfig) -> TemplateBank:
    config.validate()
    rng = random.Random(config.seed)
    selected, tables = [], []
    for _ in range(config.period):
        row = rng.sample(range(HOT), TOPK)
        force = bytearray(HOT)
        for token in rng.sample(row, config.misses):
            force[token] = 1
        selected.append(array("i", row))
        tables.append(force)
    return TemplateBank(selected, tables, config)


def classify_oracle(selected, force_miss, active=True):
    """Independent host oracle; never used by the formal native loader."""
    misses, remapped = [], []
    for token in selected:
        if active and 0 <= token < HOT:
            if force_miss[token]:
                remapped.append(HOT + len(misses))
                misses.append(token)
            else:
                remapped.append(token)
        else:
            remapped.append(0)
    return remapped, misses


def sfa_table(hot_blocks, pool_blocks=POOL_BLOCKS, lane=0):
    hot = list(map(int, hot_blocks))
    if len(hot) != 64 or len(set(hot)) != 64 or any(b < 0 or b >= pool_blocks for b in hot):
        raise ValueError("hot8k needs 64 distinct blocks inside actual-KV pool")
    return hot + list(range(pool_blocks + 16 * lane, pool_blocks + 16 * (lane + 1)))


def arena_slot(token, hot_blocks):
    if not 0 <= token < HOT:
        raise ValueError("hot token outside [0,8192)")
    return hot_blocks[token // PAGE] * PAGE + token % PAGE


def _check_indexer_blocks(indexer_blocks, max_model_len, batch_size):
    required = required_indexer_blocks(max_model_len, batch_size)
    if indexer_blocks < required:
        raise ValueError(f"hot8k Indexer has {indexer_blocks} blocks; needs {required} for "
                         f"batch {batch_size}, max_model_len={max_model_len}, page size {PAGE}")


def allocate_planes(indexer_blocks, *, device, pool_blocks=None, batch_size=1,
                    max_model_len=DEFAULT_INPUT_TOKENS + OUTPUT_TOKENS):
    """Allocate exact backing once per layer, with no context-sized actual KV."""
    import torch
    pool_blocks = pool_blocks if pool_blocks is not None else 64 * batch_size
    _check_indexer_blocks(indexer_blocks, max_model_len, batch_size)
    if pool_blocks < 64 * batch_size:
        raise ValueError("hot8k needs hot-pool capacity for every request")
    return tuple(torch.zeros((blocks, PAGE, 1, width), dtype=torch.bfloat16, device=device)
                 for blocks, width in ((pool_blocks + 16 * batch_size, LATENT_WIDTH),
                                       (pool_blocks + 16 * batch_size, ROPE_WIDTH),
                                       (indexer_blocks, 128)))


def validate_planes(planes, max_model_len, *, pool_blocks=None, batch_size=1):
    import torch
    if len(planes) != 3:
        raise ValueError("hot8k requires split latent/RoPE/BF16 Indexer")
    pool_blocks = pool_blocks if pool_blocks is not None else 64 * batch_size
    required = ((pool_blocks + 16 * batch_size, PAGE, 1, 512), (pool_blocks + 16 * batch_size, PAGE, 1, 64))
    for plane, shape in zip(planes[:2], required):
        if tuple(plane.shape) != shape or plane.dtype != torch.bfloat16 or not plane.is_contiguous():
            raise ValueError("invalid hot8k arena geometry")
        if plane.untyped_storage().nbytes() != plane.numel() * plane.element_size():
            raise ValueError("hot8k arena has hidden backing or alignment bytes")
    indexer = planes[2]
    if (tuple(indexer.shape[1:]) != (PAGE, 1, 128)
            or indexer.dtype != torch.bfloat16 or not indexer.is_contiguous()):
        raise ValueError("invalid full Indexer geometry")
    _check_indexer_blocks(indexer.shape[0], max_model_len, batch_size)
    if len({p.untyped_storage().data_ptr() for p in planes}) != 3:
        raise ValueError("hot8k planes must own distinct storage")
    return {"storage_bytes": [p.untyped_storage().nbytes() for p in planes],
            "shapes": [list(p.shape) for p in planes], "pool_blocks": pool_blocks,
            "null_bytes": 0, "request_kv_bytes": (HOT + REFILL) * 1152,
            "alignment_bytes": 0}


class FixtureSource:
    """Finite BF16 values generated on CPU only, identified by full prompt."""
    def __init__(self, seed, *, max_prompt_tokens=DEFAULT_INPUT_TOKENS):
        self.seed = seed
        self.max_prompt_tokens = max_prompt_tokens
        self.prompts = {}

    def bind(self, cache_id, prompt_len):
        if not HOT <= prompt_len <= self.max_prompt_tokens:
            raise ValueError(f"fixture prompt must be in [{HOT},{self.max_prompt_tokens}], got {prompt_len}")
        if cache_id in self.prompts and self.prompts[cache_id] != prompt_len:
            raise ValueError("fixture identity changed")
        self.prompts[cache_id] = prompt_len

    def tensor(self, layer, plane, count, width, start=0, cache_id=None):
        import torch
        tokens = torch.arange(start, start + count, dtype=torch.int64).view(-1, 1)
        features = torch.arange(width, dtype=torch.int64).view(1, -1)
        salt = int(hashlib.sha256(str(cache_id).encode()).hexdigest()[:8], 16) % 251 if cache_id is not None else 0
        return (((tokens * 17 + features * 13 + layer * 7 + plane * 19 + self.seed % 251 + salt)
                 % 251 - 125).float() / 256).to(torch.bfloat16)

    def fetch_plane(self, cache_id, logical_layer, slot_bytes):
        count = self.prompts[cache_id]
        layer, plane = divmod(logical_layer, 2)
        width = (512, 64)[plane]
        if slot_bytes != width * 2:
            raise ValueError("fixture plane width mismatch")
        data = self.tensor(layer, plane, count, width, cache_id=cache_id)
        import ctypes
        return list(range(count)), ctypes.string_at(data.data_ptr(), count * slot_bytes)

    def initialize(self, caches, hot_blocks, indexer_blocks, cache_id, *, batch_size=1, lane=0):
        """Only prompt Indexer and 8K actual KV reach NPU, one page at a time."""
        import torch
        pool_blocks = next(iter(caches.values()))[0].shape[0] - 16 * batch_size
        sfa_table(hot_blocks, pool_blocks, lane)
        if not self.prompts:
            raise RuntimeError("fixture identity not bound")
        count = self.prompts[cache_id]
        needed = (count + PAGE - 1) // PAGE
        if len(indexer_blocks) < needed or len(set(indexer_blocks[:needed])) != needed:
            raise ValueError("incomplete/aliased Indexer prompt table")
        for layer, planes in enumerate(caches.values()):
            for plane, width in enumerate((512, 64)):
                arena = planes[plane]
                arena[pool_blocks + lane * 16:pool_blocks + (lane + 1) * 16].zero_()
                values = self.tensor(layer, plane, HOT, width, cache_id=cache_id).view(64, PAGE, 1, width)
                for page, block in enumerate(hot_blocks):
                    arena[block].copy_(values[page])
            indexer = planes[2]
            values = self.tensor(layer, 2, count, 128, cache_id=cache_id).view(count, 1, 128)
            for page in range((count + PAGE - 1) // PAGE):
                block = int(indexer_blocks[page])
                if not 0 < block < indexer.shape[0]:
                    raise ValueError("Indexer block outside registered tensor")
                size = min(PAGE, count - page * PAGE)
                indexer[block, :size].copy_(values[page * PAGE:page * PAGE + size])
        if next(iter(caches.values()))[0].device.type != "cpu":
            torch.npu.synchronize()


class Hot8kPoolAdapter:
    """Scheduler-only lease ownership over the existing vLLM BlockPool."""
    def __init__(self, pool=None, batch_size=1):
        self.batch_size = batch_size
        if pool is None:
            from vllm.v1.core.block_pool import BlockPool
            pool = BlockPool(1 + 64 * batch_size, False, PAGE)
        self.pool = pool
        self.leases = {}
        self.pending = set()

    def acquire(self, request_id):
        if request_id in self.leases:
            return [b.block_id - 1 for b in self.leases[request_id]]
        if len(self.leases) >= self.batch_size:
            raise RuntimeError("hot8k pool is full, including pending drain")
        blocks = self.pool.get_new_blocks(64)
        try:
            sfa_table([b.block_id - 1 for b in blocks], self.pool.num_gpu_blocks - 1)
        except Exception:
            self.pool.free_blocks(blocks)
            raise
        self.leases[request_id] = blocks
        return [b.block_id - 1 for b in blocks]

    def finish(self, request_id):
        if request_id in self.leases:
            self.pending.add(request_id)

    def complete(self, request_id):
        # Called only with framework-aggregated finished_sending after TP drain.
        if request_id not in self.pending:
            return
        self.pool.free_blocks(self.leases[request_id])
        del self.leases[request_id]
        self.pending.remove(request_id)


class Hot8kBenchmarkSchedulerAdapter:
    def __init__(self, scheduler, pool=None, batch_size=1, *, max_prompt_tokens=DEFAULT_INPUT_TOKENS):
        self.scheduler = scheduler
        self.batch_size = batch_size
        self.max_prompt_tokens = max_prompt_tokens
        self.pool = Hot8kPoolAdapter(pool, batch_size)
        self.bindings = {}

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.config_data import LoadSpec
        count = len(request.prompt_token_ids)
        if not HOT <= count <= self.max_prompt_tokens or num_computed_tokens:
            raise ValueError(f"hot8k requires a fresh [{HOT},{self.max_prompt_tokens}]-token fixture prefix")
        if len(self.pool.leases) >= self.batch_size and request.request_id not in self.pool.leases:
            return None, False
        self.scheduler.load_specs[request.request_id] = LoadSpec(0, count - 1, False)
        return count - 1, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.scheduler.update_state_after_alloc(request, blocks, num_external_tokens)
        hot = self.pool.acquire(request.request_id)
        occupied = {binding["lane"] for key, binding in self.bindings.items() if key != request.request_id}
        previous = self.bindings.get(request.request_id)
        lane = previous["lane"] if previous is not None else min(set(range(self.batch_size)) - occupied)
        self.bindings[request.request_id] = {"hot_blocks": hot, "pool_blocks": self.pool.pool.num_gpu_blocks - 1,
                                            "lane": lane, "indexer_blocks": list(blocks.get_block_ids()[0])}

    def build_connector_meta(self, output):
        if output.preempted_req_ids:
            raise RuntimeError("hot8k does not support preemption")
        if any(n != 1 for n in output.num_scheduled_tokens.values()):
            raise RuntimeError("hot8k supports exactly one query per request")
        meta = self.scheduler.build_connector_meta(output)
        for request in meta.requests:
            request.can_save = False
        meta.hot8k_bindings = {key: dict(value) for key, value in self.bindings.items()}
        return meta

    def request_finished(self, request, block_ids):
        self.pool.finish(request.request_id)
        return request.request_id in self.pool.leases, None

    def update_connector_output(self, output):
        for request_id in output.finished_sending or ():
            self.pool.complete(request_id)
            if request_id not in self.pool.leases:
                self.bindings.pop(request_id, None)
