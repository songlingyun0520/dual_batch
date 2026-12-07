// Adapted from xkv b04fa158, hiindex_kvof.cpp. Compact joint lanes only.
#include <acl/acl_rt.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <cstring>
#include <limits>
#include <atomic>
#include <thread>
#include <stdexcept>
#include <system_error>
#include <variant>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace kvof {

namespace {

void CheckAcl(aclError code, const char* action) {
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string("KVoF ") + action +
                                 " failed: aclError=" + std::to_string(code));
    }
}

inline void PrefetchRecord(const std::uint8_t* source, std::size_t bytes) {
    for (std::size_t offset = 0; offset < bytes; offset += 512) {
        __builtin_prefetch(source + offset, 0, 3);
    }
}

enum class PairedGatherMode { Auto, Baseline, Runs, Prefetch, Ordered, Fixed, Sorted, Parallel, ParallelFixed, Spawn };

struct PairedGatherOptions {
    PairedGatherMode mode = PairedGatherMode::Auto;
    std::size_t distance = 4;
    std::size_t threads = 1;
    std::size_t min_parallel_bytes = 512 * 1024;
};

std::size_t PairedGatherEnvSize(const char* name, std::size_t fallback,
                              std::size_t maximum) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    if (!*value) throw std::invalid_argument(std::string(name) + " is empty");
    std::size_t result = 0;
    for (const char* p = value; *p; ++p) {
        if (*p < '0' || *p > '9' || result > maximum / 10)
            throw std::invalid_argument(std::string(name) + " is out of range");
        result = result * 10 + static_cast<std::size_t>(*p - '0');
        if (result > maximum)
            throw std::invalid_argument(std::string(name) + " is out of range");
    }
    return result;
}

const PairedGatherOptions& GetPairedGatherOptions() {
    static const PairedGatherOptions options = [] {
        PairedGatherOptions result;
        const char* mode = std::getenv("XKVCACHE_KVOF_PAIRED_GATHER_MODE");
        if (!mode || std::strcmp(mode, "auto") == 0) {}
        else if (std::strcmp(mode, "prefetch") == 0) result.mode = PairedGatherMode::Prefetch;
        else if (std::strcmp(mode, "baseline") == 0) result.mode = PairedGatherMode::Baseline;
        else if (std::strcmp(mode, "runs") == 0) result.mode = PairedGatherMode::Runs;
        else if (std::strcmp(mode, "ordered") == 0) result.mode = PairedGatherMode::Ordered;
        else if (std::strcmp(mode, "fixed") == 0) result.mode = PairedGatherMode::Fixed;
        else if (std::strcmp(mode, "sorted") == 0) result.mode = PairedGatherMode::Sorted;
        else if (std::strcmp(mode, "parallel") == 0) result.mode = PairedGatherMode::Parallel;
        else if (std::strcmp(mode, "parallel_fixed") == 0) result.mode = PairedGatherMode::ParallelFixed;
        else if (std::strcmp(mode, "spawn") == 0) result.mode = PairedGatherMode::Spawn;
        else throw std::invalid_argument("invalid paired gather mode");
        result.distance = PairedGatherEnvSize("XKVCACHE_KVOF_PAIRED_PREFETCH_DISTANCE", 4, 64);
        result.threads = PairedGatherEnvSize("XKVCACHE_KVOF_PAIRED_GATHER_THREADS", 4, 8);
        if (!result.threads) throw std::invalid_argument("paired gather threads must be 1..8");
        result.min_parallel_bytes = PairedGatherEnvSize(
            "XKVCACHE_KVOF_PAIRED_PARALLEL_MIN_BYTES", 512 * 1024, 64 * 1024 * 1024);
        return result;
    }();
    return options;
}

using PairedSources = std::vector<std::array<std::uint64_t, 2>>;

inline void PrefetchPairedRecord(std::uint64_t address, std::size_t bytes) {
    // host_gather.h's ordered 64-byte hints, bounded for generic large records.
    const auto* source = reinterpret_cast<const std::uint8_t*>(address);
    const auto limit = std::min(bytes, std::size_t{2048});
    for (std::size_t offset = 0; offset < limit; offset += 64)
        __builtin_prefetch(source + offset, 0, 3);
    if (limit) __builtin_prefetch(source + limit - 1, 0, 3);
}

void GatherPairedPlane(const PairedSources& sources, std::size_t plane,
                       std::size_t begin, std::size_t end, std::size_t bytes,
                       std::uint8_t* destination, std::size_t distance) {
    // Coalesce only truly contiguous payloads. RoPE's source slot stride can
    // be 1024 even though its payload is only 128 bytes.
    const bool prefetch = distance && bytes >= 128 && bytes <= 2048 &&
        end - begin >= 2 * distance && end - begin > 1 &&
        sources[begin + 1][plane] != sources[begin][plane] + bytes;
    if (prefetch)
        for (std::size_t i = begin; i < begin + distance; ++i)
            PrefetchPairedRecord(sources[i][plane], bytes);
    for (std::size_t first = begin; first < end;) {
        std::size_t next = first + 1;
        while (next < end && sources[next][plane] == sources[next - 1][plane] + bytes)
            ++next;
        if (prefetch && next == first + 1 && end - first > distance)
            PrefetchPairedRecord(sources[first + distance][plane], bytes);
        std::memcpy(destination + first * bytes,
                    reinterpret_cast<const void*>(sources[first][plane]),
                    (next - first) * bytes);
        first = next;
    }
}

template <std::size_t LatentBytes, std::size_t RopeBytes>
void GatherPairedFixed(const PairedSources& sources, std::size_t begin,
                       std::size_t end, std::uint8_t* latent, std::uint8_t* rope,
                       std::size_t distance) {
    const auto ahead = std::min(distance, end - begin);
    for (std::size_t i = begin; i < begin + ahead; ++i) {
        PrefetchPairedRecord(sources[i][0], LatentBytes);
        PrefetchPairedRecord(sources[i][1], RopeBytes);
    }
    for (std::size_t i = begin; i < end; ++i) {
        if (ahead && end - i > ahead) {
            PrefetchPairedRecord(sources[i + ahead][0], LatentBytes);
            PrefetchPairedRecord(sources[i + ahead][1], RopeBytes);
        }
        std::memcpy(latent + i * LatentBytes,
                    reinterpret_cast<const void*>(sources[i][0]), LatentBytes);
        std::memcpy(rope + i * RopeBytes,
                    reinterpret_cast<const void*>(sources[i][1]), RopeBytes);
    }
}

struct PairedGatherJob {
    const PairedSources& sources;
    std::uint8_t* latent;
    std::uint8_t* rope;
    std::size_t latent_bytes, rope_bytes, distance;
    bool fixed;

    void Run(std::size_t begin, std::size_t end) const {
        if (fixed && latent_bytes == 1024 && rope_bytes == 128) {
            GatherPairedFixed<1024, 128>(sources, begin, end, latent, rope, distance);
        } else {
            GatherPairedPlane(sources, 0, begin, end, latent_bytes, latent, distance);
            GatherPairedPlane(sources, 1, begin, end, rope_bytes, rope, distance);
        }
    }
};

// Reused by a calling thread; workers touch CPU bytes only, never ACL state.
// Condition-variable sleep avoids consuming cores while the NPU is running.
class PairedGatherWorkers {
public:
    explicit PairedGatherWorkers(std::size_t threads) : threads_(threads) {
        try {
            for (std::size_t worker = 1; worker < threads_; ++worker)
                workers_.emplace_back([this, worker] { Worker(worker); });
        } catch (...) {
            Stop();
            throw;
        }
    }
    ~PairedGatherWorkers() { Stop(); }
    PairedGatherWorkers(const PairedGatherWorkers&) = delete;
    PairedGatherWorkers& operator=(const PairedGatherWorkers&) = delete;

    void Run(const PairedGatherJob& job) {
        const auto n = job.sources.size();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = &job;
            remaining_ = threads_ - 1;
            ++generation_;
        }
        ready_.notify_all();
        job.Run(0, n / threads_);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this] { return remaining_ == 0; });
        job_ = nullptr;
    }
private:
    void Stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }
    void Worker(std::size_t worker) {
        std::size_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            ready_.wait(lock, [this, seen] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            const auto* job = job_;
            const auto n = job->sources.size();
            lock.unlock();
            job->Run(n * worker / threads_, n * (worker + 1) / threads_);
            lock.lock();
            if (--remaining_ == 0) done_.notify_one();
        }
    }
    std::size_t threads_, remaining_ = 0, generation_ = 0;
    bool stopping_ = false;
    const PairedGatherJob* job_ = nullptr;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    std::vector<std::thread> workers_;
};

std::unique_ptr<PairedGatherWorkers>& PairedGatherWorkerStorage() {
    thread_local std::unique_ptr<PairedGatherWorkers> workers;
    return workers;
}

PairedGatherWorkers* GetPairedGatherWorkers() {
    auto& workers = PairedGatherWorkerStorage();
    thread_local bool unavailable = false;
    if (!workers && !unavailable) {
        try {
            workers = std::make_unique<PairedGatherWorkers>(GetPairedGatherOptions().threads);
        } catch (const std::system_error&) {
            // CPU thread exhaustion must not turn a valid KV restore into a
            // failed graph replay. The constructor joins partial worker sets.
            unavailable = true;
        }
    }
    return workers.get();
}

void WarmPairedGatherWorkers() {
    const auto& options = GetPairedGatherOptions();
    if (options.threads > 1 && (options.mode == PairedGatherMode::Auto ||
        options.mode == PairedGatherMode::Parallel || options.mode == PairedGatherMode::ParallelFixed))
        (void)GetPairedGatherWorkers();
}

void GatherPairedHost(const PairedSources& sources, std::uint8_t* latent,
                      std::uint8_t* rope, std::size_t latent_bytes,
                      std::size_t rope_bytes) {
    const auto& options = GetPairedGatherOptions();
    const auto n = sources.size();
    if (options.mode == PairedGatherMode::Baseline) {
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(latent + i * latent_bytes,
                        reinterpret_cast<const void*>(sources[i][0]), latent_bytes);
            std::memcpy(rope + i * rope_bytes,
                        reinterpret_cast<const void*>(sources[i][1]), rope_bytes);
        }
        return;
    }
    if (options.mode == PairedGatherMode::Ordered) {
        // Runtime-length ordered kernel from host-gather.md, separately per
        // plane, retaining the exact destination index and source slot stride.
        for (std::size_t plane = 0; plane < 2; ++plane) {
            const auto bytes = plane == 0 ? latent_bytes : rope_bytes;
            auto* destination = plane == 0 ? latent : rope;
            const auto ahead = std::min(options.distance, n);
            for (std::size_t i = 0; i < ahead; ++i) PrefetchPairedRecord(sources[i][plane], bytes);
            for (std::size_t i = 0; i < n; ++i) {
                if (ahead && n - i > ahead) PrefetchPairedRecord(sources[i + ahead][plane], bytes);
                std::memcpy(destination + i * bytes,
                            reinterpret_cast<const void*>(sources[i][plane]), bytes);
            }
        }
        return;
    }
    if (options.mode == PairedGatherMode::Sorted) {
        // Unlike the reference unordered kernel, scatter back to original
        // indices so token->HBM mapping remains unchanged. Include sort cost.
        std::vector<std::size_t> order(n);
        for (std::size_t i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return sources[a][0] < sources[b][0];
        });
        for (std::size_t rank = 0; rank < n; ++rank) {
            if (options.distance && n - rank > options.distance) {
                const auto future = order[rank + options.distance];
                PrefetchPairedRecord(sources[future][0], latent_bytes);
                PrefetchPairedRecord(sources[future][1], rope_bytes);
            }
            const auto i = order[rank];
            std::memcpy(latent + i * latent_bytes, reinterpret_cast<const void*>(sources[i][0]), latent_bytes);
            std::memcpy(rope + i * rope_bytes, reinterpret_cast<const void*>(sources[i][1]), rope_bytes);
        }
        return;
    }
    const PairedGatherJob job{sources, latent, rope, latent_bytes, rope_bytes,
        options.mode == PairedGatherMode::Runs ? 0 : options.distance,
        options.mode == PairedGatherMode::Fixed || options.mode == PairedGatherMode::ParallelFixed ||
        (options.mode == PairedGatherMode::Auto &&
         (n < 2 || sources[1][0] != sources[0][0] + latent_bytes))};
    const bool parallel = options.threads > 1 && n >= options.threads &&
        n * (latent_bytes + rope_bytes) >= options.min_parallel_bytes;
    if (parallel && (options.mode == PairedGatherMode::Parallel ||
                     options.mode == PairedGatherMode::ParallelFixed ||
                     options.mode == PairedGatherMode::Auto)) {
        if (auto* workers = GetPairedGatherWorkers()) workers->Run(job);
        else job.Run(0, n);
    } else if (parallel && options.mode == PairedGatherMode::Spawn) {
        // Experimental control: deliberately includes creation/join overhead.
        std::vector<std::thread> workers;
        try {
            for (std::size_t i = 1; i < options.threads; ++i)
                workers.emplace_back([&, i] {
                    job.Run(n * i / options.threads, n * (i + 1) / options.threads);
                });
        } catch (...) {
            for (auto& worker : workers) worker.join();
            throw;
        }
        job.Run(0, n / options.threads);
        for (auto& worker : workers) worker.join();
    } else {
        job.Run(0, n);
    }
}

}  // namespace


// Direct address adapter for contiguous, prefill-populated BF16 CPU planes.
// Python retains the storage and drains in-flight loads before lane reuse.
struct PromptIndex {
    std::vector<std::array<uint64_t,2>> bases;
    size_t length;
    PairedSources batchQueryPairedIndex(const std::string& key, size_t layer,
            const std::vector<uint32_t>& ids, size_t latent, size_t rope) const {
        const auto lane = std::stoul(key);
        if (lane >= 8 || layer >= bases.size() || ids.size() != 128)
            throw std::runtime_error("bad M128 prompt lookup");
        PairedSources result;
        result.reserve(ids.size());
        for (const auto token : ids) {
            if (token >= 8192 || token >= length)
                throw std::runtime_error("token outside M128 hot window");
            const auto pos = lane * length + token;
            result.push_back({bases[layer][0] + pos * latent, bases[layer][1] + pos * rope});
        }
        return result;
    }
};

struct HiIndexKVoF {
    struct GraphLoader;
    PromptIndex engine_;
    std::mutex mutex_, graph_requests_mutex_;
    std::map<uint64_t,std::string> graph_requests_;
    aclrtStream block_stream_ = nullptr;
    aclrtEvent paired_done_events_[2]{};
    void* paired_pinned_[2]{};
    bool paired_inflight_[2]{};
    size_t paired_bytes_ = 0, paired_buffer_index_ = 0;
    std::unique_ptr<GraphLoader> graph_loader_;
    HiIndexKVoF(std::vector<std::array<uint64_t,2>> bases, size_t length);
    ~HiIndexKVoF();
    bool PrepareGraphLoaderBuffers(size_t, size_t, size_t);
    void RegisterGraphRequest(uint64_t, const std::string&);
    void UnregisterGraphRequest(uint64_t);
    bool StartGraphLoader(uint64_t,size_t,uint64_t,const std::vector<uint64_t>&);
    bool ResetGraphLoaderEvents();
    void StopGraphLoader();
    std::map<std::string,uint64_t> getGraphLoaderStats();
};

// Fixed descriptor ABI shared with the graph-side tensor builder.
// [sequence, batch, status, reserved], then batch lanes of:
// [request_handle, layer, miss_count, latent_base, rope_base,
//  latent_bytes, rope_bytes, block_tokens, token_ids[2048]], followed by a
// commit sequence word. Destination records are compact from each base.
namespace {
constexpr std::size_t kGraphHeaderWords = 4;
constexpr std::size_t kGraphLaneHeaderWords = 8;
constexpr std::size_t kGraphMaxTokens = 2048;
constexpr std::size_t kGraphLaneWords = kGraphLaneHeaderWords + kGraphMaxTokens;
constexpr std::size_t kGraphMaxBatch = 8;
constexpr std::size_t kGraphOverheadWords = kGraphHeaderWords + 1;

std::size_t GraphDescriptorCapacity(std::size_t words) {
    if (words < kGraphOverheadWords + kGraphLaneWords ||
        (words - kGraphOverheadWords) % kGraphLaneWords != 0 ||
        (words - kGraphOverheadWords) / kGraphLaneWords > kGraphMaxBatch)
        throw std::invalid_argument("invalid graph loader descriptor size");
    return (words - kGraphOverheadWords) / kGraphLaneWords;
}
}

struct HiIndexKVoF::GraphLoader {
    HiIndexKVoF& owner;
    volatile std::uint64_t* descriptor;
    std::size_t descriptor_words;
    const std::size_t descriptor_capacity;
    void* status_device;
    std::vector<aclrtEvent> done_events;
    aclrtStream reset_stream = nullptr;
    aclrtContext context = nullptr;
    std::atomic<bool> running{false};
    std::atomic<std::uint64_t> processed{0};
    std::atomic<std::uint64_t> failures{0};
    std::atomic<std::uint64_t> last_sequence{0};
    std::atomic<int> last_error{0};
    std::atomic<std::uint64_t> last_stage{0};
    std::atomic<std::uint64_t> joint_descriptors{0};
    std::atomic<std::uint64_t> last_joint_lanes{0};
    std::atomic<std::uint64_t> max_joint_lanes{0};
    std::thread thread;

    GraphLoader(HiIndexKVoF& owner_, std::uint64_t descriptor_host,
                std::size_t words, std::uint64_t status_device_,
                const std::vector<std::uint64_t>& events)
        : owner(owner_),
          descriptor(reinterpret_cast<volatile std::uint64_t*>(descriptor_host)),
          descriptor_words(words),
          descriptor_capacity(GraphDescriptorCapacity(words)),
          status_device(reinterpret_cast<void*>(status_device_)) {
        done_events.reserve(events.size());
        for (const auto event : events)
            done_events.push_back(reinterpret_cast<aclrtEvent>(event));
        CheckAcl(aclrtGetCurrentContext(&context), "get graph loader context");
        if (!context || !descriptor || !status_device || done_events.empty())
            throw std::invalid_argument("graph loader received null fixed resource");
        for (const auto event : done_events)
            if (!event) throw std::invalid_argument("graph loader received null event");
        CheckAcl(aclrtCreateStream(&reset_stream), "create graph reset stream");
        running.store(true);
        thread = std::thread(&GraphLoader::Run, this);
    }

    ~GraphLoader() {
        Stop();
        if (reset_stream) (void)aclrtDestroyStream(reset_stream);
    }

    void Stop() {
        running.store(false);
        if (thread.joinable()) thread.join();
    }

    bool ResetEvents() {
        // The graph replay path synchronizes the preceding replay before this
        // call. Reset every per-layer event on one stream and wait for those
        // resets to become visible before the next replay can consume them.
        for (const auto event : done_events)
            CheckAcl(aclrtResetEvent(event, reset_stream),
                     "reset graph loader event");
        CheckAcl(aclrtSynchronizeStream(reset_stream),
                 "complete graph loader event reset");
        return true;
    }

    [[noreturn]] void Fail(std::uint64_t sequence, const char* reason) noexcept {
        last_error.store(-1);
        failures.fetch_add(1);
        running.store(false);
        std::fprintf(stderr,
                     "XKVCACHE_GRAPH_LOADER_FATAL pid=%ld sequence=%llu stage=%llu: %s\n",
                     static_cast<long>(getpid()),
                     static_cast<unsigned long long>(sequence),
                     static_cast<unsigned long long>(last_stage.load()), reason);
        std::fflush(stderr);
        // Do not release the graph's completion event on failure. Exiting the
        // entire worker lets the executor's death monitor stop every TP rank,
        // including peers already waiting in HCCL. No Python/GIL callback or
        // device synchronization is needed, and destructors must not wait on
        // the graph that is deliberately still blocked on this failed load.
        std::_Exit(86);
    }

    // Compact lanes use separate slices in one staging buffer. Queue each
    // lane's H2D as soon as its Host gather finishes, then join once per layer.
    std::size_t RestoreJointLanes(std::size_t batch, aclrtStream completion_stream,
                                  std::array<std::string, kGraphMaxBatch>& request_ids,
                                  std::vector<std::uint32_t>& tokens) {
        constexpr std::size_t latent_bytes = 1024;
        constexpr std::size_t rope_bytes = 128;
        constexpr std::size_t record_bytes = latent_bytes + rope_bytes;
        constexpr auto max_address = std::numeric_limits<std::uint64_t>::max();
        struct Lane {
            std::uint64_t handle;
            std::uint32_t layer;
            std::size_t count;
            std::uint64_t latent_base, rope_base;
            const volatile std::uint64_t* token_ids;
        };
        std::array<Lane, kGraphMaxBatch> lanes{};
        std::size_t active = 0, total = 0;
        for (std::size_t i = 0; i < batch; ++i) {
            const auto* lane = descriptor + kGraphHeaderWords + i * kGraphLaneWords;
            const auto count = lane[2];
            if (count > kGraphMaxTokens || !lane[5] || !lane[6]) return 0;
            if (!count) continue;
            if (lane[5] != latent_bytes || lane[6] != rope_bytes || lane[7] != 128)
                return 0;
            const auto latent_base = lane[3];
            const auto rope_base = lane[4];
            if (!latent_base || !rope_base ||
                latent_base > max_address - count * latent_bytes ||
                rope_base > max_address - count * rope_bytes)
                return 0;
            lanes[active++] = {lane[0], static_cast<std::uint32_t>(lane[1]),
                               static_cast<std::size_t>(count), latent_base, rope_base,
                               lane + kGraphLaneHeaderWords};
            total += count;
        }
        if (!active) return 0;
        {
            std::lock_guard<std::mutex> lock(owner.graph_requests_mutex_);
            for (std::size_t i = 0; i < active; ++i) {
                const auto request = owner.graph_requests_.find(lanes[i].handle);
                if (request == owner.graph_requests_.end())
                    throw std::runtime_error("unknown graph request handle");
                request_ids[i] = request->second;
            }
        }

        std::lock_guard<std::mutex> lock(owner.mutex_);
        const auto index = owner.paired_buffer_index_ & 1U;
        const auto event = owner.paired_done_events_[index];
        const auto stream = owner.block_stream_;
        auto* staging = static_cast<std::uint8_t*>(owner.paired_pinned_[index]);
        auto& inflight = owner.paired_inflight_[index];
        if (!stream || !event || !staging || total * record_bytes > owner.paired_bytes_)
            return 0;
        if (inflight) {
            CheckAcl(aclrtSynchronizeEvent(event), "reuse joint staging");
            inflight = false;
        }
        ++owner.paired_buffer_index_;

        for (std::size_t i = 0; i < active; ++i) {
            const auto& lane = lanes[i];
            tokens.clear();
            for (std::size_t j = 0; j < kGraphMaxTokens && tokens.size() < lane.count; ++j) {
                const auto token = lane.token_ids[j];
                if (token != max_address)
                    tokens.push_back(static_cast<std::uint32_t>(token));
            }
            if (tokens.size() != lane.count)
                throw std::runtime_error("graph loader compact token count mismatch");
            last_stage.store(33);
            // The batch-8 direct index validates the two plane widths and
            // ready bits, including the compact 128-byte RoPE stride.
            const auto sources = owner.engine_.batchQueryPairedIndex(
                request_ids[i], lane.layer, tokens, latent_bytes, rope_bytes);
            if (sources.size() != lane.count)
                throw std::runtime_error("paired Get invalid source layout or missing/unfinished plane");

            const auto latent_size = lane.count * latent_bytes;
            const auto rope_size = lane.count * rope_bytes;
            auto* rope = staging + latent_size;
            last_stage.store(35);
            GatherPairedHost(sources, staging, rope, latent_bytes, rope_bytes);
            CheckAcl(aclrtMemcpyAsync(reinterpret_cast<void*>(lane.latent_base),
                                     latent_size, staging, latent_size,
                                     ACL_MEMCPY_HOST_TO_DEVICE, stream),
                     "joint latent H2D");
            CheckAcl(aclrtMemcpyAsync(reinterpret_cast<void*>(lane.rope_base),
                                     rope_size, rope, rope_size,
                                     ACL_MEMCPY_HOST_TO_DEVICE, stream),
                     "joint RoPE H2D");
            staging += latent_size + rope_size;
        }
        last_stage.store(36);
        CheckAcl(aclrtRecordEvent(event, stream), "record joint completion");
        inflight = true;
        CheckAcl(aclrtStreamWaitEvent(completion_stream, event),
                 "make graph loader wait for all active lanes");
        return active;
    }

    void Run() {
        aclrtStream completion_stream = nullptr;
        void* status_host = nullptr;
        std::uint64_t active_sequence = 0;
        try {
            CheckAcl(aclrtSetCurrentContext(context), "set graph loader context");
            CheckAcl(aclrtCreateStream(&completion_stream), "create graph loader stream");
            CheckAcl(aclrtMallocHost(&status_host, 2 * sizeof(std::uint64_t)),
                     "allocate graph loader status");
            auto* status = static_cast<std::uint64_t*>(status_host);
            WarmPairedGatherWorkers();
            std::array<std::string, kGraphMaxBatch> request_ids;
            std::vector<std::uint32_t> tokens;

            tokens.reserve(kGraphMaxTokens);


            std::uint64_t seen = 0;
            while (running.load(std::memory_order_acquire)) {
                const auto sequence = descriptor[0];
                if (!sequence || sequence == seen ||
                    descriptor[descriptor_words - 1] != sequence) {
                    std::this_thread::yield();
                    continue;
                }
                active_sequence = sequence;
                last_stage.store(1);
                std::size_t restored_lanes = 0;
                try {
                    const auto batch = descriptor[1];
                    if (batch == 0 || batch > descriptor_capacity)
                        throw std::runtime_error("invalid graph loader batch/layout");
                    restored_lanes = RestoreJointLanes(batch, completion_stream, request_ids, tokens);
                    size_t expected = 0;
                    for (size_t i = 0; i < batch; ++i) {
                        const auto* lane = descriptor + kGraphHeaderWords + i*kGraphLaneWords;
                        if (lane[2]) ++expected;
                    }
                    if (expected != restored_lanes)
                        throw std::runtime_error("invalid compact M128 descriptor");
                } catch (const std::exception& error) {
                    Fail(sequence, error.what());
                } catch (...) {
                    Fail(sequence, "unknown exception");
                }
                status[0] = sequence;
                status[1] = 0;
                CheckAcl(aclrtMemcpyAsync(status_device, 2 * sizeof(std::uint64_t),
                                          status_host, 2 * sizeof(std::uint64_t),
                                          ACL_MEMCPY_HOST_TO_DEVICE,
                                          completion_stream),
                         "copy graph loader status");
                last_stage.store(5);
                const auto event_index = static_cast<std::size_t>(
                    (sequence - 1) % done_events.size());
                CheckAcl(aclrtRecordEvent(done_events[event_index], completion_stream),
                         "record graph loader completion");
                last_stage.store(6);
                seen = sequence;
                last_sequence.store(sequence);
                last_joint_lanes.store(restored_lanes, std::memory_order_relaxed);
                if (restored_lanes) {
                    joint_descriptors.fetch_add(1, std::memory_order_relaxed);
                    if (restored_lanes > max_joint_lanes.load(std::memory_order_relaxed))
                        max_joint_lanes.store(restored_lanes, std::memory_order_relaxed);
                }
                processed.fetch_add(1);
            }
        } catch (const std::exception& error) {
            Fail(active_sequence, error.what());
        } catch (...) {
            Fail(active_sequence, "unknown exception");
        }
        if (completion_stream) (void)aclrtSynchronizeStream(completion_stream);
        if (status_host) (void)aclrtFreeHost(status_host);
        if (completion_stream) (void)aclrtDestroyStream(completion_stream);
    }
};

bool HiIndexKVoF::PrepareGraphLoaderBuffers(std::size_t max_tokens,
                                            std::size_t latent_bytes,
                                            std::size_t rope_bytes) {
    if (!max_tokens || !latent_bytes || !rope_bytes ||
        latent_bytes > std::numeric_limits<std::size_t>::max() - rope_bytes ||
        max_tokens > std::numeric_limits<std::size_t>::max() /
                         kGraphMaxBatch / (latent_bytes + rope_bytes))
        throw std::invalid_argument("invalid graph loader staging geometry");
    // Keep both buffers large enough for every lane in a full descriptor.
    const auto staging_bytes = max_tokens * (latent_bytes + rope_bytes) * kGraphMaxBatch;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!block_stream_)
        CheckAcl(aclrtCreateStream(&block_stream_),
                 "create graph paired stream");
    CheckAcl(aclrtSynchronizeStream(block_stream_),
             "prepare graph paired stream");
    if (paired_bytes_ < staging_bytes) {
        for (int i = 0; i < 2; ++i) {
            if (paired_pinned_[i])
                CheckAcl(aclrtFreeHost(paired_pinned_[i]),
                         "free graph paired staging");
            paired_pinned_[i] = nullptr;
            paired_inflight_[i] = false;
        }
        for (int i = 0; i < 2; ++i)
            CheckAcl(aclrtMallocHost(&paired_pinned_[i], staging_bytes),
                     "allocate graph paired staging");
        paired_bytes_ = staging_bytes;
    }
    for (int i = 0; i < 2; ++i) {
        if (!paired_done_events_[i])
            CheckAcl(aclrtCreateEvent(&paired_done_events_[i]),
                     "create graph paired completion event");
    }
    return true;
}

void HiIndexKVoF::RegisterGraphRequest(std::uint64_t handle,
                                       const std::string& request_id) {
    if (!handle || request_id.empty())
        throw std::invalid_argument("invalid graph request registration");
    std::lock_guard<std::mutex> lock(graph_requests_mutex_);
    graph_requests_[handle] = request_id;
}

void HiIndexKVoF::UnregisterGraphRequest(std::uint64_t handle) {
    std::lock_guard<std::mutex> lock(graph_requests_mutex_);
    graph_requests_.erase(handle);
}

bool HiIndexKVoF::StartGraphLoader(std::uint64_t descriptor_host,
                                   std::size_t descriptor_words,
                                   std::uint64_t status_device,
                                   const std::vector<std::uint64_t>& done_events) {
    StopGraphLoader();
    graph_loader_ = std::make_unique<GraphLoader>(
        *this, descriptor_host, descriptor_words, status_device, done_events);
    return true;
}

bool HiIndexKVoF::ResetGraphLoaderEvents() {
    if (!graph_loader_)
        throw std::runtime_error("graph loader is not running");
    return graph_loader_->ResetEvents();
}

void HiIndexKVoF::StopGraphLoader() {
    if (graph_loader_) {
        graph_loader_->Stop();
        graph_loader_.reset();
    }
}

std::map<std::string, std::uint64_t> HiIndexKVoF::getGraphLoaderStats() {
    std::map<std::string, std::uint64_t> result;
    if (!graph_loader_) return result;
    result["fatal_on_error"] = 1;
    result["max_descriptor_batch"] = kGraphMaxBatch;
    result["joint_descriptors"] = graph_loader_->joint_descriptors.load();
    result["last_joint_lanes"] = graph_loader_->last_joint_lanes.load();
    result["max_joint_lanes"] = graph_loader_->max_joint_lanes.load();
    result["processed"] = graph_loader_->processed.load();
    result["failures"] = graph_loader_->failures.load();
    result["last_sequence"] = graph_loader_->last_sequence.load();
    result["last_error"] = static_cast<std::uint64_t>(graph_loader_->last_error.load());
    result["last_stage"] = graph_loader_->last_stage.load();
    return result;
}


HiIndexKVoF::HiIndexKVoF(std::vector<std::array<uint64_t,2>> bases, size_t length)
    : engine_{std::move(bases), length} {
    PrepareGraphLoaderBuffers(128, 1024, 128);
}
HiIndexKVoF::~HiIndexKVoF() {
    StopGraphLoader();
    if (block_stream_) aclrtSynchronizeStream(block_stream_);
    for (int i=0; i<2; ++i) {
        if (paired_done_events_[i]) aclrtDestroyEvent(paired_done_events_[i]);
        if (paired_pinned_[i]) aclrtFreeHost(paired_pinned_[i]);
    }
    if (block_stream_) aclrtDestroyStream(block_stream_);
}
}
PYBIND11_MODULE(m128_loader, module) {
    using Loader = kvof::HiIndexKVoF;
    pybind11::class_<Loader>(module, "GraphLoader")
        .def(pybind11::init<std::vector<std::array<uint64_t,2>>,size_t>())
        .def("bind", &Loader::RegisterGraphRequest)
        .def("unbind", &Loader::UnregisterGraphRequest)
        .def("start", &Loader::StartGraphLoader)
        .def("reset", &Loader::ResetGraphLoaderEvents)
        .def("stats", &Loader::getGraphLoaderStats)
        .def("stop", &Loader::StopGraphLoader);
}
