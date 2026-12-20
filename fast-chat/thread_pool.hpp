#pragma once

// Cache-line-isolated persistent spin-assisted thread pool (C++20, zero warnings).
// Tuned for Apple Silicon (128-byte L1/L2 cache lines, P-core USER_INTERACTIVE QoS).

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#if defined(__aarch64__)
#define SQW4_CPU_YIELD() __asm__ __volatile__("yield" ::: "memory")
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SQW4_CPU_YIELD() _mm_pause()
#else
#define SQW4_CPU_YIELD() std::this_thread::yield()
#endif

namespace sqw4 {

class ThreadPool {
public:
    static constexpr int MAX_THREADS = 64;

    explicit ThreadPool(int num_threads = 6)
        : num_threads_(std::max(1, std::min(num_threads, MAX_THREADS))) {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        int workers = num_threads_ - 1;
        workers_.reserve(static_cast<size_t>(workers));
        for (int i = 0; i < workers; ++i) {
            workers_.emplace_back([this, tid = i + 1]() {
#if defined(__APPLE__)
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
                worker_loop(tid);
            });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            busy_.store(false, std::memory_order_release);
            uint64_t next_gen = (gen_.load(std::memory_order_relaxed) >> 8) + 1;
            gen_.store(next_gen << 8, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int num_threads() const { return num_threads_; }

    void enter_busy() {
        if (num_threads_ <= 1) return;
        if (!busy_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(mu_);
            busy_.store(true, std::memory_order_release);
        }
        cv_.notify_all();
    }

    void leave_busy() {
        if (num_threads_ <= 1) return;
        busy_.store(false, std::memory_order_release);
    }

    template <typename Fn>
    void parallel_for(int n, Fn&& fn, int min_chunk = 1, int max_threads = 0) {
        if (n <= 0) return;
        int active = max_threads > 0 ? std::min(max_threads, num_threads_) : num_threads_;
        int needed = (n + min_chunk - 1) / min_chunk;
        if (needed < active) active = needed;
        if (active <= 1) {
            fn(0, n, 0);
            return;
        }

        using FnType = std::remove_reference_t<Fn>;
        Task task;
        task.n = n;
        task.active_threads = active;
        task.fn = &fn;
        task.trampoline = [](const void* fptr, int begin, int end, int tid) {
            (*static_cast<const FnType*>(fptr))(begin, end, tid);
        };

        current_task_.store(&task, std::memory_order_relaxed);
        uint64_t next_gen = (gen_.load(std::memory_order_relaxed) >> 8) + 1;
        uint64_t token = (next_gen << 8) | static_cast<uint64_t>(active);
        gen_.store(token, std::memory_order_release);

        if (!busy_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }

        int chunk = (n + active - 1) / active;
        int c0_end = std::min(chunk, n);
        fn(0, c0_end, 0);

        for (int i = 1; i < active; ++i) {
            int wait_spins = 0;
            while (done_slots_[i].gen.load(std::memory_order_acquire) < next_gen) {
                if (++wait_spins < 16384) SQW4_CPU_YIELD();
                else { std::this_thread::yield(); wait_spins = 0; }
            }
        }
        current_task_.store(nullptr, std::memory_order_relaxed);
    }

    template <typename Fn>
    void parallel_run(Fn&& fn, int max_threads = 0) {
        int active = max_threads > 0 ? std::min(max_threads, num_threads_) : num_threads_;
        if (active <= 1) {
            fn(0, 1);
            return;
        }
        parallel_for(active, [&](int, int, int tid) { fn(tid, active); }, 1, active);
    }

private:
    struct Task {
        int n = 0;
        int active_threads = 1;
        const void* fn = nullptr;
        void (*trampoline)(const void*, int, int, int) = nullptr;
    };

    struct alignas(128) DoneSlot {
        std::atomic<uint64_t> gen{0};
    };

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        int spin_iters = 0;
        while (true) {
            uint64_t cur = gen_.load(std::memory_order_acquire);
            uint64_t cur_gen = cur >> 8;
            if (cur_gen == seen_gen) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (busy_.load(std::memory_order_relaxed)) {
                    // ~45 us spin covers intra-token serial gaps cleanly without livelock on 8/8 P-cores
                    if (++spin_iters < 65536) {
                        SQW4_CPU_YIELD();
                    } else {
                        std::this_thread::yield();
                        spin_iters = 0;
                    }
                    continue;
                }
                spin_iters = 0;
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return (gen_.load(std::memory_order_acquire) >> 8) != seen_gen ||
                           busy_.load(std::memory_order_acquire) ||
                           stop_.load(std::memory_order_acquire);
                });
                continue;
            }
            spin_iters = 0;
            seen_gen = cur_gen;
            if (stop_.load(std::memory_order_acquire)) return;

            int active = static_cast<int>(cur & 0xFFu);
            if (tid < active) {
                const Task* t = current_task_.load(std::memory_order_acquire);
                if (t) {
                    int n = t->n;
                    int chunk = (n + active - 1) / active;
                    int begin = tid * chunk;
                    int end = std::min(begin + chunk, n);
                    if (begin < end) {
                        t->trampoline(t->fn, begin, end, tid);
                    }
                }
                done_slots_[tid].gen.store(seen_gen, std::memory_order_release);
            }
        }
    }

    int num_threads_;
    std::vector<std::thread> workers_;

    alignas(128) std::atomic<uint64_t> gen_{0};
    alignas(128) std::atomic<bool> busy_{false};
    alignas(128) std::atomic<bool> stop_{false};
    alignas(128) std::atomic<const Task*> current_task_{nullptr};
    alignas(128) DoneSlot done_slots_[MAX_THREADS];

    std::mutex mu_;
    std::condition_variable cv_;
};

} // namespace sqw4
