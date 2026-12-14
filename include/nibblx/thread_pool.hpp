#pragma once

#include <type_traits>
#include <thread>
#include <vector>
#include <atomic>
#include <mutex>
#include <condition_variable>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define NIBBLX_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(__ARM_NEON)
#define NIBBLX_CPU_PAUSE() asm volatile("yield" ::: "memory")
#else
#define NIBBLX_CPU_PAUSE() std::this_thread::yield()
#endif

namespace nibblx {

// Lock-free fast-path persistent thread pool (v2.0):
// - ZERO mutex locks and ZERO futex syscalls while workers are actively spinning!
// - Only acquires mutex / notifies CV if at least one worker actually fell asleep.
class ThreadPool {
public:
    explicit ThreadPool(int num_threads)
        : stop_(false), task_fn_(nullptr), task_ctx_(nullptr),
          active_jobs_(0), sleeping_workers_(0), generation_(0) {
        if (num_threads < 1) num_threads = 1;
        num_threads_ = num_threads;
        for (int t = 1; t < num_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_.store(true, std::memory_order_release);
            generation_.fetch_add(1, std::memory_order_release);
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int size() const noexcept { return num_threads_; }

    template <typename Fn>
    void parallel_for_threads(Fn&& fn) {
        if (num_threads_ <= 1) {
            fn(0, 1);
            return;
        }
        using RawFn = std::remove_reference_t<Fn>;
        auto thunk = [](void* ctx, int tid, int nt) {
            (*static_cast<RawFn*>(ctx))(tid, nt);
        };
        task_ctx_ = &fn;
        task_fn_  = thunk;
        active_jobs_.store(num_threads_ - 1, std::memory_order_release);

        // Lock-free publication; only take mutex if a worker is actually sleeping
        generation_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mtx_);
            cv_start_.notify_all();
        }

        // Calling thread executes tid = 0
        fn(0, num_threads_);

        // Wait until all workers finish before returning (guarantees `fn` stays alive)
        int spin = 0;
        while (active_jobs_.load(std::memory_order_acquire) > 0) {
            if (++spin < 4096) NIBBLX_CPU_PAUSE();
            else std::this_thread::yield();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t my_gen = 0;
        while (true) {
            int spin = 0;
            while (generation_.load(std::memory_order_acquire) == my_gen) {
                if (++spin < 16384) {
                    NIBBLX_CPU_PAUSE();
                } else {
                    std::unique_lock<std::mutex> lk(mtx_);
                    sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                    cv_start_.wait(lk, [&]() { return generation_.load(std::memory_order_acquire) != my_gen; });
                    sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
            }
            my_gen = generation_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_acquire)) return;

            auto fn  = task_fn_;
            void* cx = task_ctx_;
            fn(cx, tid, num_threads_);
            active_jobs_.fetch_sub(1, std::memory_order_release);
        }
    }

    int num_threads_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::atomic<bool> stop_;
    void (*task_fn_)(void*, int, int);
    void* task_ctx_;
    alignas(64) std::atomic<int> active_jobs_;
    alignas(64) std::atomic<int> sleeping_workers_;
    alignas(64) std::atomic<uint64_t> generation_;
};

} // namespace nibblx
