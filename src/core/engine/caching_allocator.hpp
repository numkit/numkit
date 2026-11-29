// core/include/numkit/core/caching_allocator.hpp
//
// A `keel::Allocator` wrapper that recycles freed *large* blocks instead of
// returning them to the OS. Blocks of an identical (size, alignment) are pooled
// on a free list, so a later allocation of that size reuses warm, already-
// committed pages — eliminating repeated mmap/VirtualAlloc + demand-zero page
// faults that dominate big transient-array churn.
//
// Small allocations (< minCacheBytes) and any excess beyond maxCachedBytes pass
// straight through to the upstream allocator without locking.

#pragma once

#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/hash.h>
#include <keel/hash_map.h>
#include <keel/memory.h>
#include <keel/sync.h>

#include <new>

namespace numkit {

class CachingAllocator {
public:
    explicit CachingAllocator(
        keel::Allocator *upstream       = nullptr,
        keel::usize      minCacheBytes  = 256u * 1024u,          // cache >= 256 KiB
        keel::usize      maxCachedBytes = 1024u * 1024u * 1024u) // cap 1 GiB resident
        noexcept
        : upstream_(upstream ? upstream : keel::default_allocator()),
          minCache_(minCacheBytes),
          maxCached_(maxCachedBytes),
          free_(upstream_)
    {
        alloc_.alloc   = &CachingAllocator::allocCb;
        alloc_.realloc = &CachingAllocator::reallocCb;
        alloc_.free    = &CachingAllocator::freeCb;
        alloc_.ctx     = this;
    }

    ~CachingAllocator() { releaseCached(); }

    CachingAllocator(const CachingAllocator &)            = delete;
    CachingAllocator &operator=(const CachingAllocator &) = delete;

    [[nodiscard]] keel::Allocator *allocator() noexcept { return &alloc_; }

    // Return every pooled block to upstream (e.g. to reclaim memory at idle).
    void releaseCached() noexcept
    {
        bool hadCached = false;
        {
            keel::LockGuard<keel::Mutex> lk(mu_);
            hadCached = (cachedBytes_ > 0);
            for (auto entry : free_) {
                for (void *p : entry.value) {
                    upstream_->free_bytes(p, entry.key.bytes, entry.key.align);
                }
            }
            free_.clear();
            cachedBytes_ = 0;
        }
        if (hadCached) {
            keel::memory_trim();
        }
    }

private:
    struct BlockKey {
        keel::usize bytes;
        keel::usize align;
        constexpr bool operator==(const BlockKey &o) const noexcept
        {
            return bytes == o.bytes && align == o.align;
        }
    };

    struct BlockKeyHash {
        constexpr keel::u64 operator()(const BlockKey &k) const noexcept
        {
            return keel::hash_combine(keel::hash_u64(k.bytes), k.align);
        }
    };

    void *takeCached(keel::usize bytes, keel::usize align) noexcept
    {
        keel::LockGuard<keel::Mutex> lk(mu_);
        if (keel::Array<void *> *bucket = free_.get(BlockKey{bytes, align})) {
            if (!bucket->empty()) {
                void *p = bucket->back();
                bucket->pop_back();
                cachedBytes_ -= bytes;
                return p;
            }
        }
        return nullptr;
    }

    static void *allocCb(void *ctx, keel::usize bytes, keel::usize align) noexcept
    {
        if (bytes == 0) return nullptr;
        auto *self = static_cast<CachingAllocator *>(ctx);
        if (bytes >= self->minCache_) {
            if (void *p = self->takeCached(bytes, align)) return p;
        }
        void *p = self->upstream_->try_alloc_bytes(bytes, align);
        if (!p) {
            self->releaseCached();
            p = self->upstream_->try_alloc_bytes(bytes, align);
        }
        return p;
    }

    static void freeCb(void *ctx, void *p, keel::usize bytes, keel::usize align) noexcept
    {
        if (!p || bytes == 0) return;
        auto *self = static_cast<CachingAllocator *>(ctx);
        if (bytes >= self->minCache_) {
            try {
                keel::LockGuard<keel::Mutex> lk(self->mu_);
                if (bytes <= self->maxCached_ && self->cachedBytes_ <= self->maxCached_ - bytes) {
                    BlockKey key{bytes, align};
                    keel::Array<void *> *bucket = self->free_.get(key);
                    if (!bucket) {
                        bucket = self->free_.try_insert(key, keel::Array<void *>(self->upstream_)).value;
                    }
                    bucket->push_back(p);
                    self->cachedBytes_ += bytes;
                    return;
                }
            } catch (...) {
                // Fall through to upstream free if free-list growth fails.
            }
        }
        self->upstream_->free_bytes(p, bytes, align);
    }

    static void *reallocCb(void *ctx, void *p, keel::usize oldBytes, keel::usize newBytes,
                           keel::usize align) noexcept
    {
        auto *self = static_cast<CachingAllocator *>(ctx);
        if (!p) return allocCb(ctx, newBytes, align);
        if (newBytes == 0) {
            freeCb(ctx, p, oldBytes, align);
            return nullptr;
        }
        if (oldBytes < self->minCache_ && newBytes < self->minCache_) {
            void *rp = self->upstream_->try_realloc_bytes(p, oldBytes, newBytes, align);
            if (!rp) {
                self->releaseCached();
                rp = self->upstream_->try_realloc_bytes(p, oldBytes, newBytes, align);
            }
            return rp;
        }
        if (newBytes == oldBytes) return p;
        void *np = allocCb(ctx, newBytes, align);
        if (!np) return nullptr;
        if (oldBytes > 0) {
            keel::mem_copy(np, p, keel::min(oldBytes, newBytes));
        }
        freeCb(ctx, p, oldBytes, align);
        return np;
    }

    keel::Allocator                                            alloc_{};
    keel::Allocator                                           *upstream_;
    keel::usize                                                minCache_;
    keel::usize                                                maxCached_;
    keel::Mutex                                                mu_;
    keel::HashMap<BlockKey, keel::Array<void *>, BlockKeyHash> free_;
    keel::usize                                                cachedBytes_ = 0;
};

// Process-wide cached allocator wrapping `keel::default_allocator()`. Used as
// the implicit allocator for default-constructed Engines so large transient
// arrays recycle their backing pages. Embedders passing their own Allocator*
// keep full control and are NOT wrapped.
inline keel::Allocator *defaultCachedAllocator() noexcept
{
    static CachingAllocator instance(keel::default_allocator());
    return instance.allocator();
}

// ============================================================
// QuotaAllocator — lock-free byte-accounting & hard-limit wrapper
//
// Refcounted across the owning Engine (`+1`) and every live block (`+1` each)
// so Values returned by `Engine::eval` may safely outlive the `Engine` instance
// without dangling `DataBuffer::alloc_` pointers.
// ============================================================
class QuotaAllocator {
public:
    static QuotaAllocator *create(keel::Allocator *upstream)
    {
        keel::Allocator *host = keel::default_allocator();
        void *mem = host->alloc_bytes(sizeof(QuotaAllocator), alignof(QuotaAllocator));
        return ::new (mem) QuotaAllocator(upstream ? upstream : defaultCachedAllocator());
    }

    void releaseEngineOwner() noexcept
    {
        maxBytes_.store(0, keel::MemoryOrder::Release);
        if (activeRefs_.fetch_sub(1, keel::MemoryOrder::AcqRel) == 1) {
            destroySelf();
        }
    }

    [[nodiscard]] keel::Allocator *allocator() noexcept { return &alloc_; }

    void setMaxBytes(keel::usize limit) noexcept
    {
        maxBytes_.store(limit, keel::MemoryOrder::Release);
    }

    [[nodiscard]] keel::usize maxBytes() const noexcept
    {
        return maxBytes_.load(keel::MemoryOrder::Acquire);
    }

    [[nodiscard]] keel::usize usedBytes() const noexcept
    {
        return usedBytes_.load(keel::MemoryOrder::Acquire);
    }

private:
    explicit QuotaAllocator(keel::Allocator *upstream) noexcept
        : upstream_(upstream)
    {
        alloc_.alloc   = &QuotaAllocator::allocCb;
        alloc_.realloc = &QuotaAllocator::reallocCb;
        alloc_.free    = &QuotaAllocator::freeCb;
        alloc_.ctx     = this;
    }

    void destroySelf() noexcept
    {
        keel::Allocator *host = keel::default_allocator();
        this->~QuotaAllocator();
        host->free_bytes(this, sizeof(QuotaAllocator), alignof(QuotaAllocator));
    }

    bool tryReserve(keel::usize delta) noexcept
    {
        const keel::usize limit = maxBytes_.load(keel::MemoryOrder::Acquire);
        if (limit > 0) {
            keel::usize cur = usedBytes_.load(keel::MemoryOrder::Relaxed);
            for (;;) {
                if (delta > limit || cur > limit - delta)
                    return false;
                if (usedBytes_.compare_exchange_weak(cur, cur + delta,
                                                     keel::MemoryOrder::AcqRel,
                                                     keel::MemoryOrder::Relaxed)) {
                    return true;
                }
            }
        }
        usedBytes_.fetch_add(delta, keel::MemoryOrder::Relaxed);
        return true;
    }

    static void *allocCb(void *ctx, keel::usize bytes, keel::usize align) noexcept
    {
        if (bytes == 0) return nullptr;
        auto *self = static_cast<QuotaAllocator *>(ctx);
        if (!self->tryReserve(bytes))
            return nullptr;
        void *p = self->upstream_->try_alloc_bytes(bytes, align);
        if (!p) {
            self->usedBytes_.fetch_sub(bytes, keel::MemoryOrder::Relaxed);
            return nullptr;
        }
        self->activeRefs_.fetch_add(1, keel::MemoryOrder::Relaxed);
        return p;
    }

    static void freeCb(void *ctx, void *p, keel::usize bytes, keel::usize align) noexcept
    {
        if (!p || bytes == 0) return;
        auto *self = static_cast<QuotaAllocator *>(ctx);
        self->upstream_->free_bytes(p, bytes, align);
        self->usedBytes_.fetch_sub(bytes, keel::MemoryOrder::Relaxed);
        if (self->activeRefs_.fetch_sub(1, keel::MemoryOrder::AcqRel) == 1) {
            self->destroySelf();
        }
    }

    static void *reallocCb(void *ctx, void *p, keel::usize oldBytes, keel::usize newBytes,
                           keel::usize align) noexcept
    {
        auto *self = static_cast<QuotaAllocator *>(ctx);
        if (!p) return allocCb(ctx, newBytes, align);
        if (newBytes == 0) {
            freeCb(ctx, p, oldBytes, align);
            return nullptr;
        }
        if (newBytes == oldBytes) return p;
        if (newBytes > oldBytes) {
            const keel::usize delta = newBytes - oldBytes;
            if (!self->tryReserve(delta))
                return nullptr;
            void *np = self->upstream_->try_realloc_bytes(p, oldBytes, newBytes, align);
            if (!np) {
                self->usedBytes_.fetch_sub(delta, keel::MemoryOrder::Relaxed);
                return nullptr;
            }
            return np;
        }
        const keel::usize delta = oldBytes - newBytes;
        void *np = self->upstream_->try_realloc_bytes(p, oldBytes, newBytes, align);
        if (!np)
            return nullptr;
        self->usedBytes_.fetch_sub(delta, keel::MemoryOrder::Relaxed);
        return np;
    }

    keel::Allocator            alloc_{};
    keel::Allocator           *upstream_;
    keel::Atomic<keel::usize>  usedBytes_{0};
    keel::Atomic<keel::usize>  maxBytes_{0};
    keel::Atomic<keel::usize>  activeRefs_{1};
};

} // namespace numkit
