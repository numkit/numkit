// src/core/engine/quota_allocator.hpp
//
// Lock-free byte-accounting and hard-limit `keel::Allocator` wrapper.
//
// Reference-counted across the owning Engine (`+1`) and every live block
// (`+1` each) so Values returned by `Engine::eval` may safely outlive the
// `Engine` instance without dangling `DataBuffer::alloc_` pointers.
#pragma once

#include "core/engine/caching_allocator.hpp"

#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/memory.h>

#include <new>

namespace numkit {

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
