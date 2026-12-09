// src/builtin/datafun/randstream_payload.hpp
//
// Shared RandStream native payload and stream-argument helper for RNG builtins
// and RandStream class registration.
#pragma once

#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>

#include <numkit/sys/rng_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

struct RandStreamPayload : numkit::NativePayload {
    sys::RngContext rng;
    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override {
        return keel::make_arc_in<RandStreamPayload>(alloc, *this);
    }
};

inline sys::RngContext &resolveRngAndStripStream(keel::ArrayRef<Value> &opts,
                                                  sys::RngContext *fallback,
                                                  const char *fn)
{
    if (!opts.empty() && opts[0].isObject() && opts[0].objectClassNameRef() == "RandStream") {
        const ObjectState *st = opts[0].objectStateConst();
        opts = opts.slice(1);
        if (st && st->native) {
            if (auto *p = dynamic_cast<RandStreamPayload *>(st->native.get()))
                return p->rng;
        }
    }
    if (!fallback) {
        throw Error(keel::format("{}: null RngContext", fn),
                    0, 0, fn, "", keel::format_small<96>("numkit:{}:nullRng", fn));
    }
    return *fallback;
}

} // namespace numkit::builtin::detail
