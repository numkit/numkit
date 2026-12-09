// src/builtin/register/datafun_randstream_class.cpp
//
// Class registration for RandStream backed by datafun::detail::RandStreamPayload
// and engine-free numkit::builtin::{rand, randn, randi, randperm}.

#include "datafun/randstream_payload.hpp"

#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/builtin/datafun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {
namespace {

sys::RngContext *resolveMethodStream(Value &self, CallContext &ctx)
{
    if (auto *st = self.objectStateMut()) {
        if (auto *p = dynamic_cast<RandStreamPayload *>(st->native.get()))
            return &p->rng;
    }
    return ctx.engine ? &ctx.engine->rng() : nullptr;
}

} // namespace

void registerRandStreamClass(Engine &engine)
{
    auto *clsAlloc = engine.allocator();
    BuiltinClass rs;
    rs.name = keel::String("RandStream", clsAlloc);
    rs.isHandle = true;
    rs.propNames.push_back(keel::String("Type", clsAlloc));
    rs.propNames.push_back(keel::String("Seed", clsAlloc));
    rs.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        auto *mr = ctx.engine->allocator();
        auto st = keel::make_arc_in<ObjectState>(mr, mr);
        auto payload = keel::make_arc_in<RandStreamPayload>(mr);
        keel::String genType("mt19937ar", mr);
        keel::u64 seedVal = 0u;
        if (!args.empty() && args[0].isText())
            genType = args[0].toString();
        for (keel::usize i = 1u; i + 1u < args.size(); i += 2u) {
            if (!args[i].isText()) continue;
            keel::String k = args[i].toString();
            if (k.equals_ignore_ascii_case("seed"))
                seedVal = keel::as<keel::u64>(keel::max(0.0, args[i + 1u].toScalar()));
        }
        payload->rng.seed(seedVal);
        st->props.put(keel::String("Type", mr), Value::fromString(genType, mr));
        st->props.put(keel::String("Seed", mr), Value::scalar(keel::as<keel::f64>(seedVal), mr));
        st->native = keel::move(payload);
        return Value::object("RandStream", keel::move(st), true, mr);
    };
    rs.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &) -> bool {
        const auto *st = self.objectStateConst();
        if (!st) return false;
        const Value *v = st->props.get(name);
        if (!v) return false;
        out = *v;
        return true;
    };
    rs.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &ctx) -> bool {
        if (auto *st = self.objectStateMut()) {
            st->props.put(keel::String(name, ctx.engine->allocator()), val);
            return true;
        }
        return false;
    };
    rs.methods.put(keel::String("reset", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &) {
            if (auto *st = self.objectStateMut()) {
                keel::u64 sd = 0u;
                if (!args.empty() && args[0].isNumeric())
                    sd = keel::as<keel::u64>(keel::max(0.0, args[0].toScalar()));
                else if (const Value *sv = st->props.get("Seed"))
                    sd = keel::as<keel::u64>(keel::max(0.0, sv->toScalar()));
                if (auto *p = dynamic_cast<RandStreamPayload *>(st->native.get()))
                    p->rng.seed(sd);
            }
        });
    rs.methods.put(keel::String("rand", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            argcheck::checkNargout(nargout, 1u, "rand");
            keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : nullptr;
            Value res = numkit::builtin::rand(args, resolveMethodStream(self, ctx), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    rs.methods.put(keel::String("randn", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            argcheck::checkNargout(nargout, 1u, "randn");
            keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : nullptr;
            Value res = numkit::builtin::randn(args, resolveMethodStream(self, ctx), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    rs.methods.put(keel::String("randi", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            argcheck::checkNargout(nargout, 1u, "randi");
            keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : nullptr;
            Value res = numkit::builtin::randi(args, resolveMethodStream(self, ctx), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    rs.methods.put(keel::String("randperm", clsAlloc),
        [](Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
           keel::MutArrayRef<Value> outs, CallContext &ctx) {
            argcheck::checkNargout(nargout, 1u, "randperm");
            keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : nullptr;
            Value res = numkit::builtin::randperm(args, resolveMethodStream(self, ctx), mr);
            if (!outs.empty()) outs[0] = keel::move(res);
        });
    engine.registerClass(keel::move(rs));
}

} // namespace numkit::builtin::detail
