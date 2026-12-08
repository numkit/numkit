#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/error.hpp>

namespace numkit::builtin::detail {

void builtin_bitand(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitcmp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitget(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitset(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitshift(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitxor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_deg2rad(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_expm1(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_linspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_log1p(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_logspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_max(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mean(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_min(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nthroot(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pow2(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_prod(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rad2deg(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rand(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_randi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_randn(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_randperm(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_reallog(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_realpow(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_realsqrt(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rng(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void register_randstream(Engine &);
void builtin_sum(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapTo180(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapTo2Pi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapTo360(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapToPi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);

namespace {

void builtin_full(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                  CallContext &) {
    if (args.empty())
        throw numkit::Error("full requires 1 argument");
    outs[0] = args[0];
}

} // namespace

void register_datafun(Engine &engine) {
    engine.registerFunction("linspace", &::numkit::builtin::detail::builtin_linspace);
    engine.registerFunction("logspace", &::numkit::builtin::detail::builtin_logspace);
    engine.registerFunction("rand",     &::numkit::builtin::detail::builtin_rand);
    engine.registerFunction("randn",    &::numkit::builtin::detail::builtin_randn);
    engine.registerFunction("randi",    &::numkit::builtin::detail::builtin_randi);
    engine.registerFunction("randperm", &::numkit::builtin::detail::builtin_randperm);
    engine.registerFunction("rng",      &::numkit::builtin::detail::builtin_rng);
    register_randstream(engine);

    engine.registerFunction("max",      &::numkit::builtin::detail::builtin_max);
    engine.registerFunction("min",      &::numkit::builtin::detail::builtin_min);
    engine.registerFunction("sum",      &::numkit::builtin::detail::builtin_sum);
    engine.registerFunction("prod",     &::numkit::builtin::detail::builtin_prod);
    engine.registerFunction("mean",     &::numkit::builtin::detail::builtin_mean);

    engine.registerFunction("nthroot",  &::numkit::builtin::detail::builtin_nthroot);
    engine.registerFunction("expm1",    &::numkit::builtin::detail::builtin_expm1);
    engine.registerFunction("log1p",    &::numkit::builtin::detail::builtin_log1p);
    engine.registerFunction("pow2",     &::numkit::builtin::detail::builtin_pow2);
    engine.registerFunction("realpow",  &::numkit::builtin::detail::builtin_realpow);
    engine.registerFunction("reallog",  &::numkit::builtin::detail::builtin_reallog);
    engine.registerFunction("realsqrt", &::numkit::builtin::detail::builtin_realsqrt);

    engine.registerFunction("bitand",   &::numkit::builtin::detail::builtin_bitand);
    engine.registerFunction("bitor",    &::numkit::builtin::detail::builtin_bitor);
    engine.registerFunction("bitxor",   &::numkit::builtin::detail::builtin_bitxor);
    engine.registerFunction("bitshift", &::numkit::builtin::detail::builtin_bitshift);
    engine.registerFunction("bitcmp",   &::numkit::builtin::detail::builtin_bitcmp);
    engine.registerFunction("bitset",   &::numkit::builtin::detail::builtin_bitset);
    engine.registerFunction("bitget",   &::numkit::builtin::detail::builtin_bitget);

    engine.registerFunction("deg2rad",   &::numkit::builtin::detail::builtin_deg2rad);
    engine.registerFunction("rad2deg",   &::numkit::builtin::detail::builtin_rad2deg);
    engine.registerFunction("degtorad",  &::numkit::builtin::detail::builtin_deg2rad);
    engine.registerFunction("radtodeg",  &::numkit::builtin::detail::builtin_rad2deg);
    engine.registerFunction("wrapToPi",  &::numkit::builtin::detail::builtin_wrapToPi);
    engine.registerFunction("wrapTo2Pi", &::numkit::builtin::detail::builtin_wrapTo2Pi);
    engine.registerFunction("wrapTo180", &::numkit::builtin::detail::builtin_wrapTo180);
    engine.registerFunction("wrapTo360", &::numkit::builtin::detail::builtin_wrapTo360);

    engine.registerFunction("full",      &builtin_full);
}

} // namespace numkit::builtin::detail
