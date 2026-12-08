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
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/dsp.hpp>


namespace numkit::builtin::detail {

void builtin_allunique(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitand(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitcmp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitget(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitset(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitshift(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bitxor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_boundary(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_colperm(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_convhull(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_deg2rad(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_del2(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_delaunay(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_discretize(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_dsearchn(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_expm1(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_findgroups(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gradient(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_griddata(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_griddatan(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_groupcounts(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_groupfilter(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_groupsummary(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_grouptransform(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_histc(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_histcounts(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_histcounts2(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_inpolygon(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_intersect(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ismember(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ismembertol(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_linspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_log1p(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_logspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_assignmentoptimal(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_matchpairs(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_max(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mean(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_min(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nthroot(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_numunique(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_polyarea(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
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
void builtin_setdiff(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_setxor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_splitapply(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sum(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_symrcm(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_union(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_unique(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_uniquetol(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapTo180(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapTo2Pi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapTo360(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wrapToPi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);

namespace {

bool tryParseReducer(const Value &h, AccumReducer &op)
{
    if (!h.isFuncHandle())
        throw Error("accumarray: fn argument must be a function handle",
                     0, 0, "accumarray", "", "numkit:accumarray:fnType");
    const keel::StringRef s = h.funcHandleNameRef();
    if (s.equals_ignore_ascii_case("sum"))  { op = AccumReducer::Sum;  return true; }
    if (s.equals_ignore_ascii_case("max"))  { op = AccumReducer::Max;  return true; }
    if (s.equals_ignore_ascii_case("min"))  { op = AccumReducer::Min;  return true; }
    if (s.equals_ignore_ascii_case("prod")) { op = AccumReducer::Prod; return true; }
    if (s.equals_ignore_ascii_case("mean")) { op = AccumReducer::Mean; return true; }
    if (s.equals_ignore_ascii_case("any"))  { op = AccumReducer::Any;  return true; }
    if (s.equals_ignore_ascii_case("all"))  { op = AccumReducer::All;  return true; }
    return false;
}

keel::usize toSubIndex(keel::f64 v, keel::usize maxAllowed, const char *fn)
{
    if (!keel::is_finite(v) || v < 1.0)
        throw Error(keel::format("{}: subscripts must be positive integers", fn),
                     0, 0, fn, "", keel::format("numkit:{}:subRange", fn));
    const keel::f64 rounded = keel::round(v);
    if (keel::abs(v - rounded) > 1e-9)
        throw Error(keel::format("{}: subscripts must be integer-valued", fn),
                     0, 0, fn, "", keel::format("numkit:{}:subInt", fn));
    const keel::usize idx = keel::as<keel::usize>(rounded);
    if (maxAllowed > 0 && idx > maxAllowed)
        throw Error(keel::format("{}: subscript exceeds output dimension", fn),
                     0, 0, fn, "", keel::format("numkit:{}:subOOB", fn));
    return idx;
}

keel::Array<keel::usize> resolveOutShape(const Value &subs, const keel::usize *userShape,
                                   keel::usize nUserShape, const char *fn,
                                   keel::Allocator *mr)
{
    const auto &d = subs.dims();
    const keel::usize N = d.rows();
    const keel::usize D = (d.ndim() <= 1) ? 1 : d.cols();
    if (nUserShape > 0) {
        if (nUserShape < D)
            throw Error(keel::format("{}: sz length must be at least size(subs, 2)", fn),
                         0, 0, fn, "", keel::format("numkit:{}:sizeRank", fn));
        return keel::Array<keel::usize>(keel::ArrayRef<keel::usize>(userShape, nUserShape), mr);
    }
    keel::Array<keel::usize> shape(D, mr);
    if (N == 0) {
        return keel::Array<keel::usize>(keel::max<keel::usize>(D, 1), 0, mr);
    }
    const keel::f64 *p = subs.doubleData();
    for (keel::usize c = 0; c < D; ++c) {
        keel::f64 mx = 0.0;
        for (keel::usize r = 0; r < N; ++r) {
            const keel::f64 v = p[c * N + r];
            if (v > mx) mx = v;
        }
        shape[c] = toSubIndex(mx, 0, fn);
    }
    return shape;
}

keel::usize linearIndexFromSubs(const Value &subs, keel::usize r, keel::usize N, keel::usize D,
                           const keel::usize *shape, const char *fn)
{
    const keel::f64 *p = subs.doubleData();
    keel::usize idx = 0;
    keel::usize stride = 1;
    for (keel::usize c = 0; c < D; ++c) {
        const keel::usize s = toSubIndex(p[c * N + r], shape[c], fn);
        idx += (s - 1) * stride;
        stride *= shape[c];
    }
    return idx;
}

Value allocOutput(const keel::usize *shape, keel::usize nShape, keel::Allocator *mr)
{
    if (nShape == 1)
        return Value::matrix(shape[0], 1, ValueType::DOUBLE, mr);
    if (nShape == 2)
        return Value::matrix(shape[0], shape[1], ValueType::DOUBLE, mr);
    return Value::matrixND(shape, keel::as<keel::i32>(nShape),
                            ValueType::DOUBLE, mr);
}

inline keel::f64 readVal(const Value &vals, keel::usize i, bool valIsScalar)
{
    return valIsScalar ? vals.toScalar() : vals.doubleData()[i];
}

Value accumarrayGeneral(const Value &subs, const Value &vals,
                        keel::ArrayRef<keel::usize> outShape, const Value &handle,
                        keel::f64 fillVal, CallContext &ctx,
                        keel::Allocator *mr)
{
    const char *fn = "accumarray";
    if (subs.type() != ValueType::DOUBLE)
        throw Error("accumarray: subs must be DOUBLE", 0, 0, fn, "", "numkit:accumarray:subType");
    if (vals.type() != ValueType::DOUBLE)
        throw Error("accumarray: vals must be DOUBLE", 0, 0, fn, "", "numkit:accumarray:valType");
    const auto &sd = subs.dims();
    if (sd.ndim() > 2)
        throw Error("accumarray: subs must be a 2D matrix", 0, 0, fn, "", "numkit:accumarray:subND");
    const keel::usize N = sd.rows();
    const keel::usize D = (sd.ndim() <= 1 || sd.cols() == 0) ? 1 : sd.cols();
    const bool valIsScalar = vals.isScalar();
    if (!valIsScalar && vals.numel() != N)
        throw Error("accumarray: vals must be a scalar or a length-N vector",
                     0, 0, fn, "", "numkit:accumarray:valSize");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto shape = resolveOutShape(subs, outShape.data(), outShape.size(), fn, scratch.allocator());
    if (shape.size() < D) shape.resize(D, 1);
    Value out = allocOutput(shape.data(), shape.size(), mr);
    const keel::usize total = out.numel();
    keel::f64 *dst = out.doubleDataMut();
    if (total == 0) return out;

    auto lins = keel::Array<keel::usize>(N, scratch.allocator());
    auto cnt  = keel::Array<keel::usize>(total, 0, scratch.allocator());
    for (keel::usize r = 0; r < N; ++r) {
        lins[r] = linearIndexFromSubs(subs, r, N, D, shape.data(), fn);
        ++cnt[lins[r]];
    }
    auto off = keel::Array<keel::usize>(total + 1, 0, scratch.allocator());
    for (keel::usize i = 0; i < total; ++i) off[i + 1] = off[i] + cnt[i];
    auto ordered = keel::Array<keel::f64>(N, scratch.allocator());
    auto cur = keel::Array<keel::usize>(total, 0, scratch.allocator());
    for (keel::usize r = 0; r < N; ++r) {
        const keel::usize c = lins[r];
        ordered[off[c] + cur[c]++] = readVal(vals, r, valIsScalar);
    }

    for (keel::usize i = 0; i < total; ++i) {
        if (cnt[i] == 0) { dst[i] = fillVal; continue; }
        const keel::usize len = cnt[i];
        Value g = Value::matrix(len, 1, ValueType::DOUBLE, mr);
        keel::copy(ordered.begin() + off[i], ordered.begin() + off[i] + len,
                  g.doubleDataMut());
        Value callArgs[1] = { keel::move(g) };
        Value res = ctx.engine->callFunctionHandle(handle,
                                                   keel::ArrayRef<Value>(callArgs, 1));
        dst[i] = res.toScalar();
    }
    return out;
}

keel::Array<keel::usize> parseSizeArg(const Value &sz, keel::Allocator *mr)
{
    keel::Array<keel::usize> shape(mr);
    if (sz.isEmpty()) return shape;
    if (sz.type() != ValueType::DOUBLE || !sz.dims().isVector())
        throw Error("accumarray: sz must be a numeric row vector",
                     0, 0, "accumarray", "", "numkit:accumarray:sizeType");
    const keel::usize k = sz.numel();
    shape.resize(k);
    const keel::f64 *p = sz.doubleData();
    for (keel::usize i = 0; i < k; ++i) {
        const keel::f64 v = p[i];
        if (!keel::is_finite(v) || v < 0)
            throw Error("accumarray: sz entries must be non-negative integers",
                         0, 0, "accumarray", "", "numkit:accumarray:sizeRange");
        shape[i] = keel::as<keel::usize>(keel::round(v));
    }
    return shape;
}

} // namespace

void builtin_accumarray(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 6, "accumarray");
    argcheck::checkNargin(args.size(), 2, 6, "accumarray");
    if (args.size() > 6)
        throw Error("accumarray: too many arguments",
                     0, 0, "accumarray", "", "numkit:accumarray:nargin");

    auto *mr = ctx.engine->allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto shape = keel::Array<keel::usize>(scratch.allocator());
    if (args.size() >= 3 && !args[2].isEmpty())
        shape = parseSizeArg(args[2], scratch.allocator());

    AccumReducer op = AccumReducer::Sum;
    const Value *customFn = nullptr;
    if (args.size() >= 4 && !args[3].isEmpty()) {
        if (!tryParseReducer(args[3], op)) customFn = &args[3];
    }

    keel::f64 fillVal = 0.0;
    if (args.size() >= 5 && !args[4].isEmpty()) {
        if (!args[4].isScalar())
            throw Error("accumarray: fillval must be a scalar",
                         0, 0, "accumarray", "", "numkit:accumarray:fillType");
        fillVal = args[4].toScalar();
    }
    if (args.size() >= 6 && !args[5].isEmpty()) {
        if (args[5].toScalar() != 0.0)
            throw Error("accumarray: sparse output (issparse=1) is not supported",
                         0, 0, "accumarray", "", "numkit:accumarray:sparse");
    }

    const Value &valsArg = args[1];
    const bool valsInt = !valsArg.isComplex() && isIntegerType(valsArg.type());
    const bool valsProm = valsInt || valsArg.isLogical();
    Value valsHold;
    if (valsProm) valsHold = ops::toDoubleArray(valsArg, mr);
    const Value &vals = valsProm ? valsHold : valsArg;

    keel::ArrayRef<keel::usize> shapeSpan(shape.data(), shape.size());
    if (customFn) {
        outs[0] = accumarrayGeneral(args[0], vals, shapeSpan, *customFn, fillVal, ctx, mr);
    } else {
        Value res = accumarray(args[0], vals, shapeSpan, op, fillVal, mr);
        if (valsInt && (op == AccumReducer::Max || op == AccumReducer::Min))
            res = Value::convertSaturateRound(res, valsArg.type(), mr);
        outs[0] = keel::move(res);
    }
}

} // namespace numkit::builtin::detail

namespace numkit::builtin::detail {

namespace {

void builtin_vec2ind(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    if (args.empty())
        throw Error("vec2ind: requires at least 1 argument",
                    0, 0, "vec2ind", "", "numkit:vec2ind:nargin");
    auto *mr = ctx.engine->allocator();
    const Value &v = args[0];
    if (v.dims().rows() == 1 && v.numel() > 0) {
        // Row vector: each element is its own column. If the value
        // is closer to 1 than to 0, index = 1; else NaN.
        auto out = Value::matrix(1, v.numel(), ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < v.numel(); ++i)
            out.doubleDataMut()[i] =
                (v.doubleData()[i] > 0.5) ? 1.0 : keel::kNaN;
        outs[0] = keel::move(out);
        return;
    }
    // Matrix: each column -> row index of the value closest to 1;
    // NaN if no positive element.
    const keel::usize rows = v.dims().rows(), cols = v.dims().cols();
    auto out = Value::matrix(1, cols, ValueType::DOUBLE, mr);
    const keel::f64 *p = v.doubleData();
    for (keel::usize j = 0; j < cols; ++j) {
        keel::f64 best = keel::kNaN;
        for (keel::usize i = 0; i < rows; ++i) {
            keel::f64 val = p[i + j * rows];
            if (val > 0.5) {
                best = keel::as<keel::f64>(i + 1);
                break;
            }
        }
        out.doubleDataMut()[j] = best;
    }
    outs[0] = keel::move(out);
}

void builtin_full(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
              CallContext &) {
    if (args.empty())
        throw numkit::Error("full requires 1 argument");
    outs[0] = args[0];
}

void builtin_dist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
              CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 2, "dist");
    auto *mr = ctx.engine->allocator();
    if (args.size() == 1) {
        const Value &P = args[0];
        const keel::usize R = P.dims().rows();
        const keel::usize Q = P.dims().cols();
        if (P.isComplex()) {
            Value Z = Value::matrix(Q, Q, ValueType::COMPLEX, mr);
            auto *zd = Z.complexDataMut();
            const auto *pd = P.complexData();
            for (keel::usize q2 = 0; q2 < Q; ++q2) {
                for (keel::usize q1 = 0; q1 < Q; ++q1) {
                    keel::c64 acc(0.0, 0.0);
                    for (keel::usize r = 0; r < R; ++r) {
                        const auto diff = pd[r + q1 * R] - pd[r + q2 * R];
                        acc += diff * diff;
                    }
                    zd[q1 + q2 * Q] = keel::sqrt(acc);
                }
            }
            outs[0] = keel::move(Z);
        } else {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const auto pd = P.viewDouble(scratch);
            Value Z = Value::matrix(Q, Q, ValueType::DOUBLE, mr);
            keel::f64 *zd = Z.doubleDataMut();
            for (keel::usize q2 = 0; q2 < Q; ++q2) {
                for (keel::usize q1 = 0; q1 < Q; ++q1) {
                    keel::f64 acc = 0.0;
                    for (keel::usize r = 0; r < R; ++r) {
                        const keel::f64 diff = pd[r + q1 * R] - pd[r + q2 * R];
                        acc += diff * diff;
                    }
                    zd[q1 + q2 * Q] = keel::sqrt(acc);
                }
            }
            outs[0] = keel::move(Z);
        }
        return;
    }
    const Value &W = args[0];
    const Value &P = args[1];
    const keel::usize S = W.dims().rows();
    const keel::usize R = W.dims().cols();
    if (P.dims().rows() != R) {
        throw Error("dist: inner matrix dimensions must agree (size(W,2) must equal size(P,1))",
                    0, 0, "dist", "", "numkit:dist:dimMismatch");
    }
    const keel::usize Q = P.dims().cols();
    if (W.isComplex() || P.isComplex()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto wv = W.viewComplex(scratch);
        auto pv = P.viewComplex(scratch);
        Value Z = Value::matrix(S, Q, ValueType::COMPLEX, mr);
        auto *zd = Z.complexDataMut();
        for (keel::usize q = 0; q < Q; ++q) {
            for (keel::usize s = 0; s < S; ++s) {
                keel::c64 acc(0.0, 0.0);
                for (keel::usize r = 0; r < R; ++r) {
                    const auto diff = keel::conj(wv[s + r * S]) - pv[r + q * R];
                    acc += diff * diff;
                }
                zd[s + q * S] = keel::sqrt(acc);
            }
        }
        outs[0] = keel::move(Z);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto wv = W.viewDouble(scratch);
        const auto pv = P.viewDouble(scratch);
        Value Z = Value::matrix(S, Q, ValueType::DOUBLE, mr);
        keel::f64 *zd = Z.doubleDataMut();
        for (keel::usize q = 0; q < Q; ++q) {
            for (keel::usize s = 0; s < S; ++s) {
                keel::f64 acc = 0.0;
                for (keel::usize r = 0; r < R; ++r) {
                    const keel::f64 diff = wv[s + r * S] - pv[r + q * R];
                    acc += diff * diff;
                }
                zd[s + q * S] = keel::sqrt(acc);
            }
        }
        outs[0] = keel::move(Z);
    }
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

    engine.registerFunction("unique",     &::numkit::builtin::detail::builtin_unique);
    engine.registerFunction("ismember",   &::numkit::builtin::detail::builtin_ismember);
    engine.registerFunction("union",      &::numkit::builtin::detail::builtin_union);
    engine.registerFunction("intersect",  &::numkit::builtin::detail::builtin_intersect);
    engine.registerFunction("setdiff",    &::numkit::builtin::detail::builtin_setdiff);
    engine.registerFunction("setxor",     &::numkit::builtin::detail::builtin_setxor);
    engine.registerFunction("allunique",  &::numkit::builtin::detail::builtin_allunique);
    engine.registerFunction("numunique",  &::numkit::builtin::detail::builtin_numunique);
    engine.registerFunction("ismembertol",&::numkit::builtin::detail::builtin_ismembertol);
    engine.registerFunction("uniquetol",  &::numkit::builtin::detail::builtin_uniquetol);
    engine.registerFunction("histcounts", &::numkit::builtin::detail::builtin_histcounts);
    engine.registerFunction("histc",      &::numkit::builtin::detail::builtin_histc);
    engine.registerFunction("discretize", &::numkit::builtin::detail::builtin_discretize);
    engine.registerFunction("accumarray", &::numkit::builtin::detail::builtin_accumarray);
    engine.registerFunction("deg2rad",    &::numkit::builtin::detail::builtin_deg2rad);
    engine.registerFunction("rad2deg",    &::numkit::builtin::detail::builtin_rad2deg);
    engine.registerFunction("degtorad",   &::numkit::builtin::detail::builtin_deg2rad);
    engine.registerFunction("radtodeg",   &::numkit::builtin::detail::builtin_rad2deg);
    engine.registerFunction("wrapToPi",   &::numkit::builtin::detail::builtin_wrapToPi);
    engine.registerFunction("wrapTo2Pi",  &::numkit::builtin::detail::builtin_wrapTo2Pi);
    engine.registerFunction("wrapTo180",  &::numkit::builtin::detail::builtin_wrapTo180);
    engine.registerFunction("wrapTo360",  &::numkit::builtin::detail::builtin_wrapTo360);

    engine.registerFunction("gradient",   &::numkit::builtin::detail::builtin_gradient);
    engine.registerFunction("del2",       &::numkit::builtin::detail::builtin_del2);
    engine.registerFunction("inpolygon",  &::numkit::builtin::detail::builtin_inpolygon);
    engine.registerFunction("convhull",   &::numkit::builtin::detail::builtin_convhull);
    engine.registerFunction("polyarea",   &::numkit::builtin::detail::builtin_polyarea);
    engine.registerFunction("boundary",   &::numkit::builtin::detail::builtin_boundary);
    engine.registerFunction("delaunay",   &::numkit::builtin::detail::builtin_delaunay);
    engine.registerFunction("dsearchn",   &::numkit::builtin::detail::builtin_dsearchn);
    engine.registerFunction("histcounts2",&::numkit::builtin::detail::builtin_histcounts2);
    engine.registerFunction("griddata",   &::numkit::builtin::detail::builtin_griddata);
    engine.registerFunction("griddatan",  &::numkit::builtin::detail::builtin_griddatan);
    engine.registerFunction("matchpairs", &::numkit::builtin::detail::builtin_matchpairs);
    engine.registerFunction("assignmentoptimal", &::numkit::builtin::detail::builtin_assignmentoptimal);
    engine.registerFunction("findgroups", &::numkit::builtin::detail::builtin_findgroups);
    engine.registerFunction("splitapply", &::numkit::builtin::detail::builtin_splitapply);
    engine.registerFunction("groupcounts",&::numkit::builtin::detail::builtin_groupcounts);
    engine.registerFunction("groupsummary",&::numkit::builtin::detail::builtin_groupsummary);
    engine.registerFunction("grouptransform",&::numkit::builtin::detail::builtin_grouptransform);
    engine.registerFunction("groupfilter",&::numkit::builtin::detail::builtin_groupfilter);
    engine.registerFunction("colperm",    &::numkit::builtin::detail::builtin_colperm);
    engine.registerFunction("symrcm",     &::numkit::builtin::detail::builtin_symrcm);
    engine.registerFunction("vec2ind",    &builtin_vec2ind);
    engine.registerFunction("full",       &builtin_full);
    engine.registerFunction("dist",       &builtin_dist);

    // Base DSP primitives (FFT family, convolution, digital filtering)
    numkit::dsp::install(engine);
}

} // namespace numkit::builtin::detail
