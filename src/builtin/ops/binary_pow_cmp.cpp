#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/linalg.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <numkit/builtin/ops.hpp>
#include <numkit/sys/coercions.hpp>
#include <numkit/builtin/compare.hpp>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/ref.h>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

namespace {

enum class Cmp { EQ, NE, LT, GT, LE, GE };

inline bool applyCmp(Cmp c, keel::f64 x, keel::f64 y)
{
    switch (c) {
    case Cmp::EQ: return x == y;
    case Cmp::NE: return x != y;
    case Cmp::LT: return x <  y;
    case Cmp::GT: return x >  y;
    case Cmp::LE: return x <= y;
    case Cmp::GE: return x >= y;
    }
    return false;
}

[[noreturn]] inline void throwLogicalNanError()
{
    throw numkit::Error("NaN values cannot be converted to logicals.");
}

Value compareImpl(Cmp c, const Value &a, const Value &b, keel::Allocator *mr = nullptr)
{
    if (a.type() == ValueType::EMPTY || b.type() == ValueType::EMPTY) {
        const Value &aa = (a.type() == ValueType::EMPTY) ? Value::Empty : a;
        const Value &bb = (b.type() == ValueType::EMPTY) ? Value::Empty : b;
        return compareImpl(c, aa, bb, mr);
    }
    if (a.isString() || b.isString()) {
        auto toStr = [mr](const Value &v) -> keel::String {
            if (v.isText())
                return v.toString(mr);
            throw Error("Comparison between string and non-string is not supported",
                        0, 0, "compare", "", "numkit:compare:stringType");
        };
        keel::String sa = toStr(a), sb = toStr(b);
        const keel::usize minLen = keel::min(sa.size(), sb.size());
        keel::i32 cmpRes = (minLen > 0) ? keel::mem_cmp(sa.data(), sb.data(), minLen) : 0;
        if (cmpRes == 0)
            cmpRes = (sa.size() < sb.size()) ? -1 : (sa.size() > sb.size() ? 1 : 0);
        switch (c) {
        case Cmp::EQ: return Value::logicalScalar(cmpRes == 0, mr);
        case Cmp::NE: return Value::logicalScalar(cmpRes != 0, mr);
        case Cmp::LT: return Value::logicalScalar(cmpRes <  0, mr);
        case Cmp::GT: return Value::logicalScalar(cmpRes >  0, mr);
        case Cmp::LE: return Value::logicalScalar(cmpRes <= 0, mr);
        case Cmp::GE: return Value::logicalScalar(cmpRes >= 0, mr);
        }
    }

    if (a.isComplex() || b.isComplex()) {
        // EQ/NE use full complex equality; the orderings (< > <= >=)
        // compare REAL parts only — the imaginary part is ignored entirely.
        auto cmpC = [c](keel::c64 x, keel::c64 y) -> bool {
            switch (c) {
            case Cmp::EQ: return x.real() == y.real() && x.imag() == y.imag();
            case Cmp::NE: return !(x.real() == y.real() && x.imag() == y.imag());
            case Cmp::LT: return x.real() <  y.real();
            case Cmp::GT: return x.real() >  y.real();
            case Cmp::LE: return x.real() <= y.real();
            case Cmp::GE: return x.real() >= y.real();
            }
            return false;
        };
        if (a.isScalar() && b.isScalar())
            return Value::logicalScalar(cmpC(a.toComplex(), b.toComplex()), mr);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (a.isScalar()) {
            const keel::c64 ca = a.toComplex();
            const auto bv = b.viewComplex(scratch);
            auto r = numkit::createLikeUninit(b, ValueType::LOGICAL, mr);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < b.numel(); ++i)
                dst[i] = cmpC(ca, bv[i]) ? 1u : 0u;
            return r;
        }
        if (b.isScalar()) {
            const keel::c64 cb = b.toComplex();
            const auto av = a.viewComplex(scratch);
            auto r = numkit::createLikeUninit(a, ValueType::LOGICAL, mr);
            keel::u8 *dst = r.logicalDataMut();
            for (keel::usize i = 0; i < a.numel(); ++i)
                dst[i] = cmpC(av[i], cb) ? 1u : 0u;
            return r;
        }
        if (a.dims() != b.dims())
            throw Error(keel::format("Matrix dimensions must agree for comparison. a=[{}x{}], b=[{}x{}]",
                                     a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                        0, 0, "compareImpl", "", "numkit:compare:dimMismatch");
        const auto av = a.viewComplex(scratch);
        const auto bv = b.viewComplex(scratch);
        auto r = numkit::createLikeUninit(a, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < a.numel(); ++i)
            dst[i] = cmpC(av[i], bv[i]) ? 1u : 0u;
        return r;
    }

    {
        Value r;
        switch (c) {
        case Cmp::EQ: r = builtin::eqFast(a, b, mr); break;
        case Cmp::NE: r = builtin::neFast(a, b, mr); break;
        case Cmp::LT: r = builtin::ltFast(a, b, mr); break;
        case Cmp::GT: r = builtin::gtFast(a, b, mr); break;
        case Cmp::LE: r = builtin::leFast(a, b, mr); break;
        case Cmp::GE: r = builtin::geFast(a, b, mr); break;
        }
        if (!r.isUnset()) return r;
    }

    if (a.isScalar() && b.isScalar())
        return Value::logicalScalar(applyCmp(c, a.toScalar(), b.toScalar()), mr);

    if (a.isScalar() && b.isEmpty())
        return numkit::createLike(b, ValueType::LOGICAL, mr);
    if (b.isScalar() && a.isEmpty())
        return numkit::createLike(a, ValueType::LOGICAL, mr);

    Dims outD;
    if (!broadcastDimsND(a.dims(), b.dims(), outD)) {
        if (a.dims().ndim() >= 4 || b.dims().ndim() >= 4)
            throw Error("ND dimensions must broadcast for comparison: each axis must match or be 1",
                        0, 0, "compare", "", "numkit:dimagree");
        if (a.dims().is3D() || b.dims().is3D())
            throw Error("3D dimensions must broadcast for comparison: each axis must match or be 1",
                        0, 0, "compare", "", "numkit:dimagree");
        throw Error(keel::format("Matrix dimensions must agree for comparison. a=[{}x{}], b=[{}x{}]",
                                 a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                    0, 0, "compareString", "", "numkit:compare:dimMismatch");
    }
    if (outD.numel() == 0u)
        return numkit::createForDims(outD, ValueType::LOGICAL, mr);

    auto r = numkit::createForDimsUninit(outD, ValueType::LOGICAL, mr);
    keel::u8 *dst = r.logicalDataMut();
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        runValueBroadcast(a.doubleData(), a.dims(),
                          b.doubleData(), b.dims(),
                          dst, outD,
                          [c](keel::f64 x, keel::f64 y) -> keel::u8 {
                              return applyCmp(c, x, y) ? 1u : 0u;
                          });
        return r;
    }
    if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE) {
        runValueBroadcast(a.singleData(), a.dims(),
                          b.singleData(), b.dims(),
                          dst, outD,
                          [c](keel::f32 x, keel::f32 y) -> keel::u8 {
                              return applyCmp(c, keel::as<keel::f64>(x), keel::as<keel::f64>(y)) ? 1u : 0u;
                          });
        return r;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto av = a.viewDouble(scratch);
    const auto bv = b.viewDouble(scratch);
    runValueBroadcast(av.data(), a.dims(),
                      bv.data(), b.dims(),
                      dst, outD,
                      [c](keel::f64 x, keel::f64 y) -> keel::u8 {
                          return applyCmp(c, x, y) ? 1u : 0u;
                      });
    return r;
}

keel::ArrayRef<keel::u8> viewLogicalChecked(const Value &v, keel::ArenaTemp &scratch)
{
    const keel::usize n = v.numel();
    if (v.isLogical())
        return keel::ArrayRef<keel::u8>(v.logicalData(), n);
    if (v.type() == ValueType::DOUBLE) {
        const keel::f64 *d = v.doubleData();
        for (keel::usize i = 0; i < n; ++i)
            if (keel::is_nan(d[i])) throwLogicalNanError();
        return v.viewLogicalBytes(scratch);
    }
    if (v.type() == ValueType::SINGLE) {
        const keel::f32 *d = v.singleData();
        for (keel::usize i = 0; i < n; ++i)
            if (keel::is_nan(d[i])) throwLogicalNanError();
        return v.viewLogicalBytes(scratch);
    }
    if (v.type() == ValueType::COMPLEX) {
        const keel::c64 *d = v.complexData();
        auto out = scratch.alloc_slice<keel::u8>(n);
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(d[i].real()) || keel::is_nan(d[i].imag()))
                throwLogicalNanError();
            out[i] = (d[i].real() != 0.0 || d[i].imag() != 0.0) ? 1u : 0u;
        }
        return out.as_ref();
    }
    if (v.type() == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *d = v.complexSingleData();
        auto out = scratch.alloc_slice<keel::u8>(n);
        for (keel::usize i = 0; i < n; ++i) {
            if (keel::is_nan(d[i].real()) || keel::is_nan(d[i].imag()))
                throwLogicalNanError();
            out[i] = (d[i].real() != 0.0f || d[i].imag() != 0.0f) ? 1u : 0u;
        }
        return out.as_ref();
    }
    return v.viewLogicalBytes(scratch);
}

bool scalarTruth(const Value &v)
{
    if (v.isComplex()) {
        const keel::c64 c = v.toComplex();
        if (keel::is_nan(c.real()) || keel::is_nan(c.imag()))
            throwLogicalNanError();
        return c.real() != 0.0 || c.imag() != 0.0;
    }
    if (v.isLogical())
        return v.logicalData()[0] != 0u;
    const keel::f64 x = v.toScalar();
    if (keel::is_nan(x))
        throwLogicalNanError();
    return x != 0.0;
}

template <typename Op>
Value logicalBinary(const char *opName, Op op,
                    keel::Allocator *mr, const Value &a, const Value &b)
{
    if (a.isScalar() && b.isScalar())
        return Value::logicalScalar(op(scalarTruth(a), scalarTruth(b)), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (a.isScalar()) {
        const bool av = scalarTruth(a);
        const auto bb = viewLogicalChecked(b, scratch);
        auto r = createLike(b, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < bb.size(); ++i)
            dst[i] = op(av, bb[i] != 0u) ? 1u : 0u;
        return r;
    }
    if (b.isScalar()) {
        const bool bv = scalarTruth(b);
        const auto aa = viewLogicalChecked(a, scratch);
        auto r = createLike(a, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < aa.size(); ++i)
            dst[i] = op(aa[i] != 0u, bv) ? 1u : 0u;
        return r;
    }
    if (a.dims() == b.dims()) {
        const auto aa = viewLogicalChecked(a, scratch);
        const auto bb = viewLogicalChecked(b, scratch);
        auto r = createLike(a, ValueType::LOGICAL, mr);
        keel::u8 *dst = r.logicalDataMut();
        for (keel::usize i = 0; i < aa.size(); ++i)
            dst[i] = op(aa[i] != 0u, bb[i] != 0u) ? 1u : 0u;
        return r;
    }
    Dims outD;
    if (!broadcastDimsND(a.dims(), b.dims(), outD))
        throw Error(keel::format("Matrix dimensions must agree for {}. a=[{}x{}], b=[{}x{}]",
                                 opName, a.dims().rows(), a.dims().cols(), b.dims().rows(), b.dims().cols()),
                    0, 0, opName, "", "numkit:binary_ops:dimMismatch");
    auto r = numkit::createForDims(outD, ValueType::LOGICAL, mr);
    if (outD.numel() == 0u)
        return r;
    const auto aa = viewLogicalChecked(a, scratch);
    const auto bb = viewLogicalChecked(b, scratch);
    runValueBroadcast(aa.data(), a.dims(),
                      bb.data(), b.dims(),
                      r.logicalDataMut(), outD,
                      [&op](keel::u8 x, keel::u8 y) -> keel::u8 {
                          return op(x != 0u, y != 0u) ? 1u : 0u;
                      });
    return r;
}

} // namespace

static bool powNeedsComplex(const Value &a, const Value &b)
{
    if (a.type() != ValueType::DOUBLE || b.type() != ValueType::DOUBLE)
        return false;
    auto negBase = [](keel::f64 x) { return x < 0.0; };
    auto fracExp = [](keel::f64 y) { return y != keel::floor(y); };
    if (a.isScalar() && b.isScalar())
        return negBase(a.toScalar()) && fracExp(b.toScalar());
    if (b.isScalar()) {
        if (!fracExp(b.toScalar())) return false;
        const keel::f64 *da = a.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (negBase(da[i])) return true;
        return false;
    }
    if (a.isScalar()) {
        if (!negBase(a.toScalar())) return false;
        const keel::f64 *db = b.doubleData();
        for (keel::usize i = 0; i < b.numel(); ++i)
            if (fracExp(db[i])) return true;
        return false;
    }
    if (a.dims() == b.dims()) {
        const keel::f64 *da = a.doubleData(), *db = b.doubleData();
        for (keel::usize i = 0; i < a.numel(); ++i)
            if (negBase(da[i]) && fracExp(db[i])) return true;
    }
    return false;
}

Value power(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return power(a.isLogical() ? sys::toDoubleArray(a, p) : a,
                     b.isLogical() ? sys::toDoubleArray(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return power(a.isChar() ? sys::toDoubleArray(a, p) : a,
                     b.isChar() ? sys::toDoubleArray(b, p) : b, p);
    if (a.isScalar() && b.isScalar()) {
        if (a.isComplex() || b.isComplex()) {
            const bool outSingle = (a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                                    b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE);
            const keel::c64 res = keel::pow(a.toComplex(), b.toComplex());
            if (outSingle)
                return Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                                  keel::as<keel::f32>(res.imag()), p);
            return Value::complexScalar(res, p);
        }
        const keel::f64 base = a.toScalar(), e = b.toScalar();
        if (base < 0.0 && e != keel::floor(e)) {
            const keel::c64 res = keel::pow(keel::c64(base, 0.0), e);
            if (a.type() == ValueType::SINGLE || b.type() == ValueType::SINGLE)
                return Value::complexSingleScalar(keel::as<keel::f32>(res.real()),
                                                  keel::as<keel::f32>(res.imag()), p);
            return Value::complexScalar(res, p);
        }
        return Value::scalar(keel::pow(base, e), p);
    }
    if (b.isScalar() && !a.isScalar()
        && a.dims().rows() == a.dims().cols()
        && a.dims().ndim() == 2) {
        const keel::usize R = a.dims().rows();
        const bool bCplx = b.isComplex();
        const keel::f64 bs = bCplx ? b.toComplex().real() : b.toScalar();
        const bool bRealInt = (!bCplx || b.toComplex().imag() == 0.0)
                              && keel::is_finite(bs) && keel::floor(bs) == bs
                              && keel::abs(bs) <= 1e9;
        if (bRealInt) {
            const keel::i64 n = keel::as<keel::i64>(bs);
            auto makeEye = [&]() {
                if (a.type() == ValueType::SINGLE && !a.isComplex()) {
                    auto I = Value::matrix(R, R, ValueType::SINGLE, p);
                    keel::f32 *id = static_cast<keel::f32 *>(I.rawDataMut());
                    keel::fill(id, id + R * R, 0.0f);
                    for (keel::usize i = 0; i < R; ++i) id[i * R + i] = 1.0f;
                    return I;
                }
                auto I = Value::matrix(R, R, ValueType::DOUBLE, p);
                keel::f64 *id = I.doubleDataMut();
                keel::mem_zero(id, sizeof(keel::f64) * R * R);
                for (keel::usize i = 0; i < R; ++i) id[i * R + i] = 1.0;
                return I;
            };
            if (n == 0) return makeEye();
            keel::u64 expAbs = keel::as<keel::u64>(n > 0 ? n : -n);
            Value base = a;
            Value acc;
            bool haveAcc = false;
            while (expAbs > 0) {
                if ((expAbs & 1u) != 0u) {
                    acc = haveAcc ? mtimes(acc, base, p) : base;
                    haveAcc = true;
                }
                expAbs >>= 1u;
                if (expAbs > 0)
                    base = mtimes(base, base, p);
            }
            if (n < 0) return mldivide(acc, makeEye(), p);
            return acc;
        }
        // Fractional or complex scalar exponent on square matrix A (R x R)
        const keel::c64 expC = bCplx ? b.toComplex() : keel::c64(bs, 0.0);
        const bool realOperands = !a.isComplex() && !bCplx;
        keel::ArenaTemp scratch = keel::get_scratch(p);
        keel::Array<keel::c64> ac(R * R, scratch.allocator());
        a.copyAsComplex({ac.data(), R * R});
        Value outC = Value::matrixUninit(R, R, ValueType::COMPLEX, p);
        bool outIsReal = false;
        const keel::Error err = keel::linalg::matpow_general(
            keel::MatRef<keel::c64>(ac.as_ref(), R, R),
            expC, realOperands,
            keel::MutMatRef<keel::c64>(keel::MutArrayRef<keel::c64>(outC.complexDataMut(), R * R), R, R),
            outIsReal, p);
        if (!err.is_ok()) {
            if (err.code == keel::ErrorCode::NotConverged) {
                throw Error("mpower: Schur iteration failed to converge", 0, 0, "power", "", "numkit:power:noConverge");
            }
            throw Error("mpower: matrix power computation failed", 0, 0, "power", "", "numkit:power:failed");
        }
        if (outIsReal) {
            Value outR = Value::matrixUninit(R, R, ValueType::DOUBLE, p);
            const keel::c64 *oc = outC.complexData();
            keel::f64 *od = outR.doubleDataMut();
            for (keel::usize k = 0; k < R * R; ++k) od[k] = oc[k].real();
            return outR;
        }
        return outC;
    }
    throw Error("Matrix power not implemented", 0, 0, "power", "",
                 "numkit:power:notImplemented");
}

Value elementPower(const Value &a, const Value &b, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (a.isEmpty() || b.isEmpty())
        return emptyArithResult(a, b, p);
    if (a.type() == ValueType::LOGICAL || b.type() == ValueType::LOGICAL)
        return elementPower(a.isLogical() ? sys::toDoubleArray(a, p) : a,
                            b.isLogical() ? sys::toDoubleArray(b, p) : b, p);
    if (a.type() == ValueType::CHAR || b.type() == ValueType::CHAR)
        return elementPower(a.isChar() ? sys::toDoubleArray(a, p) : a,
                            b.isChar() ? sys::toDoubleArray(b, p) : b, p);
    if (a.isComplex() || b.isComplex()) {
        if (!(a.isScalar() && b.isScalar())) {
            const bool outSingle = a.type() == ValueType::COMPLEX_SINGLE || a.type() == ValueType::SINGLE ||
                                   b.type() == ValueType::COMPLEX_SINGLE || b.type() == ValueType::SINGLE;
            keel::ArenaTemp scratch = keel::get_scratch(p);
            if (outSingle) {
                if (a.isComplex() && b.isScalar()) {
                    const keel::c32 sb = b.toComplexSingle();
                    if (sb.imag() == 0.0f) {
                        const keel::f32 er = sb.real();
                        if (er == 2.0f)  return times(a, a, p);
                        if (er == 3.0f)  return times(times(a, a, p), a, p);
                        if (er == -1.0f) return rdivide(Value::scalar(1.0, p), a, p);
                        if (er == 0.5f) {
                            const auto av = a.viewComplexSingle(scratch);
                            auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, p);
                            keel::vmath::sqrt<keel::c32>(av.data(), r.complexSingleDataMut(), a.numel());
                            return sys::narrowComplexIfReal(r, p);
                        }
                    }
                    const auto av = a.viewComplexSingle(scratch);
                    auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, p);
                    keel::vmath::pow_scalar<keel::c32>(av.data(), sb, r.complexSingleDataMut(), a.numel());
                    return sys::narrowComplexIfReal(r, p);
                }
                if (a.isScalar() && b.isComplex()) {
                    const auto bv = b.viewComplexSingle(scratch);
                    auto r = createLikeUninit(b, ValueType::COMPLEX_SINGLE, p);
                    keel::vmath::scalar_pow<keel::c32>(a.toComplexSingle(), bv.data(), r.complexSingleDataMut(), b.numel());
                    return sys::narrowComplexIfReal(r, p);
                }
                if (a.isComplex() && b.isComplex() && a.dims() == b.dims()) {
                    const auto av = a.viewComplexSingle(scratch);
                    const auto bv = b.viewComplexSingle(scratch);
                    auto r = createLikeUninit(a, ValueType::COMPLEX_SINGLE, p);
                    keel::vmath::pow<keel::c32>(av.data(), bv.data(), r.complexSingleDataMut(), a.numel());
                    return sys::narrowComplexIfReal(r, p);
                }
            } else {
                if (a.isComplex() && b.isScalar()) {
                    const keel::c64 sb = b.toComplexScalar();
                    if (sb.imag() == 0.0) {
                        const keel::f64 er = sb.real();
                        if (er == 2.0)  return times(a, a, p);
                        if (er == 3.0)  return times(times(a, a, p), a, p);
                        if (er == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
                        if (er == 0.5) {
                            auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                            keel::vmath::sqrt<keel::c64>(a.complexData(), r.complexDataMut(), a.numel());
                            return sys::narrowComplexIfReal(r, p);
                        }
                    }
                    auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                    keel::vmath::pow_scalar<keel::c64>(a.complexData(), sb, r.complexDataMut(), a.numel());
                    return sys::narrowComplexIfReal(r, p);
                }
                if (a.isScalar() && b.isComplex()) {
                    auto r = createLikeUninit(b, ValueType::COMPLEX, p);
                    keel::vmath::scalar_pow<keel::c64>(a.toComplexScalar(), b.complexData(), r.complexDataMut(), b.numel());
                    return sys::narrowComplexIfReal(r, p);
                }
                if (a.isComplex() && b.isComplex() && a.dims() == b.dims()) {
                    auto r = createLikeUninit(a, ValueType::COMPLEX, p);
                    keel::vmath::pow<keel::c64>(a.complexData(), b.complexData(), r.complexDataMut(), a.numel());
                    return sys::narrowComplexIfReal(r, p);
                }
            }
        }
        return elementwiseComplex(
            a, b, [](const keel::c64 &x, const keel::c64 &y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::DOUBLE && b.type() == ValueType::DOUBLE) {
        if (b.isScalar()) {
            const keel::f64 e = b.toScalar();
            if (e == 1.0)  return a;
            if (e == 2.0)  return times(a, a, p);
            if (e == 3.0)  return times(times(a, a, p), a, p);
            if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
            if (e == -1.0) return rdivide(Value::scalar(1.0, p), a, p);
            if (e == -2.0) { Value sq = times(a, a, p); return rdivide(Value::scalar(1.0, p), sq, p); }
        }
        if (powNeedsComplex(a, b)) {
            Value ca = a, cb = b;
            ca.promoteToComplex(p);
            cb.promoteToComplex(p);
            return elementPower(ca, cb, p);
        }
        if (!(a.isScalar() && b.isScalar())) {
            if (b.isScalar()) {
                const keel::f64 e = b.toScalar();
                if (e == 0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return r;
                }
                if (e == -0.5) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::sqrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return rdivide(Value::scalar(1.0, p), r, p);
                }
                if (e == (1.0 / 3.0)) {
                    auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                    keel::vmath::cbrt(a.doubleData(), r.doubleDataMut(), a.numel());
                    return r;
                }
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow_scalar(a.doubleData(), e, r.doubleDataMut(), a.numel());
                return r;
            }
            if (a.isScalar()) {
                auto r = createLikeUninit(b, ValueType::DOUBLE, p);
                keel::vmath::scalar_pow(a.toScalar(), b.doubleData(), r.doubleDataMut(), b.numel());
                return r;
            }
            if (a.dims() == b.dims()) {
                auto r = createLikeUninit(a, ValueType::DOUBLE, p);
                keel::vmath::pow(a.doubleData(), b.doubleData(), r.doubleDataMut(), a.numel());
                return r;
            }
        }
        return elementwiseDouble(a, b, [](keel::f64 x, keel::f64 y) { return keel::pow(x, y); }, p);
    }
    if (a.type() == ValueType::SINGLE
        && (b.type() == ValueType::DOUBLE || b.type() == ValueType::SINGLE)
        && b.isScalar()) {
        const keel::f64 e = b.toScalar();
        if (e == 1.0)  return a;
        if (e == 2.0)  return times(a, a, p);
        if (e == 3.0)  return times(times(a, a, p), a, p);
        if (e == 4.0)  { Value sq = times(a, a, p); return times(sq, sq, p); }
        if (!a.isScalar()) {
            const keel::f32 ef = keel::as<keel::f32>(e);
            if (e == keel::floor(e)) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                keel::vmath::pow_scalar(a.singleData(), ef, r.singleDataMut(), a.numel());
                return r;
            }
            if (e == 0.5) {
                auto r = createLikeUninit(a, ValueType::SINGLE, p);
                if (keel::vmath::try_sqrt(a.singleData(), r.singleDataMut(), a.numel()))
                    return r;
            }
        }
    }
    if (a.type() == ValueType::SINGLE && b.type() == ValueType::SINGLE
        && !a.isScalar() && !b.isScalar() && a.dims() == b.dims()) {
        // Fast SIMD f32 pow when all bases >= 0
        const keel::f32 *af = a.singleData();
        bool allNonNeg = true;
        const keel::usize n = a.numel();
        for (keel::usize i = 0; i < n; ++i) {
            if (af[i] < 0.0f) { allNonNeg = false; break; }
        }
        if (allNonNeg) {
            auto r = createLikeUninit(a, ValueType::SINGLE, p);
            keel::vmath::pow(af, b.singleData(), r.singleDataMut(), n);
            return r;
        }
    }
    {
        auto r = dispatchIntegerBinaryOp(a, b, [](auto x, auto y) -> decltype(x) {
            keel::f64 r = keel::pow(keel::as<keel::f64>(x), keel::as<keel::f64>(y));
            if constexpr (keel::IsIntegral<decltype(x)>) {
                r = keel::round(r);
                if (r > keel::as<keel::f64>(keel::Limits<decltype(x)>::kMax))
                    return keel::Limits<decltype(x)>::kMax;
                if (r < keel::as<keel::f64>(keel::Limits<decltype(x)>::kMin))
                    return keel::Limits<decltype(x)>::kMin;
                return static_cast<decltype(x)>(r);
            } else {
                return static_cast<decltype(x)>(r);
            }
        }, p);
        if (!r.isUnset()) return r;
    }
    throw Error("Unsupported types for .^", 0, 0, "elementPower", "",
                 "numkit:elementPower:unsupportedTypes");
}

Value mpower(const Value &a, const Value &b, keel::Allocator *mr)
{
    return power(a, b, mr);
}

// ── Comparisons ──────────────────────────────────────────────────────────

Value eq(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::EQ, a, b, mr); }
Value ne(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::NE, a, b, mr); }
Value lt(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::LT, a, b, mr); }
Value gt(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::GT, a, b, mr); }
Value le(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::LE, a, b, mr); }
Value ge(const Value &a, const Value &b, keel::Allocator *mr) { return compareImpl(Cmp::GE, a, b, mr); }

// ── Logical ──────────────────────────────────────────────────────────────

Value logical_and(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("&", [](bool x, bool y) { return x && y; }, mr, a, b);
}

Value logical_or(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("|", [](bool x, bool y) { return x || y; }, mr, a, b);
}

Value logical_xor(const Value &a, const Value &b, keel::Allocator *mr)
{
    return logicalBinary("xor", [](bool x, bool y) { return (x || y) && !(x && y); }, mr, a, b);
}

} // namespace numkit::builtin
