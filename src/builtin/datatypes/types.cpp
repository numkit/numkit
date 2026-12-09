#include <keel/arena.h>
#include <keel/array.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/vmath.h>
#include <numkit/builtin/datatypes.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

#include <numkit/sys/coercions.hpp>
#include <keel/algo.h>
#include <keel/atomic.h>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::builtin {

// ════════════════════════════════════════════════════════════════════════
// Implementation helpers
// ════════════════════════════════════════════════════════════════════════

namespace {

inline bool isNumericComparable(ValueType t) noexcept
{
    return t == ValueType::DOUBLE || t == ValueType::SINGLE
        || t == ValueType::COMPLEX || t == ValueType::COMPLEX_SINGLE
        || t == ValueType::LOGICAL || t == ValueType::CHAR || isIntegerType(t);
}

inline bool int64EqualElem(const Value &a, keel::ArrayRef<keel::f64> av, keel::usize ia,
                           const Value &b, keel::ArrayRef<keel::f64> bv, keel::usize ib)
{
    auto cmpU64WithF64 = [](keel::u64 u, keel::f64 d) -> bool {
        if (!keel::is_finite(d) || d < 0.0 || d >= 18446744073709551616.0) return false;
        if (keel::floor(d) != d) return false;
        return static_cast<keel::u64>(d) == u;
    };
    auto cmpI64WithF64 = [](keel::i64 s, keel::f64 d) -> bool {
        if (!keel::is_finite(d) || d < -9223372036854775808.0 || d >= 9223372036854775808.0) return false;
        if (keel::floor(d) != d) return false;
        return static_cast<keel::i64>(d) == s;
    };
    auto readRealIfZeroImag = [](const Value &v, keel::ArrayRef<keel::f64> vv, keel::usize idx, keel::f64 &outReal) -> bool {
        if (v.type() == ValueType::COMPLEX) {
            const keel::c64 c = v.complexData()[idx];
            if (c.imag() != 0.0) return false;
            outReal = c.real();
            return true;
        }
        if (v.type() == ValueType::COMPLEX_SINGLE) {
            const keel::c32 c = v.complexSingleData()[idx];
            if (c.imag() != 0.0f) return false;
            outReal = keel::as<keel::f64>(c.real());
            return true;
        }
        outReal = vv[idx];
        return true;
    };
    const ValueType ta = a.type(), tb = b.type();
    if (ta == ValueType::INT64 && tb == ValueType::UINT64) {
        const keel::i64 sa = a.int64Data()[ia];
        const keel::u64 ub = b.uint64Data()[ib];
        return sa >= 0 && static_cast<keel::u64>(sa) == ub;
    }
    if (ta == ValueType::UINT64 && tb == ValueType::INT64) {
        const keel::u64 ua = a.uint64Data()[ia];
        const keel::i64 sb = b.int64Data()[ib];
        return sb >= 0 && ua == static_cast<keel::u64>(sb);
    }
    if (ta == ValueType::INT64) {
        keel::f64 rb = 0.0;
        return readRealIfZeroImag(b, bv, ib, rb) && cmpI64WithF64(a.int64Data()[ia], rb);
    }
    if (ta == ValueType::UINT64) {
        keel::f64 rb = 0.0;
        return readRealIfZeroImag(b, bv, ib, rb) && cmpU64WithF64(a.uint64Data()[ia], rb);
    }
    if (tb == ValueType::INT64) {
        keel::f64 ra = 0.0;
        return readRealIfZeroImag(a, av, ia, ra) && cmpI64WithF64(b.int64Data()[ib], ra);
    }
    if (tb == ValueType::UINT64) {
        keel::f64 ra = 0.0;
        return readRealIfZeroImag(a, av, ia, ra) && cmpU64WithF64(b.uint64Data()[ib], ra);
    }
    return false;
}

inline bool typeHasMissing(ValueType t) noexcept
{
    return t == ValueType::DOUBLE || t == ValueType::SINGLE;
}

enum class SortMode { Ascend, Descend, Monotonic, StrictAscend, StrictDescend };

inline bool readSortMode(const Value &m, SortMode &out)
{
    out = SortMode::Ascend;
    if (m.isEmpty()) return true;
    if (!m.isText()) return false;
    auto s = m.toString();
    s.to_ascii_lower_in_place();
    if (s == "ascend")        { out = SortMode::Ascend;        return true; }
    if (s == "descend")       { out = SortMode::Descend;       return true; }
    if (s == "monotonic")     { out = SortMode::Monotonic;     return true; }
    if (s == "strictascend")  { out = SortMode::StrictAscend;  return true; }
    if (s == "strictdescend") { out = SortMode::StrictDescend; return true; }
    return false;
}

inline bool runSorted(const keel::f64 *first, keel::usize n, SortMode mode) noexcept
{
    if (n < 2) return true;
    for (keel::usize i = 0; i < n; ++i)
        if (keel::is_nan(first[i])) return false;

    switch (mode) {
    case SortMode::Ascend:
        for (keel::usize i = 1; i < n; ++i) if (first[i] < first[i - 1]) return false;
        return true;
    case SortMode::Descend:
        for (keel::usize i = 1; i < n; ++i) if (first[i] > first[i - 1]) return false;
        return true;
    case SortMode::StrictAscend:
        for (keel::usize i = 1; i < n; ++i) if (first[i] <= first[i - 1]) return false;
        return true;
    case SortMode::StrictDescend:
        for (keel::usize i = 1; i < n; ++i) if (first[i] >= first[i - 1]) return false;
        return true;
    case SortMode::Monotonic: {
        bool asc = true, desc = true;
        for (keel::usize i = 1; i < n; ++i) {
            if (first[i] < first[i - 1]) asc = false;
            if (first[i] > first[i - 1]) desc = false;
        }
        return asc || desc;
    }
    }
    return true;
}

} // namespace

bool valuesEqual(const Value &a, const Value &b, bool nanEqual, keel::Allocator *mr)
{
    const keel::i32 ndA = a.dims().ndims();
    const keel::i32 ndB = b.dims().ndims();
    const keel::i32 ndMax = (ndA > ndB) ? ndA : ndB;
    for (keel::i32 d = 0; d < ndMax; ++d) {
        const keel::usize da = (d < ndA) ? a.dims().dim(d) : 1u;
        const keel::usize db = (d < ndB) ? b.dims().dim(d) : 1u;
        if (da != db) return false;
    }

    const ValueType ta = a.type(), tb = b.type();
    const keel::usize n = a.numel();

    if (ta != tb) {
        if (!isNumericComparable(ta) || !isNumericComparable(tb))
            return false;
        if (n == 0) return true;
        const bool has64 = (ta == ValueType::INT64 || ta == ValueType::UINT64
                         || tb == ValueType::INT64 || tb == ValueType::UINT64);
        if (has64) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> av =
                (ta != ValueType::INT64 && ta != ValueType::UINT64 && !a.isComplex())
                    ? a.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
            const keel::ArrayRef<keel::f64> bv =
                (tb != ValueType::INT64 && tb != ValueType::UINT64 && !b.isComplex())
                    ? b.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
            for (keel::usize i = 0; i < n; ++i) {
                if (!int64EqualElem(a, av, i, b, bv, i)) return false;
            }
            return true;
        }
        if (a.isComplex() || b.isComplex()) {
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            const keel::ArrayRef<keel::f64> av =
                !a.isComplex() ? a.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
            const keel::ArrayRef<keel::f64> bv =
                !b.isComplex() ? b.viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
            const keel::ArrayRef<keel::c64> ca =
                a.isComplex() ? a.viewComplex(scratch) : keel::ArrayRef<keel::c64>{};
            const keel::ArrayRef<keel::c64> cb =
                b.isComplex() ? b.viewComplex(scratch) : keel::ArrayRef<keel::c64>{};
            for (keel::usize i = 0; i < n; ++i) {
                const keel::f64 ra = !ca.empty() ? ca[i].real() : av[i];
                const keel::f64 ia = !ca.empty() ? ca[i].imag() : 0.0;
                const keel::f64 rb = !cb.empty() ? cb[i].real() : bv[i];
                const keel::f64 ib = !cb.empty() ? cb[i].imag() : 0.0;
                const bool rEq = (ra == rb) || (nanEqual && keel::is_nan(ra) && keel::is_nan(rb));
                const bool iEq = (ia == ib) || (nanEqual && keel::is_nan(ia) && keel::is_nan(ib));
                if (!rEq || !iEq) return false;
            }
            return true;
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> av = a.viewDouble(scratch);
        const keel::ArrayRef<keel::f64> bv = b.viewDouble(scratch);
        for (keel::usize i = 0; i < n; ++i) {
            if (av[i] == bv[i]) continue;
            if (nanEqual && keel::is_nan(av[i]) && keel::is_nan(bv[i])) continue;
            return false;
        }
        return true;
    }

    ValueType t = ta;

    if (t == ValueType::DOUBLE) {
        const keel::f64 *da = a.doubleData(), *db = b.doubleData();
        for (keel::usize i = 0; i < n; ++i) {
            if (da[i] == db[i]) continue;
            if (nanEqual && keel::is_nan(da[i]) && keel::is_nan(db[i])) continue;
            return false;
        }
        return true;
    }
    if (t == ValueType::SINGLE) {
        const keel::f32 *fa = a.singleData(), *fb = b.singleData();
        for (keel::usize i = 0; i < n; ++i) {
            if (fa[i] == fb[i]) continue;
            if (nanEqual && keel::is_nan(fa[i]) && keel::is_nan(fb[i])) continue;
            return false;
        }
        return true;
    }
    if (t == ValueType::COMPLEX) {
        const keel::c64 *ca = a.complexData(), *cb = b.complexData();
        for (keel::usize i = 0; i < n; ++i) {
            if (ca[i] == cb[i]) continue;
            if (nanEqual) {
                bool rEq = (ca[i].real() == cb[i].real())
                           || (keel::is_nan(ca[i].real()) && keel::is_nan(cb[i].real()));
                bool iEq = (ca[i].imag() == cb[i].imag())
                           || (keel::is_nan(ca[i].imag()) && keel::is_nan(cb[i].imag()));
                if (rEq && iEq) continue;
            }
            return false;
        }
        return true;
    }
    if (t == ValueType::COMPLEX_SINGLE) {
        const keel::c32 *ca = a.complexSingleData(), *cb = b.complexSingleData();
        for (keel::usize i = 0; i < n; ++i) {
            if (ca[i] == cb[i]) continue;
            if (nanEqual) {
                bool rEq = (ca[i].real() == cb[i].real())
                           || (keel::is_nan(ca[i].real()) && keel::is_nan(cb[i].real()));
                bool iEq = (ca[i].imag() == cb[i].imag())
                           || (keel::is_nan(ca[i].imag()) && keel::is_nan(cb[i].imag()));
                if (rEq && iEq) continue;
            }
            return false;
        }
        return true;
    }
    if (t == ValueType::INT64) {
        const keel::i64 *ia = a.int64Data(), *ib = b.int64Data();
        for (keel::usize i = 0; i < n; ++i)
            if (ia[i] != ib[i]) return false;
        return true;
    }
    if (t == ValueType::UINT64) {
        const keel::u64 *ua = a.uint64Data(), *ub = b.uint64Data();
        for (keel::usize i = 0; i < n; ++i)
            if (ua[i] != ub[i]) return false;
        return true;
    }
    if (t == ValueType::CHAR)
        return n == 0 || keel::mem_cmp(a.charData(), b.charData(), n) == 0;
    if (t == ValueType::LOGICAL)
        return n == 0 || keel::mem_cmp(a.logicalData(), b.logicalData(), n) == 0;
    if (isIntegerType(t))
        return n == 0 || keel::mem_cmp(a.rawData(), b.rawData(), n * elementSize(t)) == 0;
    if (t == ValueType::CELL) {
        for (keel::usize i = 0; i < n; ++i)
            if (!valuesEqual(a.cellAt(i), b.cellAt(i), nanEqual, mr)) return false;
        return true;
    }
    if (t == ValueType::STRUCT) {
        auto &fa = a.structFields(), &fb = b.structFields();
        if (fa.size() != fb.size()) return false;
        for (auto entry : fa) {
            const Value *bv = fb.get(entry.key);
            if (!bv) return false;
            if (!valuesEqual(entry.value, *bv, nanEqual, mr)) return false;
        }
        return true;
    }
    if (t == ValueType::STRING)
        return a.toString() == b.toString();
    return false;
}


// ════════════════════════════════════════════════════════════════════════
// ════════════════════════════════════════════════════════════════════════
// Public API — type predicates
// ════════════════════════════════════════════════════════════════════════

Value isnumeric(const Value &x, keel::Allocator *mr) { return Value::logicalScalar(x.isNumeric(), mr); }
Value islogical(const Value &x, keel::Allocator *mr) { return Value::logicalScalar(x.isLogical(), mr); }
Value ischar(const Value &x, keel::Allocator *mr)    { return Value::logicalScalar(x.isChar(), mr); }
Value isstring(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.isString(), mr); }
Value iscell(const Value &x, keel::Allocator *mr)    { return Value::logicalScalar(x.isCell(), mr); }
Value isstruct(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.isStruct(), mr); }
Value isempty(const Value &x, keel::Allocator *mr)   { return Value::logicalScalar(x.isEmpty(), mr); }
Value isscalar(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.isScalar(), mr); }
Value isinteger(const Value &x, keel::Allocator *mr) { return Value::logicalScalar(isIntegerType(x.type()), mr); }
Value isfloat(const Value &x, keel::Allocator *mr)   { return Value::logicalScalar(isFloatType(x.type()), mr); }
Value issingle(const Value &x, keel::Allocator *mr)  { return Value::logicalScalar(x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE, mr); }
// nk has no sparse-matrix storage class -- issparse always returns
// false for any input. Matches reference engine on dense inputs (which is all
// nk can produce). Covers the FAIL row in PROGRESS for issparse.
Value issparse(const Value & /*x*/, keel::Allocator *mr) { return Value::logicalScalar(false, mr); }

Value isnan(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_nan(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0) return r;
    if (x.type() == ValueType::COMPLEX) {
        keel::vmath::is_nan_mask<keel::c64>(x.complexData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::is_nan_mask<keel::c32>(x.complexSingleData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::DOUBLE) {
        keel::vmath::is_nan_mask<keel::f64>(x.doubleData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::SINGLE) {
        keel::vmath::is_nan_mask<keel::f32>(x.singleData(), r.logicalDataMut(), n);
    } else {
        keel::mem_zero(r.logicalDataMut(), n);
    }
    return r;
}

Value isinf(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_inf(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0) return r;
    if (x.type() == ValueType::COMPLEX) {
        keel::vmath::is_inf_mask<keel::c64>(x.complexData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::is_inf_mask<keel::c32>(x.complexSingleData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::DOUBLE) {
        keel::vmath::is_inf_mask<keel::f64>(x.doubleData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::SINGLE) {
        keel::vmath::is_inf_mask<keel::f32>(x.singleData(), r.logicalDataMut(), n);
    } else {
        keel::mem_zero(r.logicalDataMut(), n);
    }
    return r;
}

Value isfinite(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    if (x.isScalar() && x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::is_finite(x.toScalar()), p);
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0) return r;
    if (x.type() == ValueType::COMPLEX) {
        keel::vmath::is_finite_mask<keel::c64>(x.complexData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::COMPLEX_SINGLE) {
        keel::vmath::is_finite_mask<keel::c32>(x.complexSingleData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::DOUBLE) {
        keel::vmath::is_finite_mask<keel::f64>(x.doubleData(), r.logicalDataMut(), n);
    } else if (x.type() == ValueType::SINGLE) {
        keel::vmath::is_finite_mask<keel::f32>(x.singleData(), r.logicalDataMut(), n);
    } else {
        keel::mem_set(r.logicalDataMut(), 1, n);
    }
    return r;
}

// ── missing-value predicates ─────────────────────────────────────────


Value ismissing(const Value &x, keel::Allocator *mr)
{
    return ismissing(x, Value(), mr);
}

Value ismissing(const Value &x, const Value &indicator,
                keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    auto r = createLike(x, ValueType::LOGICAL, p);
    const keel::usize n = x.numel();
    if (n == 0) return r;

    keel::u8 *out = r.logicalDataMut();

    // Build the indicator value list (empty → standard missing only).
    keel::ArenaTemp scratch = keel::get_scratch(p);
    const bool have_ind = (!indicator.isEmpty());
    keel::Array<keel::f64> ind_vals(scratch.allocator());
    if (have_ind) {
        ind_vals.reserve(indicator.numel());
        const keel::ArrayRef<keel::f64> iv = indicator.viewDouble(scratch);
        for (keel::f64 v : iv)
            ind_vals.push_back(v);
    }
    const bool float_class = typeHasMissing(x.type());

    if (!have_ind) {
        // Standard missing only: NaN for float, never for ints/logical.
        if (float_class) {
            if (x.type() == ValueType::DOUBLE) {
                keel::vmath::is_nan_mask<keel::f64>(x.doubleData(), out, n);
            } else {  // SINGLE
                keel::vmath::is_nan_mask<keel::f32>(x.singleData(), out, n);
            }
        } else {
            keel::fill(out, out + n, keel::u8{0});
        }
        return r;
    }

    // With indicator: ONLY values listed in `indicator` are missing
    // (NaN is NOT auto-flagged when an indicator is given — reference engine
    // behaviour, probed). NaN entries in the indicator itself match
    // NaN values in `x` (special-cased because NaN != NaN).
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 xi = xv[i];
        const bool xi_nan = keel::is_nan(xi);
        bool tf = false;
        for (keel::f64 v : ind_vals) {
            if (keel::is_nan(v)) {
                if (xi_nan) { tf = true; break; }
            } else if (xi == v) {
                tf = true; break;
            }
        }
        out[i] = tf ? 1u : 0u;
    }
    return r;
}

Value standardizeMissing(const Value &x, const Value &indicator,
                         keel::Allocator *mr)
{
    return x.standardizeMissing(indicator, mr);
}

Value anymissing(const Value &x, keel::Allocator *mr)
{
    keel::Allocator *p = mr;
    const keel::usize n = x.numel();
    if (n == 0) return Value::logicalScalar(false, p);
    if (!typeHasMissing(x.type()))
        return Value::logicalScalar(false, p);
    if (x.type() == ValueType::DOUBLE) {
        const keel::f64 *src = x.doubleData();
        for (keel::usize i = 0; i < n; ++i)
            if (keel::is_nan(src[i])) return Value::logicalScalar(true, p);
    } else {
        const keel::f32 *src = x.singleData();
        for (keel::usize i = 0; i < n; ++i)
            if (keel::is_nan(src[i])) return Value::logicalScalar(true, p);
    }
    return Value::logicalScalar(false, p);
}

// ── Shape predicates ─────────────────────────────────────────────────

Value isvector(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    bool tf = d.ndim() <= 2 && (d.rows() == 1 || d.cols() == 1) && x.numel() > 0;
    return Value::logicalScalar(tf, mr);
}

Value isrow(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    bool tf = d.ndim() <= 2 && d.rows() == 1;
    return Value::logicalScalar(tf, mr);
}

Value iscolumn(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    bool tf = d.ndim() <= 2 && d.cols() == 1;
    return Value::logicalScalar(tf, mr);
}

Value ismatrix(const Value &x, keel::Allocator *mr)
{
    return Value::logicalScalar(x.dims().ndim() <= 2, mr);
}

// ── Order predicates ─────────────────────────────────────────────────


Value issorted(const Value &x, const Value &mode, keel::Allocator *mr)
{
    SortMode m = SortMode::Ascend;
    if (!readSortMode(mode, m))
        throw numkit::Error("issorted: unrecognized sort mode");
    if (x.isEmpty() || x.isScalar())
        return Value::logicalScalar(true, mr);

    const auto &d = x.dims();
    const keel::f64 *p = x.doubleData();
    if (d.ndim() <= 2 && (d.rows() == 1 || d.cols() == 1)) {
        return Value::logicalScalar(runSorted(p, x.numel(), m), mr);
    }
    // Matrix / 3-D / N-D: every column (along dim 1) must satisfy `mode`.
    const keel::usize r = d.rows();
    const keel::usize restCount = x.numel() / r;
    for (keel::usize k = 0; k < restCount; ++k) {
        if (!runSorted(p + k * r, r, m))
            return Value::logicalScalar(false, mr);
    }
    return Value::logicalScalar(true, mr);
}

Value issortedrows(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty() || x.isScalar())
        return Value::logicalScalar(true, mr);
    const auto &d = x.dims();
    if (d.ndim() > 2)
        throw numkit::Error("issortedrows: input must be 2-D");
    const keel::usize R = d.rows(), C = d.cols();
    if (R < 2) return Value::logicalScalar(true, mr);
    const keel::f64 *p = x.doubleData();
    auto getElem = [&](keel::usize row, keel::usize col) { return p[col * R + row]; };
    for (keel::usize i = 1; i < R; ++i) {
        for (keel::usize c = 0; c < C; ++c) {
            const keel::f64 a = getElem(i - 1, c);
            const keel::f64 b = getElem(i, c);
            if (keel::is_nan(a) || keel::is_nan(b))
                return Value::logicalScalar(false, mr);
            if (a < b) break;          // strictly less → ordered, next row.
            if (a > b)                 // strictly greater → out of order.
                return Value::logicalScalar(false, mr);
            // equal → look at next column.
        }
    }
    return Value::logicalScalar(true, mr);
}

Value isuniform(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::logicalScalar(true, mr);
    if (x.isScalar()) return Value::logicalScalar(true, mr);
    const keel::usize n = x.numel();
    const auto &d = x.dims();
    // Treat as 1-D: only meaningful for row/column vectors.
    if (d.ndim() > 2 || (d.rows() != 1 && d.cols() != 1))
        throw numkit::Error("isuniform: input must be a vector");
    if (n < 2) return Value::logicalScalar(true, mr);
    const keel::f64 *p = x.doubleData();
    for (keel::usize i = 0; i < n; ++i)
        if (!keel::is_finite(p[i])) return Value::logicalScalar(false, mr);
    const keel::f64 step = p[1] - p[0];
    // Tolerance: 4 * eps(max-magnitude in vector or step), follows reference engine
    // isuniform's "approximately uniform" semantics.
    keel::f64 scale = keel::abs(step);
    for (keel::usize i = 0; i < n; ++i) scale = keel::max(scale, keel::abs(p[i]));
    const keel::f64 tol = 4 * keel::Limits<keel::f64>::kEpsilon * scale;
    for (keel::usize i = 1; i < n - 1; ++i) {
        const keel::f64 s = p[i + 1] - p[i];
        if (keel::abs(s - step) > tol)
            return Value::logicalScalar(false, mr);
    }
    return Value::logicalScalar(true, mr);
}

// ── Whole-array float predicates ────────────────────────────────────

Value allfinite(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::logicalScalar(true, mr);
    if (!x.isNumeric()) return Value::logicalScalar(false, mr);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const auto c = x.toComplex();
            return Value::logicalScalar(keel::is_finite(c.real()) && keel::is_finite(c.imag()), mr);
        }
        if (x.type() == ValueType::DOUBLE)
            return Value::logicalScalar(keel::is_finite(x.toScalar()), mr);
        if (x.type() == ValueType::SINGLE)
            return Value::logicalScalar(keel::is_finite(x.singleData()[0]), mr);
        return Value::logicalScalar(true, mr);
    }
    if (x.type() == ValueType::COMPLEX)
        return Value::logicalScalar(keel::vmath::all_finite<keel::c64>(x.complexData(), x.numel()), mr);
    if (x.type() == ValueType::COMPLEX_SINGLE)
        return Value::logicalScalar(keel::vmath::all_finite<keel::c32>(x.complexSingleData(), x.numel()), mr);
    if (x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::vmath::all_finite<keel::f64>(x.doubleData(), x.numel()), mr);
    if (x.type() == ValueType::SINGLE)
        return Value::logicalScalar(keel::vmath::all_finite<keel::f32>(x.singleData(), x.numel()), mr);
    return Value::logicalScalar(true, mr);
}

Value anynan(const Value &x, keel::Allocator *mr)
{
    if (x.isEmpty()) return Value::logicalScalar(false, mr);
    if (!x.isNumeric()) return Value::logicalScalar(false, mr);
    if (x.isScalar()) {
        if (x.isComplex()) {
            const auto c = x.toComplex();
            return Value::logicalScalar(keel::is_nan(c.real()) || keel::is_nan(c.imag()), mr);
        }
        if (x.type() == ValueType::DOUBLE)
            return Value::logicalScalar(keel::is_nan(x.toScalar()), mr);
        if (x.type() == ValueType::SINGLE)
            return Value::logicalScalar(keel::is_nan(x.singleData()[0]), mr);
        return Value::logicalScalar(false, mr);
    }
    if (x.type() == ValueType::COMPLEX)
        return Value::logicalScalar(keel::vmath::any_nan<keel::c64>(x.complexData(), x.numel()), mr);
    if (x.type() == ValueType::COMPLEX_SINGLE)
        return Value::logicalScalar(keel::vmath::any_nan<keel::c32>(x.complexSingleData(), x.numel()), mr);
    if (x.type() == ValueType::DOUBLE)
        return Value::logicalScalar(keel::vmath::any_nan<keel::f64>(x.doubleData(), x.numel()), mr);
    if (x.type() == ValueType::SINGLE)
        return Value::logicalScalar(keel::vmath::any_nan<keel::f32>(x.singleData(), x.numel()), mr);
    return Value::logicalScalar(false, mr);
}

// ════════════════════════════════════════════════════════════════════════
// Public API — equality + introspection
// ════════════════════════════════════════════════════════════════════════

Value isequal(const Value &a, const Value &b, keel::Allocator *mr)
{
    return Value::logicalScalar(valuesEqual(a, b, false, mr), mr);
}

Value isequal(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, "isequal");
    bool eq = true;
    for (keel::usize i = 1u; i < args.size() && eq; ++i)
        eq = valuesEqual(args[0], args[i], false, mr);
    return Value::logicalScalar(eq, mr);
}

Value isequaln(const Value &a, const Value &b, keel::Allocator *mr)
{
    return Value::logicalScalar(valuesEqual(a, b, true, mr), mr);
}

Value isequaln(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, "isequaln");
    bool eq = true;
    for (keel::usize i = 1u; i < args.size() && eq; ++i)
        eq = valuesEqual(args[0], args[i], true, mr);
    return Value::logicalScalar(eq, mr);
}

Value classOf(const Value &x, keel::Allocator *mr)
{
    // OBJECT instances report their registered class name, not "object".
    if (x.isObject())
        return Value::fromString(x.objectClassNameRef(), mr);
    return Value::fromString(mtypeName(x.type()), mr);
}


} // namespace numkit::builtin
