// src/builtin/elmat/matrix_construct_value.cpp
//
// Engine-free Value-level entrypoints for array creation, matrix galleries,
// sparse/spdiags/ichol, colon, rands, topkrows, size, and epsEntry.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/random.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/tuple.h>
#include <keel/utf8.h>
#include <numkit/builtin/datatypes.hpp>
#include <numkit/builtin/elmat.hpp>
#include <numkit/sys/rng_context.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::builtin {

namespace {

inline void fillOnes(Value &v, ValueType t)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    switch (t) {
    case ValueType::DOUBLE:  { auto *p = v.doubleDataMut();  keel::fill(p, p + n, 1.0); break; }
    case ValueType::SINGLE:  { auto *p = v.singleDataMut();  keel::fill(p, p + n, 1.0f); break; }
    case ValueType::LOGICAL: { auto *p = v.logicalDataMut(); keel::fill(p, p + n, keel::u8(1)); break; }
    case ValueType::INT8:    { auto *p = v.int8DataMut();    keel::fill(p, p + n, keel::i8(1)); break; }
    case ValueType::INT16:   { auto *p = v.int16DataMut();   keel::fill(p, p + n, keel::i16(1)); break; }
    case ValueType::INT32:   { auto *p = v.int32DataMut();   keel::fill(p, p + n, keel::i32(1)); break; }
    case ValueType::INT64:   { auto *p = v.int64DataMut();   keel::fill(p, p + n, keel::i64(1)); break; }
    case ValueType::UINT8:   { auto *p = v.uint8DataMut();   keel::fill(p, p + n, keel::u8(1)); break; }
    case ValueType::UINT16:  { auto *p = v.uint16DataMut();  keel::fill(p, p + n, keel::u16(1)); break; }
    case ValueType::UINT32:  { auto *p = v.uint32DataMut();  keel::fill(p, p + n, keel::u32(1)); break; }
    case ValueType::UINT64:  { auto *p = v.uint64DataMut();  keel::fill(p, p + n, keel::u64(1)); break; }
    default:
        throw Error("ones: unsupported type for fill",
                    0, 0, "ones", "", "numkit:ones:badType");
    }
}

inline void nanInfFill(Value &v, keel::f64 fillD, keel::f32 fillS, ValueType t)
{
    const keel::usize n = v.numel();
    if (n == 0u) return;
    if (t == ValueType::DOUBLE) {
        auto *p = v.doubleDataMut();
        keel::fill(p, p + n, fillD);
    } else if (t == ValueType::SINGLE) {
        auto *p = v.singleDataMut();
        keel::fill(p, p + n, fillS);
    }
}

ValueType colonOutType(const Value *ops, keel::usize n)
{
    ValueType nonDouble = ValueType::DOUBLE;
    bool found = false;
    for (keel::usize i = 0u; i < n; ++i) {
        const ValueType t = ops[i].type();
        if (t == ValueType::DOUBLE) continue;
        if (!found) {
            nonDouble = t;
            found = true;
        } else if (t != nonDouble) {
            throw Error("colon: operands must be all the same type, "
                        "or mixed with real scalar doubles",
                        0, 0, "colon", "", "numkit:colon:typeMix");
        }
    }
    return nonDouble;
}

keel::usize requireNonNegIntSize(const Value &nVal, const char *fn)
{
    const keel::f64 nd = nVal.toScalar();
    if (!keel::is_finite(nd) || nd < 0.0 || nd != keel::floor(nd))
        throw Error(keel::format("{}: N must be a non-negative integer", fn),
                    0, 0, fn, "", keel::format("numkit:{}:badN", fn));
    return keel::as<keel::usize>(nd);
}

} // namespace

Value zeros(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    ValueType t;
    auto dimArgs = extractTypeArg(args, t);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "zeros", scratch.allocator());
    stripTrailingOnes(d);
    return createMatrixND(d.data(), d.size(), t, mr);
}

Value ones(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    ValueType t;
    auto dimArgs = extractTypeArg(args, t);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "ones", scratch.allocator());
    stripTrailingOnes(d);
    auto m = createMatrixND(d.data(), d.size(), t, mr);
    fillOnes(m, t);
    return m;
}

Value eye(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 4u, "eye");
    ValueType t;
    auto dimArgs = extractTypeArg(args, t);
    auto d = parseDimsArgs(dimArgs, "eye");
    if (t == ValueType::DOUBLE)
        return eye(d.rows, d.cols, mr);
    auto m = Value::matrix(d.rows, d.cols, t, mr);
    const keel::usize k = keel::min(d.rows, d.cols);
    switch (t) {
    case ValueType::SINGLE: { auto *p = m.singleDataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1.0f; break; }
    case ValueType::LOGICAL:{ auto *p = m.logicalDataMut(); for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::INT8:   { auto *p = m.int8DataMut();    for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT16:  { auto *p = m.int16DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT32:  { auto *p = m.int32DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::INT64:  { auto *p = m.int64DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1; break; }
    case ValueType::UINT8:  { auto *p = m.uint8DataMut();   for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT16: { auto *p = m.uint16DataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT32: { auto *p = m.uint32DataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    case ValueType::UINT64: { auto *p = m.uint64DataMut();  for (keel::usize i = 0u; i < k; ++i) p[i + i * d.rows] = 1u; break; }
    default:
        throw Error("eye: unsupported type", 0, 0, "eye", "", "numkit:eye:badType");
    }
    return m;
}

Value trueArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::logicalScalar(true, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(args, "true", scratch.allocator());
    stripTrailingOnes(d);
    auto v = createMatrixND(d.data(), d.size(), ValueType::LOGICAL, mr);
    keel::u8 *p = v.logicalDataMut();
    for (keel::usize i = 0u; i < v.numel(); ++i) p[i] = 1u;
    return v;
}

Value falseArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::logicalScalar(false, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(args, "false", scratch.allocator());
    stripTrailingOnes(d);
    return createMatrixND(d.data(), d.size(), ValueType::LOGICAL, mr);
}

Value nanArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::scalar(keel::Limits<keel::f64>::quiet_nan(), mr);
    ValueType t;
    auto dimArgs = extractTypeArg(args, t);
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw Error("nan: type must be 'double' or 'single' (NaN is float-only)",
                    0, 0, "nan", "", "numkit:nan:badType");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "nan", scratch.allocator());
    stripTrailingOnes(d);
    auto m = createMatrixND(d.data(), d.size(), t, mr);
    nanInfFill(m, keel::Limits<keel::f64>::quiet_nan(),
               keel::Limits<keel::f32>::quiet_nan(), t);
    return m;
}

Value infArray(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    if (args.empty())
        return Value::scalar(keel::Limits<keel::f64>::infinity(), mr);
    ValueType t;
    auto dimArgs = extractTypeArg(args, t);
    if (t != ValueType::DOUBLE && t != ValueType::SINGLE)
        throw Error("inf: type must be 'double' or 'single' (Inf is float-only)",
                    0, 0, "inf", "", "numkit:inf:badType");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(dimArgs, "inf", scratch.allocator());
    stripTrailingOnes(d);
    auto m = createMatrixND(d.data(), d.size(), t, mr);
    nanInfFill(m, keel::Limits<keel::f64>::infinity(),
               keel::Limits<keel::f32>::infinity(), t);
    return m;
}

Value rands(keel::ArrayRef<Value> opts, sys::RngContext *rng, keel::Allocator *mr)
{
    if (!rng)
        throw Error("rands: null RngContext", 0, 0, "rands", "", "numkit:rands:nullContext");
    keel::usize m = 1u, n = 1u;
    if (opts.size() >= 2u) {
        m = argcheck::arrayDim(opts[0], "rands");
        n = argcheck::arrayDim(opts[1], "rands");
    } else if (opts.size() == 1u) {
        m = argcheck::arrayDim(opts[0], "rands");
        n = 1u;
    }
    auto out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::f64 *p = out.doubleDataMut();
    for (keel::usize i = 0u; i < m * n; ++i)
        p[i] = keel::random::uniform_f64(*rng, -1.0, 1.0);
    return out;
}

Value colon(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 2u, 3u, "colon");
    if (args.size() == 2u) {
        const ValueType t = colonOutType(args.data(), 2u);
        return Value::colonRangeTyped(args[0].toScalar(), args[1].toScalar(), t, mr);
    }
    const ValueType t = colonOutType(args.data(), 3u);
    return Value::colonRangeTyped(args[0].toScalar(), args[1].toScalar(), args[2].toScalar(), t, mr);
}

Value sparse(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 6u, "sparse");
    if (args.size() == 1u)
        return args[0];
    if (args.size() == 2u) {
        const keel::usize M = argcheck::arrayDim(args[0], "sparse");
        const keel::usize N = argcheck::arrayDim(args[1], "sparse");
        return Value::matrix(M, N, ValueType::DOUBLE, mr);
    }
    const Value &vi = args[0];
    const Value &vj = args[1];
    const Value &vv = args[2];
    const keel::usize ni = vi.numel();
    const keel::usize nj = vj.numel();
    const keel::usize nv = vv.numel();
    const keel::usize len = keel::max({ni, nj, nv});
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> iv = vi.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> jv = vj.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> vvRef = vv.viewDouble(scratch);
    keel::usize M = 0u, N = 0u;
    for (keel::usize k = 0u; k < ni; ++k) {
        const keel::i64 r = keel::as<keel::i64>(iv[k]);
        if (r > keel::as<keel::i64>(M)) M = keel::as<keel::usize>(r);
    }
    for (keel::usize k = 0u; k < nj; ++k) {
        const keel::i64 c = keel::as<keel::i64>(jv[k]);
        if (c > keel::as<keel::i64>(N)) N = keel::as<keel::usize>(c);
    }
    if (args.size() >= 5u) {
        M = argcheck::arrayDim(args[3], "sparse");
        N = argcheck::arrayDim(args[4], "sparse");
    }
    Value out = Value::matrix(M, N, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize k = 0u; k < len; ++k) {
        const keel::usize r = keel::as<keel::usize>(iv[(ni == 1u) ? 0u : k]);
        const keel::usize c = keel::as<keel::usize>(jv[(nj == 1u) ? 0u : k]);
        const keel::f64 val = vvRef[(nv == 1u) ? 0u : k];
        if (r >= 1u && r <= M && c >= 1u && c <= N)
            od[(r - 1u) + (c - 1u) * M] += val;
    }
    return out;
}

void spdiags(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 4u, "spdiags");
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (args.size() <= 2u) {
        const Value &A = args[0];
        const keel::ArrayRef<keel::f64> av = A.viewDouble(scratch);
        const keel::i64 m = keel::as<keel::i64>(A.dims().rows());
        const keel::i64 n = keel::as<keel::i64>(A.dims().cols());
        const keel::i64 pLen = keel::min(m, n);

        keel::Array<keel::i64> diags(scratch.allocator());
        if (args.size() == 1u) {
            for (keel::i64 k = -(m - 1); k <= n - 1; ++k) {
                bool anyNz = false;
                const keel::i64 iStart = keel::max(keel::i64{0}, -k);
                const keel::i64 iEnd = keel::min(m - 1, n - 1 - k);
                for (keel::i64 i = iStart; i <= iEnd; ++i) {
                    const keel::i64 j = i + k;
                    if (av[keel::as<keel::usize>(i + j * m)] != 0.0) {
                        anyNz = true;
                        break;
                    }
                }
                if (anyNz) diags.push_back(k);
            }
        } else {
            const Value &dVal = args[1];
            const keel::ArrayRef<keel::f64> dv = dVal.viewDouble(scratch);
            diags.resize(dv.size());
            for (keel::usize idx = 0u; idx < dv.size(); ++idx)
                diags[idx] = keel::as<keel::i64>(dv[idx]);
        }

        const keel::usize numD = diags.size();
        Value B = Value::matrix(keel::as<keel::usize>(pLen), numD, ValueType::DOUBLE, mr);
        keel::f64 *bd = B.doubleDataMut();
        for (keel::usize col = 0u; col < numD; ++col) {
            const keel::i64 k = diags[col];
            const keel::i64 iStart = keel::max(keel::i64{0}, -k);
            const keel::i64 iEnd = keel::min(m - 1, n - 1 - k);
            for (keel::i64 i = iStart; i <= iEnd; ++i) {
                const keel::i64 j = i + k;
                const keel::i64 rowB = (m >= n) ? j : i;
                if (rowB >= 0 && rowB < pLen)
                    bd[keel::as<keel::usize>(rowB) + col * keel::as<keel::usize>(pLen)] =
                        av[keel::as<keel::usize>(i + j * m)];
            }
        }
        if (!outs.empty()) outs[0] = keel::move(B);
        if (outs.size() >= 2u && args.size() == 1u) {
            Value dOut = Value::matrix(numD, 1u, ValueType::DOUBLE, mr);
            keel::f64 *dd = dOut.doubleDataMut();
            for (keel::usize idx = 0u; idx < numD; ++idx)
                dd[idx] = keel::as<keel::f64>(diags[idx]);
            outs[1] = keel::move(dOut);
        }
        return;
    }

    const Value &B = args[0];
    const Value &dVal = args[1];
    keel::i64 m = 0, n = 0;
    Value out;
    if (args.size() == 3u) {
        const Value &Aold = args[2];
        m = keel::as<keel::i64>(Aold.dims().rows());
        n = keel::as<keel::i64>(Aold.dims().cols());
        out = Value::matrix(keel::as<keel::usize>(m), keel::as<keel::usize>(n), ValueType::DOUBLE, mr);
        Aold.copyAsDouble(out.doubleDataMut());
    } else {
        m = keel::as<keel::i64>(argcheck::arrayDim(args[2], "spdiags"));
        n = keel::as<keel::i64>(argcheck::arrayDim(args[3], "spdiags"));
        out = Value::matrix(keel::as<keel::usize>(m), keel::as<keel::usize>(n), ValueType::DOUBLE, mr);
    }

    keel::f64 *od = out.doubleDataMut();
    const keel::i64 bRows = keel::as<keel::i64>(B.dims().rows());
    const keel::i64 bCols = keel::as<keel::i64>(B.dims().cols());
    const keel::ArrayRef<keel::f64> dv = dVal.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = B.viewDouble(scratch);
    const keel::usize numD = dv.size();
    for (keel::usize col = 0u; col < numD && keel::as<keel::i64>(col) < bCols; ++col) {
        const keel::i64 k = keel::as<keel::i64>(dv[col]);
        const keel::i64 iStart = keel::max(keel::i64{0}, -k);
        const keel::i64 iEnd = keel::min(m - 1, n - 1 - k);
        for (keel::i64 i = iStart; i <= iEnd; ++i) {
            const keel::i64 j = i + k;
            const keel::i64 rowB = (m >= n) ? j : i;
            const keel::f64 val = (rowB >= 0 && rowB < bRows)
                                   ? bv[keel::as<keel::usize>(rowB + keel::as<keel::i64>(col) * bRows)]
                                   : 0.0;
            od[keel::as<keel::usize>(i + j * m)] = val;
        }
    }
    if (!outs.empty()) outs[0] = keel::move(out);
}

Value ichol(const Value &A, const Value & /*opts*/, keel::Allocator *mr)
{
    const keel::usize n = A.dims().rows();
    if (n != A.dims().cols())
        throw Error("ichol: input matrix must be square",
                    0, 0, "ichol", "", "numkit:ichol:notSquare");
    Value L = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::f64 *ld = L.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = A.viewDouble(scratch);
    for (keel::usize j = 0u; j < n; ++j) {
        for (keel::usize i = j; i < n; ++i)
            ld[i + j * n] = av[i + j * n];
    }
    for (keel::usize k = 0u; k < n; ++k) {
        keel::f64 lkk = ld[k + k * n];
        if (lkk <= 0.0)
            throw Error("ichol: encountered nonpositive pivot",
                        0, 0, "ichol", "", "numkit:ichol:nonposPivot");
        lkk = keel::sqrt(lkk);
        ld[k + k * n] = lkk;
        for (keel::usize i = k + 1u; i < n; ++i) {
            if (ld[i + k * n] != 0.0)
                ld[i + k * n] /= lkk;
        }
        for (keel::usize j = k + 1u; j < n; ++j) {
            const keel::f64 ljk = ld[j + k * n];
            if (ljk == 0.0) continue;
            for (keel::usize i = j; i < n; ++i) {
                if (ld[i + j * n] != 0.0)
                    ld[i + j * n] -= ld[i + k * n] * ljk;
            }
        }
    }
    return L;
}

Value magic(const Value &n, keel::Allocator *mr)
{
    return magic(requireNonNegIntSize(n, "magic"), mr);
}

Value pascalMatrix(const Value &n, keel::Allocator *mr)
{
    return pascal(requireNonNegIntSize(n, "pascal"), mr);
}

Value hilb(const Value &n, keel::Allocator *mr)
{
    return hilb(requireNonNegIntSize(n, "hilb"), mr);
}

Value invhilb(const Value &n, keel::Allocator *mr)
{
    return invhilb(requireNonNegIntSize(n, "invhilb"), mr);
}

Value wilkinson(const Value &n, keel::Allocator *mr)
{
    return wilkinson(requireNonNegIntSize(n, "wilkinson"), mr);
}

Value hadamard(const Value &n, keel::Allocator *mr)
{
    return hadamard(requireNonNegIntSize(n, "hadamard"), mr);
}

void topkrows(const Value &x, const Value &k, keel::ArrayRef<Value> opts,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 kd = k.toScalar();
    if (!keel::is_finite(kd) || kd < 0.0 || kd != keel::floor(kd))
        throw Error("topkrows: k must be a non-negative integer",
                    0, 0, "topkrows", "", "numkit:topkrows:badK");

    auto toLower = [mr](keel::StringRef sv) {
        keel::String s = keel::String::from(sv, mr);
        for (keel::usize idx = 0u; idx < s.size(); ++idx)
            s[idx] = keel::to_ascii_lower(s[idx]);
        return s;
    };
    auto parseDirStr = [&](keel::StringRef raw) -> keel::u8 {
        const keel::String s = toLower(raw);
        if (s == "descend") return 1u;
        if (s == "ascend")  return 0u;
        throw Error("topkrows: direction must be 'ascend' or 'descend'",
                    0, 0, "topkrows", "", "numkit:topkrows:badDir");
    };

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::i32> cols(scratch.allocator());
    keel::Array<bool> desc(scratch.allocator());
    keel::String compMethod = keel::String::from("auto", scratch.allocator());
    keel::usize i = 0u;
    if (i < opts.size() && !opts[i].isText() && !opts[i].isCell()) {
        const keel::ArrayRef<keel::f64> cv = opts[i].viewDouble(scratch);
        cols.reserve(cv.size());
        for (keel::usize kk = 0u; kk < cv.size(); ++kk) {
            const keel::f64 v = cv[kk];
            if (v < 1.0 || v != keel::floor(v) || v > keel::as<keel::f64>(keel::Limits<keel::i32>::kMax))
                throw Error("topkrows: col must be a positive integer "
                            "or vector of positive integers",
                            0, 0, "topkrows", "", "numkit:topkrows:badCol");
            cols.push_back(keel::as<keel::i32>(v));
        }
        ++i;
    }
    if (i < opts.size()) {
        if (opts[i].isCell()) {
            const auto &vec = opts[i].cellDataVec();
            desc.reserve(vec.size());
            for (const auto &el : vec)
                desc.push_back(parseDirStr(el.toString()) != 0u);
            ++i;
        } else if (opts[i].isString() && opts[i].numel() > 1u) {
            const keel::usize nStr = opts[i].numel();
            desc.reserve(nStr);
            for (keel::usize idx = 0u; idx < nStr; ++idx)
                desc.push_back(parseDirStr(opts[i].stringElemRef(idx)) != 0u);
            ++i;
        } else if (opts[i].isText()) {
            const keel::String s = toLower(opts[i].toString());
            if (s == "comparisonmethod") {
                if (i + 1u >= opts.size() || !opts[i + 1u].isText())
                    throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                                0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
                compMethod = toLower(opts[i + 1u].toString());
                if (compMethod != "auto" && compMethod != "real" && compMethod != "abs")
                    throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                                0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
                i += 2u;
            } else {
                desc.push_back(parseDirStr(s) != 0u);
                ++i;
            }
        }
    }
    while (i + 1u < opts.size() && opts[i].isText()) {
        const keel::String nm = toLower(opts[i].toString());
        if (nm == "comparisonmethod") {
            if (!opts[i + 1u].isText())
                throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                            0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
            compMethod = toLower(opts[i + 1u].toString());
            if (compMethod != "auto" && compMethod != "real" && compMethod != "abs")
                throw Error("topkrows: ComparisonMethod must be 'auto', 'real', or 'abs'",
                            0, 0, "topkrows", "", "numkit:topkrows:badCompMethod");
            i += 2u;
            continue;
        }
        throw Error(keel::format("topkrows: unexpected argument '{}'", opts[i].toString()),
                    0, 0, "topkrows", "", "numkit:topkrows:badArg");
    }

    const keel::usize kReq = keel::as<keel::usize>(kd);
    if (outs.size() >= 2u) {
        auto [B, I] = topkrows(x, kReq, cols.as_ref(), desc.as_ref(), compMethod.as_ref(), mr);
        outs[0] = keel::move(B);
        outs[1] = keel::move(I);
    } else if (!outs.empty()) {
        outs[0] = topkrowsValues(x, kReq, cols.as_ref(), desc.as_ref(), compMethod.as_ref(), mr);
    }
}

void size(const Value &x, const Value &dim, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!dim.isUnset()) {
        argcheck::checkNargout(outs.size(), 1u, "size");
        if (!outs.empty())
            outs[0] = size(x, argcheck::dimArg(dim, "size"), mr);
        return;
    }
    if (outs.size() > 1u) {
        const auto &dims = x.dims();
        for (keel::usize i = 0u; i < outs.size(); ++i) {
            keel::f64 v;
            if (i + 1u < outs.size()) {
                v = keel::as<keel::f64>(dims.dim(keel::as<keel::i32>(i)));
            } else {
                keel::usize prod = 1u;
                for (keel::i32 j = keel::as<keel::i32>(i); j < dims.ndim(); ++j)
                    prod *= dims.dim(j);
                if (dims.ndim() <= keel::as<keel::i32>(i)) prod = 1u;
                v = keel::as<keel::f64>(prod);
            }
            outs[i] = Value::scalar(v, mr);
        }
        return;
    }
    if (!outs.empty())
        outs[0] = size(x, mr);
}

namespace detail {

Value epsEntry(const Value &x, keel::Allocator *mr)
{
    return x.isUnset() ? numkit::builtin::eps(mr) : numkit::builtin::eps(x, mr);
}

} // namespace detail

} // namespace numkit::builtin
