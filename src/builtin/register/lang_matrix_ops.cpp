// toolboxes/signal/src/language/arrays/builtin_matrix.cpp
//
// CallContext register half of language/arrays/matrix.cpp (Phase 2b compute/register split).
// Engine-coupled glue: marshals CallContext args/outs into the engine-free
// compute API declared in the headers below. See project_layering_refactor.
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
#include <numkit/core/engine.hpp>
#include <numkit/builtin/elmat.hpp>
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/builtin/polyfun.hpp>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/la_solve.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/builtin/detail/elmat/matrix_detail.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/reductions.hpp>
#include <numkit/ops/rows_helpers.hpp>


namespace numkit::builtin {
using namespace numkit::builtin;  // C4c localized (umbrella removed)

namespace detail {

namespace {
Value charizeSortResult(const Value &d, keel::Allocator *mr)
{
    Value r = createLike(d, ValueType::CHAR, mr);
    char *dst = r.charDataMut();
    const keel::f64 *src = d.doubleData();
    const keel::usize n = d.numel();
    for (keel::usize i = 0; i < n; ++i)
        dst[i] = keel::as<char>(keel::as<keel::i32>(src[i]));
    return r;
}
} // namespace

namespace {
keel::Array<keel::usize> parseReshapeDims(const Value &x, keel::ArrayRef<Value> sizeArgs,
                                          keel::ArenaTemp &scratch)
{
    keel::Array<keel::usize> dims(scratch.allocator());
    if (sizeArgs.size() == 1 && !sizeArgs[0].isScalar()
        && !sizeArgs[0].isEmpty()) {
        argcheck::reshapeSizeReal(sizeArgs[0], "reshape");
        const keel::ArrayRef<keel::f64> sv = sizeArgs[0].viewDouble(scratch);
        dims.reserve(sv.size());
        for (keel::usize i = 0; i < sv.size(); ++i)
            dims.push_back(
                argcheck::reshapeSize(sv[i], "reshape"));
    } else {
        const keel::usize dimCount = sizeArgs.size();
        dims.assign(dimCount, 1);
        keel::i32 inferPos = -1;
        keel::usize knownProd = 1;
        for (keel::usize i = 0; i < dimCount; ++i) {
            if (sizeArgs[i].isEmpty()) {
                if (inferPos >= 0)
                    throw Error("reshape: only one size dimension may be "
                                "inferred with []; found a second one.",
                                 0, 0, "reshape", "",
                                 "numkit:reshape:multipleInferred");
                inferPos = keel::as<keel::i32>(i);
            } else {
                dims[i] = argcheck::reshapeSize(
                    argcheck::reshapeSizeArg(sizeArgs[i], "reshape"),
                    "reshape");
                knownProd *= dims[i];
            }
        }
        if (inferPos >= 0) {
            if (knownProd == 0 || x.numel() % knownProd != 0)
                throw Error(keel::format("reshape: product of known dimensions ({}) "
                                         "does not divide the total number of elements ({}).",
                                         knownProd, x.numel()),
                             0, 0, "reshape", "",
                             "numkit:reshape:notDivisible");
            dims[inferPos] = x.numel() / knownProd;
        }
    }
    stripTrailingOnes(dims);
    return dims;
}
} // namespace

void builtin_reshape(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "reshape");
    auto *mr = ctx.engine->allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> dims = parseReshapeDims(args[0], args.slice(1),
                                               scratch);
    outs[0] = reshape(args[0], keel::ArrayRef<keel::usize>(dims.data(), dims.size()), mr);
}

void builtin_transpose(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "transpose");
    outs[0] = transpose(args[0], ctx.engine->allocator());
}

void builtin_pagetranspose(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                       CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "pagetranspose");
    outs[0] = pagetranspose(args[0], ctx.engine->allocator());
}

void builtin_pagectranspose(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                        CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "pagectranspose");
    outs[0] = pagectranspose(args[0], ctx.engine->allocator());
}

void builtin_peaks(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "peaks");
    keel::usize n = 49;  // MATLAB default
    if (!args.empty()) {
        const keel::f64 dn = args[0].toScalar();
        if (dn < 0 || dn > 1.0e9 || keel::is_nan(dn))
            throw Error("peaks: n must be a non-negative integer",
                         0, 0, "peaks", "", "numkit:peaks:badN");
        n = keel::as<keel::usize>(dn);
    }
    outs[0] = peaks(n, ctx.engine->allocator());
}

void builtin_sphere(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                CallContext &ctx)
{
    keel::usize n = 20;  // MATLAB default
    if (!args.empty())
        n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(args[0], 1, "n", "sphere"), 1, "n", "sphere"));
    auto s = sphere(n, ctx.engine->allocator());
    outs[0] = keel::move(s.X);
    if (nargout > 1) outs[1] = keel::move(s.Y);
    if (nargout > 2) outs[2] = keel::move(s.Z);
}

void builtin_cylinder(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                  CallContext &ctx)
{
    auto *mr = ctx.engine->allocator();
    keel::usize n = 20;
    Value R;
    if (args.empty()) {
        // Default profile [1 1].
        R = Value::matrix(1, 2, ValueType::DOUBLE, mr);
        R.doubleDataMut()[0] = 1.0;
        R.doubleDataMut()[1] = 1.0;
    } else {
        if (args[0].isScalar()) {
            // cylinder(n) — single integer arg is `n`, R defaults to [1 1].
            n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
                argcheck::expectedReal(args[0], 1, "n", "cylinder"), 1, "n", "cylinder"));
            R = Value::matrix(1, 2, ValueType::DOUBLE, mr);
            R.doubleDataMut()[0] = 1.0;
            R.doubleDataMut()[1] = 1.0;
        } else {
            R = args[0];
            if (args.size() >= 2)
                n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(args[1], 2, "n", "cylinder"), 2, "n", "cylinder"));
        }
    }
    auto s = cylinder(R, n, mr);
    outs[0] = keel::move(s.X);
    if (nargout > 1) outs[1] = keel::move(s.Y);
    if (nargout > 2) outs[2] = keel::move(s.Z);
}

void builtin_ellipsoid(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                   CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 6, "ellipsoid");
    const keel::f64 xc = args[0].toScalar();
    const keel::f64 yc = args[1].toScalar();
    const keel::f64 zc = args[2].toScalar();
    const keel::f64 xr = args[3].toScalar();
    const keel::f64 yr = args[4].toScalar();
    const keel::f64 zr = args[5].toScalar();
    keel::usize n = 20;
    if (args.size() >= 7)
        n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
            argcheck::expectedReal(args[6], 7, "n", "ellipsoid"), 7, "n", "ellipsoid"));
    auto s = ellipsoid(xc, yc, zc, xr, yr, zr, n, ctx.engine->allocator());
    outs[0] = keel::move(s.X);
    if (nargout > 1) outs[1] = keel::move(s.Y);
    if (nargout > 2) outs[2] = keel::move(s.Z);
}

void builtin_pagemtimes(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "pagemtimes");
    auto parseFlag = [](const Value &v) -> TranspOp {
        if (!v.isText())
            throw Error("pagemtimes: transpose flag must be a string",
                         0, 0, "pagemtimes", "", "numkit:pagemtimes:flagType");
        const keel::String s = v.toString();
        if (s == "none")       return TranspOp::None;
        if (s == "transpose")  return TranspOp::Transpose;
        if (s == "ctranspose") return TranspOp::CTranspose;
        throw Error(keel::format("pagemtimes: invalid transpose flag '{}' "
                                 "(expected 'none', 'transpose', or 'ctranspose')", s),
                     0, 0, "pagemtimes", "", "numkit:pagemtimes:invalidFlag");
    };
    keel::Allocator *mr = ctx.engine->allocator();
    if (args.size() == 2) {
        outs[0] = pagemtimes(args[0], args[1], mr);
        return;
    }
    if (args.size() == 4) {
        outs[0] = pagemtimes(args[0], parseFlag(args[1]), args[2], parseFlag(args[3]), mr);
        return;
    }
    throw Error("pagemtimes: expected 2 or 4 arguments",
                 0, 0, "pagemtimes", "", "numkit:pagemtimes:nargin");
}

void builtin_diag(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "diag");
    keel::i64 k = 0;
    if (args.size() >= 2)
        k = argcheck::expectedInteger(
            argcheck::expectedReal(args[1], 2, "k", "diag"), 2, "k", "diag");
    outs[0] = numkit::narrowComplex(diag(args[0], k, ctx.engine->allocator()),
                                    ctx.engine->allocator());
}

void builtin_sort(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "sort");
    // sort(X[, dim][, direction]): a numeric trailing arg is the dim, a
    // string is the direction ('ascend' default / 'descend'). MATLAB
    // accepts sort(X,direction) and sort(X,dim,direction).
    keel::i32 dim = -1;
    bool descend = false;
    NanPlace nanPlace = NanPlace::Auto;
    auto lower = [](keel::StringRef sv) {
        keel::String s = keel::String::from(sv);
        for (keel::usize idx = 0; idx < s.size(); ++idx)
            if (s[idx] >= 'A' && s[idx] <= 'Z') s[idx] = char(s[idx] + 32);
        return s;
    };
    for (keel::usize i = 1; i < args.size(); ++i) {
        if (args[i].isEmpty()) continue;
        if (args[i].isText()) {
            const keel::String d = lower(args[i].toString());
            if (d == "descend") descend = true;
            else if (d == "ascend") descend = false;
            else if (d == "missingplacement" && i + 1 < args.size()) {
                const keel::String v = lower(args[i + 1].toString());
                nanPlace = (v == "first") ? NanPlace::First
                         : (v == "last")  ? NanPlace::Last
                                          : NanPlace::Auto;
                ++i;  // consume the placement value
            }
            // ignore other Name-Value tokens (e.g. ComparisonMethod)
        } else {
            dim = argcheck::dimArg(args[i], "sort");
        }
    }
    auto *mr = ctx.engine->allocator();
    if (nargout <= 1) {
        const ValueType vt = args[0].type();
        if (vt == ValueType::DOUBLE || vt == ValueType::SINGLE ||
            isIntegerType(vt) || vt == ValueType::LOGICAL ||
            vt == ValueType::CHAR || vt == ValueType::COMPLEX) {
            outs[0] = sortValues(args[0], dim, descend, nanPlace, mr);
            return;
        }
    }
    // Integer types: MATLAB keeps the class on the sorted VALUES (the index
    // output stays double). Sort through the double path (the order is
    // identical) then cast the sorted values back to the integer class.
    if (isIntegerType(args[0].type())) {
        const ValueType vt = args[0].type();
        Value xd = ops::toDoubleArray(args[0], mr);
        auto [sortedD, idxD] = sort(xd, dim, descend, nanPlace, mr);
        outs[0] = doubleToIntegerExact(sortedD, vt, mr);
        if (nargout > 1)
            outs[1] = keel::move(idxD);
        return;
    }
    // Logical: MATLAB keeps the logical class on the sorted VALUES (the index
    // output stays double) — same shape as the integer path above. Sort via
    // the double path (order/indices identical) then narrow 0/1 -> LOGICAL.
    // (Only logical is handled here; sorting a CHAR array is a separate
    // still-unsupported case — see bugs/builtin/sort-logical.md "Related".)
    if (args[0].isLogical()) {
        Value xd = ops::toDoubleArray(args[0], mr);
        auto [sortedD, idxD] = sort(xd, dim, descend, nanPlace, mr);
        outs[0] = logicalizeCumResult(sortedD, mr);
        if (nargout > 1)
            outs[1] = keel::move(idxD);
        return;
    }
    // Char: MATLAB sorts char by code point and PRESERVES the char class on the
    // VALUES (index stays double) — same shape as the integer/logical branches.
    // Gated on isChar(); string arrays sort through a different path and are
    // left untouched. bugs/builtin/sort-char.md.
    if (args[0].isChar()) {
        Value xd = ops::toDoubleArray(args[0], mr);
        auto [sortedD, idxD] = sort(xd, dim, descend, nanPlace, mr);
        outs[0] = charizeSortResult(sortedD, mr);
        if (nargout > 1)
            outs[1] = keel::move(idxD);
        return;
    }
    auto [sorted, idx] = sort(args[0], dim, descend, nanPlace, mr);
    outs[0] = keel::move(sorted);
    if (nargout > 1)
        outs[1] = keel::move(idx);
}

void builtin_sortrows(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "sortrows");
    keel::Allocator *mr = ctx.engine->allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto cols = keel::Array<keel::i32>(scratch.allocator());

    // 'ascend' (false) / 'descend' (true), case-insensitive.
    auto dirDescend = [](keel::StringRef sv) -> bool {
        keel::String s = keel::String::from(sv);
        for (keel::usize idx = 0; idx < s.size(); ++idx)
            s[idx] = keel::to_ascii_lower(s[idx]);
        if (s == "ascend") return false;
        if (s == "descend") return true;
        throw Error("sortrows: direction must be 'ascend' or 'descend'",
                     0, 0, "sortrows", "", "numkit:sortrows:badDirection");
    };
    // CHAR/STRING scalar → one flag; CELL or multi-element STRING → one per
    // element (both store their elements as Values in cellDataVec()).
    auto collectDirs = [&](const Value &v, keel::Array<keel::u8> &out) {
        if (v.type() == ValueType::CELL ||
            (v.type() == ValueType::STRING && v.numel() > 1)) {
            const auto &vec = v.cellDataVec();
            for (const auto &e : vec)
                out.push_back(dirDescend(e.toString()) ? 1u : 0u);
        } else {
            out.push_back(dirDescend(v.toString()) ? 1u : 0u);
        }
    };
    auto isDirArg = [](const Value &v) {
        return v.isText() || v.isCell();
    };

    if (args.size() >= 2 && !args[1].isEmpty()) {
        const auto &c = args[1];
        if (isDirArg(c)) {
            // sortrows(A, direction[s]) — direction(s) applied over ALL
            // columns. A single direction covers every column; a cell/string
            // array must supply exactly one direction per column.
            const keel::usize C = args[0].dims().cols();
            keel::Array<keel::u8> dirs(scratch.allocator());
            collectDirs(c, dirs);
            if (dirs.size() == 1) {
                const bool d = dirs[0] != 0;
                for (keel::usize k = 1; k <= C; ++k)
                    cols.push_back(d ? -keel::as<keel::i32>(k) : keel::as<keel::i32>(k));
            } else {
                if (dirs.size() != C)
                    throw Error("sortrows: number of directions must match the "
                                "number of columns",
                                 0, 0, "sortrows", "", "numkit:sortrows:dirCount");
                for (keel::usize k = 0; k < C; ++k)
                    cols.push_back(dirs[k] ? -keel::as<keel::i32>(k + 1)
                                           : keel::as<keel::i32>(k + 1));
            }
        } else {
            const keel::ArrayRef<keel::f64> cv = c.viewDouble(scratch);
            cols.reserve(cv.size());
            for (keel::usize i = 0; i < cv.size(); ++i) {
                const keel::f64 v = cv[i];
                if (v != keel::floor(v))
                    throw Error("sortrows: column index must be an integer",
                                 0, 0, "sortrows", "", "numkit:sortrows:badCol");
                cols.push_back(keel::as<keel::i32>(v));
            }
            // Optional direction argument: sortrows(A, cols, direction[s]).
            // Re-signs the listed columns by direction (overriding any sign in
            // the numeric spec). A single direction covers all listed columns.
            if (args.size() >= 3 && !args[2].isEmpty()) {
                if (!isDirArg(args[2]))
                    throw Error("sortrows: direction must be 'ascend' or "
                                "'descend'",
                                 0, 0, "sortrows", "", "numkit:sortrows:badDirection");
                keel::Array<keel::u8> dirs(scratch.allocator());
                collectDirs(args[2], dirs);
                if (dirs.size() == 1) {
                    const bool d = dirs[0] != 0;
                    for (auto &cc : cols) {
                        const keel::i32 a = cc < 0 ? -cc : cc;
                        cc = d ? -a : a;
                    }
                } else {
                    if (dirs.size() != cols.size())
                        throw Error("sortrows: number of directions must match "
                                    "the number of sort columns",
                                     0, 0, "sortrows", "", "numkit:sortrows:dirCount");
                    for (keel::usize i = 0; i < cols.size(); ++i) {
                        const keel::i32 a = cols[i] < 0 ? -cols[i] : cols[i];
                        cols[i] = dirs[i] ? -a : a;
                    }
                }
            }
        }
    }
    auto [sorted, idx] = sortrows(args[0], keel::ArrayRef<keel::i32>(cols.data(), cols.size()), mr);
    outs[0] = keel::move(sorted);
    if (nargout > 1)
        outs[1] = keel::move(idx);
}

void builtin_find(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "find");
    auto *mr = ctx.engine->allocator();
    const Value &x = args[0];

    // Optional count K (args[1]) and direction (args[2]: 'first' default /
    // 'last'). MATLAB: K must be a positive scalar integer; K exceeding the
    // nonzero count returns all. 'last' returns the last K nonzeros, still in
    // ascending index order. Applies to BOTH the single-output (linear
    // indices) and the [r,c] / [r,c,v] subscript forms.
    bool haveK = args.size() >= 2 && !args[1].isEmpty();
    keel::usize kReq = 0;
    if (haveK) {
        if (args[1].numel() != 1)
            throw Error("find: Second argument must be a positive scalar integer.",
                         0, 0, "find", "", "numkit:find:badK");
        const keel::f64 kd = args[1].toScalar();
        if (!keel::is_finite(kd) || kd < 1.0 || kd != keel::floor(kd))
            throw Error("find: Second argument must be a positive scalar integer.",
                         0, 0, "find", "", "numkit:find:badK");
        kReq = keel::as<keel::usize>(kd);
    }
    bool fromLast = false;
    if (args.size() >= 3 && !args[2].isEmpty()) {
        if (!args[2].isText())
            throw Error("find: third argument must be 'first' or 'last'",
                         0, 0, "find", "", "numkit:find:badDir");
        keel::String d = args[2].toString();
        for (char &ch : d)
            if (ch >= 'A' && ch <= 'Z') ch = keel::as<char>(ch + 32);
        if (d == "last") fromLast = true;
        else if (d == "first") fromLast = false;
        else
            throw Error("find: third argument must be 'first' or 'last'",
                         0, 0, "find", "", "numkit:find:badDir");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto lin = keel::Array<keel::usize>(scratch.allocator());
    forEachNonzero(x, [&](keel::usize i) { lin.push_back(i); });

    // Window of [start, start+count) into the ascending nonzero-index list.
    keel::usize start = 0, count = lin.size();
    if (haveK && kReq < lin.size()) {
        count = kReq;
        start = fromLast ? lin.size() - kReq : 0;
    }

    const keel::usize R = x.dims().rows() == 0 ? 1 : x.dims().rows();
    const bool rowResult = !x.dims().is3D() && x.dims().rows() == 1;
    auto mk = [&](ValueType t) {
        return rowResult ? Value::matrix(1, count, t, mr)
                         : Value::matrix(count, 1, t, mr);
    };

    if (nargout <= 1) {
        Value r = mk(ValueType::DOUBLE);
        keel::f64 *rd = r.doubleDataMut();
        for (keel::usize t = 0; t < count; ++t)
            rd[t] = keel::as<keel::f64>(lin[start + t] + 1);
        outs[0] = keel::move(r);
        return;
    }

    // [r, c] = find(X) / [r, c, v] = find(X): row/column subscripts (and the
    // nonzero values). Subscripts/values inherit X's vector orientation (row
    // vector → row results, otherwise column results), matching MATLAB.
    Value rowV = mk(ValueType::DOUBLE);
    Value colV = mk(ValueType::DOUBLE);
    keel::f64 *rd = rowV.doubleDataMut();
    keel::f64 *cd = colV.doubleDataMut();
    for (keel::usize t = 0; t < count; ++t) {
        const keel::usize i = lin[start + t];
        rd[t] = keel::as<keel::f64>(i % R + 1);
        cd[t] = keel::as<keel::f64>(i / R + 1);
    }
    outs[0] = keel::move(rowV);
    outs[1] = keel::move(colV);

    if (nargout >= 3) {
        if (x.type() == ValueType::COMPLEX) {
            Value valV = mk(ValueType::COMPLEX);
            const keel::c64 *src = x.complexData();
            keel::c64 *vd = valV.complexDataMut();
            for (keel::usize t = 0; t < count; ++t) vd[t] = src[lin[start + t]];
            outs[2] = keel::move(valV);
        } else {
            Value valV = mk(ValueType::DOUBLE);
            keel::f64 *vd = valV.doubleDataMut();
            const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
            for (keel::usize t = 0; t < count; ++t) vd[t] = xv[lin[start + t]];
            outs[2] = keel::move(valV);
        }
    }
}

void builtin_nnz(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "nnz");
    outs[0] = nnz(args[0], ctx.engine->allocator());
}

void builtin_nonzeros(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "nonzeros");
    outs[0] = nonzeros(args[0], ctx.engine->allocator());
}

void builtin_horzcat(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (!args.empty() && args[0].isObject()) {
        if (const BuiltinClass *bc = ctx.engine->findClass(args[0].objectClassNameRef())) {
            if (const ObjectMethod *op = bc->ops.get("horzcat")) {
                Value lhs = args[0];
                (*op)(lhs, args.slice(1), nargout, outs, ctx);
                return;
            }
        }
    }
    outs[0] = horzcat(args, ctx.engine->allocator());
}

void builtin_vertcat(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (!args.empty() && args[0].isObject()) {
        if (const BuiltinClass *bc = ctx.engine->findClass(args[0].objectClassNameRef())) {
            if (const ObjectMethod *op = bc->ops.get("vertcat")) {
                Value lhs = args[0];
                (*op)(lhs, args.slice(1), nargout, outs, ctx);
                return;
            }
        }
    }
    outs[0] = vertcat(args, ctx.engine->allocator());
}

void builtin_meshgrid(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "meshgrid");
    auto *mr = ctx.engine->allocator();
    if (args.size() == 1) {
        // meshgrid(x) ≡ meshgrid(x, x). See BUGS.md #21.
        auto [X, Y] = meshgrid(args[0], args[0], mr);
        outs[0] = keel::move(X);
        if (nargout > 1) outs[1] = keel::move(Y);
        return;
    }
    if (args.size() == 2) {
        auto [X, Y] = meshgrid(args[0], args[1], mr);
        outs[0] = keel::move(X);
        if (nargout > 1) outs[1] = keel::move(Y);
        return;
    }
    if (args.size() == 3) {
        auto [X, Y, Z] = meshgrid(args[0], args[1], args[2], mr);
        outs[0] = keel::move(X);
        if (nargout > 1) outs[1] = keel::move(Y);
        if (nargout > 2) outs[2] = keel::move(Z);
        return;
    }
    throw Error("meshgrid: 4+ inputs are not supported",
                 0, 0, "meshgrid", "", "numkit:meshgrid:tooManyInputs");
}

void builtin_ndgrid(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "ndgrid");
    keel::Allocator *mr = ctx.engine->allocator();
    if (args.size() == 1) {
        if (nargout <= 1) {
            keel::usize d[2] = {args[0].numel(), 1};
            outs[0] = reshape(args[0], keel::ArrayRef<keel::usize>(d, 2), mr);
            return;
        }
        if (nargout == 2) {
            auto [X, Y] = ndgrid(args[0], args[0], mr);
            outs[0] = keel::move(X);
            outs[1] = keel::move(Y);
            return;
        }
        if (nargout == 3) {
            auto [X, Y, Z] = ndgrid(args[0], args[0], args[0], mr);
            outs[0] = keel::move(X);
            outs[1] = keel::move(Y);
            outs[2] = keel::move(Z);
            return;
        }
        const keel::usize D = nargout;
        const keel::usize n0 = args[0].numel();
        keel::Array<keel::usize> shape(mr);
        shape.assign(D, n0);
        keel::Array<keel::usize> strides(mr);
        strides.assign(D, 1);
        keel::usize total = (D == 0) ? 0 : 1;
        for (keel::usize k = 0; k < D; ++k) {
            strides[k] = total;
            total *= shape[k];
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::ArrayRef<keel::f64> x0v = args[0].viewDouble(scratch);
        const keel::usize outCount = keel::min(D, outs.size());
        for (keel::usize m = 0; m < outCount; ++m) {
            Value G = Value::matrixND(shape.data(), keel::as<keel::i32>(D), ValueType::DOUBLE, mr);
            keel::f64 *gd = G.doubleDataMut();
            const keel::usize stride_m = strides[m];
            for (keel::usize lin = 0; lin < total; ++lin) {
                const keel::usize coord = (lin / stride_m) % n0;
                gd[lin] = x0v[coord];
            }
            outs[m] = keel::move(G);
        }
        return;
    }
    if (args.size() == 2) {
        auto [X, Y] = ndgrid(args[0], args[1], mr);
        outs[0] = keel::move(X);
        if (nargout > 1) outs[1] = keel::move(Y);
        return;
    }
    if (args.size() == 3) {
        auto [X, Y, Z] = ndgrid(args[0], args[1], args[2], mr);
        outs[0] = keel::move(X);
        if (nargout > 1) outs[1] = keel::move(Y);
        if (nargout > 2) outs[2] = keel::move(Z);
        return;
    }
    const keel::usize D = args.size();
    keel::Array<keel::usize> shape(mr);
    shape.resize(D);
    keel::Array<keel::usize> strides(mr);
    strides.assign(D, 1);
    keel::usize total = 1;
    for (keel::usize k = 0; k < D; ++k) {
        shape[k] = args[k].numel();
        strides[k] = total;
        total *= shape[k];
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize wantOut = keel::max<keel::usize>(1, nargout);
    const keel::usize outCount = keel::min({wantOut, D, outs.size()});
    for (keel::usize m = 0; m < outCount; ++m) {
        Value G = Value::matrixND(shape.data(), keel::as<keel::i32>(D), ValueType::DOUBLE, mr);
        keel::f64 *gd = G.doubleDataMut();
        const keel::usize stride_m = strides[m];
        const keel::usize len_m = shape[m];
        const keel::ArrayRef<keel::f64> mv = args[m].viewDouble(scratch);
        for (keel::usize lin = 0; lin < total; ++lin) {
            const keel::usize coord = (lin / stride_m) % len_m;
            gd[lin] = mv[coord];
        }
        outs[m] = keel::move(G);
    }
}

// NOTE: builtin_kron migrated to toolboxes/linalg/src/vector_ops.cpp.

// builtin_cumsum / builtin_cumprod are defined below (after the cum-flag helpers),
// where flip() is in scope — they parse the 'reverse'/'forward' direction
// and 'omitnan'/'includenan' flags like MATLAB.

// MATLAB cummax / cummin accept positional 'reverse' / 'omitnan' /
// 'includenan' string flags after the optional dim. Trick: 'reverse'
// = flip + cum + flip; 'includenan' propagation requires a second pass
// that fills NaN forward from the first NaN onwards (since the cum*
// kernel itself already skips NaN per omitnan default).
namespace {

void parseCumDirNan(keel::ArrayRef<Value> args, keel::usize start, const char *fn,
                    keel::i32 &dim, bool &reverse, bool &include_nan)
{
    dim = 0;
    reverse = false;
    include_nan = false;        // matches nk default = MATLAB default
    keel::usize i = start;
    if (i < args.size() && !args[i].isText()
        && !args[i].isEmpty()) {
        dim = argcheck::dimArg(args[i], fn); ++i;
    }
    while (i < args.size()) {
        if (!args[i].isText()) {
            throw Error("cummax/cummin: trailing positional must be a string flag",
                        0, 0, "cummax/cummin", "", "numkit:cum:badArg");
        }
        keel::String s = args[i].toString();
        for (keel::usize idx = 0; idx < s.size(); ++idx)
            s[idx] = keel::to_ascii_lower(s[idx]);
        if      (s == "reverse")    reverse = true;
        else if (s == "forward")    reverse = false;
        else if (s == "omitnan")    include_nan = false;
        else if (s == "includenan") include_nan = true;
        else
            throw Error(keel::format("cummax/cummin: unknown flag '{}'", s),
                        0, 0, "cummax/cummin", "", "numkit:cum:flag");
        ++i;
    }
}

// Propagate NaN forward in `out` based on the NaN positions in the
// (already same-shape) `src` input. Used to implement 'includenan'
// for cummax/cummin: once a NaN is hit in src along the operating
// dim, every subsequent output entry is set to NaN.
void propagateNanFromSrc(Value &out, const Value &src, keel::i32 dim1Based)
{
    const auto &dd = out.dims();
    const keel::i32 nd = dd.ndim();
    const keel::i32 d = dim1Based;
    if (d < 1 || d > nd) return;
    keel::usize inner = 1;
    for (keel::i32 i = 0; i < d - 1; ++i) inner *= dd.dim(i);
    keel::usize outer = 1;
    for (keel::i32 i = d; i < nd; ++i) outer *= dd.dim(i);
    const keel::usize L = dd.dim(d - 1);
    const keel::f64 qnan = keel::Limits<keel::f64>::quiet_nan();
    // Complex cummax/cummin (out + src both COMPLEX): an element is "missing"
    // when EITHER component is NaN, and the propagated fill is NaN+NaNi.
    if (out.isComplex() && src.isComplex()) {
        keel::c64 *o = out.complexDataMut();
        const keel::c64 *s = src.complexData();
        for (keel::usize oc = 0; oc < outer; ++oc)
            for (keel::usize b = 0; b < inner; ++b) {
                const keel::usize base = oc * inner * L + b;
                bool seenNaN = false;
                keel::c64 fill{qnan, qnan};
                for (keel::usize k = 0; k < L; ++k) {
                    const keel::c64 z = s[base + k * inner];
                    if (!seenNaN && (keel::is_nan(z.real()) || keel::is_nan(z.imag()))) {
                        // includenan: the first NaN operand wins the running
                        // max/min and propagates UNCHANGED (MATLAB keeps its
                        // imaginary part: cummax([2 NaN+1i 3],'includenan') is
                        // [2 NaN+1i NaN+1i]) — not a canonical NaN+NaNi.
                        seenNaN = true;
                        fill = z;
                    }
                    if (seenNaN)
                        o[base + k * inner] = fill;
                }
            }
        return;
    }
    keel::f64 *o = out.doubleDataMut();
    const keel::f64 *s = src.doubleData();
    for (keel::usize oc = 0; oc < outer; ++oc)
        for (keel::usize b = 0; b < inner; ++b) {
            const keel::usize base = oc * inner * L + b;
            bool seenNaN = false;
            for (keel::usize k = 0; k < L; ++k) {
                if (!seenNaN && keel::is_nan(s[base + k * inner]))
                    seenNaN = true;
                if (seenNaN)
                    o[base + k * inner] = qnan;
            }
        }
}

template <typename Fn>
Value runCumWithFlags(const Value &x, keel::ArrayRef<Value> args, const char *fn,
                      Fn impl, keel::Allocator *mr)
{
    keel::i32 dim; bool reverse; bool include_nan;
    parseCumDirNan(args, 1, fn, dim, reverse, include_nan);
    Value src = x;
    if (reverse) src = flip(src, dim, mr);
    Value out = (dim > 0) ? impl(src, dim, mr) : impl(src, 0, mr);
    if (include_nan) {
        // Determine effective dim (firstNonSingleton when dim=0).
        keel::i32 effDim = dim;
        if (effDim <= 0) {
            const auto &dd = out.dims();
            effDim = 1;
            for (keel::i32 k = 0; k < dd.ndim(); ++k)
                if (dd.dim(k) > 1) { effDim = k + 1; break; }
        }
        propagateNanFromSrc(out, src, effDim);
    }
    if (reverse) {
        keel::i32 effDim = dim;
        if (effDim <= 0) {
            const auto &dd = out.dims();
            effDim = 1;
            for (keel::i32 k = 0; k < dd.ndim(); ++k)
                if (dd.dim(k) > 1) { effDim = k + 1; break; }
        }
        out = flip(out, effDim, mr);
    }
    return out;
}

} // anonymous

void builtin_cummax(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "cummax");
    outs[0] = numkit::narrowComplex(
        runCumWithFlags(args[0], args, "cummax", [](const Value &v, keel::i32 d, keel::Allocator *mr) {
            return cummax(v, d, mr);
        }, ctx.engine->allocator()),
        ctx.engine->allocator());
}

void builtin_cummin(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "cummin");
    outs[0] = numkit::narrowComplex(
        runCumWithFlags(args[0], args, "cummin", [](const Value &v, keel::i32 d, keel::Allocator *mr) {
            return cummin(v, d, mr);
        }, ctx.engine->allocator()),
        ctx.engine->allocator());
}

namespace {

// cumsum/cumprod option handling. Unlike cummax/cummin (whose kernel skips
// NaN), the cumsum/cumprod kernels PROPAGATE NaN — which is MATLAB's
// 'includenan' default. So 'omitnan' is implemented by replacing NaN with
// the additive/multiplicative identity (0 / 1) BEFORE the scan. 'reverse'
// = flip → scan → flip along the operating dimension.
Value cumScanFlags(const Value &x, keel::ArrayRef<Value> args, bool isProd,
                   const char *fn, keel::Allocator *mr)
{
    keel::i32 dim = 0; bool reverse = false; bool omitnan = false;
    keel::usize i = 1;
    if (i < args.size() && !args[i].isEmpty()
        && !args[i].isText()) {
        dim = argcheck::dimArg(args[i], fn); ++i;
    }
    for (; i < args.size(); ++i) {
        if (!args[i].isText()) continue;
        keel::String s = args[i].toString();
        for (keel::usize idx = 0; idx < s.size(); ++idx)
            s[idx] = keel::to_ascii_lower(s[idx]);
        if      (s == "reverse")    reverse = true;
        else if (s == "forward")    reverse = false;
        else if (s == "omitnan")    omitnan = true;
        else if (s == "includenan") omitnan = false;
    }
    // Effective (1-based) dim: first non-singleton when unspecified.
    keel::i32 effDim = dim;
    if (effDim <= 0) {
        const auto &dd = x.dims();
        effDim = 1;
        for (keel::i32 k = 0; k < dd.ndim(); ++k)
            if (dd.dim(k) > 1) { effDim = k + 1; break; }
    }
    Value src = x;
    if (omitnan && src.type() == ValueType::DOUBLE) {
        const keel::f64 id = isProd ? 1.0 : 0.0;
        keel::f64 *d = src.doubleDataMut();
        const keel::usize n = src.numel();
        for (keel::usize k = 0; k < n; ++k)
            if (keel::is_nan(d[k])) d[k] = id;
    }
    if (reverse) src = flip(src, effDim, mr);
    Value out = isProd ? cumprod(src, effDim, mr) : cumsum(src, effDim, mr);
    if (reverse) out = flip(out, effDim, mr);
    return out;
}

} // anonymous

void builtin_cumsum(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "cumsum");
    outs[0] = numkit::narrowComplex(
        cumScanFlags(args[0], args, /*isProd=*/false, "cumsum", ctx.engine->allocator()),
        ctx.engine->allocator());
}

void builtin_cumprod(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "cumprod");
    outs[0] = numkit::narrowComplex(
        cumScanFlags(args[0], args, /*isProd=*/true, "cumprod", ctx.engine->allocator()),
        ctx.engine->allocator());
}

void builtin_diff(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "diff");
    keel::i32 n = 1;
    keel::i32 dim = 0;
    if (args.size() >= 2 && !args[1].isEmpty()) {
        // MATLAB: the difference order N must be a positive integer scalar
        // (a zero, negative, fractional or non-scalar order is an error).
        if (args[1].numel() != 1)
            throw Error("diff: Difference order N must be a positive integer scalar",
                         0, 0, "diff", "", "numkit:diff:badOrder");
        const keel::f64 nv = args[1].toScalar();
        if (!keel::is_finite(nv) || nv != keel::floor(nv) || nv < 1.0)
            throw Error("diff: Difference order N must be a positive integer scalar",
                         0, 0, "diff", "", "numkit:diff:badOrder");
        n = keel::as<keel::i32>(nv);
    }
    if (args.size() >= 3 && !args[2].isEmpty())
        dim = argcheck::dimArg(args[2], "diff");
    outs[0] = numkit::narrowComplex(diff(args[0], n, dim, ctx.engine->allocator()),
                                    ctx.engine->allocator());
}

#define NUMKIT_LOGICAL_RED_REG(name, fn, emptyAllResult)                           \
    void builtin_##name(keel::ArrayRef<Value> args, keel::usize /*nargout*/,           \
                    keel::MutArrayRef<Value> outs, CallContext &ctx)               \
    {                                                                              \
        argcheck::checkNargin(args.size(), 1, 2, #name);                           \
        auto *mr = ctx.engine->allocator();                                        \
        if (args.size() >= 2 && !args[1].isEmpty()) {                              \
            if (args[1].isText()) {                                                \
                const keel::StringRef opt = args[1].asStringRef();                 \
                if (opt.equals_ignore_ascii_case("all")) {                         \
                    if (args[0].numel() == 0) {                                    \
                        outs[0] = Value::logicalScalar(emptyAllResult, mr);        \
                        return;                                                    \
                    }                                                              \
                    Value cur = args[0];                                           \
                    const keel::i32 nd = cur.dims().ndims();                       \
                    for (keel::i32 d = 1; d <= nd; ++d)                            \
                        cur = fn(cur, d, mr);                                      \
                    outs[0] = keel::move(cur);                                     \
                    return;                                                        \
                }                                                                  \
            }                                                                      \
            if (!args[1].isScalar() && args[1].isNumeric()) {                      \
                if (args[1].isComplex())                                           \
                    throw Error(#name ": dimension argument must be real",         \
                                0, 0, #name, "", "numkit:" #name ":dimNotReal");   \
                keel::ArenaTemp scratch = keel::get_scratch(mr);                   \
                const keel::ArrayRef<keel::f64> dv = args[1].viewDouble(scratch);  \
                const keel::usize ndv = dv.size();                                 \
                keel::i32 dimsBuf[Dims::kMaxRank];                                 \
                keel::usize nDims = 0;                                             \
                for (keel::usize i = 0; i < ndv; ++i) {                            \
                    const keel::i32 d = argcheck::dimArg(dv[i], #name);            \
                    bool dup = false;                                              \
                    for (keel::usize j = 0; j < nDims; ++j)                        \
                        if (dimsBuf[j] == d) dup = true;                           \
                    if (dup)                                                       \
                        throw Error(#name ": duplicate entries in dimension vector", \
                                    0, 0, #name, "", "numkit:" #name ":dupVecdim"); \
                    if (nDims < keel::as<keel::usize>(Dims::kMaxRank))             \
                        dimsBuf[nDims++] = d;                                      \
                }                                                                  \
                Value cur = args[0];                                               \
                for (keel::usize i = 0; i < nDims; ++i)                            \
                    cur = fn(cur, dimsBuf[i], mr);                                 \
                outs[0] = keel::move(cur);                                         \
                return;                                                            \
            }                                                                      \
            const keel::i32 dim = argcheck::dimArg(args[1], #name);                \
            outs[0] = fn(args[0], dim, mr);                                        \
            return;                                                                \
        }                                                                          \
        outs[0] = fn(args[0], 0, mr);                                              \
    }

NUMKIT_LOGICAL_RED_REG(any, numkit::builtin::anyOf, false)
NUMKIT_LOGICAL_RED_REG(all, numkit::builtin::allOf, true)

#undef NUMKIT_LOGICAL_RED_REG

void builtin_xor(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "xor");
    argcheck::checkNargin(args.size(), 2, 2, "xor");
    outs[0] = xorOf(args[0], args[1], ctx.engine->allocator());
}

// NOTE: builtin_cross / builtin_dot migrated to toolboxes/linalg/src/vector_ops.cpp.

} // namespace detail

} // namespace numkit::builtin
