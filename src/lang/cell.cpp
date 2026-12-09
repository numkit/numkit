// toolboxes/builtin/src/datatypes/cell/cell.cpp
//
// Cell construction (cell(n) / cell(r, c) / cell(r, c, p) / cell(dims))
// + cellfun. Shares the function-handle dispatch helpers with
// struct.cpp via the inline header below.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include "lang/lang_internal.hpp"
#include <numkit/value/error.hpp>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/core/engine.hpp>

#include "engine/callback_builtin.hpp"
#include <numkit/core/types.hpp>
#include "vm/vm.hpp"


#include "lang/handlefn_helpers.hpp"

namespace numkit::lang {

using ::numkit::horzcat;
using ::numkit::vertcat;

namespace hf = ::numkit::lang::detail::handlefn;

[[nodiscard]] Value cell(keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value cell(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr);
[[nodiscard]] Value cell(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr = nullptr);
[[nodiscard]] Value cellfun(FnHandle fn, const Value &c, bool uniformOutput, keel::Allocator *mr = nullptr);
[[nodiscard]] Value num2cell(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value cell2mat(const Value &c, keel::Allocator *mr = nullptr);
[[nodiscard]] Value iscellstr(const Value &c, keel::Allocator *mr = nullptr);
[[nodiscard]] Value cellstr(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value mat2cell(const Value &x, const Value &rowSizes,
                             const Value &colSizes = Value::Empty, keel::Allocator *mr = nullptr);

// ════════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════════

Value cell(keel::usize n, keel::Allocator *)
{
    return Value::cell(n, n);
}

Value cell(keel::usize rows, keel::usize cols, keel::Allocator *)
{
    return Value::cell(rows, cols);
}

Value cell(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *)
{
    if (pages > 0)
        return Value::cell3D(rows, cols, pages);
    return Value::cell(rows, cols);
}

static Value allocMatrixShape(const Dims &d, ValueType t, keel::Allocator *mr)
{
    if (d.ndim() <= 2)
        return Value::matrix(d.rows(), d.cols(), t, mr);
    keel::usize buf[Dims::kMaxRank];
    const keel::i32 nd = d.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        buf[i] = d.dim(i);
    return Value::matrixND(buf, nd, t, mr);
}

static Value allocCellShape(const Dims &d, keel::Allocator *mr)
{
    if (d.ndim() <= 2)
        return Value::cell(d.rows(), d.cols(), mr);
    keel::usize buf[Dims::kMaxRank];
    const keel::i32 nd = d.ndim();
    for (keel::i32 i = 0; i < nd; ++i)
        buf[i] = d.dim(i);
    return Value::cellND(buf, nd, mr);
}

Value cellfun(FnHandle fn, const Value &c, bool uniformOutput,
              keel::Allocator *mr)
{
    if (!c.isCell())
        throw Error("cellfun: second argument must be a cell array",
                     0, 0, "cellfun", "", "numkit:cellfun:notCell");

    const keel::usize n = c.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> results(scratch.allocator());
    results.reserve(n);
    for (keel::usize i = 0; i < n; ++i) {
        Value arg = c.cellAt(i);
        Value out;
        keel::ArrayRef<Value> ar(&arg, 1);
        keel::MutArrayRef<Value> ou(&out, 1);
        fn(ar, ou, mr);
        results.push_back(keel::move(out));
    }

    if (uniformOutput) {
        // Pack as DOUBLE / LOGICAL based on first result's type.
        const ValueType outT = (n > 0 && results[0].isLogical())
                           ? ValueType::LOGICAL : ValueType::DOUBLE;
        auto out = allocMatrixShape(c.dims(), outT, mr);
        for (keel::usize i = 0; i < n; ++i) {
            const Value &v = results[i];
            if (!v.isScalar())
                throw Error("cellfun: fn returned a non-scalar; pass 'UniformOutput', false",
                             0, 0, "cellfun", "", "numkit:cellfun:notScalar");
            if (outT == ValueType::LOGICAL)
                out.logicalDataMut()[i] = v.toBool() ? 1 : 0;
            else
                out.doubleDataMut()[i]  = v.toScalar();
        }
        return out;
    }

    // Cell output, same shape as C.
    Value out = allocCellShape(c.dims(), mr);
    for (keel::usize i = 0; i < n; ++i)
        out.cellAt(i) = keel::move(results[i]);
    return out;
}

// ════════════════════════════════════════════════════════════════════════
// Pack 15: num2cell / cell2mat / iscellstr / cellstr
// ════════════════════════════════════════════════════════════════════════

Value num2cell(const Value &x, keel::Allocator *mr)
{
    const auto &d = x.dims();
    keel::usize shape[Dims::kMaxRank];
    for (keel::i32 k = 0; k < d.ndim(); ++k)
        shape[k] = keel::as<keel::usize>(d.dim(k));
    auto c = Value::cellND(shape, d.ndim(), mr);
    const keel::usize n = x.numel();
    if (x.type() == ValueType::COMPLEX_SINGLE) {
        for (keel::usize i = 0; i < n; ++i)
            c.cellAt(i) = Value::complexSingleScalar(x.complexSingleData()[i], mr);
    } else if (x.isComplex()) {
        for (keel::usize i = 0; i < n; ++i)
            c.cellAt(i) = Value::complexScalar(x.complexData()[i], mr);
    } else {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto dv = x.viewDouble(scratch);
        for (keel::usize i = 0; i < n; ++i)
            c.cellAt(i) = Value::scalar(dv[i], mr);
    }
    return c;
}

static Value num2cellDim(const Value &x, keel::ArrayRef<keel::i32> dims,
                         keel::Allocator *mr)
{
    const keel::i32 nd = x.dims().ndim();
    const keel::usize und = keel::as<keel::usize>(nd);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::u8> collapse(und, keel::as<keel::u8>(0), scratch.allocator());
    bool anyCollapsed = false;
    for (keel::i32 d : dims) {
        if (d < 1)
            throw Error("num2cell: dimension argument must be a positive integer",
                         0, 0, "num2cell", "", "numkit:num2cell:badDim");
        if (d <= nd) {
            collapse[keel::as<keel::usize>(d - 1)] = 1;
            anyCollapsed = true;
        }
    }
    if (!anyCollapsed) return num2cell(x, mr);

    keel::Array<keel::usize> inShape(und, scratch.allocator());
    keel::Array<keel::usize> cellShape(und, scratch.allocator());
    keel::Array<keel::usize> elemShape(und, scratch.allocator());
    keel::Array<keel::usize> inStrides(und, keel::as<keel::usize>(1), scratch.allocator());
    keel::Array<keel::usize> cellStrides(und, keel::as<keel::usize>(1), scratch.allocator());
    keel::Array<keel::usize> elemStrides(und, keel::as<keel::usize>(1), scratch.allocator());

    keel::usize inTotal = 1, cellTotal = 1, elemTotal = 1;
    for (keel::i32 k = 0; k < nd; ++k) {
        const keel::usize uk = keel::as<keel::usize>(k);
        const keel::usize sk = keel::as<keel::usize>(x.dims().dim(k));
        inShape[uk] = sk;
        inStrides[uk] = inTotal;
        inTotal *= sk;
        if (collapse[uk]) {
            cellShape[uk] = 1;
            elemShape[uk] = sk;
        } else {
            cellShape[uk] = sk;
            elemShape[uk] = 1;
        }
        cellStrides[uk] = cellTotal;
        cellTotal *= cellShape[uk];
        elemStrides[uk] = elemTotal;
        elemTotal *= elemShape[uk];
    }

    keel::i32 cellNd = nd;
    while (cellNd > 2 && cellShape[keel::as<keel::usize>(cellNd - 1)] == 1) --cellNd;
    keel::i32 elemNd = nd;
    while (elemNd > 2 && elemShape[keel::as<keel::usize>(elemNd - 1)] == 1) --elemNd;

    auto out = Value::cellND(cellShape.data(), cellNd, mr);
    const bool cplxSingle = (x.type() == ValueType::COMPLEX_SINGLE);
    const bool cplx = x.isComplex();
    const ValueType elemType = cplxSingle ? ValueType::COMPLEX_SINGLE
                             : (cplx ? ValueType::COMPLEX : ValueType::DOUBLE);
    for (keel::usize ci = 0; ci < cellTotal; ++ci)
        out.cellAt(ci) = Value::matrixND(elemShape.data(), elemNd, elemType, mr);

    const auto xv = cplx ? keel::ArrayRef<keel::f64>{} : x.viewDouble(scratch);
    for (keel::usize lin = 0; lin < inTotal; ++lin) {
        keel::usize rem = lin;
        keel::usize ci = 0, ei = 0;
        for (keel::i32 k = 0; k < nd; ++k) {
            const keel::usize uk = keel::as<keel::usize>(k);
            const keel::usize ik = rem % inShape[uk];
            rem /= inShape[uk];
            if (collapse[uk])
                ei += ik * elemStrides[uk];
            else
                ci += ik * cellStrides[uk];
        }
        Value &cellVal = out.cellAt(ci);
        if (cplxSingle)
            cellVal.complexSingleDataMut()[ei] = x.complexSingleData()[lin];
        else if (cplx)
            cellVal.complexDataMut()[ei] = x.complexData()[lin];
        else
            cellVal.doubleDataMut()[ei] = xv[lin];
    }
    return out;
}

Value cell2mat(const Value &c, keel::Allocator *mr)
{
    if (!c.isCell())
        throw Error("cell2mat: input must be a cell array",
                     0, 0, "cell2mat", "", "numkit:cell2mat:notCell");
    if (c.numel() == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    // Fast path: every entry is a DOUBLE scalar → cell shape becomes
    // matrix/tensor shape.
    bool allDoubleScalar = true;
    for (keel::usize i = 0; i < c.numel(); ++i) {
        const auto &e = c.cellAt(i);
        if (!e.isScalar() || e.type() != ValueType::DOUBLE) {
            allDoubleScalar = false;
            break;
        }
    }
    if (allDoubleScalar) {
        const auto &cd = c.dims();
        keel::usize shape[Dims::kMaxRank];
        for (keel::i32 k = 0; k < cd.ndim(); ++k)
            shape[k] = keel::as<keel::usize>(cd.dim(k));
        auto m = Value::matrixND(shape, cd.ndim(), ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < c.numel(); ++i)
            m.doubleDataMut()[i] = c.cellAt(i).toScalar();
        return m;
    }

    // General N-D case: reduce dimension by dimension from d = ndim down to 1
    // using cat(d, ...).
    const auto &cd = c.dims();
    if (cd.ndim() > 2) {
        const keel::i32 nd = cd.ndim();
        keel::usize curShape[Dims::kMaxRank];
        keel::usize total = 1;
        for (keel::i32 k = 0; k < nd; ++k) {
            curShape[k] = keel::as<keel::usize>(cd.dim(k));
            total *= curShape[k];
        }
        keel::Array<Value> cur(total);
        for (keel::usize i = 0; i < total; ++i) cur[i] = c.cellAt(i);
        for (keel::i32 d = nd; d >= 1; --d) {
            const keel::usize dimLen = curShape[d - 1];
            const keel::usize nextTotal = cur.size() / dimLen;
            keel::Array<Value> next(nextTotal);
            keel::Array<Value> slice(dimLen);
            for (keel::usize base = 0; base < nextTotal; ++base) {
                for (keel::usize k = 0; k < dimLen; ++k)
                    slice[k] = cur[base + k * nextTotal];
                next[base] = ::numkit::cat(d, keel::ArrayRef<Value>(slice.data(), dimLen), mr);
            }
            cur = keel::move(next);
        }
        return cur.empty() ? Value::matrix(0, 0, ValueType::DOUBLE, mr) : cur[0];
    }
    const keel::usize R = cd.rows(), C = cd.cols();
    if (R == 1) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<Value> row(C, scratch.allocator());
        for (keel::usize j = 0; j < C; ++j) row[j] = c.cellAt(j);
        return horzcat(keel::ArrayRef<Value>(row.data(), C), mr);
    }
    if (C == 1) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<Value> col(R, scratch.allocator());
        for (keel::usize i = 0; i < R; ++i) col[i] = c.cellAt(i);
        return vertcat(keel::ArrayRef<Value>(col.data(), R), mr);
    }
    // Full 2-D: horzcat each row, then vertcat results.
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> rowBlocks(R, scratch.allocator());
    for (keel::usize i = 0; i < R; ++i) {
        keel::Array<Value> rowCells(C, scratch.allocator());
        for (keel::usize j = 0; j < C; ++j)
            rowCells[j] = c.cellAt(j * R + i);  // column-major linear index
        rowBlocks[i] = horzcat(keel::ArrayRef<Value>(rowCells.data(), C), mr);
    }
    return vertcat(keel::ArrayRef<Value>(rowBlocks.data(), R), mr);
}

Value iscellstr(const Value &c, keel::Allocator *mr)
{
    if (!c.isCell()) return Value::logicalScalar(false, mr);
    for (keel::usize i = 0; i < c.numel(); ++i) {
        const auto &e = c.cellAt(i);
        // Each cell entry must be a char row (or empty char []).
        if (!(e.isChar() || (e.isEmpty() && e.type() == ValueType::CHAR)))
            return Value::logicalScalar(false, mr);
    }
    return Value::logicalScalar(true, mr);
}

Value cellstr(const Value &x, keel::Allocator *mr)
{
    // char row → 1×1 cell of that char row.
    // M-by-N char matrix → M-by-1 cell, each element a deblank'd row.
    // string scalar/array → numel × 1 cell of char rows.
    // cell-of-strings → unchanged.
    if (x.isCell()) {
        // Validate it's already a cellstr; otherwise copy regardless
        // (reference cellstr just rebuilds char from any input).
        return x;
    }
    if (x.isChar()) {
        const keel::usize nr = x.dims().rows();
        const keel::usize nc = x.dims().cols();
        if (nr <= 1) {
            auto c = Value::cell(1, 1, mr);
            c.cellAt(0) = x;
            return c;
        }
        // Multi-row char matrix: split per row and deblank trailing
        // spaces. Char data is column-major, so element (r, c) lives at
        // index r + c * nr. See BUGS.md #17.
        const char *src = x.charData();
        auto out = Value::cell(nr, 1, mr);
        keel::String row;
        row.reserve(nc);
        for (keel::usize r = 0; r < nr; ++r) {
            row.clear();
            for (keel::usize c = 0; c < nc; ++c)
                row.push_back(src[r + c * nr]);
            // deblank: strip trailing spaces (but not other whitespace,
            // matching reference deblank).
            while (!row.empty() && row.back() == ' ')
                row.pop_back();
            out.cellAt(r) = Value::fromString(row, mr);
        }
        return out;
    }
    if (x.isString()) {
        const keel::usize n = x.numel();
        auto c = Value::cell(n, 1, mr);
        for (keel::usize i = 0; i < n; ++i)
            c.cellAt(i) = Value::fromString(x.stringElem(i), mr);
        return c;
    }
    throw Error("cellstr: input must be a string array or char array",
                 0, 0, "cellstr", "", "numkit:cellstr:type");
}

Value mat2cell(const Value &x, const Value &rowSizesV, const Value &colSizesV, keel::Allocator *mr)
{
    if (x.dims().ndim() > 2)
        throw Error("mat2cell: only 2-D inputs are supported",
                     0, 0, "mat2cell", "", "numkit:mat2cell:rank");
    if (x.type() != ValueType::DOUBLE)
        throw Error("mat2cell: only DOUBLE inputs are supported",
                     0, 0, "mat2cell", "", "numkit:mat2cell:type");

    const keel::usize R = x.dims().rows(), C = x.dims().cols();
    const keel::usize nRow = rowSizesV.numel();
    const keel::usize nCol = colSizesV.numel();

    // Vector form: mat2cell(v, sizes). Treat sizes as row-direction
    // when v is a column, column-direction when v is a row.
    const bool vectorForm = colSizesV.isEmpty();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rowS = keel::Array<keel::usize>(scratch.allocator());
    auto colS = keel::Array<keel::usize>(scratch.allocator());

    const auto rowSizesD = rowSizesV.viewDouble(scratch);
    if (vectorForm) {
        if (R == 1) {
            rowS.push_back(R);
            colS.reserve(nRow);
            for (keel::usize i = 0; i < nRow; ++i)
                colS.push_back(keel::as<keel::usize>(rowSizesD[i]));
        } else {
            rowS.reserve(nRow);
            for (keel::usize i = 0; i < nRow; ++i)
                rowS.push_back(keel::as<keel::usize>(rowSizesD[i]));
            colS.push_back(C);
        }
    } else {
        const auto colSizesD = colSizesV.viewDouble(scratch);
        rowS.reserve(nRow);
        for (keel::usize i = 0; i < nRow; ++i)
            rowS.push_back(keel::as<keel::usize>(rowSizesD[i]));
        colS.reserve(nCol);
        for (keel::usize j = 0; j < nCol; ++j)
            colS.push_back(keel::as<keel::usize>(colSizesD[j]));
    }

    keel::usize rsum = 0, csum = 0;
    for (keel::usize s : rowS) rsum += s;
    for (keel::usize s : colS) csum += s;
    if (rsum != R)
        throw Error("mat2cell: row sizes must sum to size(A,1)",
                     0, 0, "mat2cell", "", "numkit:mat2cell:rowSum");
    if (csum != C)
        throw Error("mat2cell: column sizes must sum to size(A,2)",
                     0, 0, "mat2cell", "", "numkit:mat2cell:colSum");

    auto c = Value::cell(rowS.size(), colS.size(), mr);
    const keel::f64 *src = x.doubleData();
    keel::usize rowOff = 0;
    for (keel::usize i = 0; i < rowS.size(); ++i) {
        keel::usize colOff = 0;
        for (keel::usize j = 0; j < colS.size(); ++j) {
            const keel::usize br = rowS[i], bc = colS[j];
            auto block = Value::matrix(br, bc, ValueType::DOUBLE, mr);
            keel::f64 *dst = block.doubleDataMut();
            for (keel::usize cc = 0; cc < bc; ++cc)
                for (keel::usize rr = 0; rr < br; ++rr)
                    dst[cc * br + rr] = src[(colOff + cc) * R + (rowOff + rr)];
            c.cellAt(j * rowS.size() + i) = keel::move(block);
            colOff += bc;
        }
        rowOff += rowS[i];
    }
    return c;
}

// ════════════════════════════════════════════════════════════════════════
// Adapters
// ════════════════════════════════════════════════════════════════════════

namespace detail {

// ── State-machine cellfun (vm_callbacks_plan.md) ─────────────────────────────
// Drives cellfun(@userfunc, c [, 'UniformOutput', tf]) one element at a time via
// the shared LoopContinuation, running each callback as a pausable VM frame
// instead of the synchronous callReentrant path. Only the user-code-handle
// single-cell form is taken here; everything else (builtin handle, multi-output,
// bad options) falls back to the synchronous rt_cellfun via tryStart → nullptr.
struct CellfunCallbackBuiltin : CallbackBuiltin
{
    keel::Arc<VmContinuation> tryStart(keel::ArrayRef<Value> args, keel::usize nargout,
                                       Value *dest, Engine &eng) override
    {
        if (args.size() < 2 || nargout > 1)
            return nullptr; // nargin / multi-output → synchronous path
        if (!eng.isUserCodeHandle(args[0]))
            return nullptr; // builtin handle → fast synchronous path
        if (!args[1].isCell())
            return nullptr; // synchronous path reports notCell
        // Multi-cell form (cellfun(fn, C1, C2, ...)) → synchronous path, which
        // zips the leading cell arrays; the pausable state machine only drives
        // the single-cell user-handle case.
        if (args.size() > 2 && args[2].isCell())
            return nullptr;
        // Parse 'UniformOutput' exactly as the synchronous path (throws on
        // unsupported options — same error the user would otherwise get).
        const bool uniform = hf::parseUniformOutputFlag(args, 2, "cellfun");
        auto *mr = eng.allocator();
        Value cellArg = args[1];
        Dims outDims = cellArg.dims();
        auto cont = keel::make_arc<LoopContinuation>();
        cont->handle = args[0];
        cont->n = cellArg.numel();
        cont->dest = dest;
        cont->makeArgs = [cellArg](keel::usize i) -> keel::Array<Value> {
            keel::Array<Value> callArgs;
            callArgs.push_back(cellArg.cellAt(i));
            return callArgs;
        };
        // Mirror the synchronous cellfun() helper's output construction.
        cont->pack = [uniform, outDims, mr](keel::Array<Value> &results) -> Value {
            const keel::usize n = results.size();
            if (uniform) {
                const ValueType outT = (n > 0 && results[0].isLogical()) ? ValueType::LOGICAL
                                                                         : ValueType::DOUBLE;
                Value out = allocMatrixShape(outDims, outT, mr);
                for (keel::usize k = 0; k < n; ++k) {
                    const Value &v = results[k];
                    if (!v.isScalar())
                        throw Error("cellfun: fn returned a non-scalar; pass 'UniformOutput', "
                                    "false",
                                    0, 0, "cellfun", "", "numkit:cellfun:notScalar");
                    if (outT == ValueType::LOGICAL)
                        out.logicalDataMut()[k] = v.toBool() ? 1 : 0;
                    else
                        out.doubleDataMut()[k] = v.toScalar();
                }
                return out;
            }
            Value out = allocCellShape(outDims, mr);
            for (keel::usize k = 0; k < n; ++k)
                out.cellAt(k) = results[k];
            return out;
        };
        cont->results.reserve(cont->n);
        return cont;
    }
};

// Multi-cell cellfun: zip the leading cell arrays and apply `apply` per element
// (apply receives {C1{i}, C2{i}, ...}). Packs a uniform (scalar) result or a
// cell, with the shape of the first cell. Mirrors the single-cell cellfun().
template <typename Apply>
static Value cellfunN(keel::ArrayRef<Value> cells, bool uniformOutput, Apply apply,
                      keel::Allocator *mr)
{
    const keel::usize nc = cells.size();
    const Value &C0 = cells[0];
    const keel::usize n  = C0.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> results(scratch.allocator());
    results.reserve(n);
    keel::Array<Value> argbuf(nc, scratch.allocator());
    for (keel::usize i = 0; i < n; ++i) {
        for (keel::usize k = 0; k < nc; ++k) argbuf[k] = cells[k].cellAt(i);
        Value out;
        keel::ArrayRef<Value> ar(argbuf.data(), nc);
        keel::MutArrayRef<Value> ou(&out, 1);
        apply(ar, ou, mr);
        results.push_back(keel::move(out));
    }
    const auto &d = C0.dims();
    if (uniformOutput) {
        const ValueType outT = (n > 0 && results[0].isLogical())
                               ? ValueType::LOGICAL : ValueType::DOUBLE;
        Value out = allocMatrixShape(d, outT, mr);
        for (keel::usize i = 0; i < n; ++i) {
            const Value &v = results[i];
            if (!v.isScalar())
                throw Error("cellfun: fn returned a non-scalar; pass 'UniformOutput', false",
                             0, 0, "cellfun", "", "numkit:cellfun:notScalar");
            if (outT == ValueType::LOGICAL) out.logicalDataMut()[i] = v.toBool() ? 1 : 0;
            else                            out.doubleDataMut()[i]  = v.toScalar();
        }
        return out;
    }
    Value out = allocCellShape(d, mr);
    for (keel::usize i = 0; i < n; ++i) out.cellAt(i) = keel::move(results[i]);
    return out;
}

// Legacy string-function-name forms — cellfun('name', C[, extra]):
//   isempty | islogical | isreal  → logical per cell
//   length | ndims | prodofsize   → double per cell
//   size, C, k                    → size(C{i}, k)
//   isclass, C, 'classname'       → isa(C{i}, classname)
static Value cellfunStringForm(keel::ArrayRef<Value> args, keel::Allocator *mr,
                               const Engine *engine)
{
    const keel::String name = args[0].toString();
    if (args.size() < 2 || !args[1].isCell())
        throw Error(keel::format("cellfun: the '{}' form requires a cell array", name),
                     0, 0, "cellfun", "", "numkit:cellfun:notCell");
    const Value &C = args[1];
    const keel::usize n = C.numel();

    keel::i32 sizeDim = 0;
    keel::String clsName;
    const bool isSize       = name.equals_ignore_ascii_case("size");
    const bool isIsclass    = name.equals_ignore_ascii_case("isclass");
    const bool isIsempty    = name.equals_ignore_ascii_case("isempty");
    const bool isIsreal     = name.equals_ignore_ascii_case("isreal");
    const bool isIslogical  = name.equals_ignore_ascii_case("islogical");
    const bool isLength     = name.equals_ignore_ascii_case("length");
    const bool isNdims      = name.equals_ignore_ascii_case("ndims");
    const bool isProdofsize = name.equals_ignore_ascii_case("prodofsize");
    const bool wantLogical  = (isIsempty || isIsreal || isIslogical || isIsclass);

    if (isSize) {
        if (args.size() < 3)
            throw Error("cellfun: the 'size' form needs a dimension: cellfun('size', C, k)",
                         0, 0, "cellfun", "", "numkit:cellfun:badName");
        sizeDim = keel::as<keel::i32>(args[2].toScalar());
        if (sizeDim < 1)
            throw Error("cellfun: 'size' dimension must be a positive integer",
                         0, 0, "cellfun", "", "numkit:cellfun:badName");
    } else if (isIsclass) {
        if (args.size() < 3 || !args[2].isText())
            throw Error("cellfun: the 'isclass' form needs a class name: cellfun('isclass', C, 'cls')",
                         0, 0, "cellfun", "", "numkit:cellfun:badName");
        clsName = args[2].toString();
    } else if (!(isIsempty || isLength || isNdims || isProdofsize || isIsreal || isIslogical)) {
        throw Error(keel::format("cellfun: '{}' is not a recognised function name; "
                    "pass a function handle (e.g. @{}) instead", name, name),
                     0, 0, "cellfun", "", "numkit:cellfun:badName");
    }

    const auto &d = C.dims();
    const ValueType outT = wantLogical ? ValueType::LOGICAL : ValueType::DOUBLE;
    Value out = allocMatrixShape(d, outT, mr);
    for (keel::usize i = 0; i < n; ++i) {
        if (engine && (i & 1023u) == 0u)
            engine->checkCancelled();
        const Value e = C.cellAt(i);
        keel::f64 val = 0.0;
        if (isIsempty)          val = (e.isEmpty() || e.numel() == 0) ? 1.0 : 0.0;
        else if (isIslogical)   val = e.isLogical() ? 1.0 : 0.0;
        else if (isIsreal)      val = e.isComplex() ? 0.0 : 1.0;
        else if (isNdims)       val = keel::as<keel::f64>(e.dims().ndim());
        else if (isProdofsize)  val = keel::as<keel::f64>(e.numel());
        else if (isLength) {
            if (e.numel() == 0) val = 0.0;
            else {
                keel::usize mx = 0; const auto &ed = e.dims();
                for (keel::i32 k = 0; k < ed.ndim(); ++k)
                    if (ed.dim(k) > mx) mx = ed.dim(k);
                val = keel::as<keel::f64>(mx);
            }
        }
        else if (isSize)        val = keel::as<keel::f64>(e.dims().dim(sizeDim - 1));
        else if (isIsclass)     val = (clsName == hf::classNameOf(e)) ? 1.0 : 0.0;
        if (wantLogical) out.logicalDataMut()[i] = (val != 0.0) ? 1 : 0;
        else             out.doubleDataMut()[i]  = val;
    }
    return out;
}

void rt_cellfun(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw Error("cellfun: requires at least 2 arguments (fn, C)",
                     0, 0, "cellfun", "", "numkit:cellfun:nargin");
    auto *mr = ctx.engine->allocator();

    // Legacy string-function-name form: cellfun('isempty', C), cellfun('size', C, k), …
    if (args[0].isText()) {
        outs[0] = cellfunStringForm(args, mr, coreEnginePtr(ctx));
        return;
    }

    // Collect the leading cell arrays (multi-cell zip); name/value options follow.
    keel::usize nCells = 0;
    while (1 + nCells < args.size() && args[1 + nCells].isCell()) ++nCells;
    if (nCells == 0)
        throw Error("cellfun: second argument must be a cell array",
                     0, 0, "cellfun", "", "numkit:cellfun:notCell");
    const bool uniform = hf::parseUniformOutputFlag(args, 1 + nCells, "cellfun");

    if (nCells == 1) {
        // Single cell — built-in fast-path or engine handle (unchanged behaviour).
        hf::BuiltinFn f = hf::BuiltinFn::Numel;
        const bool isBuiltin = hf::tryParseBuiltinHandle(args[0], f, "cellfun");
        if (uniform && isBuiltin && hf::builtinReturnsString(f))
            throw Error("cellfun: @class output must use UniformOutput=false",
                         0, 0, "cellfun", "", "numkit:cellfun:nonUniform");
        if (isBuiltin) {
            auto cb = [f](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                          keel::Allocator *mr_) {
                ou[0] = hf::applyBuiltin(mr_, f, ar[0], "cellfun");
            };
            outs[0] = cellfun(cb, args[1], uniform, mr);
        } else {
            const auto &handle = args[0];
            auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                                       keel::Allocator * /*mr*/) {
                auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
                for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
                    ou[i] = keel::move(r[i]);
            };
            outs[0] = cellfun(cb, args[1], uniform, mr);
        }
        return;
    }

    // Multiple cells: all must be the same size; apply fn(C1{i}, …, Cn{i})
    // through the engine handle (covers @(a,b)… and multi-arg builtins like
    // @plus; the unary built-in fast-path doesn't fit a multi-cell call).
    const keel::usize n0 = args[1].numel();
    for (keel::usize k = 1; k < nCells; ++k)
        if (args[1 + k].numel() != n0)
            throw Error("cellfun: all of the input cell arrays must be the same size",
                         0, 0, "cellfun", "", "numkit:cellfun:size");
    const auto &handle = args[0];
    auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                               keel::Allocator * /*mr*/) {
        auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
        for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
            ou[i] = keel::move(r[i]);
    };
    outs[0] = cellfunN(keel::ArrayRef<Value>(&args[1], nCells), uniform, cb, mr);
}

void rt_cell(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::Allocator *mr = ctx.engine->allocator();
    if (args.empty())
        throw Error("cell: requires 1 argument", 0, 0, "cell", "", "numkit:cell:nargin");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    // Single vector arg: cell([m n p ...]).
    if (args.size() == 1 && !args[0].isScalar() && args[0].numel() >= 2) {
        const keel::usize n = args[0].numel();
        const auto dv = args[0].viewDouble(scratch);
        auto dims = keel::Array<keel::usize>(n, scratch.allocator());
        for (keel::usize i = 0; i < n; ++i)
            dims[i] = keel::as<keel::usize>(dv[i]);
        outs[0] = Value::cellND(dims.data(), keel::as<keel::i32>(n), mr);
        return;
    }
    keel::usize r = keel::as<keel::usize>(args[0].toScalar());
    if (args.size() == 1) {
        outs[0] = Value::cell(r, r, mr);
        return;
    }
    if (args.size() == 2) {
        keel::usize c = keel::as<keel::usize>(args[1].toScalar());
        outs[0] = Value::cell(r, c, mr);
        return;
    }
    if (args.size() == 3) {
        keel::usize c = keel::as<keel::usize>(args[1].toScalar());
        keel::usize p = keel::as<keel::usize>(args[2].toScalar());
        outs[0] = (p > 0) ? Value::cell3D(r, c, p, mr) : Value::cell(r, c, mr);
        return;
    }
    // 4+ scalar args: cell(m, n, p, q, ...).
    auto dims = keel::Array<keel::usize>(args.size(), scratch.allocator());
    for (keel::usize i = 0; i < args.size(); ++i)
        dims[i] = keel::as<keel::usize>(args[i].toScalar());
    outs[0] = Value::cellND(dims.data(), keel::as<keel::i32>(args.size()), mr);
}

void rt_num2cell(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw Error("num2cell requires 1 argument",
                     0, 0, "num2cell", "", "numkit:num2cell:nargin");
    auto *mr = ctx.engine->allocator();
    // num2cell(A, dims): the trailing arg(s) list the dimension(s) to
    // collapse into each cell.
    if (args.size() >= 2 && !args[1].isEmpty()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::i32> dims(scratch.allocator());
        for (keel::usize i = 1; i < args.size(); ++i) {
            const Value &dv = args[i];
            const auto dvals = dv.viewDouble(scratch);
            for (keel::usize k = 0; k < dv.numel(); ++k)
                dims.push_back(keel::as<keel::i32>(dvals[k]));
        }
        outs[0] = num2cellDim(args[0], dims, mr);
        return;
    }
    outs[0] = num2cell(args[0], mr);
}

void rt_cell2mat(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw Error("cell2mat requires 1 argument",
                     0, 0, "cell2mat", "", "numkit:cell2mat:nargin");
    outs[0] = cell2mat(args[0], ctx.engine->allocator());
}

void rt_iscellstr(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw Error("iscellstr requires 1 argument",
                     0, 0, "iscellstr", "", "numkit:iscellstr:nargin");
    outs[0] = iscellstr(args[0], ctx.engine->allocator());
}

void rt_cellstr(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw Error("cellstr requires 1 argument",
                     0, 0, "cellstr", "", "numkit:cellstr:nargin");
    outs[0] = cellstr(args[0], ctx.engine->allocator());
}

void rt_mat2cell(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw Error("mat2cell: requires (A, R[, C])",
                     0, 0, "mat2cell", "", "numkit:mat2cell:nargin");
    auto *mr = ctx.engine->allocator();
    const Value &rArg = args[1];
    if (args.size() == 2) {
        outs[0] = mat2cell(args[0], rArg, Value::Empty, mr);
    } else {
        outs[0] = mat2cell(args[0], rArg, args[2], mr);
    }
}

static Value packArrayfunUniform(const keel::Array<Value> &results, const Dims &outDims, keel::Allocator *mr)
{
    const keel::usize n = results.size();
    if (n == 0)
        return allocMatrixShape(outDims, ValueType::DOUBLE, mr);
    if (results[0].isObject())
        return Value::objectConcatN(results.data(), n, outDims, mr);
    if (results[0].isLogical()) {
        Value out = allocMatrixShape(outDims, ValueType::LOGICAL, mr);
        for (keel::usize k = 0; k < n; ++k)
            out.logicalDataMut()[k] = results[k].toBool() ? 1 : 0;
        return out;
    }
    if (results[0].isString()) {
        keel::usize shape[Dims::kMaxRank];
        for (keel::i32 d = 0; d < outDims.ndim(); ++d)
            shape[d] = keel::as<keel::usize>(outDims.dim(d));
        Value out = Value::stringArrayND(shape, outDims.ndim(), mr);
        for (keel::usize k = 0; k < n; ++k)
            out.stringElemSet(k, results[k].toString(mr));
        return out;
    }
    bool anyComplex = false;
    bool allSingleOrCxSingle = true;
    for (keel::usize k = 0; k < n; ++k) {
        if (results[k].isComplex()) {
            anyComplex = true;
            if (results[k].type() != ValueType::COMPLEX_SINGLE)
                allSingleOrCxSingle = false;
        } else if (results[k].type() != ValueType::SINGLE) {
            allSingleOrCxSingle = false;
        }
    }
    if (anyComplex) {
        if (allSingleOrCxSingle) {
            Value out = allocMatrixShape(outDims, ValueType::COMPLEX_SINGLE, mr);
            keel::c32 *od = out.complexSingleDataMut();
            for (keel::usize k = 0; k < n; ++k) {
                if (results[k].type() == ValueType::COMPLEX_SINGLE)
                    od[k] = results[k].complexSingleData()[0];
                else
                    od[k] = keel::c32(results[k].singleData()[0], 0.0f);
            }
            return out;
        }
        Value out = allocMatrixShape(outDims, ValueType::COMPLEX, mr);
        keel::c64 *od = out.complexDataMut();
        for (keel::usize k = 0; k < n; ++k) {
            if (results[k].isComplex())
                od[k] = results[k].toComplex();
            else
                od[k] = keel::c64(results[k].toScalar(), 0.0);
        }
        return out;
    }
    Value out = allocMatrixShape(outDims, ValueType::DOUBLE, mr);
    for (keel::usize k = 0; k < n; ++k)
        out.doubleDataMut()[k] = results[k].toScalar();
    return out;
}

struct ArrayfunCallbackBuiltin : CallbackBuiltin
{
    keel::Arc<VmContinuation> tryStart(keel::ArrayRef<Value> args, keel::usize nargout,
                                       Value *dest, Engine &eng) override
    {
        if (args.size() < 2 || nargout > 1)
            return nullptr;
        if (!eng.isUserCodeHandle(args[0]))
            return nullptr; // builtin handle -> fast synchronous path
        bool uniform = true;
        auto inputs = keel::make_arc<keel::Array<Value>>();
        for (keel::usize k = 1; k < args.size(); ++k) {
            if (args[k].isChar() && k + 1 < args.size()) {
                keel::String key = args[k].toString();
                if (key.equals_ignore_ascii_case("uniformoutput")) {
                    uniform = args[k + 1].toScalar() != 0.0;
                    ++k;
                    continue;
                }
                if (key.equals_ignore_ascii_case("errorhandler")) {
                    ++k;
                    continue;
                }
            }
            inputs->push_back(args[k]);
        }
        if (inputs->empty())
            return nullptr;
        const keel::usize n = (*inputs)[0].numel();
        for (const auto &p : *inputs)
            if (p.numel() != n)
                return nullptr; // size mismatch -> sync path throws the error
        auto *mr = eng.allocator();
        Dims outDims = (*inputs)[0].dims();
        auto dblInputs = keel::make_arc<keel::Array<Value>>();
        dblInputs->reserve(inputs->size());
        for (const auto &in : *inputs) {
            if (in.type() == ValueType::DOUBLE) {
                dblInputs->push_back(in);
            } else {
                Value dv = Value::matrix(1, n, ValueType::DOUBLE, mr);
                in.copyAsDouble(dv.doubleDataMut());
                dblInputs->push_back(keel::move(dv));
            }
        }
        auto cont = keel::make_arc<LoopContinuation>();
        cont->handle = args[0];
        cont->n = n;
        cont->dest = dest;
        cont->makeArgs = [dblInputs, mr](keel::usize i) -> keel::Array<Value> {
            keel::Array<Value> callArgs(dblInputs->size());
            for (keel::usize k = 0; k < dblInputs->size(); ++k)
                callArgs[k] = Value::scalar((*dblInputs)[k].doubleData()[i], mr);
            return callArgs;
        };
        cont->pack = [uniform, outDims, mr](keel::Array<Value> &results) -> Value {
            if (uniform)
                return packArrayfunUniform(results, outDims, mr);
            Value out = allocCellShape(outDims, mr);
            for (keel::usize k = 0; k < results.size(); ++k)
                out.cellAt(k) = results[k];
            return out;
        };
        cont->results.reserve(n);
        return cont;
    }
};

void rt_deal(keel::ArrayRef<Value> args, keel::usize nargout,
              keel::MutArrayRef<Value> outs, CallContext &)
{
    if (args.empty())
        throw numkit::Error("deal requires at least 1 argument");
    if (args.size() == 1) {
        for (keel::usize i = 0; i < nargout && i < outs.size(); ++i)
            outs[i] = args[0];
        return;
    }
    const keel::usize n = keel::min(nargout, args.size());
    for (keel::usize i = 0; i < n && i < outs.size(); ++i)
        outs[i] = args[i];
}

void rt_celldisp(keel::ArrayRef<Value> args, keel::usize,
                  keel::MutArrayRef<Value>, CallContext &ctx)
{
    if (args.empty())
        throw numkit::Error("celldisp requires 1 argument");
    const Value &c = args[0];
    if (!c.isCell())
        throw numkit::Error("celldisp: input must be a cell");
    const keel::String name = (args.size() >= 2)
                                  ? args[1].toString()
                                  : keel::String::from("ans");
    for (keel::usize i = 0; i < c.numel(); ++i) {
        coreEngine(ctx).outputText(keel::format("{}{{{}}} =\n", name, i + 1));
        keel::String disp = c.cellAt(i).formatDisplay("");
        disp.push_back('\n');
        coreEngine(ctx).outputText(disp);
    }
}

void rt_arrayfun(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw numkit::Error("arrayfun requires at least 2 arguments");
    if (!args[0].isFuncHandle())
        throw numkit::Error("arrayfun: first argument must be a function handle");
    const Value &handle = args[0];

    bool uniformOutput = true;
    keel::Array<const Value *> inputs;
    inputs.reserve(args.size() - 1);
    for (keel::usize i = 1; i < args.size(); ++i) {
        if (args[i].isChar() && i + 1 < args.size()) {
            keel::String key = args[i].toString();
            if (key.equals_ignore_ascii_case("uniformoutput")) {
                uniformOutput = args[i + 1].toScalar() != 0.0;
                ++i;
                continue;
            }
            if (key.equals_ignore_ascii_case("errorhandler")) {
                ++i;
                continue;
            }
        }
        inputs.push_back(&args[i]);
    }
    if (inputs.empty())
        throw numkit::Error("arrayfun: at least one input array required");

    const keel::usize n = inputs[0]->numel();
    for (const auto *p : inputs) {
        if (p->numel() != n)
            throw numkit::Error("arrayfun: all input arrays must be the same size");
    }
    auto *mr = ctx.engine->allocator();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::ArrayRef<keel::f64>> inputViews(inputs.size(), scratch.allocator());
    for (keel::usize k = 0; k < inputs.size(); ++k)
        inputViews[k] = inputs[k]->viewDouble(scratch);

    keel::Array<Value> callArgs(inputs.size());
    if (uniformOutput) {
        keel::Array<Value> results;
        results.reserve(n);
        for (keel::usize i = 0; i < n; ++i) {
            for (keel::usize k = 0; k < inputs.size(); ++k)
                callArgs[k] = Value::scalar(inputViews[k][i], mr);
            results.push_back(ctx.engine->callFunctionHandle(
                handle,
                keel::ArrayRef<Value>(callArgs.data(), callArgs.size()),
                ctx.env));
        }
        if (!outs.empty())
            outs[0] = packArrayfunUniform(results, inputs[0]->dims(), mr);
    } else {
        auto cell = allocCellShape(inputs[0]->dims(), mr);
        for (keel::usize i = 0; i < n; ++i) {
            for (keel::usize k = 0; k < inputs.size(); ++k)
                callArgs[k] = Value::scalar(inputViews[k][i], mr);
            Value r = ctx.engine->callFunctionHandle(
                handle,
                keel::ArrayRef<Value>(callArgs.data(), callArgs.size()),
                ctx.env);
            cell.cellAt(i) = keel::move(r);
        }
        if (!outs.empty())
            outs[0] = keel::move(cell);
    }
}

} // namespace detail

void registerCellfunCallbackBuiltin(Engine &engine)
{
    engine.registerCallbackBuiltin("cellfun", keel::make_arc<detail::CellfunCallbackBuiltin>());
    engine.registerCallbackBuiltin("arrayfun", keel::make_arc<detail::ArrayfunCallbackBuiltin>());
}

void registerCellsRuntime(Engine &engine)
{
    engine.registerFunction("cell",      &detail::rt_cell);
    engine.registerFunction("num2cell",  &detail::rt_num2cell);
    engine.registerFunction("cell2mat",  &detail::rt_cell2mat);
    engine.registerFunction("iscellstr", &detail::rt_iscellstr);
    engine.registerFunction("cellstr",   &detail::rt_cellstr);
    engine.registerFunction("mat2cell",  &detail::rt_mat2cell);
    engine.registerFunction("cellfun",   &detail::rt_cellfun);
    engine.registerFunction("deal",      &detail::rt_deal);
    engine.registerFunction("celldisp",  &detail::rt_celldisp);
    engine.registerFunction("arrayfun",  &detail::rt_arrayfun);

    registerCellfunCallbackBuiltin(engine);
}

} // namespace numkit::lang
