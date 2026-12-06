// src/vm.cpp
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/optional.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <keel/thread_pool.h>
#include <keel/utf8.h>
#include "core/vm/vm.hpp"
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/index.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/ops/binary_ops.hpp>
#include <numkit/ops/parallel_for.hpp>

#include "core/vm/vm_internal.hpp"

namespace numkit {


void VM::execCatOp(const Instruction &I, Value *R, const BytecodeChunk &chunk)
{
    switch (I.op) {
            case OpCode::HORZCAT: {
                if (I.c == 1) {
                    R[I.a] = R[I.b];
                    break;
                }
                bool handled = false;
                for (keel::u16 k = 0; k < I.c; ++k) {
                    if (R[I.b + k].isObject()) {
                        const BuiltinClass *cls = engine_.findClass(R[I.b + k].objectClassNameRef());
                        if (cls) {
                            if (const auto *catOp = cls->ops.get("horzcat")) {
                                Value self = R[I.b];
                                Value out[1];
                                CallContext ctx{&engine_, currentCallEnv()};
                                (*catOp)(self, keel::ArrayRef<Value>(&R[I.b + 1], I.c - 1), 1,
                                         keel::MutArrayRef<Value>(out, 1), ctx);
                                R[I.a] = keel::move(out[0]);
                                handled = true;
                            }
                        }
                        break;
                    }
                }
                if (!handled)
                    R[I.a] = Value::horzcat(&R[I.b], I.c, engine_.mr_);
                break;
            }
            case OpCode::HORZCAT_APPEND: {
                Value &dst = R[I.a];
                const Value &val = R[I.b];
                if ((val.isDoubleScalar() || (val.isHeapDouble() && val.numel() == 1))
                    && dst.heapRefCount() == 1
                    && (dst.isEmpty()
                        || (dst.isHeapDouble() && dst.dims().rows() == 1))) {
                    dst.appendScalar(val.toScalar(), engine_.mr_);
                    break;
                }
                Value elems[2] = { dst, val };
                if (dst.isObject() || val.isObject()) {
                    const Value &obj = dst.isObject() ? dst : val;
                    const BuiltinClass *cls = engine_.findClass(obj.objectClassNameRef());
                    if (cls) {
                        if (const auto *catOp = cls->ops.get("horzcat")) {
                            Value self = dst;
                            Value out[1];
                            CallContext ctx{&engine_, currentCallEnv()};
                            (*catOp)(self, keel::ArrayRef<Value>(&elems[1], 1), 1,
                                     keel::MutArrayRef<Value>(out, 1), ctx);
                            R[I.a] = keel::move(out[0]);
                            break;
                        }
                    }
                }
                R[I.a] = Value::horzcat(elems, 2, engine_.mr_);
                break;
            }
            case OpCode::VERTCAT: {
                if (I.c == 1) {
                    R[I.a] = R[I.b];
                    break;
                }
                bool handled = false;
                for (keel::u16 k = 0; k < I.c; ++k) {
                    if (R[I.b + k].isObject()) {
                        const BuiltinClass *cls = engine_.findClass(R[I.b + k].objectClassNameRef());
                        if (cls) {
                            if (const auto *catOp = cls->ops.get("vertcat")) {
                                Value self = R[I.b];
                                Value out[1];
                                CallContext ctx{&engine_, currentCallEnv()};
                                (*catOp)(self, keel::ArrayRef<Value>(&R[I.b + 1], I.c - 1), 1,
                                         keel::MutArrayRef<Value>(out, 1), ctx);
                                R[I.a] = keel::move(out[0]);
                                handled = true;
                            }
                        }
                        break;
                    }
                }
                if (!handled)
                    R[I.a] = Value::vertcat(&R[I.b], I.c, engine_.mr_);
                break;
            }
            case OpCode::VERTCAT_APPEND: {
                // dst = [dst; val] — vertical twin of HORZCAT_APPEND:
                // appendScalarCol fast path when dst is an (or empty)
                // uniquely-owned column and val a real scalar; generic
                // two-element vertcat otherwise.
                Value &dst = R[I.a];
                const Value &val = R[I.b];
                if ((val.isDoubleScalar() || (val.isHeapDouble() && val.numel() == 1))
                    && dst.heapRefCount() == 1
                    && (dst.isEmpty()
                        || (dst.isHeapDouble() && dst.dims().cols() == 1))) {
                    dst.appendScalarCol(val.toScalar(), engine_.mr_);
                    break;
                }
                Value elems[2] = { dst, val };
                if (dst.isObject() || val.isObject()) {
                    const Value &obj = dst.isObject() ? dst : val;
                    const BuiltinClass *cls = engine_.findClass(obj.objectClassNameRef());
                    if (cls) {
                        if (const auto *catOp = cls->ops.get("vertcat")) {
                            Value self = dst;
                            Value out[1];
                            CallContext ctx{&engine_, currentCallEnv()};
                            (*catOp)(self, keel::ArrayRef<Value>(&elems[1], 1), 1,
                                     keel::MutArrayRef<Value>(out, 1), ctx);
                            R[I.a] = keel::move(out[0]);
                            break;
                        }
                    }
                }
                R[I.a] = Value::vertcat(elems, 2, engine_.mr_);
                break;
            }
            case OpCode::HORZCAT_APPEND_CSL: {
                // a = dst (in/out), b = struct array source, d = nameIdx.
                // Expand `[dst, src(0).f, ..., src(N-1).f]` in one
                // horzcat to avoid quadratic growth.
                const keel::String &fname = chunk.strings[I.d];
                Value &dst = R[I.a];
                const Value &src = R[I.b];
                keel::Array<Value> elems;
                elems.push_back(dst);
                if (src.isStruct()) {
                    keel::usize n = src.numel();
                    if (n == 0 && !src.hasField(fname))
                        throw numkit::Error(
                            keel::format("Reference to non-existent field '{}'", fname).c_str());
                    elems.reserve(n + 1);
                    for (keel::usize i = 0; i < n; ++i) {
                        const auto &m = src.structArrayElem(i);
                        const Value *vp = m.get(fname);
                        if (!vp)
                            throw numkit::Error(
                                keel::format("Reference to non-existent field '{}'", fname).c_str());
                        elems.push_back(*vp);
                    }
                } else if (src.isObject()) {
                    // OBJECT array CSL: [arr.prop] expands prop over each
                    // element via the class propGet hook.
                    const BuiltinClass *cls = engine_.findClass(src.objectClassNameRef());
                    keel::usize n = src.objectCount();
                    elems.reserve(n + 1);
                    CallContext ctx{&engine_, currentCallEnv()};
                    for (keel::usize i = 0; i < n; ++i) {
                        keel::usize idx = i;
                        Value elem = src.objectSubArray(keel::ArrayRef<keel::usize>(&idx, 1), engine_.mr_);
                        Value out;
                        if (!cls || !cls->propGet || !cls->propGet(elem, fname, out, ctx))
                            throw numkit::Error(
                                keel::format("No appropriate property '{}' for class '{}'",
                                             fname, src.objectClassNameRef())
                                    .c_str());
                        elems.push_back(keel::move(out));
                    }
                } else {
                    throw numkit::Error(
                        "Comma-separated list expansion needs a struct or object");
                }
                dst = Value::horzcat(elems.data(), elems.size(), engine_.mr_);
                break;
            }
            case OpCode::HORZCAT_APPEND_FLATTEN: {
                // a=dst (in/out), b=elem. First-class concat builder: if R[elem] is a
                // comma-separated list, horzcat-append each item; else append the one
                // value. Driven by the runtime value, so [a, c{idx}, b] flattens for any
                // subscript. See dev-docs/memory/csl_first_class.md.
                Value             &dst  = R[I.a];
                const Value       &elem = R[I.b];
                keel::Array<Value> elems;
                elems.push_back(dst);
                if (elem.isCsl())
                    for (keel::usize k = 0; k < elem.cslCount(); ++k)
                        elems.push_back(elem.cslAt(k));
                else
                    elems.push_back(elem);
                dst = Value::horzcat(elems.data(), elems.size(), engine_.mr_);
                break;
            }

            // ── Array indexing ───────────────────────────────────
    default:
        break;
    }
}

bool VM::execSlice2DBinOpSet(const Instruction &I, Value *R)
{
                if (engine_.fusionEnabled()) {
                    Value &dst = R[I.a];
                    const Value &va = R[I.b];
                    const Value &vb = R[I.b + 1];
                    keel::usize rank = keel::as<keel::usize>(I.c >> 4u);
                    if (rank == 0u) rank = 2u;
                    const keel::u16 opKind = keel::as<keel::u16>(I.c & 0xFu);
                    const bool allDbl = dst.isHeapDouble() && va.isHeapDouble() && vb.isHeapDouble();
                    const bool allSgl = dst.isHeapType(ValueType::SINGLE)
                                        && va.isHeapType(ValueType::SINGLE)
                                        && vb.isHeapType(ValueType::SINGLE);
                    bool shapeOk = false;
                    if (rank >= 1u && rank <= 4u && dst.heapRefCount() == 1 && (allDbl || allSgl)
                        && dst.rawData() != va.rawData() && dst.rawData() != vb.rawData()) {
                        if (rank == 1u) {
                            shapeOk = dst.dims().isVector() && va.dims().isVector() && vb.dims().isVector();
                        } else {
                            const keel::i32 rI32 = keel::as<keel::i32>(rank);
                            shapeOk = (dst.heapDims().ndim() == rI32
                                       && va.heapDims().ndim() == rI32
                                       && vb.heapDims().ndim() == rI32);
                        }
                    }
                    if (shapeOk) {
                        const keel::usize nTotalSubs = 3u * rank;
                        keel::usize dimLimits[12] = {};
                        if (rank == 1u) {
                            dimLimits[0] = dst.numel();
                            dimLimits[1] = va.numel();
                            dimLimits[2] = vb.numel();
                        } else {
                            for (keel::usize d = 0u; d < rank; ++d) {
                                const keel::i32 di = keel::as<keel::i32>(d);
                                dimLimits[d]             = dst.heapDims().dim(di);
                                dimLimits[rank + d]      = va.heapDims().dim(di);
                                dimLimits[2u * rank + d] = vb.heapDims().dim(di);
                            }
                        }
                        keel::usize start0[12] = {};
                        keel::usize spanLen[12] = {};
                        bool boundsOk = true;
                        for (keel::usize k = 0u; k < nTotalSubs; ++k) {
                            if ((I.d & (1 << k)) != 0) {
                                start0[k] = 0u;
                                spanLen[k] = dimLimits[k];
                            } else {
                                const Value &vLo = R[I.b + 2 + 2 * k];
                                const Value &vHi = R[I.b + 2 + 2 * k + 1];
                                if (!isArithScalar(vLo) || !isArithScalar(vHi)) { boundsOk = false; return false; }
                                const keel::f64 dLo = asScalar(vLo);
                                const keel::f64 dHi = asScalar(vHi);
                                if (!keel::is_finite(dLo) || !keel::is_finite(dHi) || dLo < 1.0 || dHi < dLo) {
                                    boundsOk = false;
                                    return false;
                                }
                                const keel::usize uLo = keel::as<keel::usize>(dLo);
                                const keel::usize uHi = keel::as<keel::usize>(dHi);
                                if (keel::as<keel::f64>(uLo) != dLo || keel::as<keel::f64>(uHi) != dHi
                                    || uHi > dimLimits[k]) {
                                    boundsOk = false;
                                    return false;
                                }
                                start0[k] = uLo - 1u;
                                spanLen[k] = uHi - uLo + 1u;
                            }
                        }
                        for (keel::usize d = 0u; d < rank && boundsOk; ++d) {
                            if (spanLen[d] == 0u
                                || spanLen[d] != spanLen[rank + d]
                                || spanLen[d] != spanLen[2u * rank + d]) {
                                boundsOk = false;
                            }
                        }
                        if (boundsOk) {
                            auto runSpanF32 = [opKind](const keel::f32 *ap, const keel::f32 *bp,
                                                       keel::f32 *op, keel::usize len) noexcept {
                                switch (opKind) {
                                case 0: for (keel::usize i = 0u; i < len; ++i) op[i] = ap[i] + bp[i]; break;
                                case 1: for (keel::usize i = 0u; i < len; ++i) op[i] = ap[i] - bp[i]; break;
                                case 2: for (keel::usize i = 0u; i < len; ++i) op[i] = ap[i] * bp[i]; break;
                                case 3: for (keel::usize i = 0u; i < len; ++i) op[i] = ap[i] / bp[i]; break;
                                }
                            };
                            auto runSpanF64 = [opKind](const keel::f64 *ap, const keel::f64 *bp,
                                                       keel::f64 *op, keel::usize len) noexcept {
                                switch (opKind) {
                                case 0: ops::detail::plusLoop(ap, bp, op, len);    break;
                                case 1: ops::detail::minusLoop(ap, bp, op, len);   break;
                                case 2: ops::detail::timesLoop(ap, bp, op, len);   break;
                                case 3: ops::detail::rdivideLoop(ap, bp, op, len); break;
                                }
                            };

                            if (rank == 1u) {
                                const keel::usize len = spanLen[0];
                                if (allDbl) {
                                    runSpanF64(va.doubleDataFast() + start0[1],
                                               vb.doubleDataFast() + start0[2],
                                               dst.doubleDataMutFast() + start0[0], len);
                                } else {
                                    keel::f32 *dp = dst.singleDataMut() + start0[0];
                                    const keel::f32 *ap = va.singleData() + start0[1];
                                    const keel::f32 *bp = vb.singleData() + start0[2];
                                    if (len >= 65536u) {
                                        keel::parallel_for(len, 16384u,
                                            [=](keel::usize s, keel::usize e) noexcept {
                                                runSpanF32(ap + s, bp + s, dp + s, e - s);
                                            });
                                    } else {
                                        runSpanF32(ap, bp, dp, len);
                                    }
                                }
                            } else {
                                const keel::usize n0 = spanLen[0];
                                keel::usize outerCount = 1u;
                                for (keel::usize d = 1u; d < rank; ++d) outerCount *= spanLen[d];

                                keel::usize dstSt[4] = {1u, 1u, 1u, 1u};
                                keel::usize aSt[4]   = {1u, 1u, 1u, 1u};
                                keel::usize bSt[4]   = {1u, 1u, 1u, 1u};
                                for (keel::usize d = 1u; d < rank; ++d) {
                                    dstSt[d] = dstSt[d - 1u] * dimLimits[d - 1u];
                                    aSt[d]   = aSt[d - 1u]   * dimLimits[rank + d - 1u];
                                    bSt[d]   = bSt[d - 1u]   * dimLimits[2u * rank + d - 1u];
                                }

                                auto execOuter = [&](auto *dstPtr, const auto *aPtr, const auto *bPtr,
                                                     auto spanFn) {
                                    auto worker = [=](keel::usize ub, keel::usize ue) noexcept {
                                        for (keel::usize u = ub; u < ue; ++u) {
                                            keel::usize rem = u;
                                            keel::usize dOff = start0[0];
                                            keel::usize aOff = start0[rank];
                                            keel::usize bOff = start0[2u * rank];
                                            for (keel::usize d = 1u; d < rank; ++d) {
                                                const keel::usize idx = (d + 1u == rank) ? rem : (rem % spanLen[d]);
                                                if (d + 1u < rank) rem /= spanLen[d];
                                                dOff += (start0[d] + idx) * dstSt[d];
                                                aOff += (start0[rank + d] + idx) * aSt[d];
                                                bOff += (start0[2u * rank + d] + idx) * bSt[d];
                                            }
                                            spanFn(aPtr + aOff, bPtr + bOff, dstPtr + dOff, n0);
                                        }
                                    };
                                    if (n0 < 65536u && n0 * outerCount >= 65536u && outerCount >= 4u) {
                                        const keel::usize grain = keel::max<keel::usize>(1u, 32768u / n0);
                                        keel::parallel_for(outerCount, grain, worker);
                                    } else {
                                        worker(0u, outerCount);
                                    }
                                };

                                if (allDbl) {
                                    execOuter(dst.doubleDataMutFast(), va.doubleDataFast(),
                                              vb.doubleDataFast(), runSpanF64);
                                } else {
                                    execOuter(dst.singleDataMut(), va.singleData(),
                                              vb.singleData(), runSpanF32);
                                }
                            }

                            engine_.noteFusionHit();
                            return true;
                        }
                    }
                }
                return false;
}

bool VM::execCallTransposedTry(const Instruction &I, Value *&R, CallFrame &frame,
                               keel::Array<CallCacheEntry> &resolvedFuncs)
{
                if (engine_.tieredJitHook() && !frames_.empty() && debugCtl() == nullptr
                    && I.c >= 1 && I.c <= 15) {
                    const BytecodeChunk &curChunk  = *frame.chunk;
                    const keel::String  &rawSymbol = curChunk.strings[I.d];
                    const keel::usize    hashPos   = rawSymbol.rfind('#');
                    const keel::StringRef baseRef =
                        (hashPos != keel::kInvalidIndex) ? rawSymbol.substr(0, hashPos)
                                                         : rawSymbol.as_ref();
                    const keel::StringRef viewTag =
                        (hashPos != keel::kInvalidIndex) ? rawSymbol.substr(hashPos)
                                                         : keel::StringRef("#T");
                    keel::i32 expectedRank = 0;
                    if (viewTag == "#T") {
                        expectedRank = 2;
                    } else if (viewTag.size() >= 4u && viewTag.size() <= 10u && viewTag[1] == 'P') {
                        expectedRank = keel::as<keel::i32>(viewTag.size() - 2u);
                    }

                    bool      argsOk   = (expectedRank >= 2 && !baseRef.empty());
                    bool      anyArr   = false;
                    ValueType arrDtype = ValueType::EMPTY;
                    for (keel::u16 k = 0; k < I.c && argsOk; ++k) {
                        const Value &av = R[I.b + k];
                        const bool wasPermuted =
                            (I.e & keel::as<keel::u16>(1u << k)) != 0;
                        if (!wasPermuted) {
                            if (av.isDoubleScalar()
                                || (av.isScalar() && !av.isComplex()
                                    && (av.isNumeric() || av.isLogical()))) {
                                continue;
                            }
                            argsOk = false;
                            return false;
                        }
                        const bool isFloatHeap =
                            av.isHeapDouble() || av.isHeapType(ValueType::SINGLE);
                        if (!isFloatHeap || av.heapDims().ndim() != expectedRank || av.numel() <= 1u) {
                            argsOk = false;
                            return false;
                        }
                        if (expectedRank == 2 && (av.heapDims().rows() <= 1u || av.heapDims().cols() <= 1u)) {
                            argsOk = false;
                            return false;
                        }
                        if (arrDtype == ValueType::EMPTY)
                            arrDtype = av.type();
                        else if (av.type() != arrDtype) {
                            argsOk = false;
                            return false;
                        }
                        anyArr = true;
                    }
                    if (argsOk && anyArr) {
                        const keel::String funcName = keel::String::from(baseRef);
                        if (!findDynLocalVar(curChunk, frame, R, funcName)) {
                            const keel::u64    curEpoch = engine_.callCacheEpoch();
                            const Environment *scopeForImports = frame.isScriptFrame
                                ? (inheritedScope_ ? inheritedScope_ : &engine_.workspaceEnv())
                                : frame.env.get();
                            const bool hasImports =
                                scopeForImports && scopeForImports->hasAnyActiveImports();
                            const bool originStable =
                                curChunk.originKnown || !engine_.currentScriptDir()
                                || engine_.currentScriptDir()->empty();

                            const BytecodeChunk *tc = nullptr;
                            if (I.d < keel::as<keel::i32>(resolvedFuncs.size())
                                && resolvedFuncs[I.d].epoch == curEpoch
                                && resolvedFuncs[I.d].userChunk != nullptr) {
                                tc = resolvedFuncs[I.d].userChunk;
                            }
                            if (!tc) {
                                if (const BytecodeChunk *found = findCompiledFunc(funcName)) {
                                    if (I.d >= keel::as<keel::i32>(resolvedFuncs.size()))
                                        resolvedFuncs.resize(I.d + 1);
                                    resolvedFuncs[I.d] = {found, nullptr, curEpoch};
                                    tc = found;
                                } else if (!engine_.findClass(funcName)) {
                                    if (auto *uf = engine_.lookupUserFunction(
                                            funcName, currentCallEnv())) {
                                        const BytecodeChunk *mc = findCompiledFunc(uf->name);
                                        if (!mc)
                                            mc = engine_.ensureClassMethodChunk(*uf);
                                        if (mc && !hasImports && originStable) {
                                            if (I.d >= keel::as<keel::i32>(resolvedFuncs.size()))
                                                resolvedFuncs.resize(I.d + 1);
                                            resolvedFuncs[I.d] = {mc, nullptr, curEpoch};
                                        }
                                        tc = mc;
                                    }
                                }
                            }
                            if (tc && tc->sourceCode && !tc->sourceCode->empty()
                                && tc->returnNames.size() == 1
                                && tc->returnNames[0] != "varargout"
                                && tc->upvalueParamRegs.empty()
                                && (tc->paramNames.empty()
                                    || tc->paramNames.back() != "varargin")
                                && I.c == tc->numParams
                                && tc->globalNames.empty()
                                && tc->persistentNames.empty()
                                && !tc->mayUseInputname) {
                                Value smallArgs[16];
                                for (keel::u16 k = 0; k < I.c; ++k)
                                    smallArgs[k] = R[I.b + k];
                                Value        outVal;
                                keel::String tName = keel::format("{}{}", tc->name, viewTag);
                                if (engine_.tieredJitHook()(
                                        engine_, tName.as_ref(), tc->sourceCode->as_ref(),
                                        keel::ArrayRef<Value>(smallArgs, I.c), 1,
                                        keel::MutArrayRef<Value>(&outVal, 1))) {
                                    R       = frames_.back().R;
                                    R_      = R;
                                    R[I.a]  = keel::move(outVal);
                                    return true;
                                }
                                R  = frames_.back().R;
                                R_ = R;
                            }
                        }
                    }
                }
                return false;
}

} // namespace numkit
