// src/core/compiler/compiler_expr.cpp
// Expression, assignment, binary/unary, and expression-statement compilation.
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/utf8.h>
#include "core/compiler/compiler.hpp"
#include "core/compiler/compiler_internal.hpp"
#include "core/engine/stack_guard.hpp"
#include "core/vm/vm.hpp"
#include <numkit/core/engine.hpp>
#include <numkit/value/error.hpp>

namespace numkit {

keel::u16 Compiler::compileBlock(const ASTNode *node)
{
    // Release transient temps allocated during each statement so
    // subsequent statements can reuse those slots. Without this, a
    // long block (e.g. the heavy try-body in audio_cepstral) bumps
    // nextReg_ past the 256-slot bytecode limit; the old code silently
    // wrapped uint16_t and corrupted variable slot 0.
    //
    // Floor is max(entryNext, maxVarReg_):
    //   * entryNext preserves temps that the *parent* compileX
    //     allocated before invoking us (e.g. compileSwitch's
    //     switchReg/cmpReg live across case bodies).
    //   * maxVarReg_ preserves any *new* variable slot the statement
    //     introduced via varRegLookup or the canEliminate adopt-temp
    //     path in compileAssign.
    // Cached LOAD_CONST regs above the floor are released and must be
    // re-emitted by future statements; that's safe and cheap.
    //
    // CRITICAL: we must also emit runtime CLEAR_VAR for each released
    // slot. Otherwise the runtime register file keeps the previous
    // statement's value in that slot, and a subsequent varRegLookup
    // for an undefined variable will allocate the same slot and see
    // a stale value — ASSERT_DEF then passes incorrectly. (Nested
    // try/catch with undefined variables exposed this: the inner
    // catch's LOAD_CONST(1) at slot S survived after release, and a
    // following `r + undef` re-allocated S for `undef`, so ASSERT_DEF
    // saw R[S]=1 and never threw — turning the expected outer-catch
    // into a silent computation of `r + 1`.)
    const keel::i32 entryNext = nextReg_;
    keel::u16 last = 0;

    auto releaseTemps = [&]() {
        const keel::i32 floor = entryNext > maxVarReg_ ? entryNext : maxVarReg_;
        if (nextReg_ > floor) {
            nextReg_ = floor;
            constRegCache_.clear();
            scalarRegs_.reset();
        }
    };

    auto countIdentInTree = [](const auto &self, const ASTNode *n, keel::StringRef target,
                               bool &hasDyn) -> keel::usize {
        if (!n) return 0u;
        keel::usize c = 0u;
        if (n->type == NodeType::IDENTIFIER) {
            if (n->strValue == target) ++c;
            if (n->strValue == "eval" || n->strValue == "evalin" || n->strValue == "assignin"
                || n->strValue == "who" || n->strValue == "whos" || n->strValue == "save"
                || n->strValue == "clear") {
                hasDyn = true;
            }
        } else if (n->type == NodeType::COMMAND_CALL) {
            hasDyn = true;
        }
        for (const auto &ch : n->children) c += self(self, ch.get(), target, hasDyn);
        for (const auto &br : n->branches) {
            c += self(self, br.cond.get(), target, hasDyn);
            c += self(self, br.body.get(), target, hasDyn);
        }
        if (n->elseBranch) c += self(self, n->elseBranch.get(), target, hasDyn);
        return c;
    };

    auto extractPermLiteral = [](const ASTNode *pn, keel::SmallArray<keel::usize, 8> &out) -> bool {
        out.clear();
        if (!pn || pn->type != NodeType::MATRIX_LITERAL || pn->children.size() != 1
            || !pn->children[0])
            return false;
        const auto       &row = pn->children[0]->children;
        const keel::usize R   = row.size();
        if (R < 2u || R > 8u) return false;
        keel::u32 seen = 0u;
        for (keel::usize i = 0u; i < R; ++i) {
            if (!row[i] || row[i]->type != NodeType::NUMBER_LITERAL) return false;
            const keel::f64   dv = row[i]->numValue;
            const keel::usize uv = keel::as<keel::usize>(dv);
            if (dv < 1.0 || keel::as<keel::f64>(uv) != dv || uv > R) return false;
            if ((seen & (1u << (uv - 1u))) != 0u) return false;
            seen |= (1u << (uv - 1u));
            out.push_back(uv);
        }
        return true;
    };

    auto isSpecialVarBinding = [&](keel::StringRef nm) -> bool {
        if (upvalueRegs_.contains(nm) || allScopeUpvalueBoxRegs_.contains(nm)
            || nestedFuncInfo_.contains(nm))
            return true;
        for (const auto &g : chunk_.globalNames) if (g == nm) return true;
        for (const auto &p : chunk_.persistentNames) if (p == nm) return true;
        return false;
    };

    auto isParamOrReturn = [&](keel::StringRef nm) -> bool {
        for (const auto &p : chunk_.paramNames) if (p == nm) return true;
        for (const auto &r : chunk_.returnNames) if (r == nm) return true;
        return false;
    };

    for (keel::usize idx = 0u; idx < node->children.size(); ++idx) {
        // Multi-statement SSA paired transpose / permute elimination:
        //   t1     = X.'              | permute(X, p1);
        //   t2     = fn(..., t1, ...);
        //   dstVar = t2.'             | ipermute(t2, p1) | permute(t2, inv(p1));
        if (idx + 2u < node->children.size()) {
            const ASTNode *s0 = node->children[idx].get();
            const ASTNode *s1 = node->children[idx + 1u].get();
            const ASTNode *s2 = node->children[idx + 2u].get();
            if (s0 && s1 && s2
                && s0->type == NodeType::ASSIGN && s0->children.size() == 2 && s0->suppressOutput
                && s1->type == NodeType::ASSIGN && s1->children.size() == 2 && s1->suppressOutput
                && s2->type == NodeType::ASSIGN && s2->children.size() == 2
                && s0->children[0] && s0->children[0]->type == NodeType::IDENTIFIER
                && s1->children[0] && s1->children[0]->type == NodeType::IDENTIFIER
                && s2->children[0] && s2->children[0]->type == NodeType::IDENTIFIER
                && s1->children[1] && s1->children[1]->type == NodeType::CALL
                && s1->children[1]->children.size() >= 2
                && s1->children[1]->children.size() <= 16
                && s1->children[1]->children[0]
                && s1->children[1]->children[0]->type == NodeType::IDENTIFIER) {
                const keel::String &t1     = s0->children[0]->strValue;
                const keel::String &t2     = s1->children[0]->strValue;
                const keel::String &dstVar = s2->children[0]->strValue;
                const ASTNode      *r0     = s0->children[1].get();
                const ASTNode      *call1  = s1->children[1].get();
                const ASTNode      *r2     = s2->children[1].get();

                bool                             matchedKind = false;
                bool                             is2DTrans   = false;
                bool                             inConj      = false;
                bool                             outConj     = false;
                const ASTNode                   *rawSrcExpr  = nullptr;
                const ASTNode                   *inPermNode  = nullptr;
                const ASTNode                   *outPermNode = nullptr;
                keel::String                     outerPermFn;
                keel::SmallArray<keel::usize, 8> pIn;

                // Pattern A: 2-D transpose (`t1 = X.' | X'`, `dstVar = t2.' | t2'`).
                if (r0 && r0->type == NodeType::UNARY_OP && r0->children.size() == 1 && r0->children[0]
                    && (r0->strValue == ".'" || r0->strValue == "'")
                    && r2 && r2->type == NodeType::UNARY_OP && r2->children.size() == 1 && r2->children[0]
                    && (r2->strValue == ".'" || r2->strValue == "'")
                    && r2->children[0]->type == NodeType::IDENTIFIER
                    && r2->children[0]->strValue == t2
                    && !refsTopLevelEnd(r0->children[0].get())) {
                    matchedKind = true;
                    is2DTrans   = true;
                    inConj      = (r0->strValue == "'");
                    outConj     = (r2->strValue == "'");
                    rawSrcExpr  = r0->children[0].get();
                }
                // Pattern B: N-D permute (`t1 = permute(X, p1)`, `dstVar = ipermute(t2, p1) | permute(t2, p2)`).
                else if (r0 && r0->type == NodeType::CALL && r0->children.size() == 3
                         && r0->children[0] && r0->children[0]->type == NodeType::IDENTIFIER
                         && r0->children[0]->strValue == "permute"
                         && r2 && r2->type == NodeType::CALL && r2->children.size() == 3
                         && r2->children[0] && r2->children[0]->type == NodeType::IDENTIFIER
                         && (r2->children[0]->strValue == "ipermute"
                             || r2->children[0]->strValue == "permute")
                         && r2->children[1] && r2->children[1]->type == NodeType::IDENTIFIER
                         && r2->children[1]->strValue == t2
                         && !refsTopLevelEnd(r0->children[1].get())
                         && !refsTopLevelEnd(r0->children[2].get())
                         && !refsTopLevelEnd(r2->children[2].get())) {
                    keel::SmallArray<keel::usize, 8> pOut;
                    if (extractPermLiteral(r0->children[2].get(), pIn)
                        && extractPermLiteral(r2->children[2].get(), pOut)
                        && pIn.size() == pOut.size()) {
                        bool cancels = true;
                        if (r2->children[0]->strValue == "ipermute") {
                            for (keel::usize i = 0u; i < pIn.size(); ++i)
                                if (pIn[i] != pOut[i]) cancels = false;
                        } else {
                            for (keel::usize i = 0u; i < pIn.size(); ++i)
                                if (pIn[pOut[i] - 1u] != i + 1u) cancels = false;
                        }
                        if (cancels) {
                            matchedKind = true;
                            rawSrcExpr  = r0->children[1].get();
                            inPermNode  = r0->children[2].get();
                            outPermNode = r2->children[2].get();
                            outerPermFn = r2->children[0]->strValue.clone();
                        }
                    }
                }

                if (matchedKind && rawSrcExpr != nullptr
                    && !isSpecialVarBinding(t1) && !isSpecialVarBinding(t2)
                    && !isSpecialVarBinding(dstVar)) {
                    const keel::String &fn    = call1->children[0]->strValue;
                    const keel::usize   nargs = call1->children.size() - 1u;
                    auto isShadowedName = [&](keel::StringRef nm) -> bool {
                        return varRegisters_.contains(nm) || upvalueRegs_.contains(nm)
                               || nestedFuncInfo_.contains(nm)
                               || (isTopLevel_ && !engine_.isReservedName(nm)
                                   && engine_.getVariable(nm) != nullptr);
                    };
                    const bool permShadowed =
                        !is2DTrans && (isShadowedName("permute") || isShadowedName(outerPermFn)
                                       || t1 == "permute" || t1 == outerPermFn);
                    const bool fnShadowed = isShadowedName(fn) || fn == t1;
                    const keel::StringRef fileSub = fnShadowed ? keel::StringRef{} : resolveFileSubfunc(fn);
                    const bool specialCmd =
                        (fn == "who" || fn == "whos" || fn == "clear" || fn == "eval"
                         || fn == "evalin" || fn == "assignin" || fn == "load");
                    const bool isFastBuiltin =
                        fileSub.empty() && resolveBuiltinId(fn, nargs) != FastBuiltinId::None;

                    keel::u16   t1Mask = 0u;
                    keel::usize t1ArgUses = 0u;
                    bool        argsClean = !permShadowed && !fnShadowed && !specialCmd && !isFastBuiltin;
                    for (keel::usize k = 0u; k < nargs && argsClean; ++k) {
                        const ASTNode *arg = call1->children[k + 1u].get();
                        if (!arg || arg->type == NodeType::CELL_INDEX || refsTopLevelEnd(arg)) {
                            argsClean = false;
                            break;
                        }
                        if (arg->type == NodeType::IDENTIFIER && arg->strValue == t1) {
                            t1Mask |= keel::as<keel::u16>(1u << k);
                            ++t1ArgUses;
                        } else {
                            bool dummyDyn = false;
                            if (countIdentInTree(countIdentInTree, arg, t1, dummyDyn) > 0u)
                                argsClean = false;
                        }
                    }

                    // Verify SSA liveness of `t1` and `t2`:
                    // Either in-place overwrite (`t1 == dstVar && t2 == dstVar`), OR inside a
                    // function (`!isTopLevel_ && chunkRootAst_ != nullptr && !mayClear_`) where
                    // `t1`/`t2` have zero occurrences outside `(s0, s1, s2)`!
                    bool livenessOk = false;
                    if (argsClean && t1ArgUses >= 1u) {
                        if (t1 == dstVar && t2 == dstVar) {
                            livenessOk = true;
                        } else if (!isTopLevel_ && chunkRootAst_ != nullptr && !mayClear_) {
                            bool hasDyn = false;
                            const keel::usize nT1 =
                                countIdentInTree(countIdentInTree, chunkRootAst_, t1, hasDyn);
                            const keel::usize nT2 =
                                countIdentInTree(countIdentInTree, chunkRootAst_, t2, hasDyn);
                            bool dummyDyn = false;
                            const keel::usize srcUsesT1 =
                                countIdentInTree(countIdentInTree, rawSrcExpr, t1, dummyDyn);
                            const keel::usize srcUsesT2 =
                                countIdentInTree(countIdentInTree, rawSrcExpr, t2, dummyDyn);
                            if (!hasDyn && srcUsesT1 == 0u && srcUsesT2 == 0u) {
                                bool t1Dead = (t1 == dstVar);
                                bool t2Dead = (t2 == dstVar);
                                if (t1 == t2 && t1 != dstVar) {
                                    if (!isParamOrReturn(t1) && nT1 == 3u + t1ArgUses) {
                                        t1Dead = true;
                                        t2Dead = true;
                                    }
                                } else {
                                    if (!t1Dead && !isParamOrReturn(t1) && nT1 == 1u + t1ArgUses)
                                        t1Dead = true;
                                    if (!t2Dead && !isParamOrReturn(t2) && nT2 == 2u)
                                        t2Dead = true;
                                }
                                livenessOk = t1Dead && t2Dead;
                            }
                        }
                    }

                    if (livenessOk) {
                        if (s0->line > 0) currentLoc_ = {s0->line, s0->col};
                        const keel::u16 srcValReg = compileNode(rawSrcExpr);
                        keel::Array<keel::u16> argRegs;
                        argRegs.reserve(nargs);
                        for (keel::usize k = 0u; k < nargs; ++k) {
                            if ((t1Mask & keel::as<keel::u16>(1u << k)) != 0u)
                                argRegs.push_back(srcValReg);
                            else
                                argRegs.push_back(compileNode(call1->children[k + 1u].get()));
                        }
                        const keel::u16 argBase = keel::as<keel::u16>(nextReg_);
                        for (keel::usize k = 0u; k < nargs; ++k) {
                            const keel::u16 slot = tempReg();
                            if (argRegs[k] != slot)
                                emitAB(OpCode::MOVE, slot, argRegs[k]);
                        }
                        const keel::u16 resReg = tempReg();
                        const keel::StringRef callTarget = fileSub.empty() ? fn.as_ref() : fileSub;
                        keel::String taggedName;
                        if (is2DTrans) {
                            taggedName = keel::format("{}#T", callTarget);
                        } else {
                            keel::String permDigits;
                            for (keel::usize ax : pIn)
                                permDigits.push_back(static_cast<char>('0' + ax));
                            taggedName = keel::format("{}#P{}", callTarget, permDigits);
                        }
                        const keel::i32 taggedIdx = addStringConstant(taggedName);
                        const keel::i32 funcIdx   = addStringConstant(callTarget);
                        const keel::usize tryPos  = currentPos();
                        emit(Instruction::make_abcdef(
                            OpCode::CALL_TRANSPOSED_TRY, resReg, argBase,
                            keel::as<keel::u16>(nargs), taggedIdx, t1Mask, 0));

                        if (is2DTrans) {
                            for (keel::usize k = 0u; k < nargs; ++k) {
                                if ((t1Mask & keel::as<keel::u16>(1u << k)) != 0u) {
                                    const keel::u16 rSlot = keel::as<keel::u16>(argBase + k);
                                    emitAB(inConj ? OpCode::CTRANSPOSE : OpCode::TRANSPOSE,
                                           rSlot, rSlot);
                                }
                            }
                            const keel::usize callIdx = chunk_.code.size();
                            emit(Instruction::make_abcde(
                                OpCode::CALL, resReg, argBase, keel::as<keel::u16>(nargs), funcIdx, 1u));
                            recordCallArgNames(call1, callIdx);
                            emitAB(outConj ? OpCode::CTRANSPOSE : OpCode::TRANSPOSE, resReg, resReg);
                        } else {
                            const keel::i32 permFnIdx  = addStringConstant("permute");
                            const keel::i32 outerFnIdx = addStringConstant(outerPermFn);
                            const keel::u16 permInReg  = compileNode(inPermNode);
                            for (keel::usize k = 0u; k < nargs; ++k) {
                                if ((t1Mask & keel::as<keel::u16>(1u << k)) != 0u) {
                                    const keel::u16 rSlot = keel::as<keel::u16>(argBase + k);
                                    const keel::u16 pBase = keel::as<keel::u16>(nextReg_);
                                    const keel::u16 p0    = tempReg();
                                    const keel::u16 p1    = tempReg();
                                    emitAB(OpCode::MOVE, p0, rSlot);
                                    emitAB(OpCode::MOVE, p1, permInReg);
                                    emit(Instruction::make_abcde(
                                        OpCode::CALL, rSlot, pBase, 2u, permFnIdx, 1u));
                                }
                            }
                            const keel::usize callIdx = chunk_.code.size();
                            emit(Instruction::make_abcde(
                                OpCode::CALL, resReg, argBase, keel::as<keel::u16>(nargs), funcIdx, 1u));
                            recordCallArgNames(call1, callIdx);
                            const keel::u16 permOutReg =
                                (outerPermFn == "ipermute") ? permInReg : compileNode(outPermNode);
                            const keel::u16 oBase = keel::as<keel::u16>(nextReg_);
                            const keel::u16 o0    = tempReg();
                            const keel::u16 o1    = tempReg();
                            emitAB(OpCode::MOVE, o0, resReg);
                            emitAB(OpCode::MOVE, o1, permOutReg);
                            emit(Instruction::make_abcde(
                                OpCode::CALL, resReg, oBase, 2u, outerFnIdx, 1u));
                        }

                        chunk_.code[tryPos].f = keel::as<keel::u16>(currentPos() - tryPos - 1u);

                        markAssigned(dstVar);
                        const keel::u16 dstReg = varRegLookup(dstVar);
                        if (resReg != dstReg)
                            emitAB(OpCode::MOVE, dstReg, resReg);
                        scalarRegs_.reset(dstReg);
                        if (!mayClear_)
                            definedRegs_.set(dstReg);
                        emitUpvalStoreIfShared(dstVar, dstReg);
                        if (!s2->suppressOutput) {
                            const keel::i32 nameIdx = addStringConstant(dstVar);
                            emitAD(OpCode::DISPLAY, dstReg, nameIdx);
                        }
                        last = dstReg;
                        releaseTemps();
                        idx += 2u;
                        continue;
                    }
                }
            }
        }

        last = compileNode(node->children[idx].get());
        releaseTemps();
    }
    return last;
}

keel::u16 Compiler::compileNumber(const ASTNode *node)
{
    keel::i32 idx = addConstant(node->numValue);
    if (const keel::u16 *pr = pinnedConstRegs_.get(idx)) {
        scalarRegs_.set(*pr);
        return *pr;
    }
    // Reuse register if this constant was already loaded
    if (const keel::u16 *cr = constRegCache_.get(idx)) {
        scalarRegs_.set(*cr);
        return *cr;
    }
    keel::u16 dst = tempReg();
    emitAD(OpCode::LOAD_CONST, dst, idx);
    constRegCache_.put(idx, dst);
    scalarRegs_.set(dst);
    return dst;
}

keel::u16 Compiler::compileString(const ASTNode *node)
{
    keel::u16 dst = tempReg();
    keel::i32 idx = addStringConstant(node->strValue);
    emitAD(OpCode::LOAD_STRING, dst, idx);
    return dst;
}

keel::u16 Compiler::compileBool(const ASTNode *node)
{
    keel::u16 dst = tempReg();
    // Store as logical (tag-based, no heap allocation) for islogical() correctness
    keel::i32 idx = appendConstant(Value::logicalScalar(node->boolValue, nullptr));
    emitAD(OpCode::LOAD_CONST, dst, idx);
    return dst;
}

keel::u16 Compiler::compileIdentifier(const ASTNode *node)
{
    return varRegRead(node->strValue);
}

keel::u16 Compiler::compileAssign(const ASTNode *node)
{
    auto *lhs = node->children[0].get();
    auto *rhs = node->children[1].get();

    if (lhs->type == NodeType::IDENTIFIER) {
        // ── Grow-by-one rewrite ─────────────────────────────────
        // `A = [A, x]` is the canonical MATLAB incremental-build
        // pattern but compiles to a fresh O(N) HORZCAT every loop
        // iteration. Detect it and emit HORZCAT_APPEND instead, which
        // routes through Value::appendScalar (geometric capacity)
        // when the runtime shape allows — turning an O(N²) loop into
        // amortised O(N). Same observable shape semantics: the
        // HORZCAT_APPEND opcode falls back to a full two-element
        // horzcat when fast-path conditions don't hold.
        if (rhs->type == NodeType::MATRIX_LITERAL
            && rhs->children.size() == 1                            // single row
            && rhs->children[0]->children.size() == 2               // two elements
            && rhs->children[0]->children[0]->type == NodeType::IDENTIFIER
            && rhs->children[0]->children[0]->strValue == lhs->strValue
            && varRegisters_.contains(lhs->strValue)) {
            keel::u16 valReg = compileNode(rhs->children[0]->children[1].get());
            keel::u16 dst = varRegLookup(lhs->strValue);
            markAssigned(lhs->strValue);
            emitUpvalLoadRawIfShared(lhs->strValue, dst);
            emitAB(OpCode::HORZCAT_APPEND, dst, valReg);
            emitUpvalStoreIfShared(lhs->strValue, dst);
            scalarRegs_.reset(dst);  // result is no longer scalar
            if (!mayClear_)
                definedRegs_.set(dst);
            if (!node->suppressOutput) {
                keel::i32 nameIdx = addStringConstant(lhs->strValue);
                emitAD(OpCode::DISPLAY, dst, nameIdx);
            }
            return dst;
        }

        keel::u16 src = compileNode(rhs);

        // MOVE elimination: redirect last instruction to write directly to var register
        const keel::u16 *varPtr = varRegisters_.get(lhs->strValue);
        bool canEliminate = (src == nextReg_ - 1 && !chunk_.code.empty()
                             && chunk_.code.back().a == src);
        if (canEliminate) {
            OpCode lastOp = chunk_.code.back().op;
            // Only redirect arithmetic/builtin ops (not LOAD_CONST — constRegCache)
            canEliminate = (lastOp >= OpCode::ADD && lastOp <= OpCode::UPLUS)
                           || (lastOp >= OpCode::EMUL && lastOp <= OpCode::EPOW)
                           || (lastOp >= OpCode::ADD_SS && lastOp <= OpCode::NEG_S)
                           || (lastOp >= OpCode::MULADD && lastOp <= OpCode::EMULSUB)
                           || lastOp == OpCode::CALL_BUILTIN
                           || lastOp == OpCode::ROW_GET
                           || lastOp == OpCode::COL_GET;
        }

        // This node produces a write to lhs — track it for DebugWorkspace
        // regardless of which codegen path we take below.
        markAssigned(lhs->strValue);

        keel::u16 dst;
        if (canEliminate && !varPtr) {
            // First assignment: adopt temp register as the variable.
            // We MUST pin this slot in maxVarReg_ so the compileBlock
            // statement-boundary release does not later free a slot
            // that still holds the variable's value.
            varRegisters_.put(lhs->strValue.clone(), src);
            if (keel::as<keel::i32>(src) + 1 > maxVarReg_)
                maxVarReg_ = keel::as<keel::i32>(src) + 1;
            dst = src;
            // No instruction emitted, no reclaim needed — src IS the variable now
        } else if (canEliminate && varPtr) {
            // Existing variable: redirect last instruction to write to var register
            dst = *varPtr;
            chunk_.code.back().a = dst;
            nextReg_--;  // reclaim temp
            scalarRegs_.reset(src);
        } else {
            // Write site; assignedVars already updated via markAssigned()
            // above — hence the Lookup variant here.
            dst = varRegLookup(lhs->strValue);
            if (src != dst)
                emitAB(OpCode::MOVE, dst, src);
        }
        // Propagate scalar tracking through assignment
        if (scalarRegs_.test(src))
            scalarRegs_.set(dst);
        else
            scalarRegs_.reset(dst);
        if (!mayClear_)
            definedRegs_.set(dst);
        emitUpvalStoreIfShared(lhs->strValue, dst);

        // Display if no semicolon
        if (!node->suppressOutput) {
            keel::i32 nameIdx = addStringConstant(lhs->strValue);
            emitAD(OpCode::DISPLAY, dst, nameIdx);
        }
        return dst;
    }

    // Compound / non-identifier-rooted lvalue (`s.x(2)`, `d(i).a.b`,
    // `c{i}(2)`, `c{i}.f`, …) → general get/set write-back chain.
    if (needsGeneralLValuePath(lhs))
        return compileLValueStore(lhs, node->children[1].get(), -1, node->suppressOutput);

    if (lhs->type == NodeType::INDEX || lhs->type == NodeType::CALL) {
        return compileIndexAssign(node);
    }

    if (lhs->type == NodeType::FIELD_ACCESS) {
        return compileFieldAssign(node);
    }

    if (lhs->type == NodeType::DYNAMIC_FIELD_ACCESS) {
        // s.(expr) = val — child[0]=obj, child[1]=field name expr
        auto *objNode = lhs->children[0].get();
        if (objNode->type != NodeType::IDENTIFIER)
            throw numkit::Error("Compiler: dynamic field assign requires identifier target");
        keel::u16 obj = varRegWrite(objNode->strValue);
        emitUpvalLoadRawIfShared(objNode->strValue, obj);
        keel::u16 val = compileNode(node->children[1].get());
        keel::u16 nameReg = compileNode(lhs->children[1].get());
        emitABC(OpCode::FIELD_SET_DYN, obj, nameReg, val);
        emitUpvalStoreIfShared(objNode->strValue, obj);
        if (!mayClear_)
            definedRegs_.set(obj);
        if (!node->suppressOutput) {
            keel::i32 dispIdx = addStringConstant(objNode->strValue);
            emitAD(OpCode::DISPLAY, obj, dispIdx);
        }
        return obj;
    }

    if (lhs->type == NodeType::CELL_INDEX) {
        return compileCellAssign(node);
    }

    throw numkit::Error("Compiler: unsupported assignment target");
}

keel::u16 Compiler::compileMultiAssign(const ASTNode *node)
{
    // [a, b, c] = func(args)  OR  [a, b] = c{idx}
    // node->returnNames = ["a", "b", "c"]  (~ means ignore)
    // node->children[0] = CALL or CELL_INDEX node
    //
    // Complex-target form ([s.f, a(i), c{j}] = ...) carries an
    // lhsTargets entry per output (nullptr = `~`); outputs are routed
    // through compileStoreLValue instead of a bare var-register write.
    auto *rhsNode = node->children[0].get();
    keel::usize nout = node->returnNames.size();
    const bool complex = !node->lhsTargets.empty();

    // Superclass multi-output call `[a,b] = method@Base(obj)` is handled below
    // (after the distribute lambda is in scope) via compileSuperCall.

    // Allocate destination registers for outputs (simple path only; the
    // complex path materialises outputs at outBase then stores them).
    keel::Array<keel::u16> outRegs;
    if (!complex) {
        for (const auto &name : node->returnNames) {
            if (name == "~")
                outRegs.push_back(tempReg()); // throwaway
            else
                outRegs.push_back(varRegWrite(name));
        }
    }

    // `[x] = <expr>` where the RHS is neither a CALL nor a cell CSL is a
    // single-value bracketed assignment (MATLAB: `[X] = Y` ≡ `X = Y`). The
    // multi-output codegen below assumes the RHS is a CALL and reads
    // callNode->children[0], so a literal/expression RHS would index past the
    // node's children — an out-of-bounds read (access violation). Handle it
    // here as a single assignment to the lone target; >1 targets with a
    // single-valued RHS is "too many outputs".
    if (rhsNode->type != NodeType::CELL_INDEX
        && rhsNode->type != NodeType::CALL) {
        if (nout > 1)
            throw numkit::Error(
                "Compiler: too many output arguments for single-valued "
                "right-hand side");
        keel::u16 src = compileNode(rhsNode);
        // Complex single target (`[s.f] = 5`, `[a(i)] = x`): route the
        // value through the general lvalue store.
        if (complex) {
            if (!node->lhsTargets.empty() && node->lhsTargets[0])
                compileStoreLValue(node->lhsTargets[0].get(), src,
                                   node->suppressOutput);
            return src;
        }
        keel::u16 dst = outRegs.empty() ? src : outRegs[0];
        if (!outRegs.empty() && dst != src)
            emitAB(OpCode::MOVE, dst, src);
        if (scalarRegs_.test(src)) scalarRegs_.set(dst);
        else scalarRegs_.reset(dst);
        if (!mayClear_ && !node->returnNames.empty() && node->returnNames[0] != "~")
            definedRegs_.set(dst);
        if (!node->returnNames.empty() && node->returnNames[0] != "~")
            emitUpvalStoreIfShared(node->returnNames[0], dst);
        if (!node->suppressOutput && !node->returnNames.empty()
            && node->returnNames[0] != "~") {
            keel::i32 nameIdx = addStringConstant(node->returnNames[0]);
            emitAD(OpCode::DISPLAY, dst, nameIdx);
        }
        return dst;
    }

    // Distribute the nout outputs sitting at [outBase, outBase+nout) into
    // their destinations and emit displays. Shared by both RHS shapes.
    auto distribute = [&](keel::u16 outBase) {
        if (complex) {
            for (keel::usize i = 0; i < nout; ++i) {
                const ASTNode *t = node->lhsTargets[i].get();
                if (t)
                    compileStoreLValue(t, outBase + keel::as<keel::u16>(i),
                                       node->suppressOutput);
            }
            return;
        }
        for (keel::usize i = 0; i < nout; ++i) {
            if (outRegs[i] != outBase + i)
                emitAB(OpCode::MOVE, outRegs[i], outBase + keel::as<keel::u16>(i));
            if (i < node->returnNames.size() && node->returnNames[i] != "~") {
                if (!mayClear_)
                    definedRegs_.set(outRegs[i]);
                emitUpvalStoreIfShared(node->returnNames[i], outRegs[i]);
            }
        }
        if (!node->suppressOutput) {
            for (keel::usize i = 0; i < node->returnNames.size(); ++i)
                if (node->returnNames[i] != "~") {
                    keel::i32 nameIdx = addStringConstant(node->returnNames[i]);
                    emitAD(OpCode::DISPLAY, outRegs[i], nameIdx);
                }
        }
    };

    // Cell CSL: [a, b] = c{idx}  (1-D)  or  [a, b] = c{r, cols}  (2-D).
    if (rhsNode->type == NodeType::CELL_INDEX) {
        keel::usize  nidx    = rhsNode->children.size() - 1;
        keel::u16 cellReg = compileNode(rhsNode->children[0].get());

        if (nidx == 2) {
            // 2-D subscript [a,b]=c{r,:} / c{:,j}: resolveIndices per dim + sub2ind.
            // Guard so `end` binds to the cell rows (dim 0) / cols (dim 1).
            IndexContextGuard guard(*this, cellReg, 2);
            keel::u16 rowReg = compileNode(rhsNode->children[1].get());
            guard.setDim(1);
            keel::u16 colReg = compileNode(rhsNode->children[2].get());
            keel::u16 outBase = reserveRegs(nout);
            emit(Instruction::make_abcde(OpCode::CELL_GET_MULTI_2D,
                                         outBase, cellReg, rowReg, colReg,
                                         keel::as<keel::u16>(nout)));
            distribute(outBase);
            if (complex)
                return nout ? outBase : 0;
            return outRegs.empty() ? 0 : outRegs[0];
        }
        if (nidx != 1)  // 3-D+ cell CSL multi-assign — mirror the TreeWalker refusal.
            throw numkit::Error(
                keel::format("Cell CSL with {} indices not supported", nidx).c_str());

        // 1-D subscript [a,b]=c{:} / c{vec}. Guard so `end` binds to the cell numel.
        IndexContextGuard guard(*this, cellReg, 1);
        keel::u16 idxReg = compileNode(rhsNode->children[1].get());

        keel::u16 outBase = reserveRegs(nout);

        emit(Instruction::make_abcde(OpCode::CELL_GET_MULTI,
                                     outBase, cellReg, idxReg, 0,
                                     keel::as<keel::u16>(nout)));

        distribute(outBase);
        if (complex)
            return nout ? outBase : 0;
        return outRegs.empty() ? 0 : outRegs[0];
    }

    auto *callNode = rhsNode;

    // Superclass multi-output method call: [a,b] = method@Base(obj, …).
    // Compiled into the method/ctor chunk so the body runs on the VM (P2).
    if (callNode->children[0]->type == NodeType::SUPERCLASS_REF) {
        keel::u16 outBase = reserveRegs(nout);
        compileSuperCall(callNode, callNode->children[0].get(),
                         keel::as<keel::i32>(outBase), keel::as<keel::u16>(nout));
        distribute(outBase);
        if (complex)
            return nout ? outBase : 0;
        return outRegs.empty() ? 0 : outRegs[0];
    }

    // Dotted multi-output RHS: [a,b] = X.leaf(args). Mirror compileCall's
    // gating so the two shapes route correctly:
    //   • pkg.fn(args), `pkg` NOT a variable → qualified function name on
    //     CALL_MULTI (runtime resolves the namespace / +pkg m-file).
    //   • obj.m(args), root IS a variable → CALL_METHOD_MULTI (runtime
    //     dispatches the class method with nout outputs).
    // (Same split-mode workspace invariant as compileCall.)
    if (callNode->children[0]->type == NodeType::FIELD_ACCESS) {
        const ASTNode *fa = callNode->children[0].get();
        const ASTNode *rootIdent = nullptr;
        keel::String qualified = tryBuildQualifiedName(fa, &rootIdent);
        bool rootIsVar = false;
        if (rootIdent) {
            const keel::String &root = rootIdent->strValue;
            rootIsVar = varRegisters_.contains(root)
                        || upvalueRegs_.contains(root)
                        || (isTopLevel_ && engine_.workspaceEnv().getLocal(root) != nullptr);
        }
        auto compileArgsBlock = [&](keel::u16 &argBaseOut, bool splatCsl) {
            // splatCsl: a brace-index arg (obj.method(c{:})) stays an
            // uncollapsed CSL so the VM handler flattens it at runtime —
            // same split as the single-output CALL_METHOD compile
            // (bugs/closed/core/call-method-multi-no-csl-splat).
            bool anyBrace = false;
            if (splatCsl)
                for (keel::usize i = 1; i < callNode->children.size(); ++i)
                    if (callNode->children[i]->type == NodeType::CELL_INDEX) {
                        anyBrace = true;
                        break;
                    }
            keel::Array<keel::u16> ar;
            ar.reserve(callNode->children.size() - 1);
            for (keel::usize i = 1; i < callNode->children.size(); ++i)
                ar.push_back(anyBrace
                                 ? compileNodeExpand(callNode->children[i].get())
                                 : compileNode(callNode->children[i].get()));
            argBaseOut = nextReg_;
            for (keel::usize i = 0; i < ar.size(); ++i) {
                keel::u16 slot = tempReg();
                if (ar[i] != slot)
                    emitAB(OpCode::MOVE, slot, ar[i]);
            }
            return ar.size();
        };

        if (!qualified.empty() && !rootIsVar
            // MATLAB `gca.Parent.Children(2)`: nothing registered under
            // the dotted name, but the HEAD is a plain callable → the
            // callee is a VALUE (call-then-fields chain, portion 30) and
            // the args index it — fall through to CALL_METHOD_MULTI.
            && !(rootIdent && engine_.hasCallableName(rootIdent->strValue)
                 && !engine_.findClass(rootIdent->strValue)
                 && !engine_.classCtor(rootIdent->strValue)
                 && !engine_.hasExternalFunction(qualified))) {
            keel::u16 argBase = 0;
            keel::usize nargs = compileArgsBlock(argBase, /*splatCsl=*/true);
            keel::u16 outBase = reserveRegs(nout);
            keel::i32 funcIdx = addStringConstant(qualified);
            emit(Instruction::make_abcde(OpCode::CALL_MULTI, outBase, argBase,
                                         keel::as<keel::u16>(nargs), funcIdx,
                                         keel::as<keel::u16>(nout)));
            distribute(outBase);
            if (complex)
                return nout ? outBase : 0;
            return outRegs.empty() ? 0 : outRegs[0];
        }

        // Receiver compiles into a register whether it is a bare variable or
        // an rvalue expression (`f().m()`, `a.b.m()`), so no IDENTIFIER gate:
        // CALL_METHOD_MULTI dispatches on the value in objReg either way (a
        // handle's shared state still propagates through the register copy).
        if (nout <= 65535u && (callNode->children.size() - 1) <= 65535u) {
            keel::u16 objReg = compileNode(fa->children[0].get());
            keel::u16 argBase = 0;
            keel::usize nargs = compileArgsBlock(argBase, /*splatCsl=*/true);
            keel::u16 outBase = reserveRegs(nout);
            keel::i32 nameIdx = addStringConstant(fa->strValue);
            emit(Instruction::make_abcdef(OpCode::CALL_METHOD_MULTI, outBase, objReg,
                                          argBase, nameIdx,
                                          keel::as<keel::u16>(nargs),
                                          keel::as<keel::u16>(nout)));
            distribute(outBase);
            if (complex)
                return nout ? outBase : 0;
            return outRegs.empty() ? 0 : outRegs[0];
        }
    }

    if (callNode->children[0]->type != NodeType::IDENTIFIER) {
        keel::u16 fhReg = compileNode(callNode->children[0].get());
        bool anyBraceArg = false;
        for (keel::usize i = 1; i < callNode->children.size(); ++i)
            if (callNode->children[i]->type == NodeType::CELL_INDEX) {
                anyBraceArg = true;
                break;
            }
        keel::Array<keel::u16> argRegs;
        argRegs.reserve(callNode->children.size() - 1);
        for (keel::usize i = 1; i < callNode->children.size(); ++i) {
            argRegs.push_back(anyBraceArg
                                  ? compileNodeExpand(callNode->children[i].get())
                                  : compileNode(callNode->children[i].get()));
        }
        keel::u16 argBase = nextReg_;
        for (keel::usize i = 0; i < argRegs.size(); ++i) {
            keel::u16 slot = tempReg();
            if (argRegs[i] != slot)
                emitAB(OpCode::MOVE, slot, argRegs[i]);
        }
        if (anyBraceArg) {
            const keel::u16 noutF = keel::as<keel::u16>(keel::max<keel::usize>(nout, 1));
            keel::u16 outBase = reserveRegs(noutF);
            emit(Instruction::make_abcde(OpCode::CALL_INDIRECT_FLATTEN,
                                         outBase, fhReg, argBase,
                                         keel::as<keel::i32>(argRegs.size()),
                                         noutF));
            distribute(outBase);
            if (complex)
                return nout ? outBase : 0;
            return outRegs.empty() ? 0 : outRegs[0];
        }
        keel::u16 outBase = reserveRegs(nout);
        keel::usize callIdx = chunk_.code.size();
        emit(Instruction::make_abcde(OpCode::CALL_INDIRECT_MULTI,
                                     outBase, fhReg, argBase,
                                     keel::as<keel::i32>(argRegs.size()),
                                     keel::as<keel::u16>(nout)));
        recordCallArgNames(callNode, callIdx);
        distribute(outBase);
        if (complex)
            return nout ? outBase : 0;
        return outRegs.empty() ? 0 : outRegs[0];
    }

    // First-class multi-output call args [a,b]=f(x, c{idx}): if any arg is a brace cell-
    // index (a potential CSL, incl. a variable subscript), compile every arg with
    // compileNodeExpand (preserving a CSL) into consecutive registers and emit
    // CALL_FLATTEN_MULTI, which flattens any CSL arg into the runtime arg list and runs
    // the full CALL_MULTI target dispatch. A plain named-function callee only -- a
    // handle/variable callee falls through to the normal path. See csl_first_class.md.
    if (callNode->children[0]->type == NodeType::IDENTIFIER) {
        bool anyBraceArg = false;
        for (keel::usize i = 1; i < callNode->children.size(); ++i)
            if (callNode->children[i]->type == NodeType::CELL_INDEX) { anyBraceArg = true; break; }
        const keel::String &fname = callNode->children[0]->strValue;
        const bool calleeIsVar = varRegisters_.contains(fname)
                                 || upvalueRegs_.contains(fname)
                                 || (isTopLevel_ && engine_.workspaceEnv().getLocal(fname) != nullptr);
        if (anyBraceArg && !calleeIsVar) {
            keel::Array<keel::u16> argRegs;
            for (keel::usize i = 1; i < callNode->children.size(); ++i)
                argRegs.push_back(compileNodeExpand(callNode->children[i].get()));
            const NestedFuncInfo *nit = nestedFuncInfo_.get(fname);
            if (nit) {
                for (const auto &uvName : nit->upvalueNames) {
                    const keel::u16 *boxPtr = allScopeUpvalueBoxRegs_.get(uvName);
                    if (!boxPtr)
                        throw numkit::Error("Compiler: missing upvalue box register");
                    argRegs.push_back(*boxPtr);
                }
            }
            keel::u16 argBase = nextReg_;
            for (keel::usize i = 0; i < argRegs.size(); ++i) {
                keel::u16 slot = tempReg();
                if (argRegs[i] != slot)
                    emitAB(OpCode::MOVE, slot, argRegs[i]);
            }
            keel::u16 outBase = reserveRegs(nout);
            keel::StringRef subName = nit ? keel::StringRef{} : resolveFileSubfunc(fname);
            keel::i32 funcIdx = addStringConstant(
                nit ? nit->compiledName.as_ref()
                    : (!subName.empty() ? subName : fname.as_ref()));
            emit(Instruction::make_abcde(OpCode::CALL_FLATTEN_MULTI, outBase, argBase,
                                         keel::as<keel::u16>(argRegs.size()), funcIdx,
                                         keel::as<keel::u16>(nout)));
            distribute(outBase);
            if (complex)
                return nout ? outBase : 0;
            return outRegs.empty() ? 0 : outRegs[0];
        }
        if (anyBraceArg && calleeIsVar) {
            keel::Array<keel::u16> flatRegs;
            for (keel::usize i = 1; i < callNode->children.size(); ++i)
                flatRegs.push_back(compileNodeExpand(callNode->children[i].get()));
            keel::u16 flatBase = nextReg_;
            for (keel::usize i = 0; i < flatRegs.size(); ++i) {
                keel::u16 slot = tempReg();
                if (flatRegs[i] != slot)
                    emitAB(OpCode::MOVE, slot, flatRegs[i]);
            }
            keel::u16 fhReg = varRegLookup(fname);
            keel::i32 nameIdx = addStringConstant(fname);
            if (const keel::u16 *uv = upvalueRegs_.get(fname))
                emit(Instruction::make_abcde(OpCode::UPVAL_LOAD, fhReg, *uv, 0, nameIdx, 0));
            else
                emit(Instruction::make_abcde(OpCode::ASSERT_DEF, fhReg, fhReg, 0, nameIdx, 1));
            const keel::u16 noutF = keel::as<keel::u16>(keel::max<keel::usize>(nout, 1));
            keel::u16 outBase = reserveRegs(noutF);
            emit(Instruction::make_abcde(OpCode::CALL_INDIRECT_FLATTEN,
                                         outBase, fhReg, flatBase,
                                         keel::as<keel::u16>(flatRegs.size()),
                                         noutF));
            distribute(outBase);
            if (complex)
                return nout ? outBase : 0;
            return outRegs.empty() ? 0 : outRegs[0];
        }
    }

    const keel::String &funcName = callNode->children[0]->strValue;

    bool calleeIsVar = (varRegisters_.contains(funcName)
                        || upvalueRegs_.contains(funcName));
    if (!calleeIsVar && isTopLevel_ && !engine_.isReservedName(funcName)) {
        Value *existing = engine_.getVariable(funcName);
        if (existing && !existing->isUnset() && !existing->isDeleted()) {
            const bool isCallable = existing->isFuncHandle();
            if (isCallable
                || (!engine_.isKnownLeafName(funcName) && !engine_.hasFunction(funcName)))
                calleeIsVar = true;
        }
    }

    // Compile call arguments
    keel::Array<keel::u16> argRegs;
    for (keel::usize i = 1; i < callNode->children.size(); ++i)
        argRegs.push_back(compileNode(callNode->children[i].get()));

    const NestedFuncInfo *nestedIt = (!calleeIsVar) ? nestedFuncInfo_.get(funcName) : nullptr;
    if (nestedIt) {
        for (const auto &uvName : nestedIt->upvalueNames) {
            const keel::u16 *boxPtr = allScopeUpvalueBoxRegs_.get(uvName);
            if (!boxPtr)
                throw numkit::Error("Compiler: missing upvalue box register");
            argRegs.push_back(*boxPtr);
        }
    }

    keel::u16 argBase = nextReg_;
    for (keel::usize i = 0; i < argRegs.size(); ++i) {
        keel::u16 slot = tempReg();
        if (argRegs[i] != slot)
            emitAB(OpCode::MOVE, slot, argRegs[i]);
    }

    // Allocate consecutive registers for output
    keel::u16 outBase = reserveRegs(nout);

    if (calleeIsVar) {
        keel::u16 fhReg = varRegLookup(funcName);
        if (const keel::u16 *uv = upvalueRegs_.get(funcName)) {
            keel::i32 nameIdx = addStringConstant(funcName);
            emit(Instruction::make_abcde(OpCode::UPVAL_LOAD, fhReg, *uv, 0, nameIdx, 0));
        }
        keel::usize callIdx = chunk_.code.size();
        // CALL_INDIRECT_MULTI: a=outBase, b=fhReg, c=argBase, d=nargs, e=nout
        emit(Instruction::make_abcde(OpCode::CALL_INDIRECT_MULTI,
                                     outBase, fhReg, argBase,
                                     keel::as<keel::i32>(argRegs.size()),
                                     keel::as<keel::u16>(nout)));
        recordCallArgNames(callNode, callIdx);
        distribute(outBase);
        if (complex)
            return nout ? outBase : 0;
        return outRegs.empty() ? 0 : outRegs[0];
    }

    keel::StringRef subName = nestedIt ? keel::StringRef{} : resolveFileSubfunc(funcName);
    keel::i32 funcIdx = addStringConstant(
        nestedIt ? nestedIt->compiledName.as_ref()
                 : (!subName.empty() ? subName : funcName.as_ref()));

    // CALL_MULTI: a=outBase, d=funcIdx, b=argBase, c=nargs, e=nout
    keel::usize callMultiIdx = chunk_.code.size();
    emit(Instruction::make_abcde(OpCode::CALL_MULTI,
                                 outBase,
                                 argBase,
                                 keel::as<keel::u16>(argRegs.size()),
                                 funcIdx,
                                 keel::as<keel::u16>(nout)));
    recordCallArgNames(callNode, callMultiIdx);

    distribute(outBase);

    if (complex)
        return nout ? outBase : 0;
    return outRegs.empty() ? 0 : outRegs[0];
}

keel::u16 Compiler::compileBinaryOp(const ASTNode *node)
{
    const keel::String &op = node->strValue;

    // Short-circuit: && and || need special handling
    // (right operand should not be evaluated if left decides result)
    if (op == "&&" || op == "||") {
        keel::u16 dst = tempReg();
        keel::u16 left = compileNode(node->children[0].get());
        emitAB(OpCode::TO_LOGICAL_SCALAR, dst, left);
        keel::usize jumpPos = currentPos();
        emitAD(op == "&&" ? OpCode::JMP_FALSE : OpCode::JMP_TRUE, dst, 0); // placeholder
        // The right operand is conditionally executed: whatever it
        // loads into the const cache is only valid when the jump was
        // NOT taken, so its cache entries must not survive past the
        // merge. Save/restore via move — the right operand compiles
        // against an empty cache (it may emit a duplicate LOAD_CONST,
        // always safe) instead of paying an O(n) map copy per
        // short-circuit op (PVS V836).
        keel::HashMap<keel::i32, keel::u16> savedConsts = keel::move(constRegCache_);
        constRegCache_.clear();
        RegBitset savedScalars{scalarRegs_.words.clone()};
        RegBitset savedDefined{definedRegs_.words.clone()};
        keel::u16 right = compileNode(node->children[1].get());
        emitAB(OpCode::TO_LOGICAL_SCALAR, dst, right);
        patchJump(jumpPos, keel::as<keel::i32>(currentPos()) - keel::as<keel::i32>(jumpPos));
        constRegCache_ = keel::move(savedConsts);
        scalarRegs_ = keel::move(savedScalars);
        scalarRegs_.reset(dst);
        definedRegs_ = keel::move(savedDefined);
        return dst;
    }

    // Element-wise fusion fast path: a binary-rooted idiom (affine `a.*x+b`, …)
    // emits FUSE_EWISE + the normally compiled op as fallback. After the
    // short-circuit ops (never fusable); a matched node has an array operand so
    // it can't constant-fold, so checking here vs. below is equivalent.
    if (keel::i32 r = tryCompileFused(node); r >= 0) return keel::as<keel::u16>(r);

    // Constant folding: both operands are number literals → compute at compile time
    if (node->children[0]->type == NodeType::NUMBER_LITERAL
        && node->children[1]->type == NodeType::NUMBER_LITERAL) {
        keel::f64 lv = node->children[0]->numValue;
        keel::f64 rv = node->children[1]->numValue;
        keel::f64 result;
        bool folded = true;
        if (op == "+")       result = lv + rv;
        else if (op == "-")  result = lv - rv;
        else if (op == "*")  result = lv * rv;
        else if (op == "/")  result = lv / rv;
        // negative base ^ non-integer exp is complex in MATLAB — don't
        // constant-fold to a real NaN; let it run through power() at runtime.
        else if (op == "^")  { if (lv < 0.0 && rv != keel::floor(rv)) folded = false; else result = keel::pow(lv, rv); }
        else if (op == ".*") result = lv * rv;
        else if (op == "./") result = lv / rv;
        else if (op == ".^") { if (lv < 0.0 && rv != keel::floor(rv)) folded = false; else result = keel::pow(lv, rv); }
        else folded = false;
        if (folded) {
            keel::i32 idx = addConstant(result);
            if (const keel::u16 *pr = pinnedConstRegs_.get(idx)) {
                scalarRegs_.set(*pr);
                return *pr;
            }
            if (const keel::u16 *cr = constRegCache_.get(idx)) {
                scalarRegs_.set(*cr);
                return *cr;
            }
            keel::u16 dst = tempReg();
            emitAD(OpCode::LOAD_CONST, dst, idx);
            constRegCache_.put(idx, dst);
            scalarRegs_.set(dst);
            return dst;
        }
    }

    // ── Left-assoc chain spine ────────────────────────────────────
    // `((a+b)+c)+d` recursed one compileBinaryOp level per term; a
    // ~1000-term chain overflows Debug stacks before StackGuard can
    // fire (Release frames happen to fit). Compile the spine
    // iteratively: collect the levels down to the base, then fold
    // upward — the temp-allocation order is identical to the recursive
    // post-order, so codegen is unchanged. Per-level pre-passes:
    // const-fold can't match (a spine level's left is a BINARY_OP, not
    // a literal); fusion idioms need a product-shaped left operand,
    // never a +/- chain, so skipping the per-level fusion check costs
    // nothing today (and fusion is an optimization, never semantics);
    // MULADD fires per level with the accumulated left.
    // (bugs/closed/core/debug-compiler-overflow-crash.md)
    auto unwrapMulTrans = [&](const ASTNode *sub, keel::u8 &outTr) -> const ASTNode * {
        outTr = 0u;
        if (sub && sub->type == NodeType::UNARY_OP && sub->children.size() == 1
            && sub->children[0] && !fusedOperandRegs_.contains(sub)) {
            if (sub->strValue == ".'") {
                outTr = 1u;
                return sub->children[0].get();
            }
            if (sub->strValue == "'") {
                outTr = 2u;
                return sub->children[0].get();
            }
        }
        return sub;
    };

    if (node->children[0]->type == NodeType::BINARY_OP) {
        keel::Array<const ASTNode *> levels;
        const ASTNode *n = node;
        while (n->type == NodeType::BINARY_OP && n->children.size() == 2
               && n->strValue != "&&" && n->strValue != "||"
               && (n == node || !fusedOperandRegs_.contains(n))) {
            levels.push_back(n);
            n = n->children[0].get();
        }
        keel::u8 pendingTransA = 0u;
        const ASTNode *leafNode = (!levels.empty() && levels.back()->strValue == "*")
            ? unwrapMulTrans(n, pendingTransA)
            : n;
        keel::u16 acc = compileNode(leafNode);
        for (keel::usize li = levels.size(); li > 0; --li) {
            const ASTNode *lv = levels[li - 1];
            const keel::String &lOp = lv->strValue;
            const ASTNode *rhs = lv->children[1].get();
            const keel::u8 curTransA = pendingTransA;
            pendingTransA = 0u;
            if ((lOp == "*" || lOp == ".*") && li >= 2) {
                const ASTNode *nextLv = levels[li - 2];
                const ASTNode *nextRhs = nextLv->children[1].get();
                const bool nextRhsIsProd = nextRhs->type == NodeType::BINARY_OP
                                           && (nextRhs->strValue == "*" || nextRhs->strValue == ".*");
                if (nextLv->strValue == "+" && !nextRhsIsProd) {
                    keel::u8 transB = 0u;
                    const ASTNode *rhsMul = (lOp == "*") ? unwrapMulTrans(rhs, transB) : rhs;
                    keel::u16 mulB = compileNode(rhsMul);
                    keel::u16 addend = compileNode(nextRhs);
                    keel::u16 dst = tempReg();
                    OpCode fop = (lOp == ".*") ? OpCode::EMULADD : OpCode::MULADD;
                    const keel::i32 trFlags = (lOp == "*") ? keel::as<keel::i32>(curTransA | (transB << 2u)) : 0;
                    emit(Instruction::make_abcde(fop, dst, addend, acc, trFlags, mulB));
                    if (trFlags == 0 && scalarRegs_.test(addend) && scalarRegs_.test(acc) && scalarRegs_.test(mulB))
                        scalarRegs_.set(dst);
                    acc = dst;
                    --li;
                    continue;
                }
            }
            if ((lOp == "+" || lOp == "-") && rhs->type == NodeType::BINARY_OP
                && (rhs->strValue == "*" || rhs->strValue == ".*")
                && !fusedOperandRegs_.contains(rhs)) {
                acc = emitFusedMulAdd(lOp == "+", rhs, acc);
                continue;
            }
            if (lOp == "*") {
                keel::u8 transB = 0u;
                const ASTNode *rhsUnwrapped = unwrapMulTrans(rhs, transB);
                keel::u16 right = compileNode(rhsUnwrapped);
                if (curTransA != 0u || transB != 0u) {
                    keel::u16 dst = tempReg();
                    emit(Instruction::make_abcde(OpCode::MUL, dst, acc, right, 0,
                                                 keel::as<keel::u16>(curTransA | (transB << 2u))));
                    acc = dst;
                    continue;
                }
                acc = emitPlainBinary(lOp, acc, right);
                continue;
            }
            keel::u16 right = compileNode(rhs);
            acc = emitPlainBinary(lOp, acc, right);
        }
        return acc;
    }

    // Fused multiply-add/sub (loop opt #2): `acc ± a*b` (the rhs is a product)
    // → one MULADD/MULSUB opcode instead of MUL into a temp + ADD/SUB. Collapses
    // MAC chains (filters / polynomials / dot products). The VM keeps a two-step
    // double evaluation, so the result is bit-identical to the unfused form;
    // non-scalar operands fall back to the matching product + sum/diff. Runs
    // after const-fold + vector fusion (tryCompileFused), so those win first.
    if (op == "+" || op == "-") {
        const ASTNode *rhs = node->children[1].get();
        if (rhs->type == NodeType::BINARY_OP
            && (rhs->strValue == "*" || rhs->strValue == ".*")
            && !fusedOperandRegs_.contains(rhs))
            return emitFusedMulAdd(op == "+", rhs, compileNode(node->children[0].get()));
        if (op == "+") {
            const ASTNode *lhsChild = node->children[0].get();
            if (lhsChild->type == NodeType::BINARY_OP
                && (lhsChild->strValue == "*" || lhsChild->strValue == ".*")
                && !fusedOperandRegs_.contains(lhsChild)) {
                // Preserve strict left-to-right operand evaluation order: mulA, mulB, then acc.
                const bool ewise = (lhsChild->strValue == ".*");
                keel::u8 transA = 0u, transB = 0u;
                const ASTNode *aNode = ewise ? lhsChild->children[0].get()
                                             : unwrapMulTrans(lhsChild->children[0].get(), transA);
                const ASTNode *bNode = ewise ? lhsChild->children[1].get()
                                             : unwrapMulTrans(lhsChild->children[1].get(), transB);
                keel::u16 mulA = compileNode(aNode);
                keel::u16 mulB = compileNode(bNode);
                keel::u16 acc  = compileNode(rhs);
                keel::u16 dst  = tempReg();
                OpCode fop = ewise ? OpCode::EMULADD : OpCode::MULADD;
                const keel::i32 trFlags = ewise ? 0 : keel::as<keel::i32>(transA | (transB << 2u));
                emit(Instruction::make_abcde(fop, dst, acc, mulA, trFlags, mulB));
                if (trFlags == 0 && scalarRegs_.test(acc) && scalarRegs_.test(mulA) && scalarRegs_.test(mulB))
                    scalarRegs_.set(dst);
                return dst;
            }
        }
    }

    if (op == "*") {
        keel::u8 transA = 0u, transB = 0u;
        const ASTNode *lhsUnwrapped = unwrapMulTrans(node->children[0].get(), transA);
        const ASTNode *rhsUnwrapped = unwrapMulTrans(node->children[1].get(), transB);
        if (transA != 0u || transB != 0u) {
            keel::u16 left = compileNode(lhsUnwrapped);
            keel::u16 right = compileNode(rhsUnwrapped);
            keel::u16 dst = tempReg();
            emit(Instruction::make_abcde(OpCode::MUL, dst, left, right, 0,
                                         keel::as<keel::u16>(transA | (transB << 2u))));
            return dst;
        }
    }

    keel::u16 left = compileNode(node->children[0].get());
    keel::u16 right = compileNode(node->children[1].get());
    return emitPlainBinary(op, left, right);
}

// Fused multiply-add/sub helper: `acc ± a*b` where `rhs` is the product
// node — compiles its operands and emits one MULADD/MULSUB opcode.
keel::u16 Compiler::emitFusedMulAdd(bool isPlus, const ASTNode *rhs, keel::u16 acc)
{
    const bool ewise = (rhs->strValue == ".*");
    keel::u8 transA = 0u, transB = 0u;
    auto unwrapSub = [&](const ASTNode *sub, keel::u8 &outTr) -> const ASTNode * {
        outTr = 0u;
        if (!ewise && sub && sub->type == NodeType::UNARY_OP && sub->children.size() == 1
            && sub->children[0] && !fusedOperandRegs_.contains(sub)) {
            if (sub->strValue == ".'") { outTr = 1u; return sub->children[0].get(); }
            if (sub->strValue == "'")  { outTr = 2u; return sub->children[0].get(); }
        }
        return sub;
    };
    const ASTNode *aNode = unwrapSub(rhs->children[0].get(), transA);
    const ASTNode *bNode = unwrapSub(rhs->children[1].get(), transB);
    keel::u16 mulA = compileNode(aNode);
    keel::u16 mulB = compileNode(bNode);
    keel::u16 dst  = tempReg();
    OpCode fop = isPlus ? (ewise ? OpCode::EMULADD : OpCode::MULADD)
                        : (ewise ? OpCode::EMULSUB : OpCode::MULSUB);
    const keel::i32 trFlags = ewise ? 0 : keel::as<keel::i32>(transA | (transB << 2u));
    emit(Instruction::make_abcde(fop, dst, acc, mulA, trFlags, mulB));
    if (trFlags == 0 && scalarRegs_.test(acc) && scalarRegs_.test(mulA) && scalarRegs_.test(mulB))
        scalarRegs_.set(dst);
    return dst;
}

// The plain (unfused, unfolded) binary-op tail: opcode selection over
// already-compiled operand registers, emit, scalar-result tracking.
keel::u16 Compiler::emitPlainBinary(keel::StringRef op, keel::u16 left, keel::u16 right)
{
    keel::u16 dst = tempReg();
    bool bothScalar = scalarRegs_.test(left) && scalarRegs_.test(right);

    OpCode opcode;
    if (op == "+")
        opcode = bothScalar ? OpCode::ADD_SS : OpCode::ADD;
    else if (op == "-")
        opcode = bothScalar ? OpCode::SUB_SS : OpCode::SUB;
    else if (op == "*")
        opcode = bothScalar ? OpCode::MUL_SS : OpCode::MUL;
    else if (op == "/")
        opcode = bothScalar ? OpCode::RDIV_SS : OpCode::RDIV;
    else if (op == "\\")
        opcode = OpCode::LDIV;
    else if (op == "^")
        opcode = bothScalar ? OpCode::POW_SS : OpCode::POW;
    else if (op == ".*")
        opcode = bothScalar ? OpCode::MUL_SS : OpCode::EMUL;
    else if (op == "./")
        opcode = bothScalar ? OpCode::RDIV_SS : OpCode::ERDIV;
    else if (op == ".\\")
        opcode = OpCode::ELDIV;
    else if (op == ".^")
        opcode = bothScalar ? OpCode::POW_SS : OpCode::EPOW;
    else if (op == "==")
        opcode = OpCode::EQ;
    else if (op == "~=")
        opcode = OpCode::NE;
    else if (op == "<")
        opcode = OpCode::LT;
    else if (op == ">")
        opcode = OpCode::GT;
    else if (op == "<=")
        opcode = OpCode::LE;
    else if (op == ">=")
        opcode = OpCode::GE;
    else if (op == "&")
        opcode = OpCode::AND;
    else if (op == "|")
        opcode = OpCode::OR;
    else
        throw numkit::Error(
            keel::format("Compiler: unsupported binary operator '{}'", op).c_str());

    emitABC(opcode, dst, left, right);
    // Scalar-specialized ops produce scalar results
    if (bothScalar && (opcode == OpCode::ADD_SS || opcode == OpCode::SUB_SS
                       || opcode == OpCode::MUL_SS || opcode == OpCode::RDIV_SS
                       || opcode == OpCode::POW_SS))
        scalarRegs_.set(dst);
    return dst;
}

keel::u16 Compiler::compileUnaryOp(const ASTNode *node)
{
    const keel::String &op = node->strValue;

    // Constant folding: -<number> → load negated constant directly
    if (op == "-" && node->children[0]->type == NodeType::NUMBER_LITERAL) {
        keel::i32 idx = addConstant(-node->children[0]->numValue);
        if (const keel::u16 *cr = constRegCache_.get(idx)) {
            scalarRegs_.set(*cr);
            return *cr;
        }
        keel::u16 dst = tempReg();
        emitAD(OpCode::LOAD_CONST, dst, idx);
        constRegCache_.put(idx, dst);
        scalarRegs_.set(dst);
        return dst;
    }

    // Paired-transpose JIT fast-path: `(f(args...)).'` / `(f(args...))'` where >= 1
    // argument is `X.'` / `X'`. Evaluates untransposed arguments once, attempts zero-
    // transpose unit-stride native JIT dispatch (`CALL_TRANSPOSED_TRY`), and falls
    // back seamlessly to in-place `TRANSPOSE + CALL + TRANSPOSE` when declined.
    if ((op == ".'" || op == "'") && !mayInjectVars_ && !node->children.empty()
        && node->children[0] && node->children[0]->type == NodeType::CALL) {
        const ASTNode *callNode = node->children[0].get();
        if (callNode->children.size() >= 2 && callNode->children.size() <= 16
            && callNode->children[0] && callNode->children[0]->type == NodeType::IDENTIFIER) {
            const keel::String &fn = callNode->children[0]->strValue;
            const keel::usize nargs = callNode->children.size() - 1;
            const bool calleeIsVar =
                varRegisters_.contains(fn) || upvalueRegs_.contains(fn)
                || nestedFuncInfo_.contains(fn)
                || (isTopLevel_ && !engine_.isReservedName(fn)
                    && engine_.getVariable(fn) != nullptr);
            const keel::StringRef fileSub = calleeIsVar ? keel::StringRef{} : resolveFileSubfunc(fn);
            const bool specialCmd =
                (fn == "who" || fn == "whos" || fn == "clear" || fn == "eval"
                 || fn == "evalin" || fn == "assignin" || fn == "load");
            const bool isFastBuiltin =
                fileSub.empty() && resolveBuiltinId(fn, nargs) != FastBuiltinId::None;
            if (!calleeIsVar && !specialCmd && !isFastBuiltin) {
                bool argsOk = true;
                keel::u16 transMask = 0;
                keel::u16 ctransMask = 0;
                keel::usize numTransposed = 0;
                for (keel::usize k = 0; k < nargs; ++k) {
                    const ASTNode *arg = callNode->children[k + 1].get();
                    if (!arg || arg->type == NodeType::CELL_INDEX || refsTopLevelEnd(arg)) {
                        argsOk = false;
                        break;
                    }
                    if (arg->type == NodeType::UNARY_OP && arg->children.size() == 1
                        && arg->children[0]
                        && (arg->strValue == ".'" || arg->strValue == "'")) {
                        transMask |= keel::as<keel::u16>(1u << k);
                        if (arg->strValue == "'")
                            ctransMask |= keel::as<keel::u16>(1u << k);
                        ++numTransposed;
                    }
                }
                if (argsOk && numTransposed >= 1) {
                    keel::Array<keel::u16> argRegs;
                    argRegs.reserve(nargs);
                    for (keel::usize k = 0; k < nargs; ++k) {
                        const ASTNode *arg = callNode->children[k + 1].get();
                        if ((transMask & keel::as<keel::u16>(1u << k)) != 0)
                            argRegs.push_back(compileNode(arg->children[0].get()));
                        else
                            argRegs.push_back(compileNode(arg));
                    }
                    const keel::u16 argBase = nextReg_;
                    for (keel::usize k = 0; k < nargs; ++k) {
                        const keel::u16 slot = tempReg();
                        if (argRegs[k] != slot)
                            emitAB(OpCode::MOVE, slot, argRegs[k]);
                    }
                    const keel::u16 dst = tempReg();
                    const keel::StringRef callTarget = fileSub.empty() ? fn.as_ref() : fileSub;
                    const keel::String    taggedName = keel::format("{}#T", callTarget);
                    const keel::i32 taggedIdx = addStringConstant(taggedName);
                    const keel::i32 funcIdx   = addStringConstant(callTarget);
                    emit(Instruction::make_abcdef(
                        OpCode::CALL_TRANSPOSED_TRY, dst, argBase,
                        keel::as<keel::u16>(nargs), taggedIdx, transMask,
                        keel::as<keel::u16>(numTransposed + 2)));
                    for (keel::usize k = 0; k < nargs; ++k) {
                        if ((transMask & keel::as<keel::u16>(1u << k)) != 0) {
                            const keel::u16 rSlot = keel::as<keel::u16>(argBase + k);
                            emitAB((ctransMask & keel::as<keel::u16>(1u << k))
                                       ? OpCode::CTRANSPOSE
                                       : OpCode::TRANSPOSE,
                                   rSlot, rSlot);
                        }
                    }
                    const keel::usize callIdx = chunk_.code.size();
                    emit(Instruction::make_abcde(
                        OpCode::CALL, dst, argBase, keel::as<keel::u16>(nargs), funcIdx, 1));
                    recordCallArgNames(callNode, callIdx);
                    emitAB(op == "'" ? OpCode::CTRANSPOSE : OpCode::TRANSPOSE, dst, dst);
                    return dst;
                }
            }
        }
    }

    keel::u16 src = compileNode(node->children[0].get());
    keel::u16 dst = tempReg();

    if (op == "-") {
        if (scalarRegs_.test(src)) {
            emitAB(OpCode::NEG_S, dst, src);
            scalarRegs_.set(dst);
        } else {
            emitAB(OpCode::NEG, dst, src);
        }
    } else if (op == "+")
        emitAB(OpCode::UPLUS, dst, src);
    else if (op == "~")
        emitAB(OpCode::NOT, dst, src);
    else if (op == "'")
        emitAB(OpCode::CTRANSPOSE, dst, src);
    else if (op == ".'")
        emitAB(OpCode::TRANSPOSE, dst, src);
    else
        throw numkit::Error(
            keel::format("Compiler: unsupported unary operator '{}'", op).c_str());

    return dst;
}

keel::u16 Compiler::compileExprStmt(const ASTNode *node)
{
    auto *child = node->children[0].get();

    // Expression statements are nargout=0 context for top-level calls —
    // functions should not produce output values (tic, figure, fprintf, etc.).
    // Non-call expressions (e.g. `1 + numel(dir(p))`) evaluate operands in
    // value context (nargout=1).
    const keel::u16 stmtNargout =
        node->captureResult
            ? 1
            : ((child->type == NodeType::CALL || child->type == NodeType::COMMAND_CALL) ? 0 : 1);
    struct NargoutGuard
    {
        keel::u16 &ref;
        keel::u16 saved;
        NargoutGuard(keel::u16 &r, keel::u16 v)
            : ref(r)
            , saved(r)
        {
            ref = v;
        }
        ~NargoutGuard() { ref = saved; }
    } nargoutGuard(nargoutContext_, stmtNargout);

    // MATLAB display / ans rule:
    //   - A bare read of a user variable (`v` on a line by itself) displays
    //     using the variable's own name and does NOT overwrite `ans`.
    //   - Any other expression (`5+3`, `sin(0.5)`, `pi`, function call, …)
    //     stores its result into `ans` and displays with the label "ans".
    //   - Display happens only when the statement isn't suppressed by `;`;
    //     the `ans` store happens regardless.
    //
    // "User variable" is classified by storage location, not by varRegisters_
    // (preImport brings even built-ins into the chunk's register file now,
    // so we can't use that as the signal). Instead:
    //   - At top level, ask the base workspace directly: getLocal() returns
    //     non-null only for actual workspace locals, never for the
    //     inherited constantsEnv_ entries (pi, eps, …). A shadow
    //     (`pi = 5; pi`) therefore counts as a user variable.
    //   - Inside a function, varRegisters_ holds params + locals + preImport
    //     constants; exclude the reserved names so pi/nargin/… still hit
    //     the ans path.
    bool bareUserVar = false;
    keel::StringRef displayName;
    if (child->type == NodeType::IDENTIFIER) {
        const keel::String &name = child->strValue;
        if (isTopLevel_) {
            Value *local = engine_.workspaceEnv().getLocal(name);
            if (local && !local->isUnset() && !local->isDeleted())
                bareUserVar = true; // empty `[]` is a defined value: `x=[]; x` shows x, not ans
        } else {
            if ((varRegisters_.contains(name) || upvalueRegs_.contains(name))
                && !engine_.isReservedName(name))
                bareUserVar = true;
        }
        if (bareUserVar)
            displayName = name.as_ref();
    }

    if (!bareUserVar && child->type == NodeType::IDENTIFIER) {
        const keel::String &name = child->strValue;
        bool isKnownVar = varRegisters_.contains(name) || upvalueRegs_.contains(name);

        // Also check workspaceEnv for variables from previous eval() calls
        if (!isKnownVar && isTopLevel_ && !engine_.isReservedName(name)) {
            Value *existing = engine_.getVariable(name);
            if (existing && !existing->isUnset() && !existing->isDeleted())
                isKnownVar = true;
        }

        if (!isKnownVar) {
            if (const NestedFuncInfo *nit = nestedFuncInfo_.get(name)) {
                keel::u16 argBase = keel::as<keel::u16>(nextReg_);
                for (const auto &uvName : nit->upvalueNames) {
                    keel::u16 slot = tempReg();
                    const keel::u16 *boxPtr = allScopeUpvalueBoxRegs_.get(uvName);
                    if (!boxPtr)
                        throw numkit::Error("Compiler: missing upvalue box register");
                    keel::u16 boxReg = *boxPtr;
                    if (boxReg != slot)
                        emitAB(OpCode::MOVE, slot, boxReg);
                }
                keel::u16 dst = tempReg();
                keel::i32 funcIdx = addStringConstant(nit->compiledName);
                emit(Instruction::make_abcde(OpCode::CALL, dst, argBase,
                                             keel::as<keel::u16>(nit->upvalueNames.size()),
                                             funcIdx, node->captureResult ? 1 : 0));
                if (node->captureResult)
                    return dst;
                if (!node->suppressOutput) {
                    keel::i32 nameIdx = addStringConstant("ans");
                    emitAD(OpCode::DISPLAY, dst, nameIdx);
                }
                keel::u16 ansReg = varRegWrite("ans");
                emitABC(OpCode::COLLAPSE, ansReg, dst, 1);
                emitUpvalStoreIfShared("ans", ansReg);
                return ansReg;
            }
            if (const keel::StringRef sub = resolveFileSubfunc(name);
                !sub.empty() && !mayInjectVars_) {
                keel::u16 argBase = nextReg_;
                keel::u16 dst = tempReg();
                keel::i32 funcIdx = addStringConstant(sub);
                emit(Instruction::make_abcde(OpCode::CALL, dst, argBase, 0,
                                             funcIdx, node->captureResult ? 1 : 0));
                if (node->captureResult)
                    return dst;
                if (!node->suppressOutput) {
                    keel::i32 nameIdx = addStringConstant("ans");
                    emitAD(OpCode::DISPLAY, dst, nameIdx);
                }
                keel::u16 ansReg = varRegWrite("ans");
                emitABC(OpCode::COLLAPSE, ansReg, dst, 1);
                emitUpvalStoreIfShared("ans", ansReg);
                return ansReg;
            }
        }

        bool knownCallable = !isKnownVar && !mayInjectVars_
            && (engine_.isKnownLeafName(name) || engine_.hasFunction(name));
        if (!isKnownVar && !mayInjectVars_ && !knownCallable) {
            // lookupUserFunction may register a script or classdef .m file as an
            // external callable while returning nullptr; re-check hasFunction after.
            if (engine_.lookupUserFunction(name, &engine_.workspaceEnv()) != nullptr
                || engine_.hasFunction(name)) {
                knownCallable = true;
            }
        }
        if (knownCallable) {
            // Workspace builtins inside functions -> opcodes (statement nargout=0 only)
            if (!isTopLevel_ && !node->captureResult) {
                if (name == "who") {
                    emitAB(OpCode::WHO, 0, 0);
                    return tempReg();
                }
                if (name == "whos") {
                    emitAB(OpCode::WHOS, 0, 0);
                    return tempReg();
                }
                if (name == "clear") {
                    for (auto [vname, reg] : varRegisters_) {
                        if (!engine_.isReservedName(vname)) {
                            emitA(OpCode::CLEAR_VAR, reg);
                            emitUpvalStoreIfShared(vname, reg);
                        }
                    }
                    if (!mayInjectVars_)
                        return tempReg();
                }
                if (name == "exist") {
                    // exist (no args) — error, but let it go to CALL
                }
            } else if (name == "clear") {
                for (auto [vname, reg] : varRegisters_) {
                    if (!engine_.isReservedName(vname)) {
                        emitA(OpCode::CLEAR_VAR, reg);
                        emitUpvalStoreIfShared(vname, reg);
                    }
                }
            }

            // Compile as zero-arg CALL (nargout=1 when result is captured by eval/evalin).
            keel::u16 argBase = nextReg_;
            keel::u16 dst = tempReg();
            keel::i32 funcIdx = addStringConstant(name);
            emit(Instruction::make_abcde(OpCode::CALL, dst, argBase, 0, funcIdx,
                                         node->captureResult ? 1 : 0));
            if (node->captureResult)
                return dst;

            // Anonymous call result -> bind to `ans` (preserving prior `ans` if void).
            if (!node->suppressOutput) {
                keel::i32 nameIdx = addStringConstant("ans");
                emitAD(OpCode::DISPLAY, dst, nameIdx);
            }
            keel::u16 ansReg = varRegWrite("ans");
            emitABC(OpCode::COLLAPSE, ansReg, dst, 1);
            emitUpvalStoreIfShared("ans", ansReg);
            return ansReg;
        }
    }

    keel::u16 reg = compileNodeExpand(child);

    if (bareUserVar) {
        if (!node->suppressOutput) {
            keel::i32 nameIdx = addStringConstant(displayName);
            emitAD(OpCode::DISPLAY, reg, nameIdx);
        }
        return reg;
    }

    if (node->captureResult) {
        keel::u16 dst = tempReg();
        emitABC(OpCode::COLLAPSE, dst, reg, 1);
        return dst;
    }

    if (!node->suppressOutput) {
        keel::i32 nameIdx = addStringConstant("ans");
        emitAD(OpCode::DISPLAY, reg, nameIdx);
    }
    keel::u16 ansReg = varRegWrite("ans");
    emitABC(OpCode::COLLAPSE, ansReg, reg, 1);
    emitUpvalStoreIfShared("ans", ansReg);
    return ansReg;
}

// ============================================================
} // namespace numkit
