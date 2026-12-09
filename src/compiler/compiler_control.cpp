// src/compiler/compiler_control.cpp
// Block and control-flow statement compilation.
#include <keel/core.h>
#include <keel/algo.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/utf8.h>
#include "compiler/compiler.hpp"
#include "compiler/compiler_internal.hpp"
#include "engine/stack_guard.hpp"
#include "vm/vm.hpp"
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
                    if (extractPermVec(r0->children[2].get(), pIn)
                        && extractPermVec(r2->children[2].get(), pOut)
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
                                permDigits.push_back(keel::as<char>('0' + ax));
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

// Phase 2: Control flow
// ============================================================

keel::u16 Compiler::compileIf(const ASTNode *node)
{
    constRegCache_.clear(); scalarRegs_.reset(); // branches may skip LOAD_CONST
    // branches: Array<ASTBranch{cond, body}>
    // elseBranch: optional else body
    //
    // Compiled as:
    //   eval cond1
    //   JMP_FALSE cond1 → L_next1
    //   body1
    //   JMP → L_end
    // L_next1:
    //   eval cond2
    //   JMP_FALSE cond2 → L_next2
    //   body2
    //   JMP → L_end
    // L_next2:
    //   else body
    // L_end:

    keel::Array<keel::usize> endJumps; // positions of JMP → L_end
    RegBitset savedDefined{definedRegs_.words.clone()};

    for (keel::usize i = 0; i < node->branches.size(); ++i) {
        const auto &branch = node->branches[i];

        // Clear cache: previous branch body may have been skipped
        constRegCache_.clear(); scalarRegs_.reset();
        definedRegs_.words = savedDefined.words.clone();
        // Compile condition
        keel::u16 condReg = compileNode(branch.cond.get());

        // JMP_FALSE to next branch (placeholder)
        keel::usize skipPos = currentPos();
        emitAD(OpCode::JMP_FALSE, condReg, 0);

        // Compile body
        compileNode(branch.body.get());

        // JMP to end (skip remaining branches) — unless this is the last branch with no else
        if (i < node->branches.size() - 1 || node->elseBranch) {
            endJumps.push_back(currentPos());
            emitD(OpCode::JMP, 0); // placeholder
        }

        // Patch the JMP_FALSE to jump here (next branch)
        patchJump(skipPos, currentPos() - skipPos);
    }

    // Compile else branch if present
    if (node->elseBranch) {
        constRegCache_.clear(); scalarRegs_.reset();
        definedRegs_.words = savedDefined.words.clone();
        compileNode(node->elseBranch.get());
    }

    // Emit NOP for the 'end' keyword so breakpoints on it fire
    keel::usize endNopPos = currentPos();
    if (node->endLine > 0) {
        currentLoc_ = {node->endLine, 1};
        emitNone(OpCode::NOP);
    }

    // Patch all end jumps to the NOP (all branches converge here)
    for (keel::usize pos : endJumps) {
        patchJump(pos, endNopPos - pos);
    }

    constRegCache_.clear(); scalarRegs_.reset(); // don't know which branch ran
    definedRegs_ = keel::move(savedDefined);
    return 0;
}

// ============================================================
// Switch/case
// ============================================================
keel::u16 Compiler::compileSwitch(const ASTNode *node)
{
    constRegCache_.clear(); scalarRegs_.reset();
    // AST: children[0] = switch expression
    //      branches = Array<ASTBranch{case_expr, case_body}>
    //      elseBranch = otherwise body (optional)
    //
    // Compiled as chain of EQ + JMP_FALSE (like if/elseif):
    //   eval switch_val → rSV
    //   eval case1_val → rCV
    //   EQ rCmp, rSV, rCV
    //   JMP_FALSE rCmp → L_next1
    //   body1
    //   JMP → L_end
    // L_next1:
    //   eval case2_val → rCV
    //   EQ rCmp, rSV, rCV
    //   JMP_FALSE rCmp → L_next2
    //   body2
    //   JMP → L_end
    // L_next2:
    //   otherwise body
    // L_end:

    // Compile switch expression
    keel::u16 switchReg = compileNode(node->children[0].get());

    // Temp register for comparison result
    keel::u16 cmpReg = tempReg();

    keel::Array<keel::usize> endJumps;
    RegBitset savedDefined{definedRegs_.words.clone()};

    for (keel::usize i = 0; i < node->branches.size(); ++i) {
        const auto &branch = node->branches[i];
        const auto &caseExpr = branch.cond;
        const auto &caseBody = branch.body;
        definedRegs_.words = savedDefined.words.clone();

        if (caseExpr->type == NodeType::CELL_LITERAL) {
            // Cell case {val1, val2, ...}: match if switchReg == any element
            // Get cell elements: may be wrapped in a BLOCK child
            const keel::Array<ASTNodePtr> *elements = &caseExpr->children;
            if (caseExpr->children.size() == 1 && caseExpr->children[0]->type == NodeType::BLOCK) {
                elements = &caseExpr->children[0]->children;
            }

            // Compile: cmpReg = (sv==el1) | (sv==el2) | ...
            keel::u16 tmpCmp = tempReg();
            // Start with false
            keel::i32 zeroIdx = addConstant(0.0);
            emitAD(OpCode::LOAD_CONST, cmpReg, zeroIdx);

            for (keel::usize ei = 0; ei < elements->size(); ++ei) {
                keel::u16 elReg = compileNode((*elements)[ei].get());
                Instruction swEq{};
                swEq.op = OpCode::EQ;
                swEq.a  = tmpCmp;
                swEq.b  = switchReg;
                swEq.c  = elReg;
                swEq.e  = 1u;
                emit(swEq);
                emitABC(OpCode::OR, cmpReg, cmpReg, tmpCmp);
            }
        } else {
            // Simple case: switch case value comparison (e=1 -> char/string strcmp, else ==)
            keel::u16 caseReg = compileNode(caseExpr.get());
            Instruction swEq{};
            swEq.op = OpCode::EQ;
            swEq.a  = cmpReg;
            swEq.b  = switchReg;
            swEq.c  = caseReg;
            swEq.e  = 1u;
            emit(swEq);
        }

        // JMP_FALSE to next case
        keel::usize skipPos = currentPos();
        emitAD(OpCode::JMP_FALSE, cmpReg, 0);

        // Compile case body
        compileNode(caseBody.get());

        // JMP to end
        if (i < node->branches.size() - 1 || node->elseBranch) {
            endJumps.push_back(currentPos());
            emitD(OpCode::JMP, 0);
        }

        // Patch JMP_FALSE
        patchJump(skipPos, currentPos() - skipPos);
    }

    // Compile otherwise
    if (node->elseBranch) {
        definedRegs_.words = savedDefined.words.clone();
        compileNode(node->elseBranch.get());
    }

    // Emit NOP for the 'end' keyword so breakpoints on it fire
    keel::usize endNopPos = currentPos();
    if (node->endLine > 0) {
        currentLoc_ = {node->endLine, 1};
        emitNone(OpCode::NOP);
    }

    // Patch end jumps
    for (keel::usize pos : endJumps) {
        patchJump(pos, endNopPos - pos);
    }

    definedRegs_ = keel::move(savedDefined);
    return 0;
}

// ============================================================
// Try/catch
// ============================================================
keel::u16 Compiler::compileTryCatch(const ASTNode *node)
{
    constRegCache_.clear(); scalarRegs_.reset();
    // AST: children[0] = try body
    //      children[1] = catch body (optional)
    //      strValue = catch variable name (e.g. "e")
    //
    // Compiled as:
    //   TRY_BEGIN catchOffset, exReg
    //   ... try body ...
    //   TRY_END
    //   JMP → L_end
    // L_catch:
    //   ... catch body ...
    // L_end:

    RegBitset savedDefined{definedRegs_.words.clone()};

    // Register for exception variable (if named)
    keel::u16 exReg = 0;
    if (!node->strValue.empty()) {
        exReg = varRegWrite(node->strValue);
    } else {
        exReg = tempReg();
    }

    // TRY_BEGIN: d = catchOffset (placeholder), a = exReg
    keel::usize tryBeginPos = currentPos();
    emitAD(OpCode::TRY_BEGIN, exReg, 0);

    // Compile try body (track activeTryDepth_ so break/continue inside try pop TRY_END)
    {
        struct TryDepthGuard {
            keel::i32 &depth;
            explicit TryDepthGuard(keel::i32 &d) : depth(d) { ++depth; }
            ~TryDepthGuard() { --depth; }
        } tryDepthGuard(activeTryDepth_);
        compileNode(node->children[0].get());
    }

    // TRY_END
    emitA(OpCode::TRY_END, 0);

    // JMP past catch body
    keel::usize endJmpPos = currentPos();
    emitD(OpCode::JMP, 0);

    // Patch TRY_BEGIN to jump here on exception
    patchJump(tryBeginPos, currentPos() - tryBeginPos);

    // Compile catch body
    definedRegs_.words = savedDefined.words.clone();
    if (!node->strValue.empty()) {
        if (!mayClear_)
            definedRegs_.set(exReg);
        emitUpvalStoreIfShared(node->strValue, exReg);
    }
    if (node->children.size() > 1) {
        compileNode(node->children[1].get());
    }
    definedRegs_ = keel::move(savedDefined);

    // Emit NOP for the 'end' keyword so breakpoints on it fire
    keel::usize endNopPos = currentPos();
    if (node->endLine > 0) {
        currentLoc_ = {node->endLine, 1};
        emitNone(OpCode::NOP);
    }

    // Patch JMP to end (land on NOP)
    patchJump(endJmpPos, endNopPos - endJmpPos);

    return 0;
}

keel::u16 Compiler::compileWhile(const ASTNode *node)
{
    constRegCache_.clear(); scalarRegs_.reset();
    // children[0] = condition, children[1] = body
    //
    // L_start:
    //   eval condition
    //   JMP_FALSE → L_end
    //   body
    //   JMP → L_start
    // L_end:

    loopStack_.push_back(LoopContext{{}, {}, false, activeTryDepth_});

    keel::usize loopStart = currentPos();

    // Compile condition
    const keel::i32 condMark = nextReg_;
    keel::u16 condReg = compileNode(node->children[0].get());

    // JMP_FALSE to end (placeholder)
    keel::usize exitPos = currentPos();
    emitAD(OpCode::JMP_FALSE, condReg, 0);

    const keel::i32 condFloor = condMark > maxVarReg_ ? condMark : maxVarReg_;
    if (nextReg_ > condFloor)
        nextReg_ = condFloor;

    // Compile body
    RegBitset savedDefined{definedRegs_.words.clone()};
    compileNode(node->children[1].get());
    definedRegs_ = keel::move(savedDefined);

    // Patch continue targets → jump to loopStart (re-evaluate condition)
    for (keel::usize pos : loopStack_.back().continuePatches) {
        patchJump(pos, loopStart - pos);
    }

    // Emit source location for the 'end' keyword so breakpoints on it fire
    if (node->endLine > 0)
        currentLoc_ = {node->endLine, 1};

    // JMP back to start
    emitD(OpCode::JMP, keel::as<keel::i32>(loopStart) - keel::as<keel::i32>(currentPos()));

    // Patch JMP_FALSE exit
    patchJump(exitPos, currentPos() - exitPos);

    // Patch break targets → jump to here (after loop)
    for (keel::usize pos : loopStack_.back().breakPatches) {
        patchJump(pos, currentPos() - pos);
    }

    loopStack_.pop_back();
    constRegCache_.clear(); scalarRegs_.reset(); // body constants may not have executed
    return 0;
}

keel::u16 Compiler::compileBreak(const ASTNode * /*node*/)
{
    if (loopStack_.empty())
        throw numkit::Error("Compiler: break outside of loop");

    keel::i32 triesToPop = activeTryDepth_ - loopStack_.back().tryDepthAtEntry;
    for (keel::i32 i = 0; i < triesToPop; ++i)
        emitA(OpCode::TRY_END, 0);

    if (loopStack_.back().isForLoop) {
        emitA(OpCode::NOP, 1);
    }

    loopStack_.back().breakPatches.push_back(currentPos());
    emitD(OpCode::JMP, 0);
    return 0;
}

keel::u16 Compiler::compileContinue(const ASTNode * /*node*/)
{
    if (loopStack_.empty())
        throw numkit::Error("Compiler: continue outside of loop");
    keel::i32 triesToPop = activeTryDepth_ - loopStack_.back().tryDepthAtEntry;
    for (keel::i32 i = 0; i < triesToPop; ++i)
        emitA(OpCode::TRY_END, 0);
    loopStack_.back().continuePatches.push_back(currentPos());
    emitD(OpCode::JMP, 0);
    return 0;
}

keel::u16 Compiler::compileFor(const ASTNode *node)
{
    // node->strValue = loop variable name
    // children[0] = range expression
    // children[1] = body
    //
    // Compiled as:
    //   eval range → rangeReg
    //   FOR_INIT varReg, rangeReg, endOffset(placeholder)
    // L_body:
    //   body
    // L_continue:
    //   FOR_NEXT varReg, backOffset  (jumps to L_body or falls through)
    // L_end:

    // Fast path: `for v = a:b` and `for v = a:s:b` — emit FOR_INIT_RANGE
    // directly so the colon range never gets materialised. Saves an
    // 8N-byte heap allocation for the common `for i = 1:N` numeric loop.
    // Bare ":" (no children) is the colon-all marker; falls through to
    // the general path.
    const ASTNode *rangeNode = node->children[0].get();
    const bool isColonRange = rangeNode->type == NodeType::COLON_EXPR
                              && (rangeNode->children.size() == 2
                                  || rangeNode->children.size() == 3);

    // Compile range expression(s) FIRST — they emit LOAD_CONST etc.
    // Then capture forInitPos so the patchJump after the body targets
    // the FOR_INIT[_RANGE] instruction itself, not whatever range
    // emission ended up first in the bytecode.
    keel::u16 startReg = 0, stopReg = 0, stepReg = kInvalidReg, rangeReg = 0;
    if (isColonRange) {
        startReg = compileNode(rangeNode->children[0].get());
        if (rangeNode->children.size() == 2) {
            stopReg = compileNode(rangeNode->children[1].get());
            stepReg = kInvalidReg;  // sentinel: implicit step=1
        } else {
            stepReg = compileNode(rangeNode->children[1].get());
            stopReg = compileNode(rangeNode->children[2].get());
        }
    } else {
        rangeReg = compileNode(rangeNode);
    }
    keel::u16 vReg = varRegWrite(node->strValue);
    loopStack_.push_back(LoopContext{{}, {}, true, activeTryDepth_});

    keel::usize forInitPos = currentPos();
    if (isColonRange) {
        // FOR_INIT_RANGE: a=vReg, b=start, c=stop, d=endOffset, e=step (or 0xFF)
        emit(Instruction::make_abcde(OpCode::FOR_INIT_RANGE,
                                     vReg, startReg, stopReg, 0, stepReg));
        scalarRegs_.set(vReg);
    } else {
        // FOR_INIT: a=varReg, b=rangeReg, d=endOffset(placeholder)
        emit(Instruction::make_abd(OpCode::FOR_INIT, vReg, rangeReg, 0));
        if (rangeNode->type == NodeType::COLON_EXPR)
            scalarRegs_.set(vReg);
    }

    keel::usize bodyStart = currentPos();
    emitUpvalStoreIfShared(node->strValue, vReg);

    // Compile body
    RegBitset savedDefined{definedRegs_.words.clone()};
    if (!mayClear_)
        definedRegs_.set(vReg);
    compileNode(node->children[1].get());
    definedRegs_ = keel::move(savedDefined);

    // Patch continue targets -> jump to FOR_NEXT
    keel::usize forNextPos = currentPos();
    for (keel::usize pos : loopStack_.back().continuePatches) {
        patchJump(pos, forNextPos - pos);
    }

    // Emit source location for the 'end' keyword so breakpoints on it fire
    if (node->endLine > 0)
        currentLoc_ = {node->endLine, 1};

    emitAD(OpCode::FOR_NEXT, vReg, 0);
    chunk_.code.back().d =
        keel::as<keel::i32>(bodyStart) - keel::as<keel::i32>(currentPos() - 1);

    // Patch FOR_INIT endOffset -> jump past FOR_NEXT
    patchJump(forInitPos, currentPos() - forInitPos);
    emitUpvalStoreIfShared(node->strValue, vReg);

    // Patch break targets → jump to here (after loop)
    for (keel::usize pos : loopStack_.back().breakPatches) {
        patchJump(pos, currentPos() - pos);
    }

    loopStack_.pop_back();
    constRegCache_.clear(); scalarRegs_.reset(); // body constants may not have executed (empty range)
    return 0;
}
} // namespace numkit
