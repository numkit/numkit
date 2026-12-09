// src/compiler/compiler_expr.cpp
// Value expressions, operators, literals, and indexed/field/cell reads.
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
        // negative base ^ non-integer exp is complex in the reference engine — don't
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

keel::u16 Compiler::compileColonExpr(const ASTNode *node)
{
    // No children = bare ":" (colon-all marker)
    if (node->children.empty()) {
        keel::u16 dst = tempReg();
        emitA(OpCode::COLON_ALL, dst);
        return dst;
    }

    // 2 children: start:stop
    if (node->children.size() == 2) {
        keel::u16 start = compileNode(node->children[0].get());
        keel::u16 stop = compileNode(node->children[1].get());
        keel::u16 dst = tempReg();
        emitABC(OpCode::COLON, dst, start, stop);
        return dst;
    }

    // 3 children: start:step:stop
    if (node->children.size() == 3) {
        keel::u16 start = compileNode(node->children[0].get());
        keel::u16 step = compileNode(node->children[1].get());
        keel::u16 stop = compileNode(node->children[2].get());
        keel::u16 dst = tempReg();
        // COLON3: dst, start, step, stop — need 4 regs
        // Use: a=dst, b=start, c=step, d is not suitable (int16), e=stop
        emit(Instruction::make_abcde(OpCode::COLON3, dst, start, step, 0, stop));
        return dst;
    }

    throw numkit::Error("Compiler: invalid colon expression");
}

keel::u16 Compiler::compileMatrixLiteral(const ASTNode *node)
{
    // node->children = rows
    // Each row's children = elements

    if (node->children.empty()) {
        keel::u16 dst = tempReg();
        emitA(OpCode::LOAD_EMPTY, dst);
        return dst;
    }

    // Detect comma-separated-list elements: a FIELD_ACCESS or
    // DYNAMIC_FIELD_ACCESS on a struct-array base. We can't tell at
    // compile time whether the base is single or multi-element, so we
    // conservatively treat any FIELD_ACCESS-on-IDENTIFIER as a CSL
    // candidate when the row has more than one element. Single-struct
    // bases still produce one element (HORZCAT_APPEND_CSL of a 1-element
    // struct array yields a single-value horzcat — same as the regular
    // path).
    auto isCslCandidate = [](const ASTNode *elem) {
        return (elem->type == NodeType::FIELD_ACCESS && !elem->children.empty())
            || (elem->type == NodeType::DYNAMIC_FIELD_ACCESS && !elem->children.empty())
            // a cell brace-index: 1-D c{:} / c{vec} / c{i} or 2-D c{r,:} / c{:,j} (CSL)
            || (elem->type == NodeType::CELL_INDEX
                && (elem->children.size() == 2 || elem->children.size() == 3));
    };

    // Row compiler: compiles one row (a semicolon-separated line of the
    // literal) into a single register. Shared by the vertical
    // strategies below so both produce identical row semantics.
    constexpr keel::usize kLiteralBlockMax = 16;
    auto compileRow = [&](const ASTNode *row) -> keel::u16 {
        if (row->children.empty()) {
            keel::u16 dst = tempReg();
            emitA(OpCode::LOAD_EMPTY, dst);
            return dst;
        }

        // Single-element row: skip the HORZCAT path entirely UNLESS the
        // sole element is a CSL candidate — `[d.bytes]` may expand to
        // multiple values at runtime, so it has to go through the
        // append-CSL builder even though the AST has only one child.
        if (row->children.size() == 1 && !isCslCandidate(row->children[0].get())) {
            return compileNode(row->children[0].get());
        }

        bool hasCsl = false;
        for (auto &elem : row->children) {
            if (isCslCandidate(elem.get())) { hasCsl = true; break; }
        }

        if (hasCsl) {
            // Build dst incrementally. Seed as empty, then append each element.
            keel::u16 dst = tempReg();
            emitA(OpCode::LOAD_EMPTY, dst);
            for (auto &elem : row->children) {
                if (elem->type == NodeType::CELL_INDEX || elem->type == NodeType::DYNAMIC_FIELD_ACCESS) {
                    // cell CSL c{:} / c{vec} / c{idx} / c{r,:} or s.(f): compileNodeExpand
                    // preserves a CSL; HORZCAT_APPEND_FLATTEN appends all of a CSL or one
                    // of a non-CSL at runtime. See csl_first_class.md.
                    keel::u16 v = compileNodeExpand(elem.get());
                    emitAB(OpCode::HORZCAT_APPEND_FLATTEN, dst, v);
                } else if (elem->type == NodeType::FIELD_ACCESS && !elem->children.empty()) {
                    // struct-array field [s.field] or chained [s.sub.field]
                    keel::u16 baseReg = compileNode(elem->children[0].get());
                    keel::i32 nameIdx = addStringConstant(elem->strValue);
                    emit(Instruction::make_abcde(
                        OpCode::HORZCAT_APPEND_CSL, dst, baseReg, 0, nameIdx, 0));
                } else {
                    keel::u16 valReg = compileNode(elem.get());
                    emitAB(OpCode::HORZCAT_APPEND, dst, valReg);
                }
            }
            return dst;
        }

        // Multi-element row. Two compilation strategies:
        //
        // SMALL rows (≤ kLiteralBlockMax): compile each element, move
        // into a consecutive block, one HORZCAT — the single-opcode
        // vectorized fast path.
        //
        // LARGE rows: the ACCUMULATOR — seed dst with LOAD_EMPTY, then
        // HORZCAT_APPEND each element, releasing the element's temps
        // back to a mark after each append (the compileBlock
        // register-release pattern). Register usage is O(1) regardless
        // of the element count, so a literal of ANY size compiles
        // (bugs/closed/core/register-exhaustion-no-fallback — the
        // block path burned one register per element and died at 252).
        // Scalar appends hit the appendScalar fast path (amortised
        // O(1)); matrix-valued elements go through the generic
        // two-element horzcat (O(N²) total for exotic all-matrix
        // literals — documented, rare).
        if (row->children.size() > kLiteralBlockMax) {
            keel::u16 dst = tempReg();
            emitA(OpCode::LOAD_EMPTY, dst);
            const keel::i32 mark = nextReg_;
            for (auto &elem : row->children) {
                keel::u16 v = compileNode(elem.get());
                emitAB(OpCode::HORZCAT_APPEND, dst, v);
                const keel::i32 floor = mark > maxVarReg_ ? mark : maxVarReg_;
                if (nextReg_ > floor) {
                    nextReg_ = floor;
                    constRegCache_.clear();
                    scalarRegs_.reset();
                }
            }
            return dst;
        }

        // Multi-element row: compile each, move into consecutive block, HORZCAT
        keel::Array<keel::u16> elemRegs;
        for (auto &elem : row->children) {
            elemRegs.push_back(compileNode(elem.get()));
        }

        keel::u16 hBase = nextReg_;
        for (keel::usize i = 0; i < elemRegs.size(); ++i) {
            keel::u16 slot = tempReg();
            if (elemRegs[i] != slot) {
                emitAB(OpCode::MOVE, slot, elemRegs[i]);
            }
        }

        keel::u16 dst = tempReg();
        emitABC(OpCode::HORZCAT, dst, hBase, keel::as<keel::u16>(elemRegs.size()));
        return dst;
    };

    const keel::usize rowCount = node->children.size();
    if (rowCount == 1)
        return compileRow(node->children[0].get());

    // MANY rows: vertical accumulator with mark/reset per row — each
    // row's temps are dead the moment VERTCAT_APPEND consumes them, so
    // a 1000-row column literal `[1;2;3;…]` compiles in O(1)
    // registers (the block path burned one per row).
    if (rowCount > kLiteralBlockMax) {
        keel::u16 dst = tempReg();
        emitA(OpCode::LOAD_EMPTY, dst);
        const keel::i32 mark = nextReg_;
        for (auto &row : node->children) {
            keel::u16 rr = compileRow(row.get());
            emitAB(OpCode::VERTCAT_APPEND, dst, rr);
            const keel::i32 floor = mark > maxVarReg_ ? mark : maxVarReg_;
            if (nextReg_ > floor) {
                nextReg_ = floor;
                constRegCache_.clear();
                scalarRegs_.reset();
            }
        }
        return dst;
    }

    // Few rows: compile each, move into consecutive block, VERTCAT
    keel::Array<keel::u16> rowRegs;
    for (auto &row : node->children)
        rowRegs.push_back(compileRow(row.get()));

    keel::u16 vBase = nextReg_;
    for (keel::usize i = 0; i < rowRegs.size(); ++i) {
        keel::u16 slot = tempReg();
        if (rowRegs[i] != slot) {
            emitAB(OpCode::MOVE, slot, rowRegs[i]);
        }
    }

    keel::u16 dst = tempReg();
    emitABC(OpCode::VERTCAT, dst, vBase, keel::as<keel::u16>(rowRegs.size()));
    return dst;
}

keel::u16 Compiler::compileIndexExpr(const ASTNode *node)
{
    // For CALL nodes: children[0] = base identifier, children[1..] = index args
    // For INDEX nodes: strValue = name, children = index args

    keel::StringRef name;
    keel::usize nargs;
    keel::usize argOffset; // first index arg in children[]

    if (node->type == NodeType::CALL) {
        name = node->children[0]->strValue.as_ref();
        nargs = node->children.size() - 1;
        argOffset = 1;
    } else {
        name = node->strValue.as_ref();
        nargs = node->children.size();
        argOffset = 0;
    }

    keel::u16 arr = varRegRead(name);

    if (nargs == 1) {
        IndexContextGuard guard(*this, arr, 1);
        keel::u16 idx = compileNode(node->children[argOffset].get());
        keel::u16 dst = tempReg();
        emitABC(OpCode::INDEX_GET, dst, arr, idx);
        return dst;
    }

    if (nargs == 2) {
        const ASTNode *arg0 = node->children[argOffset].get();
        const ASTNode *arg1 = node->children[argOffset + 1].get();
        const bool c0 = arg0 && arg0->type == NodeType::COLON_EXPR && arg0->children.empty();
        const bool c1 = arg1 && arg1->type == NodeType::COLON_EXPR && arg1->children.empty();
        IndexContextGuard guard(*this, arr, 2);
        if (!c0 && c1) {
            keel::u16 row = compileNode(arg0);
            keel::u16 dst = tempReg();
            emitABC(OpCode::ROW_GET, dst, arr, row);
            return dst;
        }
        if (c0 && !c1) {
            guard.setDim(1);
            keel::u16 col = compileNode(arg1);
            keel::u16 dst = tempReg();
            emitABC(OpCode::COL_GET, dst, arr, col);
            return dst;
        }
        keel::u16 row = compileNode(arg0);
        guard.setDim(1);
        keel::u16 col = compileNode(arg1);
        keel::u16 dst = tempReg();
        emit(Instruction::make_abcde(OpCode::INDEX_GET_2D, dst, arr, row, 0, col));
        return dst;
    }

    // ND indexing (3D+): compile indices into consecutive registers
    {
        IndexContextGuard guard(*this, arr, keel::as<keel::u16>(nargs));
        keel::Array<keel::u16> idxRegs;
        for (keel::usize i = 0; i < nargs; ++i) {
            idxRegs.push_back(compileNode(node->children[argOffset + i].get()));
            if (i + 1 < nargs)
                guard.setDim(keel::as<keel::u16>(i + 1));
        }
        keel::u16 base = nextReg_;
        for (keel::usize i = 0; i < nargs; ++i) {
            keel::u16 slot = tempReg();
            if (idxRegs[i] != slot)
                emitAB(OpCode::MOVE, slot, idxRegs[i]);
        }
        keel::u16 dst = tempReg();
        emit(Instruction::make_abcde(OpCode::INDEX_GET_ND,
                                     dst,
                                     arr,
                                     base,
                                     0,
                                     keel::as<keel::u16>(nargs)));
        return dst;
    }
}

// ============================================================
// Struct field access and assignment
// ============================================================

keel::u16 Compiler::compileFieldAccess(const ASTNode *node)
{
    // Bare qualified access `Pkg.member` / `ClassName.Const`: when the root
    // identifier is not a known variable, resolve as a 0-arg qualified call
    // (mirrors compileCall's qualified path) so namespace constants and
    // classdef Constant properties read without parentheses.
    {
        const ASTNode *root = nullptr;
        keel::String qualified = tryBuildQualifiedName(node, &root);
        if (!qualified.empty() && root) {
            const keel::String &rootName = root->strValue;
            const bool isLocalVar = varRegisters_.contains(rootName)
                                    || upvalueRegs_.contains(rootName);
            const bool isWsVar = isTopLevel_ && engine_.workspaceEnv().getLocal(rootName) != nullptr;
            if (!isLocalVar && !isWsVar) {
                // Split into dotted segments. Normally the whole name is one
                // qualified reference (`pkg.sub.fn`, `Class.Const`). But when
                // the full name is NOT registered yet a proper prefix IS
                // (e.g. an enum member `Weekday.Monday`), that prefix is a
                // VALUE and the trailing segments are field accesses on it
                // (`Weekday.Monday.num` → (Weekday.Monday).num). If nothing is
                // registered, keep the single CALL — the runtime resolves it
                // (an m-file qualified name loaded lazily).
                keel::Array<keel::StringRef> segs;
                for (keel::usize s = 0, e; s < qualified.size(); s = e + 1) {
                    e = qualified.find('.', s);
                    if (e == keel::kInvalidIndex)
                        e = qualified.size();
                    segs.push_back(qualified.substr(s, e - s));
                }
                auto join = [&](keel::usize n) {
                    keel::String r = keel::String::from(segs[0]);
                    for (keel::usize i = 1; i < n; ++i) {
                        r.push_back('.');
                        r.append(segs[i]);
                    }
                    return r;
                };
                keel::usize prefixLen = segs.size(); // default: the whole name
                if (segs.size() >= 3 && !engine_.hasExternalFunction(qualified))
                    for (keel::usize k = segs.size() - 1; k >= 2; --k)
                        if (engine_.hasExternalFunction(join(k))) {
                            prefixLen = k;
                            break;
                        }
                // Reference `gcf.Number`: NOTHING dotted is registered, but
                // the HEAD is a callable function name → the expression
                // is a 0-arg call of the head with field reads on the
                // result — exactly what the TreeWalker does. Class heads
                // are excluded: classdef Static/Constant members register
                // the full dotted name (caught above), and an
                // unregistered drift must not silently construct an
                // instance. Package-like heads (`pkg.sub.fn` m-files,
                // lazily resolved at runtime) are not callable names
                // either — they keep the qualified CALL below.
                // (bugs/closed/lang/dotted-rvalue-on-call-result.md)
                if (prefixLen == segs.size()
                    && !engine_.hasExternalFunction(qualified)
                    && !engine_.findClass(segs[0])
                    && !engine_.classCtor(segs[0])
                    && engine_.hasCallableName(segs[0])) {
                    keel::u16 hd = tempReg();
                    keel::u16 argBase = nextReg_;
                    keel::i32 funcIdx = addStringConstant(segs[0]);
                    emit(Instruction::make_abcde(OpCode::CALL, hd, argBase, 0,
                                                 funcIdx, 0));
                    for (keel::usize i = 1; i < segs.size(); ++i) {
                        keel::u16 nd = tempReg();
                        keel::i32 nameIdx = addStringConstant(segs[i]);
                        emitABC(OpCode::FIELD_GET, nd, hd, 0);
                        chunk_.code.back().d = nameIdx;
                        hd = nd;
                    }
                    return hd;
                }
                keel::u16 dst = tempReg();
                keel::u16 argBase = nextReg_;
                keel::i32 funcIdx = addStringConstant(join(prefixLen));
                emit(Instruction::make_abcde(OpCode::CALL, dst, argBase, 0, funcIdx, 0));
                // Trailing segments (if the prefix was a value) → field reads.
                for (keel::usize i = prefixLen; i < segs.size(); ++i) {
                    keel::u16 nd = tempReg();
                    keel::i32 nameIdx = addStringConstant(segs[i]);
                    emitABC(OpCode::FIELD_GET, nd, dst, 0);
                    chunk_.code.back().d = nameIdx;
                    dst = nd;
                }
                return dst;
            }
        }
    }
    // node->children[0] = object expression
    // node->strValue = field name
    keel::u16 obj = compileNode(node->children[0].get());
    keel::u16 dst = tempReg();
    keel::i32 nameIdx = addStringConstant(node->strValue);
    emitABC(OpCode::FIELD_GET, dst, obj, 0);
    // Store nameIdx in d field
    chunk_.code.back().d = nameIdx;
    return dst;
}

// ============================================================
// Cell operations
// ============================================================

keel::u16 Compiler::compileCellLiteral(const ASTNode *node)
{
    if (node->children.empty()) {
        keel::u16 dst = tempReg();
        emitABC(OpCode::CELL_LITERAL, dst, 0, 0);
        return dst;
    }

    // Each child is a row (BLOCK node). Same structure as matrix literals.
    // {a, b; c, d} → 2 BLOCK children: BLOCK(a,b) and BLOCK(c,d) → 2x2 cell
    // {a, b, c}    → 1 BLOCK child: BLOCK(a,b,c) → 1x3 cell

    // Compile each row into a cell row
    keel::Array<keel::u16> rowRegs;
    for (auto &row : node->children) {
        if (row->children.empty()) {
            keel::u16 dst = tempReg();
            emitABC(OpCode::CELL_LITERAL, dst, 0, 0);
            rowRegs.push_back(dst);
            continue;
        }

        // CSL row: any cell brace-index element c{sub} may expand to a comma-separated
        // list whose count is runtime-variable, so the row can't go through the fixed-
        // count CELL_LITERAL. First-class build: compile each element with
        // compileNodeExpand (preserving a CSL -- CELL_GET produces one for a multi-select,
        // including a variable subscript), then CELL_APPEND_FLATTEN, which appends all of
        // a CSL or one of a non-CSL at runtime. Handles {c{:}} / {c{vec}} / {c{idx}}
        // (variable) / {0, c{:}, 9} uniformly. A row with no brace index keeps the fast
        // fixed-count path below. See dev-docs/memory/csl_first_class.md.
        bool hasBraceIndex = false;
        for (auto &elem : row->children)
            if (elem->type == NodeType::CELL_INDEX
                || elem->type == NodeType::FIELD_ACCESS
                || elem->type == NodeType::DYNAMIC_FIELD_ACCESS) {
                hasBraceIndex = true;
                break;
            }
        if (hasBraceIndex) {
            keel::u16 acc = tempReg();
            emitABC(OpCode::CELL_LITERAL, acc, 0, 0);  // seed an empty 1x0 cell
            for (auto &elem : row->children) {
                keel::u16 v = compileNodeExpand(elem.get());  // preserve a CSL
                emitAB(OpCode::CELL_APPEND_FLATTEN, acc, v);
            }
            rowRegs.push_back(acc);
            continue;
        }

        // Compile row elements into consecutive registers → CELL_LITERAL
        keel::Array<keel::u16> elemRegs;
        for (auto &elem : row->children)
            elemRegs.push_back(compileNode(elem.get()));

        keel::u16 base = nextReg_;
        for (keel::usize i = 0; i < elemRegs.size(); ++i) {
            keel::u16 slot = tempReg();
            if (elemRegs[i] != slot)
                emitAB(OpCode::MOVE, slot, elemRegs[i]);
        }

        keel::u16 dst = tempReg();
        emitABC(OpCode::CELL_LITERAL, dst, base, keel::as<keel::u16>(elemRegs.size()));
        rowRegs.push_back(dst);
    }

    if (rowRegs.size() == 1)
        return rowRegs[0];

    // Multiple rows: vertcat the cell rows
    keel::u16 vBase = nextReg_;
    for (keel::usize i = 0; i < rowRegs.size(); ++i) {
        keel::u16 slot = tempReg();
        if (rowRegs[i] != slot)
            emitAB(OpCode::MOVE, slot, rowRegs[i]);
    }

    keel::u16 dst = tempReg();
    emitABC(OpCode::VERTCAT, dst, vBase, keel::as<keel::u16>(rowRegs.size()));
    return dst;
}

keel::u16 Compiler::compileCellIndex(const ASTNode *node)
{
    // node->children[0] = cell variable
    // node->children[1..] = indices
    keel::u16 cell = compileNode(node->children[0].get());
    keel::usize nidx = node->children.size() - 1;

    if (nidx == 1) {
        IndexContextGuard guard(*this, cell, 1);
        keel::u16 idx = compileNode(node->children[1].get());
        keel::u16 dst = tempReg();
        emitABC(OpCode::CELL_GET, dst, cell, idx);
        return dst;
    }
    if (nidx == 2) {
        IndexContextGuard guard(*this, cell, 2);
        keel::u16 row = compileNode(node->children[1].get());
        guard.setDim(1);
        keel::u16 col = compileNode(node->children[2].get());
        keel::u16 dst = tempReg();
        emit(Instruction::make_abcde(OpCode::CELL_GET_2D, dst, cell, row, 0, col));
        return dst;
    }
    // ND cell indexing (3D+): use CELL_GET_ND — returns content, not sub-cell
    {
        IndexContextGuard guard(*this, cell, keel::as<keel::u16>(nidx));
        keel::Array<keel::u16> idxRegs;
        for (keel::usize i = 0; i < nidx; ++i) {
            idxRegs.push_back(compileNode(node->children[1 + i].get()));
            if (i + 1 < nidx)
                guard.setDim(keel::as<keel::u16>(i + 1));
        }
        keel::u16 base = nextReg_;
        for (keel::usize i = 0; i < nidx; ++i) {
            keel::u16 slot = tempReg();
            if (idxRegs[i] != slot)
                emitAB(OpCode::MOVE, slot, idxRegs[i]);
        }
        keel::u16 dst = tempReg();
        emit(Instruction::make_abcde(OpCode::CELL_GET_ND,
                                     dst,
                                     cell,
                                     base,
                                     0,
                                     keel::as<keel::u16>(nidx)));
        return dst;
    }
}
} // namespace numkit
