// src/core/vm/vm_tiled_loop.cpp
//
// General-purpose column-tiled / row-tiled parallel SIMD recurrence loop executor
// for 2D slice loops (`FOR_INIT_RANGE .. FOR_NEXT` with `ROW_GET`/`ROW_SET` or
// `COL_GET`/`COL_SET` and elementwise/scalar register operations).
//
// Partitions the independent transverse axis (columns `[0, W)` for row-slice loops,
// rows `[0, H)` for column-slice loops) into cache-resident 32-lane SIMD strips
// executed across worker threads via `keel::parallel_for`. For row-slice loops on
// column-major `H x W` matrices, each worker maintains a 2-way (`blockId & 1`)
// `64 x 32` L1/L2 block transpose cache with a 64-bit `dirtyMask`, turning strided
// `O(H)` row gathers/scatters into contiguous 32-double AVX2/AVX-512 register ops
// while preserving 100% IEEE-754 bit-exactness (`max|d| = 0`).

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/small_array.h>
#include <keel/thread_pool.h>
#include "core/vm/vm.hpp"
#include "core/vm/vm_internal.hpp"
#include <numkit/core/engine.hpp>

namespace numkit {

namespace {

constexpr keel::usize kMaxFrameRegs = 512;
constexpr keel::usize kMaxBodyOps   = 128;
constexpr keel::usize kMaxMats      = 12;
constexpr keel::usize kMaxVecSlots  = 48;
constexpr keel::usize kTileW        = 32;
constexpr keel::usize kBlkR         = 64;

enum class SliceMode : keel::u8
{
    None = 0,
    Row  = 1,
    Col  = 2,
};

enum class RegKind : keel::u8
{
    Untouched = 0,
    Scalar    = 1,
    Vec       = 2,
    Mat2D     = 3,
};

enum class MicroOp : keel::u8
{
    LoadConst,
    MoveS,
    MoveV,
    NegS,
    NegV,
    UPlusS,
    UPlusV,
    AddSS,
    SubSS,
    MulSS,
    DivSS,
    AddVV,
    SubVV,
    MulVV,
    DivVV,
    AddSV,
    SubSV,
    MulSV,
    DivSV,
    AddVS,
    SubVS,
    MulVS,
    DivVS,
    MacSSS,   // dst = acc + a * b (cFlags bit0 = isPlus)
    MacVVV,   // dst = acc +/- a * b
    MacVSV,   // dst = acc +/- s * v
    MacSVV,   // dst = s   +/- a * b
    MacSSV,   // dst = sAcc +/- sA * vB
    Builtin1S,
    Builtin1V,
    Builtin2SS,
    Builtin2VV,
    Builtin2SV,
    Builtin2VS,
    SliceGet, // a=dstVecSlot, b=matSlot, c=idxScalarSlot
    SliceSetV,// a=matSlot,    b=idxScalarSlot, c=srcVecSlot
    SliceSetS,// a=matSlot,    b=idxScalarSlot, c=srcScalarSlot
};

struct MicroInstr
{
    MicroOp op = MicroOp::LoadConst;
    keel::u8 flags = 0; // Mac*: 1 = plus, 0 = minus; Builtin*: FastBuiltinId
    keel::u16 a = 0;
    keel::u16 b = 0;
    keel::u16 c = 0;
    keel::u16 e = 0;
    keel::f64 imm = 0.0;
};

struct alignas(64) VecRegBuf
{
    keel::f64 lane[kTileW];
};

struct alignas(64) RowTileSlot
{
    keel::f64 data[kBlkR * kTileW]; // row-major [inR * kTileW + j]
    keel::usize loadedBlk = keel::Limits<keel::usize>::kMax;
    keel::u64 dirtyMask = 0;
};

struct RowMatCache
{
    RowTileSlot slots[2];
};

inline bool isArithScalarVal(const Value &v) noexcept
{
    return v.isDoubleScalar() || v.isLogicalScalar();
}

inline keel::f64 getArithScalarVal(const Value &v) noexcept
{
    return v.fastScalarVal();
}

inline bool isSupportedBuiltin1(FastBuiltinId id) noexcept
{
    switch (id) {
    case FastBuiltinId::Abs:
    case FastBuiltinId::Floor:
    case FastBuiltinId::Ceil:
    case FastBuiltinId::Round:
    case FastBuiltinId::Fix:
    case FastBuiltinId::Exp:
    case FastBuiltinId::Sign:
        return true;
    default:
        return false;
    }
}

inline bool isSupportedBuiltin2(FastBuiltinId id) noexcept
{
    return id == FastBuiltinId::Max || id == FastBuiltinId::Min;
}

inline keel::f64 evalBuiltin1(FastBuiltinId id, keel::f64 v) noexcept
{
    switch (id) {
    case FastBuiltinId::Abs:   return keel::abs(v);
    case FastBuiltinId::Floor: return keel::floor(v);
    case FastBuiltinId::Ceil:  return keel::ceil(v);
    case FastBuiltinId::Round: return keel::round(v);
    case FastBuiltinId::Fix:   return keel::trunc(v);
    case FastBuiltinId::Exp:   return keel::exp(v);
    case FastBuiltinId::Sign:
        return keel::is_nan(v) ? keel::Limits<keel::f64>::quiet_nan()
             : (v > 0.0) ? 1.0
             : (v < 0.0) ? -1.0
                         : 0.0;
    default:
        return v;
    }
}

inline keel::f64 evalBuiltin2(FastBuiltinId id, keel::f64 a, keel::f64 b) noexcept
{
    return (id == FastBuiltinId::Max) ? keel::fmax(a, b) : keel::fmin(a, b);
}

// Transpose column-major block [blkRows x tileW] (stride matH) -> row-major [kBlkR x kTileW]
// Replicates column (tileW - 1) into padded lanes [tileW .. kTileW - 1] so fixed-32 SIMD
// arithmetic always operates on valid finite normal values.
inline void loadRowBlock(RowTileSlot &slot, const keel::f64 *matBase,
                         keel::usize matH, keel::usize rStart, keel::usize blkRows,
                         keel::usize c0, keel::usize tileW) noexcept
{
    keel::usize rb = 0;
    for (; rb + 8 <= blkRows; rb += 8) {
        keel::usize jb = 0;
        for (; jb + 8 <= tileW; jb += 8) {
            const keel::f64 *srcBase = matBase + (c0 + jb) * matH + (rStart + rb);
            keel::f64 *dstBase = slot.data + rb * kTileW + jb;
            for (keel::usize jj = 0; jj < 8; ++jj) {
                const keel::f64 *sc = srcBase + jj * matH;
                for (keel::usize rr = 0; rr < 8; ++rr)
                    dstBase[rr * kTileW + jj] = sc[rr];
            }
        }
        for (; jb < tileW; ++jb) {
            const keel::f64 *sc = matBase + (c0 + jb) * matH + (rStart + rb);
            for (keel::usize rr = 0; rr < 8; ++rr)
                slot.data[(rb + rr) * kTileW + jb] = sc[rr];
        }
    }
    for (; rb < blkRows; ++rb) {
        for (keel::usize jb = 0; jb < tileW; ++jb)
            slot.data[rb * kTileW + jb] = matBase[(c0 + jb) * matH + (rStart + rb)];
    }
    if (tileW < kTileW && tileW > 0) {
        for (keel::usize r = 0; r < blkRows; ++r) {
            const keel::f64 padVal = slot.data[r * kTileW + (tileW - 1)];
            for (keel::usize j = tileW; j < kTileW; ++j)
                slot.data[r * kTileW + j] = padVal;
        }
    }
}

// Flush dirty rows of row-major [blkRows x tileW] -> column-major [blkRows x tileW] (stride matH)
inline void flushRowBlock(RowTileSlot &slot, keel::f64 *matBase,
                          keel::usize matH, keel::usize c0, keel::usize tileW) noexcept
{
    if (slot.dirtyMask == 0)
        return;
    const keel::usize rStart = slot.loadedBlk * kBlkR;
    const keel::usize blkRows = keel::min<keel::usize>(kBlkR, matH - rStart);
    const keel::u64 fullMask = (blkRows == 64) ? ~keel::u64{0} : ((keel::u64{1} << blkRows) - 1);

    if ((slot.dirtyMask & fullMask) == fullMask) {
        keel::usize jb = 0;
        for (; jb + 8 <= tileW; jb += 8) {
            keel::usize rb = 0;
            for (; rb + 8 <= blkRows; rb += 8) {
                const keel::f64 *srcBase = slot.data + rb * kTileW + jb;
                keel::f64 *dstBase = matBase + (c0 + jb) * matH + (rStart + rb);
                for (keel::usize jj = 0; jj < 8; ++jj) {
                    keel::f64 *dc = dstBase + jj * matH;
                    for (keel::usize rr = 0; rr < 8; ++rr)
                        dc[rr] = srcBase[rr * kTileW + jj];
                }
            }
            for (; rb < blkRows; ++rb) {
                const keel::f64 *sr = slot.data + rb * kTileW + jb;
                for (keel::usize jj = 0; jj < 8; ++jj)
                    matBase[(c0 + jb + jj) * matH + (rStart + rb)] = sr[jj];
            }
        }
        for (; jb < tileW; ++jb) {
            keel::f64 *dc = matBase + (c0 + jb) * matH + rStart;
            for (keel::usize r = 0; r < blkRows; ++r)
                dc[r] = slot.data[r * kTileW + jb];
        }
    } else {
        for (keel::usize j = 0; j < tileW; ++j) {
            keel::f64 *dc = matBase + (c0 + j) * matH + rStart;
            keel::u64 mask = slot.dirtyMask & fullMask;
            while (mask != 0) {
                const keel::usize r = keel::as<keel::usize>(keel::countr_zero(mask));
                dc[r] = slot.data[r * kTileW + j];
                mask &= (mask - 1);
            }
        }
    }
    slot.dirtyMask = 0;
}

inline RowTileSlot &ensureRowBlock(RowMatCache &mc, keel::usize blk, bool needRead,
                                   keel::f64 *matMut, const keel::f64 *matConst,
                                   keel::usize matH, keel::usize c0, keel::usize tileW) noexcept
{
    RowTileSlot &slot = mc.slots[blk & 1u];
    if (slot.loadedBlk == blk)
        return slot;
    if (slot.dirtyMask != 0)
        flushRowBlock(slot, matMut, matH, c0, tileW);
    slot.loadedBlk = blk;
    if (needRead) {
        const keel::usize rStart = blk * kBlkR;
        const keel::usize blkRows = keel::min<keel::usize>(kBlkR, matH - rStart);
        loadRowBlock(slot, matConst, matH, rStart, blkRows, c0, tileW);
    }
    return slot;
}

} // namespace

bool VM::tryExecTiledSliceLoop(const BytecodeChunk &chunk,
                               const Instruction *forInitIp,
                               const Instruction &forInitInstr,
                               keel::f64 start,
                               keel::f64 step,
                               keel::usize count,
                               Value *R)
{
    if (forInitInstr.d < 3 || chunk.numRegisters > kMaxFrameRegs)
        return false;
    if (!keel::is_finite(start) || !keel::is_finite(step) || step == 0.0)
        return false;

    const Instruction *bodyBegin = forInitIp + 1;
    const Instruction *forNextIp = forInitIp + forInitInstr.d - 1;
    const Instruction *codeEnd   = chunk.code.data() + chunk.code.size();
    if (forNextIp >= codeEnd || forNextIp <= bodyBegin)
        return false;
    if (forNextIp->op != OpCode::FOR_NEXT || forNextIp->a != forInitInstr.a)
        return false;

    const keel::usize bodyLen = keel::as<keel::usize>(forNextIp - bodyBegin);
    if (bodyLen == 0 || bodyLen > kMaxBodyOps)
        return false;

    const keel::u16 vReg = forInitInstr.a;

    // ── Step 1: Discover slice mode (Row vs Col) and 2D matrix registers ──
    SliceMode mode = SliceMode::None;
    keel::u16 matRegs[kMaxMats] = {};
    bool matRead[kMaxMats] = {};
    bool matWritten[kMaxMats] = {};
    keel::usize numMats = 0;
    keel::i8 regToMatSlot[kMaxFrameRegs];
    keel::fill_n(regToMatSlot, kMaxFrameRegs, keel::i8{-1});

    auto registerMat = [&](keel::u16 reg, bool isRead, bool isWrite) -> bool {
        if (reg == vReg || reg >= chunk.numRegisters)
            return false;
        if (!R[reg].isHeapDouble() || R[reg].heapDims().ndim() != 2)
            return false;
        keel::i8 slot = regToMatSlot[reg];
        if (slot < 0) {
            if (numMats >= kMaxMats)
                return false;
            slot = keel::as<keel::i8>(numMats++);
            regToMatSlot[reg] = slot;
            matRegs[keel::as<keel::usize>(slot)] = reg;
        }
        const keel::usize uSlot = keel::as<keel::usize>(slot);
        if (isRead)  matRead[uSlot] = true;
        if (isWrite) matWritten[uSlot] = true;
        return true;
    };

    bool anyWrite = false;
    for (const Instruction *pc = bodyBegin; pc < forNextIp; ++pc) {
        switch (pc->op) {
        case OpCode::ROW_GET:
            if (mode == SliceMode::Col) return false;
            mode = SliceMode::Row;
            if (!registerMat(pc->b, true, false)) return false;
            break;
        case OpCode::ROW_SET:
            if (mode == SliceMode::Col) return false;
            mode = SliceMode::Row;
            anyWrite = true;
            if (!registerMat(pc->a, false, true)) return false;
            break;
        case OpCode::COL_GET:
            if (mode == SliceMode::Row) return false;
            mode = SliceMode::Col;
            if (!registerMat(pc->b, true, false)) return false;
            break;
        case OpCode::COL_SET:
            if (mode == SliceMode::Row) return false;
            mode = SliceMode::Col;
            anyWrite = true;
            if (!registerMat(pc->a, false, true)) return false;
            break;
        default:
            break;
        }
    }

    if (mode == SliceMode::None || numMats == 0)
        return false;

    // Verify consistent transverse dimension (W in Row mode, H in Col mode)
    const keel::usize indepLen = (mode == SliceMode::Row)
                                 ? R[matRegs[0]].heapDims().cols()
                                 : R[matRegs[0]].heapDims().rows();
    if (indepLen < 64 || indepLen * count < 16384)
        return false;

    for (keel::usize m = 0; m < numMats; ++m) {
        const Dims &md = R[matRegs[m]].heapDims();
        if (md.rows() < 2 || md.cols() < 2)
            return false;
        const keel::usize mIndep = (mode == SliceMode::Row) ? md.cols() : md.rows();
        if (mIndep != indepLen)
            return false;
    }

    // ── Step 2: Classify all registers & lower body to compact MicroInstrs ──
    RegKind kind[kMaxFrameRegs] = {};
    bool writtenInBody[kMaxFrameRegs] = {};
    bool preloadVec[kMaxFrameRegs] = {};
    bool preloadScalar[kMaxFrameRegs] = {};

    for (keel::usize m = 0; m < numMats; ++m)
        kind[matRegs[m]] = RegKind::Mat2D;
    kind[vReg] = RegKind::Scalar;

    auto ensureReadKind = [&](keel::u16 r) -> RegKind {
        if (r >= chunk.numRegisters)
            return RegKind::Untouched;
        if (kind[r] == RegKind::Mat2D)
            return RegKind::Untouched;
        if (kind[r] != RegKind::Untouched)
            return kind[r];
        // Read before written in body -> inspect pre-loop R[r]
        const Value &v = R[r];
        if (isArithScalarVal(v)) {
            kind[r] = RegKind::Scalar;
            preloadScalar[r] = true;
            return RegKind::Scalar;
        }
        if (v.isHeapDouble() && v.heapDims().ndim() == 2) {
            const bool shapeOk = (mode == SliceMode::Row)
                                 ? (v.heapDims().rows() == 1 && v.heapDims().cols() == indepLen)
                                 : (v.heapDims().cols() == 1 && v.heapDims().rows() == indepLen);
            if (shapeOk) {
                kind[r] = RegKind::Vec;
                preloadVec[r] = true;
                return RegKind::Vec;
            }
        }
        return RegKind::Untouched;
    };

    auto setWriteKind = [&](keel::u16 r, RegKind k) -> bool {
        if (r >= chunk.numRegisters || kind[r] == RegKind::Mat2D)
            return false;
        if (kind[r] != RegKind::Untouched && kind[r] != k)
            return false; // type/shape must stay invariant across loop iterations
        kind[r] = k;
        writtenInBody[r] = true;
        if (k == RegKind::Vec)
            anyWrite = true;
        return true;
    };

    keel::SmallArray<MicroInstr, 64> prog;

    // Run two passes of abstract typing over the body: pass 0 discovers types of written
    // registers; pass 1 verifies fixed-point type stability across loop back-edge and emits prog.
    for (keel::usize pass = 0; pass < 2; ++pass) {
        prog.clear();
        for (const Instruction *pc = bodyBegin; pc < forNextIp; ++pc) {
            const Instruction &ins = *pc;
            switch (ins.op) {
            case OpCode::NOP:
            case OpCode::FUSE_EWISE:
                break;

            case OpCode::ASSERT_DEF: {
                if (ins.a >= chunk.numRegisters)
                    return false;
                if (!writtenInBody[ins.a] && (R[ins.a].isUnset() || R[ins.a].isDeleted()))
                    return false;
                break;
            }

            case OpCode::LOAD_CONST: {
                if (ins.d < 0 || keel::as<keel::usize>(ins.d) >= chunk.constants.size())
                    return false;
                const Value &cv = chunk.constants[keel::as<keel::usize>(ins.d)];
                if (!isArithScalarVal(cv))
                    return false;
                if (!setWriteKind(ins.a, RegKind::Scalar))
                    return false;
                if (pass == 1) {
                    MicroInstr mi{};
                    mi.op = MicroOp::LoadConst;
                    mi.a = ins.a;
                    mi.imm = getArithScalarVal(cv);
                    prog.push_back(mi);
                }
                break;
            }

            case OpCode::MOVE: {
                RegKind sk = ensureReadKind(ins.b);
                if (sk != RegKind::Scalar && sk != RegKind::Vec)
                    return false;
                if (!setWriteKind(ins.a, sk))
                    return false;
                if (pass == 1 && ins.a != ins.b) {
                    MicroInstr mi{};
                    mi.op = (sk == RegKind::Scalar) ? MicroOp::MoveS : MicroOp::MoveV;
                    mi.a = ins.a;
                    mi.b = ins.b;
                    prog.push_back(mi);
                }
                break;
            }

            case OpCode::NEG_S:
            case OpCode::NEG:
            case OpCode::UPLUS: {
                RegKind sk = ensureReadKind(ins.b);
                if (ins.op == OpCode::NEG_S && sk != RegKind::Scalar)
                    return false;
                if (sk != RegKind::Scalar && sk != RegKind::Vec)
                    return false;
                if (!setWriteKind(ins.a, sk))
                    return false;
                if (pass == 1) {
                    MicroInstr mi{};
                    if (ins.op == OpCode::UPLUS)
                        mi.op = (sk == RegKind::Scalar) ? MicroOp::UPlusS : MicroOp::UPlusV;
                    else
                        mi.op = (sk == RegKind::Scalar) ? MicroOp::NegS : MicroOp::NegV;
                    mi.a = ins.a;
                    mi.b = ins.b;
                    prog.push_back(mi);
                }
                break;
            }

            case OpCode::ADD_SS:
            case OpCode::SUB_SS:
            case OpCode::MUL_SS:
            case OpCode::RDIV_SS: {
                if (ensureReadKind(ins.b) != RegKind::Scalar || ensureReadKind(ins.c) != RegKind::Scalar)
                    return false;
                if (!setWriteKind(ins.a, RegKind::Scalar))
                    return false;
                if (pass == 1) {
                    MicroInstr mi{};
                    mi.op = (ins.op == OpCode::ADD_SS) ? MicroOp::AddSS
                          : (ins.op == OpCode::SUB_SS) ? MicroOp::SubSS
                          : (ins.op == OpCode::MUL_SS) ? MicroOp::MulSS
                                                       : MicroOp::DivSS;
                    mi.a = ins.a;
                    mi.b = ins.b;
                    mi.c = ins.c;
                    prog.push_back(mi);
                }
                break;
            }

            case OpCode::ADD:
            case OpCode::SUB:
            case OpCode::EMUL:
            case OpCode::ERDIV:
            case OpCode::MUL:
            case OpCode::RDIV: {
                if (ins.op == OpCode::MUL && ins.e != 0u)
                    return false;
                RegKind lk = ensureReadKind(ins.b);
                RegKind rk = ensureReadKind(ins.c);
                if ((lk != RegKind::Scalar && lk != RegKind::Vec)
                    || (rk != RegKind::Scalar && rk != RegKind::Vec))
                    return false;
                if (ins.op == OpCode::MUL && lk == RegKind::Vec && rk == RegKind::Vec)
                    return false;
                if (ins.op == OpCode::RDIV && rk != RegKind::Scalar)
                    return false;
                RegKind outK = (lk == RegKind::Vec || rk == RegKind::Vec) ? RegKind::Vec : RegKind::Scalar;
                if (!setWriteKind(ins.a, outK))
                    return false;
                if (pass == 1) {
                    MicroInstr mi{};
                    mi.a = ins.a;
                    mi.b = ins.b;
                    mi.c = ins.c;
                    const bool isAdd = (ins.op == OpCode::ADD);
                    const bool isSub = (ins.op == OpCode::SUB);
                    const bool isMul = (ins.op == OpCode::EMUL || ins.op == OpCode::MUL);
                    if (lk == RegKind::Scalar && rk == RegKind::Scalar) {
                        mi.op = isAdd ? MicroOp::AddSS : isSub ? MicroOp::SubSS : isMul ? MicroOp::MulSS : MicroOp::DivSS;
                    } else if (lk == RegKind::Vec && rk == RegKind::Vec) {
                        mi.op = isAdd ? MicroOp::AddVV : isSub ? MicroOp::SubVV : isMul ? MicroOp::MulVV : MicroOp::DivVV;
                    } else if (lk == RegKind::Scalar && rk == RegKind::Vec) {
                        mi.op = isAdd ? MicroOp::AddSV : isSub ? MicroOp::SubSV : isMul ? MicroOp::MulSV : MicroOp::DivSV;
                    } else {
                        mi.op = isAdd ? MicroOp::AddVS : isSub ? MicroOp::SubVS : isMul ? MicroOp::MulVS : MicroOp::DivVS;
                    }
                    prog.push_back(mi);
                }
                break;
            }

            case OpCode::MULADD:
            case OpCode::MULSUB:
            case OpCode::EMULADD:
            case OpCode::EMULSUB: {
                if ((ins.op == OpCode::MULADD || ins.op == OpCode::MULSUB) && ins.d != 0)
                    return false;
                RegKind ak = ensureReadKind(ins.b);
                RegKind mk1 = ensureReadKind(ins.c);
                RegKind mk2 = ensureReadKind(ins.e);
                if ((ak != RegKind::Scalar && ak != RegKind::Vec)
                    || (mk1 != RegKind::Scalar && mk1 != RegKind::Vec)
                    || (mk2 != RegKind::Scalar && mk2 != RegKind::Vec))
                    return false;
                const bool isEwise = (ins.op == OpCode::EMULADD || ins.op == OpCode::EMULSUB);
                if (!isEwise && mk1 == RegKind::Vec && mk2 == RegKind::Vec)
                    return false;
                RegKind outK = (ak == RegKind::Vec || mk1 == RegKind::Vec || mk2 == RegKind::Vec)
                               ? RegKind::Vec : RegKind::Scalar;
                if (!setWriteKind(ins.a, outK))
                    return false;
                if (pass == 1) {
                    MicroInstr mi{};
                    mi.flags = (ins.op == OpCode::MULADD || ins.op == OpCode::EMULADD) ? 1u : 0u;
                    mi.a = ins.a;
                    mi.b = ins.b;
                    if (ak == RegKind::Scalar && mk1 == RegKind::Scalar && mk2 == RegKind::Scalar) {
                        mi.op = MicroOp::MacSSS;
                        mi.c = ins.c;
                        mi.e = ins.e;
                    } else if (ak == RegKind::Vec && mk1 == RegKind::Vec && mk2 == RegKind::Vec) {
                        mi.op = MicroOp::MacVVV;
                        mi.c = ins.c;
                        mi.e = ins.e;
                    } else if (ak == RegKind::Vec && mk1 == RegKind::Scalar && mk2 == RegKind::Vec) {
                        mi.op = MicroOp::MacVSV;
                        mi.c = ins.c;
                        mi.e = ins.e;
                    } else if (ak == RegKind::Vec && mk1 == RegKind::Vec && mk2 == RegKind::Scalar) {
                        mi.op = MicroOp::MacVSV;
                        mi.c = ins.e; // normalize scalar into c, vec into e
                        mi.e = ins.c;
                    } else if (ak == RegKind::Scalar && mk1 == RegKind::Vec && mk2 == RegKind::Vec) {
                        mi.op = MicroOp::MacSVV;
                        mi.c = ins.c;
                        mi.e = ins.e;
                    } else if (ak == RegKind::Scalar && mk1 == RegKind::Scalar && mk2 == RegKind::Vec) {
                        mi.op = MicroOp::MacSSV;
                        mi.c = ins.c;
                        mi.e = ins.e;
                    } else if (ak == RegKind::Scalar && mk1 == RegKind::Vec && mk2 == RegKind::Scalar) {
                        mi.op = MicroOp::MacSSV;
                        mi.c = ins.e;
                        mi.e = ins.c;
                    } else {
                        // Vec +/- (Scalar * Scalar)
                        mi.op = MicroOp::MacSSV;
                        return false;
                    }
                    prog.push_back(mi);
                }
                break;
            }

            case OpCode::CALL_BUILTIN: {
                const FastBuiltinId bid = static_cast<FastBuiltinId>(ins.d);
                if (ins.c == 1 && isSupportedBuiltin1(bid)) {
                    RegKind xk = ensureReadKind(ins.b);
                    if (xk != RegKind::Scalar && xk != RegKind::Vec)
                        return false;
                    if (!setWriteKind(ins.a, xk))
                        return false;
                    if (pass == 1) {
                        MicroInstr mi{};
                        mi.op = (xk == RegKind::Scalar) ? MicroOp::Builtin1S : MicroOp::Builtin1V;
                        mi.flags = keel::as<keel::u8>(static_cast<keel::i8>(bid));
                        mi.a = ins.a;
                        mi.b = ins.b;
                        prog.push_back(mi);
                    }
                } else if (ins.c == 2 && isSupportedBuiltin2(bid)) {
                    RegKind lk = ensureReadKind(ins.b);
                    RegKind rk = ensureReadKind(keel::as<keel::u16>(ins.b + 1));
                    if ((lk != RegKind::Scalar && lk != RegKind::Vec)
                        || (rk != RegKind::Scalar && rk != RegKind::Vec))
                        return false;
                    RegKind outK = (lk == RegKind::Vec || rk == RegKind::Vec) ? RegKind::Vec : RegKind::Scalar;
                    if (!setWriteKind(ins.a, outK))
                        return false;
                    if (pass == 1) {
                        MicroInstr mi{};
                        mi.flags = keel::as<keel::u8>(static_cast<keel::i8>(bid));
                        mi.a = ins.a;
                        mi.b = ins.b;
                        mi.c = keel::as<keel::u16>(ins.b + 1);
                        mi.op = (lk == RegKind::Scalar && rk == RegKind::Scalar) ? MicroOp::Builtin2SS
                              : (lk == RegKind::Vec && rk == RegKind::Vec)       ? MicroOp::Builtin2VV
                              : (lk == RegKind::Scalar && rk == RegKind::Vec)    ? MicroOp::Builtin2SV
                                                                                 : MicroOp::Builtin2VS;
                        prog.push_back(mi);
                    }
                } else {
                    return false;
                }
                break;
            }

            case OpCode::ROW_GET:
            case OpCode::COL_GET: {
                if (ensureReadKind(ins.c) != RegKind::Scalar)
                    return false;
                if (!setWriteKind(ins.a, RegKind::Vec))
                    return false;
                if (pass == 1) {
                    MicroInstr mi{};
                    mi.op = MicroOp::SliceGet;
                    mi.a = ins.a;
                    mi.b = keel::as<keel::u16>(regToMatSlot[ins.b]);
                    mi.c = ins.c;
                    prog.push_back(mi);
                }
                break;
            }

            case OpCode::ROW_SET:
            case OpCode::COL_SET: {
                if (ensureReadKind(ins.b) != RegKind::Scalar)
                    return false;
                RegKind vk = ensureReadKind(ins.c);
                if (vk != RegKind::Vec && vk != RegKind::Scalar)
                    return false;
                if (pass == 1) {
                    MicroInstr mi{};
                    mi.op = (vk == RegKind::Vec) ? MicroOp::SliceSetV : MicroOp::SliceSetS;
                    mi.a = keel::as<keel::u16>(regToMatSlot[ins.a]);
                    mi.b = ins.b;
                    mi.c = ins.c;
                    prog.push_back(mi);
                }
                break;
            }

            default:
                return false;
            }
        }
    }

    if (!anyWrite || prog.empty())
        return false;

    // Assign compact Vec slot IDs [0 .. numVecSlots) to every RegKind::Vec register
    keel::i16 regToVecSlot[kMaxFrameRegs];
    keel::fill_n(regToVecSlot, kMaxFrameRegs, keel::i16{-1});
    keel::u16 vecSlotRegs[kMaxVecSlots] = {};
    keel::usize numVecSlots = 0;

    for (keel::usize r = 0; r < chunk.numRegisters; ++r) {
        if (kind[r] == RegKind::Vec) {
            if (numVecSlots >= kMaxVecSlots)
                return false;
            regToVecSlot[r] = keel::as<keel::i16>(numVecSlots);
            vecSlotRegs[numVecSlots] = keel::as<keel::u16>(r);
            ++numVecSlots;
        }
    }

    // Remap Vec register operands in MicroInstrs to compact Vec slot IDs [0 .. numVecSlots)
    for (keel::usize i = 0; i < prog.size(); ++i) {
        MicroInstr &mi = prog[i];
        switch (mi.op) {
        case MicroOp::MoveV:
        case MicroOp::NegV:
        case MicroOp::UPlusV:
        case MicroOp::Builtin1V:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.b = keel::as<keel::u16>(regToVecSlot[mi.b]);
            break;
        case MicroOp::AddVV:
        case MicroOp::SubVV:
        case MicroOp::MulVV:
        case MicroOp::DivVV:
        case MicroOp::Builtin2VV:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.b = keel::as<keel::u16>(regToVecSlot[mi.b]);
            mi.c = keel::as<keel::u16>(regToVecSlot[mi.c]);
            break;
        case MicroOp::AddSV:
        case MicroOp::SubSV:
        case MicroOp::MulSV:
        case MicroOp::DivSV:
        case MicroOp::Builtin2SV:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.c = keel::as<keel::u16>(regToVecSlot[mi.c]);
            break;
        case MicroOp::AddVS:
        case MicroOp::SubVS:
        case MicroOp::MulVS:
        case MicroOp::DivVS:
        case MicroOp::Builtin2VS:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.b = keel::as<keel::u16>(regToVecSlot[mi.b]);
            break;
        case MicroOp::MacVVV:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.b = keel::as<keel::u16>(regToVecSlot[mi.b]);
            mi.c = keel::as<keel::u16>(regToVecSlot[mi.c]);
            mi.e = keel::as<keel::u16>(regToVecSlot[mi.e]);
            break;
        case MicroOp::MacVSV:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.b = keel::as<keel::u16>(regToVecSlot[mi.b]);
            mi.e = keel::as<keel::u16>(regToVecSlot[mi.e]);
            break;
        case MicroOp::MacSVV:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.c = keel::as<keel::u16>(regToVecSlot[mi.c]);
            mi.e = keel::as<keel::u16>(regToVecSlot[mi.e]);
            break;
        case MicroOp::MacSSV:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            mi.e = keel::as<keel::u16>(regToVecSlot[mi.e]);
            break;
        case MicroOp::SliceGet:
            mi.a = keel::as<keel::u16>(regToVecSlot[mi.a]);
            break;
        case MicroOp::SliceSetV:
            mi.c = keel::as<keel::u16>(regToVecSlot[mi.c]);
            break;
        default:
            break;
        }
    }

    // ── Step 3: Scalar dry-run across all `count` iterations to prove 100% bounds validity ──
    keel::usize matSliceLim[kMaxMats] = {};
    keel::usize matRows[kMaxMats] = {};
    for (keel::usize m = 0; m < numMats; ++m) {
        const Dims &md = R[matRegs[m]].heapDims();
        matRows[m] = md.rows();
        matSliceLim[m] = (mode == SliceMode::Row) ? md.rows() : md.cols();
    }

    keel::f64 initScalars[kMaxFrameRegs] = {};
    for (keel::usize r = 0; r < chunk.numRegisters; ++r) {
        if (preloadScalar[r])
            initScalars[r] = getArithScalarVal(R[r]);
    }

    keel::f64 finalScalars[kMaxFrameRegs] = {};
    keel::mem_copy(finalScalars, initScalars, chunk.numRegisters * sizeof(keel::f64));

    auto validOneBasedIdx = [](keel::f64 v, keel::usize lim) noexcept -> bool {
        if (!keel::is_finite(v) || v < 1.0)
            return false;
        const keel::usize u = keel::as<keel::usize>(v);
        return keel::as<keel::f64>(u) == v && u <= lim;
    };

    for (keel::usize iter = 0; iter < count; ++iter) {
        finalScalars[vReg] = start + keel::as<keel::f64>(iter) * step;
        for (keel::usize pc = 0; pc < prog.size(); ++pc) {
            const MicroInstr &mi = prog[pc];
            switch (mi.op) {
            case MicroOp::LoadConst:  finalScalars[mi.a] = mi.imm; break;
            case MicroOp::MoveS:      finalScalars[mi.a] = finalScalars[mi.b]; break;
            case MicroOp::NegS:       finalScalars[mi.a] = -finalScalars[mi.b]; break;
            case MicroOp::UPlusS:     finalScalars[mi.a] = finalScalars[mi.b]; break;
            case MicroOp::AddSS:      finalScalars[mi.a] = finalScalars[mi.b] + finalScalars[mi.c]; break;
            case MicroOp::SubSS:      finalScalars[mi.a] = finalScalars[mi.b] - finalScalars[mi.c]; break;
            case MicroOp::MulSS:      finalScalars[mi.a] = finalScalars[mi.b] * finalScalars[mi.c]; break;
            case MicroOp::DivSS:      finalScalars[mi.a] = finalScalars[mi.b] / finalScalars[mi.c]; break;
            case MicroOp::MacSSS: {
                const keel::f64 pr = finalScalars[mi.c] * finalScalars[mi.e];
                finalScalars[mi.a] = mi.flags ? (finalScalars[mi.b] + pr) : (finalScalars[mi.b] - pr);
                break;
            }
            case MicroOp::Builtin1S:
                finalScalars[mi.a] = evalBuiltin1(static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags)),
                                                  finalScalars[mi.b]);
                break;
            case MicroOp::Builtin2SS:
                finalScalars[mi.a] = evalBuiltin2(static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags)),
                                                  finalScalars[mi.b], finalScalars[mi.c]);
                break;
            case MicroOp::SliceGet:
                if (!validOneBasedIdx(finalScalars[mi.c], matSliceLim[mi.b]))
                    return false;
                break;
            case MicroOp::SliceSetV:
            case MicroOp::SliceSetS:
                if (!validOneBasedIdx(finalScalars[mi.b], matSliceLim[mi.a]))
                    return false;
                break;
            default:
                break;
            }
        }
    }

    engine_.checkCancelled();

    // ── Step 4: Prepare COW-detached matrix pointers & Vec register buffers ──
    const keel::f64 *preloadVecPtrs[kMaxVecSlots] = {};
    keel::SmallArray<Value, 16> savedPreloadVals;
    for (keel::usize vs = 0; vs < numVecSlots; ++vs) {
        const keel::u16 r = vecSlotRegs[vs];
        if (preloadVec[r]) {
            if (writtenInBody[r]) {
                // Keep a snapshot ref if R[r] will be detached/reused for post-loop output
                savedPreloadVals.push_back(R[r]);
                preloadVecPtrs[vs] = savedPreloadVals.back().doubleDataFast();
            } else {
                preloadVecPtrs[vs] = R[r].doubleDataFast();
            }
        }
    }

    const keel::f64 *matConstPtrs[kMaxMats] = {};
    keel::f64 *matMutPtrs[kMaxMats] = {};
    for (keel::usize m = 0; m < numMats; ++m) {
        if (matWritten[m]) {
            matMutPtrs[m] = R[matRegs[m]].doubleDataMutFast();
            matConstPtrs[m] = matMutPtrs[m];
        } else {
            matConstPtrs[m] = R[matRegs[m]].doubleDataFast();
        }
    }

    keel::f64 *outVecPtrs[kMaxVecSlots] = {};
    const keel::usize vecOutRows = (mode == SliceMode::Row) ? 1 : indepLen;
    const keel::usize vecOutCols = (mode == SliceMode::Row) ? indepLen : 1;
    for (keel::usize vs = 0; vs < numVecSlots; ++vs) {
        const keel::u16 r = vecSlotRegs[vs];
        if (writtenInBody[r]) {
            if (R[r].isHeapDouble() && R[r].heapRefCount() == 1
                && R[r].heapDims().ndim() == 2
                && R[r].heapDims().rows() == vecOutRows
                && R[r].heapDims().cols() == vecOutCols) {
                outVecPtrs[vs] = R[r].doubleDataMutFast();
            } else {
                R[r] = Value::matrixUninit(vecOutRows, vecOutCols, ValueType::DOUBLE, engine_.mr_);
                outVecPtrs[vs] = R[r].doubleDataMutFast();
            }
        }
    }

    // ── Step 5: Execute independent 32-lane strips in parallel across worker threads ──
    const keel::usize numStrips = (indepLen + kTileW - 1) / kTileW;
    const MicroInstr *progPtr = prog.data();
    const keel::usize progLen = prog.size();
    const keel::usize nFrameRegs = chunk.numRegisters;

    auto execStripRange = [&](keel::usize stripBegin, keel::usize stripEnd) noexcept {
        keel::f64 sReg[kMaxFrameRegs];
        VecRegBuf vRegBuf[kMaxVecSlots];
        RowMatCache rowCache[kMaxMats];

        for (keel::usize stripIdx = stripBegin; stripIdx < stripEnd; ++stripIdx) {
            const keel::usize c0 = stripIdx * kTileW;
            const keel::usize tileW = keel::min<keel::usize>(kTileW, indepLen - c0);

            // Reset scalar registers to pre-loop values
            keel::mem_copy(sReg, initScalars, nFrameRegs * sizeof(keel::f64));

            // Preload loop-carried Vec registers for this strip (replicating tail lane)
            for (keel::usize vs = 0; vs < numVecSlots; ++vs) {
                if (const keel::f64 *src = preloadVecPtrs[vs]) {
                    keel::mem_copy(vRegBuf[vs].lane, src + c0, tileW * sizeof(keel::f64));
                    if (tileW < kTileW) {
                        const keel::f64 padVal = vRegBuf[vs].lane[tileW - 1];
                        for (keel::usize j = tileW; j < kTileW; ++j)
                            vRegBuf[vs].lane[j] = padVal;
                    }
                } else {
                    for (keel::usize j = 0; j < kTileW; ++j)
                        vRegBuf[vs].lane[j] = 1.0;
                }
            }

            if (mode == SliceMode::Row) {
                for (keel::usize m = 0; m < numMats; ++m) {
                    rowCache[m].slots[0].loadedBlk = keel::Limits<keel::usize>::kMax;
                    rowCache[m].slots[0].dirtyMask = 0;
                    rowCache[m].slots[1].loadedBlk = keel::Limits<keel::usize>::kMax;
                    rowCache[m].slots[1].dirtyMask = 0;
                }
            }

            for (keel::usize iter = 0; iter < count; ++iter) {
                sReg[vReg] = start + keel::as<keel::f64>(iter) * step;

                for (keel::usize pc = 0; pc < progLen; ++pc) {
                    const MicroInstr &mi = progPtr[pc];
                    switch (mi.op) {
                    case MicroOp::LoadConst:
                        sReg[mi.a] = mi.imm;
                        break;
                    case MicroOp::MoveS:
                        sReg[mi.a] = sReg[mi.b];
                        break;
                    case MicroOp::MoveV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *src = vRegBuf[mi.b].lane;
                        keel::mem_copy(dst, src, kTileW * sizeof(keel::f64));
                        break;
                    }
                    case MicroOp::NegS:
                        sReg[mi.a] = -sReg[mi.b];
                        break;
                    case MicroOp::NegV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *src = vRegBuf[mi.b].lane;
                        for (keel::usize j = 0; j < kTileW; ++j)
                            dst[j] = -src[j];
                        break;
                    }
                    case MicroOp::UPlusS:
                        sReg[mi.a] = sReg[mi.b];
                        break;
                    case MicroOp::UPlusV: {
                        if (mi.a != mi.b)
                            keel::mem_copy(vRegBuf[mi.a].lane, vRegBuf[mi.b].lane, kTileW * sizeof(keel::f64));
                        break;
                    }
                    case MicroOp::AddSS: sReg[mi.a] = sReg[mi.b] + sReg[mi.c]; break;
                    case MicroOp::SubSS: sReg[mi.a] = sReg[mi.b] - sReg[mi.c]; break;
                    case MicroOp::MulSS: sReg[mi.a] = sReg[mi.b] * sReg[mi.c]; break;
                    case MicroOp::DivSS: sReg[mi.a] = sReg[mi.b] / sReg[mi.c]; break;

                    case MicroOp::AddVV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] + b[j];
                        break;
                    }
                    case MicroOp::SubVV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] - b[j];
                        break;
                    }
                    case MicroOp::MulVV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] * b[j];
                        break;
                    }
                    case MicroOp::DivVV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] / b[j];
                        break;
                    }

                    case MicroOp::AddSV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 s = sReg[mi.b];
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = s + b[j];
                        break;
                    }
                    case MicroOp::SubSV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 s = sReg[mi.b];
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = s - b[j];
                        break;
                    }
                    case MicroOp::MulSV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 s = sReg[mi.b];
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = s * b[j];
                        break;
                    }
                    case MicroOp::DivSV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 s = sReg[mi.b];
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = s / b[j];
                        break;
                    }

                    case MicroOp::AddVS: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 s = sReg[mi.c];
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] + s;
                        break;
                    }
                    case MicroOp::SubVS: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 s = sReg[mi.c];
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] - s;
                        break;
                    }
                    case MicroOp::MulVS: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 s = sReg[mi.c];
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] * s;
                        break;
                    }
                    case MicroOp::DivVS: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 s = sReg[mi.c];
                        for (keel::usize j = 0; j < kTileW; ++j) dst[j] = a[j] / s;
                        break;
                    }

                    case MicroOp::MacSSS: {
                        const keel::f64 pr = sReg[mi.c] * sReg[mi.e];
                        sReg[mi.a] = mi.flags ? (sReg[mi.b] + pr) : (sReg[mi.b] - pr);
                        break;
                    }
                    case MicroOp::MacVVV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *acc = vRegBuf[mi.b].lane;
                        const keel::f64 *a = vRegBuf[mi.c].lane;
                        const keel::f64 *b = vRegBuf[mi.e].lane;
                        if (mi.flags) {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc[j] + (a[j] * b[j]);
                        } else {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc[j] - (a[j] * b[j]);
                        }
                        break;
                    }
                    case MicroOp::MacVSV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *acc = vRegBuf[mi.b].lane;
                        const keel::f64 s = sReg[mi.c];
                        const keel::f64 *v = vRegBuf[mi.e].lane;
                        if (mi.flags) {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc[j] + (s * v[j]);
                        } else {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc[j] - (s * v[j]);
                        }
                        break;
                    }
                    case MicroOp::MacSVV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 acc = sReg[mi.b];
                        const keel::f64 *a = vRegBuf[mi.c].lane;
                        const keel::f64 *b = vRegBuf[mi.e].lane;
                        if (mi.flags) {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc + (a[j] * b[j]);
                        } else {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc - (a[j] * b[j]);
                        }
                        break;
                    }
                    case MicroOp::MacSSV: {
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 acc = sReg[mi.b];
                        const keel::f64 s = sReg[mi.c];
                        const keel::f64 *v = vRegBuf[mi.e].lane;
                        if (mi.flags) {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc + (s * v[j]);
                        } else {
                            for (keel::usize j = 0; j < kTileW; ++j) dst[j] = acc - (s * v[j]);
                        }
                        break;
                    }

                    case MicroOp::Builtin1S: {
                        const auto bid = static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags));
                        sReg[mi.a] = evalBuiltin1(bid, sReg[mi.b]);
                        break;
                    }
                    case MicroOp::Builtin1V: {
                        const auto bid = static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags));
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *src = vRegBuf[mi.b].lane;
                        for (keel::usize j = 0; j < kTileW; ++j)
                            dst[j] = evalBuiltin1(bid, src[j]);
                        break;
                    }
                    case MicroOp::Builtin2SS: {
                        const auto bid = static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags));
                        sReg[mi.a] = evalBuiltin2(bid, sReg[mi.b], sReg[mi.c]);
                        break;
                    }
                    case MicroOp::Builtin2VV: {
                        const auto bid = static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags));
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j)
                            dst[j] = evalBuiltin2(bid, a[j], b[j]);
                        break;
                    }
                    case MicroOp::Builtin2SV: {
                        const auto bid = static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags));
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 s = sReg[mi.b];
                        const keel::f64 *b = vRegBuf[mi.c].lane;
                        for (keel::usize j = 0; j < kTileW; ++j)
                            dst[j] = evalBuiltin2(bid, s, b[j]);
                        break;
                    }
                    case MicroOp::Builtin2VS: {
                        const auto bid = static_cast<FastBuiltinId>(static_cast<keel::i8>(mi.flags));
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        const keel::f64 *a = vRegBuf[mi.b].lane;
                        const keel::f64 s = sReg[mi.c];
                        for (keel::usize j = 0; j < kTileW; ++j)
                            dst[j] = evalBuiltin2(bid, a[j], s);
                        break;
                    }

                    case MicroOp::SliceGet: {
                        const keel::usize idx0 = keel::as<keel::usize>(sReg[mi.c]) - 1u;
                        keel::f64 *dst = vRegBuf[mi.a].lane;
                        if (mode == SliceMode::Row) {
                            const keel::usize blk = idx0 / kBlkR;
                            const keel::usize inR = idx0 % kBlkR;
                            RowTileSlot &slot = ensureRowBlock(rowCache[mi.b], blk, true,
                                                               matMutPtrs[mi.b], matConstPtrs[mi.b],
                                                               matRows[mi.b], c0, tileW);
                            keel::mem_copy(dst, slot.data + inR * kTileW, kTileW * sizeof(keel::f64));
                        } else {
                            const keel::f64 *colBase = matConstPtrs[mi.b] + idx0 * indepLen + c0;
                            keel::mem_copy(dst, colBase, tileW * sizeof(keel::f64));
                            if (tileW < kTileW) {
                                const keel::f64 padVal = dst[tileW - 1];
                                for (keel::usize j = tileW; j < kTileW; ++j)
                                    dst[j] = padVal;
                            }
                        }
                        break;
                    }

                    case MicroOp::SliceSetV: {
                        const keel::usize idx0 = keel::as<keel::usize>(sReg[mi.b]) - 1u;
                        const keel::f64 *src = vRegBuf[mi.c].lane;
                        if (mode == SliceMode::Row) {
                            const keel::usize blk = idx0 / kBlkR;
                            const keel::usize inR = idx0 % kBlkR;
                            RowTileSlot &slot = ensureRowBlock(rowCache[mi.a], blk, matRead[mi.a],
                                                               matMutPtrs[mi.a], matConstPtrs[mi.a],
                                                               matRows[mi.a], c0, tileW);
                            keel::mem_copy(slot.data + inR * kTileW, src, kTileW * sizeof(keel::f64));
                            slot.dirtyMask |= (keel::u64{1} << inR);
                        } else {
                            keel::mem_copy(matMutPtrs[mi.a] + idx0 * indepLen + c0,
                                           src, tileW * sizeof(keel::f64));
                        }
                        break;
                    }

                    case MicroOp::SliceSetS: {
                        const keel::usize idx0 = keel::as<keel::usize>(sReg[mi.b]) - 1u;
                        const keel::f64 sv = sReg[mi.c];
                        if (mode == SliceMode::Row) {
                            const keel::usize blk = idx0 / kBlkR;
                            const keel::usize inR = idx0 % kBlkR;
                            RowTileSlot &slot = ensureRowBlock(rowCache[mi.a], blk, matRead[mi.a],
                                                               matMutPtrs[mi.a], matConstPtrs[mi.a],
                                                               matRows[mi.a], c0, tileW);
                            keel::fill_n(slot.data + inR * kTileW, kTileW, sv);
                            slot.dirtyMask |= (keel::u64{1} << inR);
                        } else {
                            keel::fill_n(matMutPtrs[mi.a] + idx0 * indepLen + c0, tileW, sv);
                        }
                        break;
                    }
                    }
                }
            }

            // Flush any remaining dirty row blocks for this strip
            if (mode == SliceMode::Row) {
                for (keel::usize m = 0; m < numMats; ++m) {
                    if (matWritten[m]) {
                        flushRowBlock(rowCache[m].slots[0], matMutPtrs[m], matRows[m], c0, tileW);
                        flushRowBlock(rowCache[m].slots[1], matMutPtrs[m], matRows[m], c0, tileW);
                    }
                }
            }

            // Scatter final post-loop Vec register values for columns/rows [c0 .. c0 + tileW)
            for (keel::usize vs = 0; vs < numVecSlots; ++vs) {
                if (keel::f64 *outV = outVecPtrs[vs])
                    keel::mem_copy(outV + c0, vRegBuf[vs].lane, tileW * sizeof(keel::f64));
            }
        }
    };

    if (numStrips >= 2) {
        keel::parallel_for(numStrips, keel::usize{1}, execStripRange);
    } else {
        execStripRange(0, numStrips);
    }

    // Commit final post-loop scalar registers (including loop var `vReg`)
    R[vReg].setScalarFast(finalScalars[vReg]);
    for (keel::usize r = 0; r < chunk.numRegisters; ++r) {
        if (kind[r] == RegKind::Scalar && writtenInBody[r])
            R[r].setScalarFast(finalScalars[r]);
    }

    return true;
}

} // namespace numkit
