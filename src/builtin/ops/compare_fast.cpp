// ops/src/builtin/ops/compare_fast.cpp
//
// Value-level relational comparison dispatch (`==`, `~=`, `<`, `>`, `<=`, `>=`)
// forwarding to `keel::vmath::{cmp_vv, cmp_vs, cmp_int_vs_f64}`.

#include <keel/core.h>
#include <keel/math.h>
#include <keel/vmath.h>
#include <numkit/builtin/compare.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {
namespace {

using detail::CmpKind;
using detail::compatibleShape;
using detail::flipCmp;
using detail::isRealComparable;
using detail::isSupportedScalar;
using detail::isU8Like;
using detail::u8LikeData;

constexpr keel::vmath::CmpOp toVmathCmp(CmpKind op) noexcept
{
    switch (op) {
    case CmpKind::Eq: return keel::vmath::CmpOp::Eq;
    case CmpKind::Ne: return keel::vmath::CmpOp::Ne;
    case CmpKind::Lt: return keel::vmath::CmpOp::Lt;
    case CmpKind::Gt: return keel::vmath::CmpOp::Gt;
    case CmpKind::Le: return keel::vmath::CmpOp::Le;
    case CmpKind::Ge: return keel::vmath::CmpOp::Ge;
    }
    return keel::vmath::CmpOp::Eq;
}

Value runArrayVsScalar(keel::vmath::CmpOp op, const Value &arr, const Value &scl, keel::Allocator *mr)
{
    keel::f64 s = 0.0;
    if (!isSupportedScalar(scl, s))
        return Value{};

    const keel::usize n = arr.numel();
    const ValueType at = arr.type();

    if (at == ValueType::DOUBLE) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vs<keel::f64>(op, arr.doubleData(), s, r.logicalDataMut(), n);
        return r;
    }
    if (at == ValueType::SINGLE) {
        if (scl.type() == ValueType::SINGLE) {
            auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
            if (n > 0u)
                keel::vmath::cmp_vs<keel::f32>(op, arr.singleData(), scl.singleData()[0], r.logicalDataMut(), n);
            return r;
        }
        const keel::f32 sf = keel::as<keel::f32>(s);
        if (keel::is_nan(s) || keel::as<keel::f64>(sf) == s) {
            auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
            if (n > 0u)
                keel::vmath::cmp_vs<keel::f32>(op, arr.singleData(), sf, r.logicalDataMut(), n);
            return r;
        }
        return Value{};
    }
    if (isU8Like(arr)) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_int_vs_f64<keel::u8>(op, u8LikeData(arr), s, r.logicalDataMut(), n);
        return r;
    }
    if (at == ValueType::INT32) {
        auto r = createLikeUninit(arr, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_int_vs_f64<keel::i32>(op, arr.int32Data(), s, r.logicalDataMut(), n);
        return r;
    }
    return Value{};
}

Value dispatchFast(CmpKind op, const Value &a, const Value &b, keel::Allocator *mr)
{
    if (!isRealComparable(a) || !isRealComparable(b))
        return Value{};
    if (!compatibleShape(a, b))
        return Value{};
    if (a.isScalar() && b.isScalar())
        return Value{};

    const keel::vmath::CmpOp vop = toVmathCmp(op);
    if (b.isScalar())
        return runArrayVsScalar(vop, a, b, mr);
    if (a.isScalar())
        return runArrayVsScalar(keel::vmath::flip_cmp(vop), b, a, mr);

    const keel::usize n = a.numel();
    const ValueType at = a.type();
    const ValueType bt = b.type();

    if (at == ValueType::DOUBLE && bt == ValueType::DOUBLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::f64>(vop, a.doubleData(), b.doubleData(), r.logicalDataMut(), n);
        return r;
    }
    if (at == ValueType::SINGLE && bt == ValueType::SINGLE) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::f32>(vop, a.singleData(), b.singleData(), r.logicalDataMut(), n);
        return r;
    }
    if (isU8Like(a) && isU8Like(b)) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::u8>(vop, u8LikeData(a), u8LikeData(b), r.logicalDataMut(), n);
        return r;
    }
    if (at == ValueType::INT32 && bt == ValueType::INT32) {
        auto r = createLikeUninit(a, ValueType::LOGICAL, mr);
        if (n > 0u)
            keel::vmath::cmp_vv<keel::i32>(vop, a.int32Data(), b.int32Data(), r.logicalDataMut(), n);
        return r;
    }
    return Value{};
}

} // namespace

Value eqFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Eq, a, b, mr); }
Value neFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Ne, a, b, mr); }
Value ltFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Lt, a, b, mr); }
Value gtFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Gt, a, b, mr); }
Value leFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Le, a, b, mr); }
Value geFast(const Value &a, const Value &b, keel::Allocator *mr) { return dispatchFast(CmpKind::Ge, a, b, mr); }

} // namespace numkit::builtin
