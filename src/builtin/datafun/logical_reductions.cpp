// src/builtin/datafun/logical_reductions.cpp
//
// Reference-engine parity any() / all() tensor reductions over Value,
// delegating B x N x O scans to keel::vmath::reduce_any_all_bno_{f64,u8,c64}.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>
#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/sys/reductions.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {
namespace {

template <bool IsAny>
void runLogicalBno(const Value &x, keel::usize B, keel::usize sliceLen, keel::usize O, keel::u8 *dst)
{
    if (x.type() == ValueType::DOUBLE) {
        keel::vmath::reduce_any_all_bno_f64(x.doubleData(), B, sliceLen, O, IsAny, dst);
        return;
    }
    if (x.type() == ValueType::LOGICAL) {
        keel::vmath::reduce_any_all_bno_u8(x.logicalData(), B, sliceLen, O, IsAny, dst);
        return;
    }
    if (x.isComplex()) {
        keel::vmath::reduce_any_all_bno_c64(x.complexData(), B, sliceLen, O, IsAny, dst);
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    keel::vmath::reduce_any_all_bno_f64(xv.data(), B, sliceLen, O, IsAny, dst);
}

template <bool IsAny>
Value logicalReduceImpl(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    if (x.isEmpty())
        return Value::logicalScalar(IsAny ? false : true, mr);
    if (x.isScalar()) {
        const bool nz = x.isComplex()
            ? (x.toComplex().real() != 0.0 || x.toComplex().imag() != 0.0)
            : (x.toScalar() != 0.0);
        return Value::logicalScalar(nz, mr);
    }
    if (x.dims().isVector()) {
        keel::u8 res = 0u;
        runLogicalBno<IsAny>(x, 1u, x.numel(), 1u, &res);
        return Value::logicalScalar(res != 0u, mr);
    }

    const keel::i32 d = numkit::sys::resolveDim(x, dim, IsAny ? "any" : "all");
    const auto &dd = x.dims();
    const auto ext = numkit::sys::bnoExtentForDim(dd, d);

    if (dd.ndim() >= 4 && d >= 1 && d <= dd.ndim()) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        auto shape = numkit::sys::outShapeForDimND(x, d, scratch.allocator());
        Value out = Value::matrixNDUninit(
            shape.data(), keel::as<keel::i32>(shape.size()), ValueType::LOGICAL, mr);
        runLogicalBno<IsAny>(x, ext.B, ext.N, ext.O, out.logicalDataMut());
        return out;
    }

    const auto outShape = numkit::sys::outShapeForDim(x, d);
    Value out = createMatrixUninit(outShape, ValueType::LOGICAL, mr);
    runLogicalBno<IsAny>(x, ext.B, ext.N, ext.O, out.logicalDataMut());
    return out;
}

} // namespace

Value anyOf(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return logicalReduceImpl<true>(x, dim, mr);
}

Value allOf(const Value &x, keel::i32 dim, keel::Allocator *mr)
{
    return logicalReduceImpl<false>(x, dim, mr);
}

} // namespace numkit::builtin
