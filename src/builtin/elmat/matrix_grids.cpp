// src/builtin/elmat/matrix_grids.cpp
//
// Thin Value-level concatenation and grid builders delegating meshgrid/ndgrid
// kernels to keel::vmath.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

// ── Concatenation ────────────────────────────────────────────────────
Value horzcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value();
    return Value::horzcat(values.data(), values.size(), mr);
}

Value vertcat(keel::ArrayRef<Value> values, keel::Allocator *mr)
{
    if (values.empty())
        return Value();
    return Value::vertcat(values.data(), values.size(), mr);
}

// ── Grids ────────────────────────────────────────────────────────────
keel::Tuple<Value, Value> meshgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    auto X = Value::matrixUninit(ny, nx, ValueType::DOUBLE, mr);
    auto Y = Value::matrixUninit(ny, nx, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::meshgrid_2d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), X.doubleDataMut(), Y.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

keel::Tuple<Value, Value, Value>
meshgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3dUninit(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3dUninit(ny, nx, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3dUninit(ny, nx, nz, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::meshgrid_3d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), z.viewDouble(scratch),
        X.doubleDataMut(), Y.doubleDataMut(), Z.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}

keel::Tuple<Value, Value>
ndgrid(const Value &x, const Value &y, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel();
    auto X = Value::matrixUninit(nx, ny, ValueType::DOUBLE, mr);
    auto Y = Value::matrixUninit(nx, ny, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::ndgrid_2d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), X.doubleDataMut(), Y.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y));
}

keel::Tuple<Value, Value, Value>
ndgrid(const Value &x, const Value &y, const Value &z, keel::Allocator *mr)
{
    const keel::usize nx = x.numel(), ny = y.numel(), nz = z.numel();
    auto X = Value::matrix3dUninit(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Y = Value::matrix3dUninit(nx, ny, nz, ValueType::DOUBLE, mr);
    auto Z = Value::matrix3dUninit(nx, ny, nz, ValueType::DOUBLE, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::vmath::ndgrid_3d_f64(
        x.viewDouble(scratch), y.viewDouble(scratch), z.viewDouble(scratch),
        X.doubleDataMut(), Y.doubleDataMut(), Z.doubleDataMut());
    return keel::make_tuple(keel::move(X), keel::move(Y), keel::move(Z));
}

} // namespace numkit::builtin
