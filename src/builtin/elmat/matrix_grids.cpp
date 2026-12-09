// src/builtin/elmat/matrix_grids.cpp
//
// Thin Value-level concatenation and grid builders delegating meshgrid/ndgrid
// kernels to keel::vmath.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/tuple.h>
#include <keel/vmath.h>
#include <numkit/builtin/elmat.hpp>
#include <numkit/value/argcheck.hpp>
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
keel::Tuple<Value, Value> meshgrid(const Value &x, keel::Allocator *mr)
{
    return meshgrid(x, x, mr);
}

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

void meshgrid(const Value &x, const Value &y, const Value &z, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (y.isUnset()) {
        argcheck::checkNargout(outs.size(), 2u, "meshgrid");
        auto [X, Y] = meshgrid(x, x, mr);
        if (outs.size() > 0u) outs[0] = keel::move(X);
        if (outs.size() > 1u) outs[1] = keel::move(Y);
        return;
    }
    if (z.isUnset()) {
        argcheck::checkNargout(outs.size(), 2u, "meshgrid");
        auto [X, Y] = meshgrid(x, y, mr);
        if (outs.size() > 0u) outs[0] = keel::move(X);
        if (outs.size() > 1u) outs[1] = keel::move(Y);
        return;
    }
    auto [X, Y, Z] = meshgrid(x, y, z, mr);
    if (outs.size() > 0u) outs[0] = keel::move(X);
    if (outs.size() > 1u) outs[1] = keel::move(Y);
    if (outs.size() > 2u) outs[2] = keel::move(Z);
}

void ndgrid(const Value &x0, keel::ArrayRef<Value> more, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (more.empty()) {
        if (outs.size() <= 1u) {
            const keel::usize d[2] = {x0.numel(), 1u};
            if (!outs.empty())
                outs[0] = reshape(x0, keel::ArrayRef<keel::usize>(d, 2u), mr);
            return;
        }
        if (outs.size() == 2u) {
            auto [X, Y] = ndgrid(x0, x0, mr);
            outs[0] = keel::move(X);
            outs[1] = keel::move(Y);
            return;
        }
        if (outs.size() == 3u) {
            auto [X, Y, Z] = ndgrid(x0, x0, x0, mr);
            outs[0] = keel::move(X);
            outs[1] = keel::move(Y);
            outs[2] = keel::move(Z);
            return;
        }
        const keel::usize D = outs.size();
        const keel::usize n0 = x0.numel();
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::usize> shape(scratch.allocator());
        shape.assign(D, n0);
        keel::Array<keel::usize> strides(scratch.allocator());
        strides.assign(D, 1u);
        keel::usize total = (D == 0u) ? 0u : 1u;
        for (keel::usize k = 0u; k < D; ++k) {
            strides[k] = total;
            total *= shape[k];
        }
        const keel::ArrayRef<keel::f64> x0v = x0.viewDouble(scratch);
        for (keel::usize m = 0u; m < D; ++m) {
            Value G = Value::matrixND(shape.data(), keel::as<keel::i32>(D), ValueType::DOUBLE, mr);
            keel::f64 *gd = G.doubleDataMut();
            const keel::usize stride_m = strides[m];
            for (keel::usize lin = 0u; lin < total; ++lin) {
                const keel::usize coord = (lin / stride_m) % n0;
                gd[lin] = x0v[coord];
            }
            outs[m] = keel::move(G);
        }
        return;
    }

    if (more.size() == 1u) {
        auto [X, Y] = ndgrid(x0, more[0], mr);
        if (outs.size() > 0u) outs[0] = keel::move(X);
        if (outs.size() > 1u) outs[1] = keel::move(Y);
        return;
    }
    if (more.size() == 2u) {
        auto [X, Y, Z] = ndgrid(x0, more[0], more[1], mr);
        if (outs.size() > 0u) outs[0] = keel::move(X);
        if (outs.size() > 1u) outs[1] = keel::move(Y);
        if (outs.size() > 2u) outs[2] = keel::move(Z);
        return;
    }

    const keel::usize D = 1u + more.size();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::usize> shape(D, scratch.allocator());
    keel::Array<keel::usize> strides(scratch.allocator());
    strides.assign(D, 1u);
    keel::usize total = 1u;
    for (keel::usize k = 0u; k < D; ++k) {
        const Value &xk = (k == 0u) ? x0 : more[k - 1u];
        shape[k] = xk.numel();
        strides[k] = total;
        total *= shape[k];
    }
    const keel::usize outCount = keel::min(outs.size(), D);
    for (keel::usize m = 0u; m < outCount; ++m) {
        Value G = Value::matrixND(shape.data(), keel::as<keel::i32>(D), ValueType::DOUBLE, mr);
        keel::f64 *gd = G.doubleDataMut();
        const keel::usize stride_m = strides[m];
        const keel::usize len_m = shape[m];
        const Value &xm = (m == 0u) ? x0 : more[m - 1u];
        const keel::ArrayRef<keel::f64> mv = xm.viewDouble(scratch);
        for (keel::usize lin = 0u; lin < total; ++lin) {
            const keel::usize coord = (lin / stride_m) % len_m;
            gd[lin] = mv[coord];
        }
        outs[m] = keel::move(G);
    }
}

} // namespace numkit::builtin
