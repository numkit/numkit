// src/bundle/src/register/builtin/builtin_math_integration.cpp
//
// Engine adapters + the embedded-.m `integral` registration for polyfun
// integration compute. The pure calculus + Gauss-Kronrod compute lives
// engine-free in numkit::builtin (integration.cpp).

#include <keel/core.h>
#include <keel/algo.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/builtin/polyfun.hpp>
#include <numkit/builtin/detail/polyfun/integration_detail.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/core/types.hpp>
#include <numkit/ops/coercions.hpp>
#include <numkit/ops/helpers.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>


namespace numkit::builtin {
// ── Engine adapters ──────────────────────────────────────────────────
namespace detail {
// Bring polyfun compute (numkit::builtin, integration.cpp)
// into adapter scope so the bodies below stay verbatim.
using ::numkit::builtin::gradient;     using ::numkit::builtin::gradient2;
using ::numkit::builtin::del2;         using ::numkit::builtin::cumtrapz;
using ::numkit::builtin::cumtrapzDim;
using ::numkit::builtin::integral;     using ::numkit::builtin::trapz;
using ::numkit::builtin::integral2;    using ::numkit::builtin::integral3;
using ::numkit::builtin::detail::gradientND;
using ::numkit::builtin::detail::cumtrapzMatrixRows;
using ::numkit::builtin::detail::cumtrapzMatrixRowsC;
using ::numkit::builtin::detail::cumtrapzMatrixCols;
using ::numkit::builtin::detail::cumtrapzMatrixColsC;
using ::numkit::builtin::detail::trapzImpl;
using ::numkit::builtin::detail::kKronrodX;
using ::numkit::builtin::detail::kKronrodW;
using ::numkit::builtin::detail::kGaussW;

void builtin_gradient(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "gradient");
    keel::Allocator *mr = ctx.engine->allocator();
    const Dims &shape = args[0].dims();
    const bool isND = shape.is3D() || shape.ndim() > 2;

    if (!isND) {
        if (args.size() >= 2 && !args[1].isScalar() &&
            (shape.rows() == 1 || shape.cols() == 1) &&
            args[0].numel() == args[1].numel() && args[0].numel() >= 1) {
            const keel::usize n = args[0].numel();
            Value f = ops::toDoubleArray(args[0], mr);
            Value x = ops::toDoubleArray(args[1], mr);
            Value res = Value::matrix(shape.rows(), shape.cols(), ValueType::DOUBLE, mr);
            const keel::f64 *fp = f.doubleData();
            const keel::f64 *xp = x.doubleData();
            keel::f64 *rp = res.doubleDataMut();
            if (n == 1) {
                rp[0] = 0.0;
            } else {
                rp[0] = (fp[1] - fp[0]) / (xp[1] - xp[0]);
                for (keel::usize i = 1; i + 1 < n; ++i)
                    rp[i] = (fp[i + 1] - fp[i - 1]) / (xp[i + 1] - xp[i - 1]);
                rp[n - 1] = (fp[n - 1] - fp[n - 2]) / (xp[n - 1] - xp[n - 2]);
            }
            outs[0] = keel::move(res);
            return;
        }
        // Vector / 2-D matrix — unchanged fast paths.
        keel::f64 hx = 1.0, hy = 1.0;
        if (args.size() >= 2) hx = args[1].toScalar();
        if (args.size() >= 3) hy = args[2].toScalar();
        else                  hy = hx;  // single spacing applies to both axes

        if (nargout <= 1) {
            outs[0] = gradient(args[0], hx, mr);
            return;
        }
        auto [fx, fy] = gradient2(args[0], hx, hy, mr);
        outs[0] = keel::move(fx);
        outs[1] = keel::move(fy);
        return;
    }

    // N-D (3-D+) array: one gradient per dimension, up to nargout.
    const keel::usize nout = (nargout < 1) ? 1 : nargout;
    keel::ArenaTemp arena = keel::get_scratch(mr);
    auto hs = keel::Array<keel::f64>(arena.allocator());
    const keel::usize nspac = (args.size() >= 2) ? args.size() - 1 : 0;
    if (nspac == 0) {
        hs.assign(nout, 1.0);
    } else if (nspac == 1) {
        hs.assign(nout, args[1].toScalar());  // single spacing → every dim
    } else {
        for (keel::usize i = 1; i < args.size(); ++i) hs.push_back(args[i].toScalar());
        while (hs.size() < nout) hs.push_back(1.0);
    }
    auto results = gradientND(args[0], hs.data(), hs.size(), nout, mr);
    for (keel::usize o = 0; o < nout && o < outs.size(); ++o)
        outs[o] = keel::move(results[o]);
}

void builtin_del2(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "del2");
    keel::Allocator *mr = ctx.engine->allocator();
    keel::f64 h = 1.0;
    if (args.size() >= 2) {
        if (!args[1].isScalar())
            throw Error("del2: coordinate-vector spacing is not supported in "
                        "this revision (use a scalar spacing h)",
                        0, 0, "del2", "", "numkit:del2:spacing");
        h = args[1].toScalar();
    }
    if (args.size() >= 3)
        throw Error("del2: per-axis spacing (hx, hy) is not supported in this "
                    "revision (use a single scalar h)",
                    0, 0, "del2", "", "numkit:del2:spacing");
    outs[0] = del2(args[0], h, mr);
}

void builtin_cumtrapz(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "cumtrapz");
    keel::Allocator *mr = ctx.engine->allocator();
    if (args.size() == 1) {
        outs[0] = cumtrapz(args[0], mr);
        return;
    }
    if (args.size() == 2) {
        // A scalar 2nd arg is always the dim → cumtrapz(Y, dim).
        // Otherwise it is X in cumtrapz(X, Y) (X is a coordinate vector
        // or same-size matrix).
        if (args[1].isScalar()) {
            outs[0] = cumtrapzDim(args[0], argcheck::dimArg(args[1], "cumtrapz"), mr);
            return;
        }
        outs[0] = cumtrapz(args[0], args[1], mr);
        return;
    }
    // cumtrapz(X, Y, dim): X is a coordinate vector of length size(Y,dim)
    // (MATLAB), broadcast across the other dimension. nk also accepts
    // an X matrix the same size as Y (per-element spacing — extension).
    const keel::i32 dim = argcheck::dimArg(args[2], "cumtrapz");
    const Value &x = args[0], &y = args[1];
    if (x.type() == ValueType::COMPLEX)
        throw Error("cumtrapz: the X coordinate must be real",
                     0, 0, "cumtrapz", "", "numkit:cumtrapz:complexX");
    const bool yIsC = (y.type() == ValueType::COMPLEX);
    const keel::usize rows = y.dims().rows(), cols = y.dims().cols();
    Value ys;
    if (!yIsC) ys = ops::toDoubleArray(y, mr);
    auto xs = ops::toDoubleArray(x, mr);
    const keel::f64 *xsrc = xs.doubleData();

    auto xMat = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    keel::f64 *dx = xMat.doubleDataMut();
    const bool xIsVec = x.dims().isVector() || x.isScalar();
    if (x.dims().rows() == rows && x.dims().cols() == cols) {
        keel::copy_n(xsrc, rows * cols, dx);   // per-element
    } else if (xIsVec && dim == 2 && x.numel() == cols) {
        for (keel::usize c = 0; c < cols; ++c)
            for (keel::usize r = 0; r < rows; ++r) dx[c * rows + r] = xsrc[c];
    } else if (xIsVec && dim != 2 && x.numel() == rows) {
        for (keel::usize c = 0; c < cols; ++c)
            for (keel::usize r = 0; r < rows; ++r) dx[c * rows + r] = xsrc[r];
    } else {
        throw Error("cumtrapz: X must be a vector of length size(Y,dim)",
                     0, 0, "cumtrapz", "", "numkit:cumtrapz:shapeMismatch");
    }
    if (dim == 2)
        outs[0] = yIsC ? cumtrapzMatrixRowsC(y.complexData(), dx, rows, cols, mr)
                       : cumtrapzMatrixRows(ys.doubleData(), dx, rows, cols, mr);
    else
        outs[0] = yIsC ? cumtrapzMatrixColsC(y.complexData(), dx, rows, cols, mr)
                       : cumtrapzMatrixCols(ys.doubleData(), dx, rows, cols, mr);
}

// C++ primitive for the embedded-.m integral: returns the Gauss-Kronrod-15
// abscissae + weights (NO f-calls). The .m wrapper does the f-evaluations and
// the adaptive recursion, so the integrand is pausable. xk/wk: 15-vectors,
// wg: the 7 Gauss weights. (vm_callbacks_plan.md)
void builtin_gk15_nodes(keel::ArrayRef<Value> /*args*/, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs,
                    CallContext &ctx)
{
    auto *mr = ctx.engine->allocator();
    Value xk = Value::matrix(1, 15, ValueType::DOUBLE, mr);
    Value wk = Value::matrix(1, 15, ValueType::DOUBLE, mr);
    Value wg = Value::matrix(1, 7, ValueType::DOUBLE, mr);
    for (keel::i32 i = 0; i < 15; ++i) {
        xk.doubleDataMut()[i] = kKronrodX[i];
        wk.doubleDataMut()[i] = kKronrodW[i];
    }
    for (keel::i32 i = 0; i < 7; ++i)
        wg.doubleDataMut()[i] = kGaussW[i];
    if (outs.size() >= 1) outs[0] = keel::move(xk);
    if (outs.size() >= 2) outs[1] = keel::move(wk);
    if (outs.size() >= 3) outs[2] = keel::move(wg);
}

static bool isCallableHandleArg(const Value &v)
{
    return v.isFuncHandle();
}

void builtin_integral(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 3)
        throw Error("integral: requires at least 3 arguments (fn, a, b)",
                     0, 0, "integral", "", "numkit:integral:nargin");
    if (!isCallableHandleArg(args[0]))
        throw Error("integral: 1st argument must be a function handle",
                     0, 0, "integral", "", "numkit:integral:fnType");
    const keel::f64 a = args[1].toScalar();
    const keel::f64 b = args[2].toScalar();
    keel::f64 absTol = 1e-10;
    for (keel::usize i = 3; i + 1 < args.size(); i += 2) {
        if (!args[i].isText())
            throw Error("integral: expected option name (string)",
                         0, 0, "integral", "", "numkit:integral:badFlag");
        keel::String key = args[i].toString();
        key.to_ascii_lower_in_place();
        if (key == "abstol") {
            absTol = args[i + 1].toScalar();
        } else {
            throw Error(keel::format("integral: unsupported option '{}'", key),
                         0, 0, "integral", "", "numkit:integral:badFlag");
        }
    }
    auto handle = args[0];
    auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                               keel::Allocator * /*mr*/) {
        auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
        for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
            ou[i] = keel::move(r[i]);
    };
    outs[0] = integral(cb, a, b, absTol, ctx.engine->allocator());
}

static keel::f64 integral2AbsTol(keel::ArrayRef<Value> args, keel::usize firstOpt)
{
    keel::f64 absTol = 1e-10;
    for (keel::usize i = firstOpt; i + 1 < args.size(); i += 2) {
        keel::String key = args[i].toString();
        key.to_ascii_lower_in_place();
        if (key == "abstol") absTol = args[i + 1].toScalar();
    }
    return absTol;
}

void builtin_integral2(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, "integral2");
    if (!isCallableHandleArg(args[0]))
        throw Error("integral2: 1st argument must be a function handle",
                     0, 0, "integral2", "", "numkit:integral2:fnType");
    const keel::f64 a = args[1].toScalar(), b = args[2].toScalar();
    const keel::f64 c = args[3].toScalar(), d = args[4].toScalar();
    const keel::f64 absTol = integral2AbsTol(args, 5);
    auto handle = args[0];
    auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                               keel::Allocator * /*mr*/) {
        auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
        for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
            ou[i] = keel::move(r[i]);
    };
    outs[0] = integral2(cb, a, b, c, d, absTol, ctx.engine->allocator());
}

void builtin_integral3(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 7, "integral3");
    argcheck::checkNargin(args.size(), 7, 7, "integral3");
    if (!isCallableHandleArg(args[0]))
        throw Error("integral3: 1st argument must be a function handle",
                     0, 0, "integral3", "", "numkit:integral3:fnType");
    const keel::f64 a = args[1].toScalar(), b = args[2].toScalar();
    const keel::f64 c = args[3].toScalar(), d = args[4].toScalar();
    const keel::f64 e = args[5].toScalar(), f = args[6].toScalar();
    const keel::f64 absTol = integral2AbsTol(args, 7);
    auto handle = args[0];
    auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                               keel::Allocator * /*mr*/) {
        auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
        for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
            ou[i] = keel::move(r[i]);
    };
    outs[0] = integral3(cb, a, b, c, d, e, f, absTol, ctx.engine->allocator());
}

// quadgk = adaptive Gauss-Kronrod 1-D quadrature = the existing `integral`.
// [q, errbnd] = quadgk(...); we return q and the requested tolerance as a
// (conservative) error-bound placeholder.
void builtin_quadgk(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, "quadgk");
    if (!isCallableHandleArg(args[0]))
        throw Error("quadgk: 1st argument must be a function handle",
                     0, 0, "quadgk", "", "numkit:quadgk:fnType");
    const keel::f64 a = args[1].toScalar(), b = args[2].toScalar();
    const keel::f64 absTol = integral2AbsTol(args, 3);
    auto handle = args[0];
    auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                               keel::Allocator * /*mr*/) {
        auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
        for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
            ou[i] = keel::move(r[i]);
    };
    outs[0] = integral(cb, a, b, absTol, ctx.engine->allocator());
    if (outs.size() >= 2) outs[1] = Value::scalar(absTol, ctx.engine->allocator());
}

// quad2d = the older name for a rectangular double integral = integral2.
void builtin_quad2d(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, "quad2d");
    if (!isCallableHandleArg(args[0]))
        throw Error("quad2d: 1st argument must be a function handle",
                     0, 0, "quad2d", "", "numkit:quad2d:fnType");
    const keel::f64 a = args[1].toScalar(), b = args[2].toScalar();
    const keel::f64 c = args[3].toScalar(), d = args[4].toScalar();
    const keel::f64 absTol = integral2AbsTol(args, 5);
    auto handle = args[0];
    auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                               keel::Allocator * /*mr*/) {
        auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
        for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
            ou[i] = keel::move(r[i]);
    };
    outs[0] = integral2(cb, a, b, c, d, absTol, ctx.engine->allocator());
}

void builtin_trapz(keel::ArrayRef<Value> args, keel::usize /*nargout*/, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "trapz");
    auto *mr = ctx.engine->allocator();
    // MATLAB promotes a logical X and/or Y to double (trapz(logical([1 0 1 1]))
    // = 2, class double — bugs/builtin/trapz-logical.md). Only logical is
    // coerced; the doubleData() paths below still throw for char / other
    // non-numeric, which matches MATLAB ("numeric or logical" only). The
    // sibling cumtrapz already handles this via its toDoubleCopy reader.
    Value a0 = args[0].isLogical() ? ops::toDoubleArray(args[0], mr) : args[0];
    if (args.size() == 1) {
        outs[0] = trapz(a0, mr);
        return;
    }
    Value a1 = args[1].isLogical() ? ops::toDoubleArray(args[1], mr) : args[1];
    if (args.size() == 2) {
        // trapz(Y, dim) when the 2nd arg is a scalar; trapz(X, Y) otherwise.
        if (!a1.isText() && a1.numel() == 1)
            outs[0] = trapzImpl(a0, argcheck::dimArg(a1, "trapz"),
                                nullptr, mr);
        else
            outs[0] = trapz(a0, a1, mr);
        return;
    }
    // trapz(X, Y, dim): integrate Y along dim with X spacing.
    const keel::i32 dim = argcheck::dimArg(args[2], "trapz");
    const keel::usize along = (dim != 2) ? a1.dims().rows() : a1.dims().cols();
    if (a0.numel() != along)
        throw Error("trapz: numel(x) must match size(y, dim)",
                     0, 0, "trapz", "", "numkit:trapz:lengthMismatch");
    outs[0] = trapzImpl(a1, dim, a0.doubleData(), mr);
}

} // namespace detail

// ── integral as an embedded `.m` wrapper (vm_callbacks_plan.md) ───────────────
// The registered integral is implemented in `.m`: the integrand is evaluated
// from bytecode (pausable), and the adaptive Gauss-Kronrod recursion is the
// natural `.m` recursion. The `__gk15_nodes` C++ primitive supplies the
// abscissae/weights (no f-calls); the per-node accumulation mirrors the C++
// gaussKronrod15 loop exactly (fused K/G in node order) so results are
// bit-identical to the synchronous `Value integral(...)` API, which is retained.
static const char *kIntegralMSource = R"NUMKIT_M(
function r = integral(fn, a, b, opt, optval)
  if ~(strcmp(class(fn), 'function_handle') || iscell(fn))
    error('numkit:integral:fnType', 'integral: 1st argument must be a function handle');
  end
  absTol = 1e-10;
  if nargin >= 4
    if nargin < 5
      error('numkit:integral:badFlag', 'integral: option name without a value');
    end
    if ~strcmp(lower(opt), 'abstol')
      error('numkit:integral:badFlag', 'integral: unsupported option');
    end
    absTol = optval;
  end
  if ~(isfinite(a) && isfinite(b))
    error('numkit:integral:badBounds', 'integral: bounds must be finite');
  end
  if absTol <= 0
    error('numkit:integral:badTol', 'integral: absTol must be positive');
  end
  sgn = 1;
  if b < a
    t = a; a = b; b = t; sgn = -1;
  end
  if a == b
    r = 0; return;
  end
  [xk, wk, wg] = __gk15_nodes();
  r = sgn * numkit_adaptint(fn, a, b, absTol, 0, xk, wk, wg);
end

function [K, G] = numkit_gk15(fn, a, b, xk, wk, wg)
  half = 0.5*(b - a);
  mid = 0.5*(b + a);
  K = 0; G = 0; gi = 1;
  for j = 1:15
    fvj = fn(mid + half*xk(j));
    K = K + wk(j)*fvj;
    if mod(j, 2) == 0
      G = G + wg(gi)*fvj;
      gi = gi + 1;
    end
  end
  K = half*K;
  G = half*G;
end

function r = numkit_adaptint(fn, a, b, tol, depth, xk, wk, wg)
  [K, G] = numkit_gk15(fn, a, b, xk, wk, wg);
  if abs(K - G) < 0.01*tol || depth >= 20
    r = K;
    return;
  end
  mid = 0.5*(a + b);
  r = numkit_adaptint(fn, a, mid, tol*0.5, depth+1, xk, wk, wg) + numkit_adaptint(fn, mid, b, tol*0.5, depth+1, xk, wk, wg);
end
)NUMKIT_M";

static const char *kQuadMSource = R"NUMKIT_M(
function [q, fcnt] = quad(fun, a, b, tol, varargin)
    % quad(fun, a, b[, tol[, trace]]): adaptive quadrature (legacy alias for integral).
    if ischar(fun) || isstring(fun)
        fun = str2func(char(fun));
    end
    if nargin < 4 || isempty(tol)
        tol = 1e-6;
    end
    q = integral(fun, a, b, 'AbsTol', tol);
    fcnt = 15;
end
)NUMKIT_M";

void registerIntegralM(Engine &engine)
{
    engine.registerBuiltinMSource(kIntegralMSource);
    engine.registerBuiltinMSource(kQuadMSource);
}


// Legacy textbook forms (fieldtest portion 10, springer-math books):
//   inline(expr, arg1, ...) — the legacy anonymous-function constructor
//   impulse(b, a, t)        — the analog impulse response of b(s)/a(s)
//     evaluated on the t grid (partial fractions via residue; strictly
//     proper transfers — direct-feedthrough terms error clearly).
static const char *kInlineClassSource = R"NUMKIT_M(

classdef inline
    % inline(expr, arg1, ...) — the legacy anonymous-function constructor.
    % MATLAB semantics (probed R2025b): class(f) == 'inline', formula(f)
    % and char(f) return the expression source, f(x) evaluates. Callable
    % via the subsref overload.
    properties
        expr
        args
        fh
    end
    methods
        function obj = inline(exprstr, varargin)
            if ~ischar(exprstr)
                error('inline: expression must be a char vector');
            end
            obj.expr = exprstr;
            obj.args = varargin;
            if isempty(varargin)
                toks = regexp(exprstr, '[0-9.]*[A-Za-z][A-Za-z0-9_]*', 'match');
                vname = 'x';
                for m = 1:numel(toks)
                    tk = toks{m};
                    if tk(1) <= '9'
                        continue;
                    end
                    if ~isempty(strfind(exprstr, [tk '(']))
                        continue;
                    end
                    if strcmp(tk, 'pi') || strcmp(tk, 'i') || strcmp(tk, 'j') || strcmp(tk, 'inf') || strcmp(tk, 'Inf') || strcmp(tk, 'nan') || strcmp(tk, 'NaN') || strcmp(tk, 'eps')
                        continue;
                    end
                    vname = tk;
                    break;
                end
                obj.args = {vname};
                obj.fh = str2func(['@(' vname ') ' exprstr]);
            else
                args = '';
                for k = 1:numel(varargin)
                    args = [args ',' varargin{k}];
                end
                obj.fh = str2func(['@(' args(2:end) ') ' exprstr]);
            end
        end
        function r = subsref(obj, s)
            if strcmp(s(1).type, '()')
                % Direct handle call with CSL-splat — the underlying
                % f(c{:}) gap is fixed (CALL_INDIRECT_FLATTEN), so the
                % old feval bridge is retired
                % (bugs/closed/lang/handle-call-csl-splat).
                r = obj.fh(s(1).subs{:});
            else
                r = builtin('subsref', obj, s);
            end
        end
        function s = char(obj)
            s = obj.expr;
        end
        function s = formula(obj)
            s = obj.expr;
        end
        function disp(obj)
            fprintf(['     Inline function:' char(10) '     %s(%s)' char(10)], ...
                    strjoin(obj.args, ','), obj.expr);
        end
    end
end

)NUMKIT_M";

static const char *kImpulseMSource = R"NUMKIT_M(
function [h, tout, x] = impulse(b, a, t)
    % impulse(b, a, t): analog impulse response of b(s)/a(s) on the t
    % grid — the legacy Signals & Systems textbook form (probed vs
    % MATLAB R2025b). Repeated poles supported since 2026-09-06:
    % residue returns the partial-fraction coefficients in ascending
    % power order within each repeated group, and the m-loop below
    % turns them into t^(m-1)/(m-1)! * exp(p t) terms. Direct-
    % feedthrough k terms are not representable on a grid — MATLAB
    % samples the strictly-proper part only (probed: impulse([1 0],
    % [1 1]) at t=0 gives -e^0, not delta).
    [rk, pk, ~] = residue(b, a);
    n = numel(pk);
    % MATLAB R2025b shape contract (probed): h is a Nx1 COLUMN whatever
    % t's orientation, and tout is EMPTY for the (b,a,t) form.
    tc = t(:);
    h = zeros(numel(t), 1);
    tol = 1e-8;
    for k = 1:n
        m = 1;
        for j = k:-1:1
            if abs(pk(j) - pk(k)) <= tol * (1 + abs(pk(k)))
                m = k - j + 1;
            end
        end
        h = h + rk(k) .* tc.^(m-1) ./ factorial(m-1) .* exp(pk(k) .* tc);
    end
    if isreal(b) && isreal(a)
        h = real(h);
    end
    tout = [];
    x = [];
)NUMKIT_M";

void registerInlineImpulseM(Engine &engine)
{
    // registerBuiltinClassSource parses the CLASSDEF_DEF and calls
    // registerClassDef directly (the same call the compiler makes for a
    // classdef statement) AND retains the text so `clear all/classes`
    // can replay it — the evalSafe form died with the first clear.
    engine.registerBuiltinClassSource(kInlineClassSource);
    engine.registerBuiltinMSource(kImpulseMSource);
}

} // namespace numkit::builtin
