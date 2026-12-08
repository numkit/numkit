/// @file math_library.cpp
/// @brief MathLibrary installer wiring `numkit::math` builtins and embedded .m helpers.

#include <numkit/math/library.hpp>
#include <numkit/math.hpp>
#include <numkit/core/engine.hpp>

namespace numkit {

namespace {

const char *kIntegralMSource = R"NUMKIT_M(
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

const char *kQuadMSource = R"NUMKIT_M(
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

const char *kInlineClassSource = R"NUMKIT_M(

classdef inline
    % inline(expr, arg1, ...) — the legacy anonymous-function constructor.
    % Reference engine semantics (probed R2025b): class(f) == 'inline', formula(f)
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

const char *kImpulseMSource = R"NUMKIT_M(
function [h, tout, x] = impulse(b, a, t)
    % impulse(b, a, t): analog impulse response of b(s)/a(s) on the t
    % grid — the legacy Signals & Systems textbook form (probed vs
    % reference engine R2025b). Repeated poles supported since 2026-09-06:
    % residue returns the partial-fraction coefficients in ascending
    % power order within each repeated group, and the m-loop below
    % turns them into t^(m-1)/(m-1)! * exp(p t) terms. Direct-
    % feedthrough k terms are not representable on a grid — reference engine
    % samples the strictly-proper part only (probed: impulse([1 0],
    % [1 1]) at t=0 gives -e^0, not delta).
    [rk, pk, ~] = residue(b, a);
    n = numel(pk);
    % Reference engine R2025b shape contract (probed): h is a Nx1 COLUMN whatever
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

const char *kGriddedInterpolantClassSource = R"NUMKIT_M(
classdef griddedInterpolant
    properties
        GridVectors
        Values
        Method
        ExtrapolationMethod
    end
    methods
        function obj = griddedInterpolant(varargin)
            obj.Method = 'linear';
            obj.ExtrapolationMethod = '';
            nNum = 0;
            for k = 1:nargin
                if ischar(varargin{k}) || isstring(varargin{k})
                    break;
                end
                nNum = k;
            end
            if nargin >= nNum + 1 && (ischar(varargin{nNum + 1}) || isstring(varargin{nNum + 1}))
                obj.Method = char(varargin{nNum + 1});
            end
            if nargin >= nNum + 2 && (ischar(varargin{nNum + 2}) || isstring(varargin{nNum + 2}))
                obj.ExtrapolationMethod = char(varargin{nNum + 2});
            else
                obj.ExtrapolationMethod = obj.Method;
            end
            if nNum == 1
                V = varargin{1};
                obj.Values = V;
                if isvector(V)
                    obj.GridVectors = {1:numel(V)};
                else
                    obj.GridVectors = {1:size(V,1), 1:size(V,2)};
                end
            elseif nNum == 2
                if iscell(varargin{1})
                    obj.GridVectors = varargin{1};
                    obj.Values = varargin{2};
                else
                    x = varargin{1};
                    obj.GridVectors = {x(:)'};
                    obj.Values = varargin{2};
                end
            elseif nNum >= 3
                X = varargin{1};
                Y = varargin{2};
                obj.Values = varargin{3};
                if size(X, 1) > 1 && size(X, 2) > 1
                    xg = X(:, 1)';
                else
                    xg = X(:)';
                end
                if size(Y, 1) > 1 && size(Y, 2) > 1
                    yg = Y(1, :);
                else
                    yg = Y(:)';
                end
                obj.GridVectors = {xg, yg};
            end
        end
        function vq = subsref(obj, s)
            if strcmp(s(1).type, '()')
                q = s(1).subs;
                if numel(q) == 1 && iscell(q{1})
                    q = q{1};
                end
                useExtrap = ~strcmpi(obj.ExtrapolationMethod, 'none');
                if numel(obj.GridVectors) == 1
                    xq = q{1};
                    if useExtrap
                        vq = interp1(obj.GridVectors{1}, obj.Values, xq, obj.Method, 'extrap');
                    else
                        vq = interp1(obj.GridVectors{1}, obj.Values, xq, obj.Method);
                    end
                else
                    xg = obj.GridVectors{1};
                    yg = obj.GridVectors{2};
                    V = obj.Values;
                    xq = q{1};
                    yq = q{2};
                    ny = numel(yg);
                    nq = numel(xq);
                    T = zeros(nq, ny);
                    xqf = xq(:);
                    yqf = yq(:);
                    for j = 1:ny
                        if useExtrap
                            col = interp1(xg, V(:, j), xqf, obj.Method, 'extrap');
                        else
                            col = interp1(xg, V(:, j), xqf, obj.Method);
                        end
                        T(:, j) = col(:);
                    end
                    vqf = zeros(nq, 1);
                    for k = 1:nq
                        if useExtrap
                            vqf(k) = interp1(yg, T(k, :), yqf(k), obj.Method, 'extrap');
                        else
                            vqf(k) = interp1(yg, T(k, :), yqf(k), obj.Method);
                        end
                    end
                    vq = reshape(vqf, size(xq));
                end
                if numel(s) > 1
                    vq = builtin('subsref', vq, s(2:end));
                end
            else
                vq = builtin('subsref', obj, s);
            end
        end
    end
end
)NUMKIT_M";

const char *kScatteredInterpolantClassSource = R"NUMKIT_M(
classdef scatteredInterpolant
    properties
        Points
        Values
        Method
        ExtrapolationMethod
    end
    methods
        function obj = scatteredInterpolant(varargin)
            obj.Method = 'linear';
            obj.ExtrapolationMethod = 'linear';
            nNum = 0;
            for k = 1:nargin
                if ischar(varargin{k}) || isstring(varargin{k})
                    break;
                end
                nNum = k;
            end
            if nargin >= nNum + 1 && (ischar(varargin{nNum + 1}) || isstring(varargin{nNum + 1}))
                obj.Method = char(varargin{nNum + 1});
            end
            if nargin >= nNum + 2 && (ischar(varargin{nNum + 2}) || isstring(varargin{nNum + 2}))
                obj.ExtrapolationMethod = char(varargin{nNum + 2});
            end
            if nNum == 2
                obj.Points = varargin{1};
                obj.Values = varargin{2}(:);
            elseif nNum >= 3
                x = varargin{1}(:);
                y = varargin{2}(:);
                obj.Points = [x, y];
                obj.Values = varargin{3}(:);
            end
        end
        function vq = subsref(obj, s)
            if strcmp(s(1).type, '()')
                q = s(1).subs;
                if numel(q) == 1 && iscell(q{1})
                    xq = q{1}{1};
                    yq = q{1}{2};
                elseif numel(q) == 1
                    P = q{1};
                    xq = P(:, 1);
                    yq = P(:, 2);
                else
                    xq = q{1};
                    yq = q{2};
                end
                vq = griddata(obj.Points(:, 1), obj.Points(:, 2), obj.Values, xq, yq, obj.Method);
                if numel(s) > 1
                    vq = builtin('subsref', vq, s(2:end));
                end
            else
                vq = builtin('subsref', obj, s);
            end
        end
    end
end
)NUMKIT_M";

} // namespace

void MathLibrary::install(Engine &engine)
{
    numkit::math::install(engine);
    engine.registerBuiltinMSource(kIntegralMSource);
    engine.registerBuiltinMSource(kQuadMSource);
    engine.registerBuiltinMSource(kImpulseMSource);
    engine.registerBuiltinClassSource(kInlineClassSource);
    engine.registerBuiltinClassSource(kGriddedInterpolantClassSource);
    engine.registerBuiltinClassSource(kScatteredInterpolantClassSource);
}

} // namespace numkit
