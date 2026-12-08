// src/bundle/src/register/builtin/builtin_elmat.cpp

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/builtin/datatypes.hpp>
#include <numkit/builtin/elmat.hpp>
#include <numkit/value/error.hpp>
#include <numkit/core/engine.hpp>
#include "core/engine/callback_builtin.hpp"
#include <numkit/value/value.hpp>
#include <numkit/value/argcheck.hpp>

#include <keel/random.h>

namespace numkit::builtin::detail {

void builtin_blkdiag(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cat(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_circshift(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_colon(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_compan(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cylinder(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_diag(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ellipsoid(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_eye(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_false(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_find(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_flip(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_fliplr(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_flipud(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_freqspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gallery(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_hadamard(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_hankel(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_hilb(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ichol(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ind2sub(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_inf(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_invhilb(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ipermute(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_iscolumn(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isempty(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isequal(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isequaln(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isequalwithequalnans(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ismatrix(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isrow(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isscalar(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_issorted(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_issortedrows(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_issparse(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isvector(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_kron(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_length(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_linspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_logspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_magic(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_meshgrid(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nan(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ndgrid(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ndims(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nnz(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nonzeros(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_numel(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nzmax(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ones(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_paddata(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pagectranspose(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pagetranspose(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pascal(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_peaks(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_permute(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_repelem(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_repmat(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_reshape(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_resize(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rosser(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rot90(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_shiftdim(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_size(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sparse(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_spdiags(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sphere(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_squeeze(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sub2ind(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_toeplitz(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_topkrows(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_transpose(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_tril(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_trimdata(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_triu(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_true(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_vander(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_wilkinson(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_zeros(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);

struct BsxfunCallbackBuiltin : CallbackBuiltin
{
    // Single-shot: bsxfun forwards the WHOLE arrays to the handle in one
    // call (the pinned contract, debug_session_test BreakInsideBsxfunCallback
    // — one pausable frame). Lost when e95e6054 rewrote this per-element.
    keel::Arc<VmContinuation> tryStart(keel::ArrayRef<Value> args, keel::usize nargout,
                                       Value *dest, Engine &eng) override
    {
        if (args.size() < 3 || nargout > 1)
            return nullptr;
        if (!eng.isUserCodeHandle(args[0]))
            return nullptr;
        Value arg1 = args[1];
        Value arg2 = args[2];
        auto cont = keel::make_arc<LoopContinuation>();
        cont->handle = args[0];
        cont->n = 1;
        cont->dest = dest;
        cont->makeArgs = [arg1, arg2](keel::usize) -> keel::Array<Value> {
            keel::Array<Value> callArgs;
            callArgs.reserve(2);
            callArgs.push_back(arg1);
            callArgs.push_back(arg2);
            return callArgs;
        };
        cont->pack = [](keel::Array<Value> &results) -> Value {
            return results.empty() ? Value() : keel::move(results[0]);
        };
        cont->results.reserve(1);
        return cont;
    }
};

} // namespace numkit::builtin::detail

namespace numkit::builtin::detail {

namespace {

void builtin_rands(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx) {
    auto *mr = ctx.engine->allocator();
    keel::usize m = 1, n = 1;
    if (args.size() >= 2) {
        m = argcheck::arrayDim(args[0], "rands");
        n = argcheck::arrayDim(args[1], "rands");
    } else if (args.size() == 1) {
        // NN toolbox: rands(S) -> Sx1 column vector
        m = argcheck::arrayDim(args[0], "rands");
        n = 1;
    }
    auto out = Value::matrix(m, n, ValueType::DOUBLE, mr);
    keel::f64 *p = out.doubleDataMut();
    auto &rng = ctx.engine->rng();
    for (keel::usize i = 0; i < m * n; ++i) p[i] = keel::random::uniform_f64(rng, -1.0, 1.0);
    outs[0] = keel::move(out);
}

void builtin_head(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
              CallContext &ctx) {
    if (args.empty()) throw numkit::Error("head requires at least 1 argument");
    keel::usize k = (args.size() > 1) ? argcheck::arrayDim(args[1], "head") : 8;
    outs[0] = numkit::builtin::head(args[0], k, ctx.engine->allocator());
}

void builtin_tail(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
              CallContext &ctx) {
    if (args.empty()) throw numkit::Error("tail requires at least 1 argument");
    keel::usize k = (args.size() > 1) ? argcheck::arrayDim(args[1], "tail") : 8;
    outs[0] = numkit::builtin::tail(args[0], k, ctx.engine->allocator());
}

void builtin_bsxfun(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                CallContext &ctx) {
    if (args.size() < 3)
        throw numkit::Error("bsxfun requires at least 3 arguments (fun, A, B)");
    const auto &fn = args[0];
    const auto &a = args[1];
    const auto &b = args[2];
    auto *mr = ctx.engine->allocator();

    if (fn.isFuncHandle()) {
        const keel::StringRef name = fn.funcHandleNameRef();
        if (!name.empty() && name[0] != '@') {
            try {
                outs[0] = numkit::builtin::bsxfun(name, a, b, mr);
                return;
            } catch (...) {
            }
        }
    } else if (fn.isText()) {
        try {
            outs[0] = numkit::builtin::bsxfun(fn.asStringRef(), a, b, mr);
            return;
        } catch (...) {
        }
    }

    if (a.isEmpty() || b.isEmpty()) {
        outs[0] = Value::Empty;
        return;
    }
    keel::usize ar = a.dims().rows(), ac = a.dims().cols();
    keel::usize br = b.dims().rows(), bc = b.dims().cols();
    if ((ar != br && ar != 1 && br != 1) || (ac != bc && ac != 1 && bc != 1)) {
        throw numkit::Error("bsxfun: non-singleton dimensions must match");
    }
    keel::usize outR = keel::max(ar, br);
    keel::usize outC = keel::max(ac, bc);
    Value res;
    keel::f64 *outData = nullptr;
    keel::u8 *outLog = nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = a.isLogical() ? keel::ArrayRef<keel::f64>{} : a.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = b.isLogical() ? keel::ArrayRef<keel::f64>{} : b.viewDouble(scratch);
    for (keel::usize c = 0; c < outC; ++c) {
        keel::usize acIdx = (ac == 1) ? 0 : c;
        keel::usize bcIdx = (bc == 1) ? 0 : c;
        for (keel::usize r = 0; r < outR; ++r) {
            keel::usize arIdx = (ar == 1) ? 0 : r;
            keel::usize brIdx = (br == 1) ? 0 : r;
            Value elemA = a.isLogical() ? Value::logicalScalar(a.logicalData()[acIdx * ar + arIdx] != 0, mr)
                                        : Value::scalar(av[acIdx * ar + arIdx], mr);
            Value elemB = b.isLogical() ? Value::logicalScalar(b.logicalData()[bcIdx * br + brIdx] != 0, mr)
                                        : Value::scalar(bv[bcIdx * br + brIdx], mr);
            Value argsArr[2] = {elemA, elemB};
            Value callOut = ctx.engine->callFunctionHandle(fn, keel::ArrayRef<Value>(argsArr, 2));
            if (c == 0 && r == 0) {
                if (callOut.isLogical()) {
                    res = Value::matrix(outR, outC, ValueType::LOGICAL, mr);
                    outLog = res.logicalDataMut();
                } else {
                    res = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
                    outData = res.doubleDataMut();
                }
            }
            if (outLog != nullptr)
                outLog[c * outR + r] = keel::as<keel::u8>(callOut.toScalar() != 0.0);
            else
                outData[c * outR + r] = callOut.toScalar();
        }
    }
    outs[0] = keel::move(res);
}

void builtin_eps(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
             CallContext &ctx) {
    argcheck::checkNargin(args.size(), 0, 1, "eps");
    auto *mr = ctx.engine->allocator();
    outs[0] = args.empty() ? builtin::eps(mr) : builtin::eps(args[0], mr);
}

} // namespace

void register_elmat(Engine &engine) {
    engine.registerFunction("blkdiag",    &::numkit::builtin::detail::builtin_blkdiag);
    engine.registerFunction("cat",        &::numkit::builtin::detail::builtin_cat);
    engine.registerFunction("circshift",  &::numkit::builtin::detail::builtin_circshift);
    engine.registerFunction("colon",      &::numkit::builtin::detail::builtin_colon);
    engine.registerFunction("compan",     &::numkit::builtin::detail::builtin_compan);
    engine.registerFunction("cylinder",   &::numkit::builtin::detail::builtin_cylinder);
    engine.registerFunction("ellipsoid",  &::numkit::builtin::detail::builtin_ellipsoid);
    engine.registerFunction("eye",        &::numkit::builtin::detail::builtin_eye);
    engine.registerFunction("false",      &::numkit::builtin::detail::builtin_false);
    engine.registerFunction("flip",       &::numkit::builtin::detail::builtin_flip);
    engine.registerFunction("flipdim",    &::numkit::builtin::detail::builtin_flip);
    engine.registerFunction("fliplr",     &::numkit::builtin::detail::builtin_fliplr);
    engine.registerFunction("flipud",     &::numkit::builtin::detail::builtin_flipud);
    engine.registerFunction("hadamard",   &::numkit::builtin::detail::builtin_hadamard);
    engine.registerFunction("hankel",     &::numkit::builtin::detail::builtin_hankel);
    engine.registerFunction("hilb",       &::numkit::builtin::detail::builtin_hilb);
    engine.registerFunction("ichol",      &::numkit::builtin::detail::builtin_ichol);
    engine.registerFunction("ind2sub",    &::numkit::builtin::detail::builtin_ind2sub);
    engine.registerFunction("inf",        &::numkit::builtin::detail::builtin_inf);
    engine.registerFunction("Inf",        &::numkit::builtin::detail::builtin_inf);
    engine.registerFunction("invhilb",    &::numkit::builtin::detail::builtin_invhilb);
    engine.registerFunction("ipermute",   &::numkit::builtin::detail::builtin_ipermute);
    engine.registerFunction("length",     &::numkit::builtin::detail::builtin_length);
    engine.registerFunction("magic",      &::numkit::builtin::detail::builtin_magic);
    engine.registerFunction("nan",        &::numkit::builtin::detail::builtin_nan);
    engine.registerFunction("NaN",        &::numkit::builtin::detail::builtin_nan);
    engine.registerFunction("ndims",      &::numkit::builtin::detail::builtin_ndims);
    engine.registerFunction("numel",      &::numkit::builtin::detail::builtin_numel);
    engine.registerFunction("ones",       &::numkit::builtin::detail::builtin_ones);
    engine.registerFunction("pagectranspose", &::numkit::builtin::detail::builtin_pagectranspose);
    engine.registerFunction("pagetranspose",  &::numkit::builtin::detail::builtin_pagetranspose);
    engine.registerFunction("pascal",     &::numkit::builtin::detail::builtin_pascal);
    engine.registerFunction("peaks",      &::numkit::builtin::detail::builtin_peaks);
    engine.registerFunction("permute",    &::numkit::builtin::detail::builtin_permute);
    engine.registerFunction("repelem",    &::numkit::builtin::detail::builtin_repelem);
    engine.registerFunction("repmat",     &::numkit::builtin::detail::builtin_repmat);
    engine.registerFunction("reshape",    &::numkit::builtin::detail::builtin_reshape);
    engine.registerFunction("resize",     &::numkit::builtin::detail::builtin_resize);
    engine.registerFunction("rosser",     &::numkit::builtin::detail::builtin_rosser);
    engine.registerFunction("rot90",      &::numkit::builtin::detail::builtin_rot90);
    engine.registerFunction("shiftdim",   &::numkit::builtin::detail::builtin_shiftdim);
    engine.registerFunction("size",       &::numkit::builtin::detail::builtin_size);
    engine.registerFunction("sparse",     &::numkit::builtin::detail::builtin_sparse);
    engine.registerFunction("spdiags",    &::numkit::builtin::detail::builtin_spdiags);
    engine.registerFunction("sphere",     &::numkit::builtin::detail::builtin_sphere);
    engine.registerFunction("squeeze",    &::numkit::builtin::detail::builtin_squeeze);
    engine.registerFunction("sub2ind",    &::numkit::builtin::detail::builtin_sub2ind);
    engine.registerFunction("toeplitz",   &::numkit::builtin::detail::builtin_toeplitz);
    engine.registerFunction("topkrows",   &::numkit::builtin::detail::builtin_topkrows);
    engine.registerFunction("transpose",  &::numkit::builtin::detail::builtin_transpose);
    engine.registerFunction("tril",       &::numkit::builtin::detail::builtin_tril);
    engine.registerFunction("triu",       &::numkit::builtin::detail::builtin_triu);
    engine.registerFunction("true",       &::numkit::builtin::detail::builtin_true);
    engine.registerFunction("vander",     &::numkit::builtin::detail::builtin_vander);
    engine.registerFunction("wilkinson",  &::numkit::builtin::detail::builtin_wilkinson);
    engine.registerFunction("rands",      &builtin_rands);
    engine.registerFunction("zeros",      &::numkit::builtin::detail::builtin_zeros);
    engine.registerFunction("paddata",    &::numkit::builtin::detail::builtin_paddata);
    engine.registerFunction("trimdata",   &::numkit::builtin::detail::builtin_trimdata);
    engine.registerFunction("head",       &builtin_head);
    engine.registerFunction("tail",       &builtin_tail);
    engine.registerFunction("bsxfun",     &builtin_bsxfun);
    engine.registerCallbackBuiltin("bsxfun", keel::make_arc<::numkit::builtin::detail::BsxfunCallbackBuiltin>());
    engine.registerFunction("eps",        &builtin_eps);
}

} // namespace numkit::builtin::detail
