// src/bundle/src/register/builtin/builtin_ops.cpp

#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/builtin/ops.hpp>
#include <numkit/builtin/library.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/core/types.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>


// Each registered adapter in ops/*_reg.cpp enforces argcheck::checkNargin.
namespace numkit::builtin::detail {
void builtin_all(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_and(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_any(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ctranspose(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cummax(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cummin(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cumprod(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_cumsum(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_diag(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_diff(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_eq(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_find(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ge(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_gt(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_horzcat(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ldivide(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_le(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_lt(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_meshgrid(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_minus(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mldivide(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mpower(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mrdivide(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mtimes(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ndgrid(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_ne(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nnz(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_nonzeros(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_not(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_or(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pagemtimes(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_plus(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_power(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rdivide(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sort(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_sortrows(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_times(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_uminus(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_uplus(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_vertcat(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_xor(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
} // namespace numkit::builtin::detail

namespace numkit {

void BuiltinLibrary::registerBinaryOps(Engine &engine)
{
    engine.registerBinaryOp("+",  [&engine](const Value &a, const Value &b) { return numkit::builtin::plus(a, b, engine.allocator()); });
    engine.registerBinaryOp("-",  [&engine](const Value &a, const Value &b) { return numkit::builtin::minus(a, b, engine.allocator()); });
    engine.registerBinaryOp(".*", [&engine](const Value &a, const Value &b) { return numkit::builtin::times(a, b, engine.allocator()); });
    engine.registerBinaryOp("*",  [&engine](const Value &a, const Value &b) { return numkit::builtin::mtimes(a, b, engine.allocator()); });
    engine.registerBinaryOp("./", [&engine](const Value &a, const Value &b) { return numkit::builtin::rdivide(a, b, engine.allocator()); });
    engine.registerBinaryOp("/",  [&engine](const Value &a, const Value &b) { return numkit::builtin::mrdivide(a, b, engine.allocator()); });
    engine.registerBinaryOp("\\", [&engine](const Value &a, const Value &b) { return numkit::builtin::mldivide(a, b, engine.allocator()); });
    engine.registerBinaryOp("^",  [&engine](const Value &a, const Value &b) { return numkit::builtin::power(a, b, engine.allocator()); });
    engine.registerBinaryOp(".^", [&engine](const Value &a, const Value &b) { return numkit::builtin::elementPower(a, b, engine.allocator()); });

    engine.registerBinaryOp("==", [&engine](const Value &a, const Value &b) { return numkit::builtin::eq(a, b, engine.allocator()); });
    engine.registerBinaryOp("~=", [&engine](const Value &a, const Value &b) { return numkit::builtin::ne(a, b, engine.allocator()); });
    engine.registerBinaryOp("<",  [&engine](const Value &a, const Value &b) { return numkit::builtin::lt(a, b, engine.allocator()); });
    engine.registerBinaryOp(">",  [&engine](const Value &a, const Value &b) { return numkit::builtin::gt(a, b, engine.allocator()); });
    engine.registerBinaryOp("<=", [&engine](const Value &a, const Value &b) { return numkit::builtin::le(a, b, engine.allocator()); });
    engine.registerBinaryOp(">=", [&engine](const Value &a, const Value &b) { return numkit::builtin::ge(a, b, engine.allocator()); });

    engine.registerBinaryOp("&",  [&engine](const Value &a, const Value &b) { return numkit::builtin::logical_and(a, b, engine.allocator()); });
    engine.registerBinaryOp("|",  [&engine](const Value &a, const Value &b) { return numkit::builtin::logical_or(a, b, engine.allocator()); });
}

void BuiltinLibrary::registerUnaryOps(Engine &engine)
{
    engine.registerUnaryOp("-",  [&engine](const Value &a) { return numkit::builtin::uminus(a, engine.allocator()); });
    engine.registerUnaryOp("+",  [&engine](const Value &a) { return numkit::builtin::uplus(a, engine.allocator()); });
    engine.registerUnaryOp("~",  [&engine](const Value &a) { return numkit::builtin::logical_not(a, engine.allocator()); });
    engine.registerUnaryOp("'",  [&engine](const Value &a) { return numkit::builtin::ctranspose(a, engine.allocator()); });
    engine.registerUnaryOp(".'", [&engine](const Value &a) { return numkit::builtin::transposeNC(a, engine.allocator()); });
}

} // namespace numkit

namespace numkit::builtin::detail {

void register_ops(Engine &engine) {
    BuiltinLibrary::registerBinaryOps(engine);
    BuiltinLibrary::registerUnaryOps(engine);

    engine.registerFunction("plus",       &::numkit::builtin::detail::builtin_plus);
    engine.registerFunction("minus",      &::numkit::builtin::detail::builtin_minus);
    engine.registerFunction("times",      &::numkit::builtin::detail::builtin_times);
    engine.registerFunction("mtimes",     &::numkit::builtin::detail::builtin_mtimes);
    engine.registerFunction("rdivide",    &::numkit::builtin::detail::builtin_rdivide);
    engine.registerFunction("mrdivide",   &::numkit::builtin::detail::builtin_mrdivide);
    engine.registerFunction("mldivide",   &::numkit::builtin::detail::builtin_mldivide);
    engine.registerFunction("ldivide",    &::numkit::builtin::detail::builtin_ldivide);
    engine.registerFunction("power",      &::numkit::builtin::detail::builtin_power);
    engine.registerFunction("mpower",     &::numkit::builtin::detail::builtin_mpower);
    engine.registerFunction("eq",         &::numkit::builtin::detail::builtin_eq);
    engine.registerFunction("ne",         &::numkit::builtin::detail::builtin_ne);
    engine.registerFunction("lt",         &::numkit::builtin::detail::builtin_lt);
    engine.registerFunction("le",         &::numkit::builtin::detail::builtin_le);
    engine.registerFunction("gt",         &::numkit::builtin::detail::builtin_gt);
    engine.registerFunction("ge",         &::numkit::builtin::detail::builtin_ge);
    engine.registerFunction("and",        &::numkit::builtin::detail::builtin_and);
    engine.registerFunction("or",         &::numkit::builtin::detail::builtin_or);
    engine.registerFunction("uminus",     &::numkit::builtin::detail::builtin_uminus);
    engine.registerFunction("uplus",      &::numkit::builtin::detail::builtin_uplus);
    engine.registerFunction("not",        &::numkit::builtin::detail::builtin_not);
    engine.registerFunction("ctranspose", &::numkit::builtin::detail::builtin_ctranspose);
    engine.registerFunction("pagemtimes", &::numkit::builtin::detail::builtin_pagemtimes);
    engine.registerFunction("diag",       &::numkit::builtin::detail::builtin_diag);
    engine.registerFunction("sort",       &::numkit::builtin::detail::builtin_sort);
    engine.registerFunction("sortrows",   &::numkit::builtin::detail::builtin_sortrows);
    engine.registerFunction("find",       &::numkit::builtin::detail::builtin_find);
    engine.registerFunction("nnz",        &::numkit::builtin::detail::builtin_nnz);
    engine.registerFunction("nonzeros",   &::numkit::builtin::detail::builtin_nonzeros);
    engine.registerFunction("horzcat",    &::numkit::builtin::detail::builtin_horzcat);
    engine.registerFunction("vertcat",    &::numkit::builtin::detail::builtin_vertcat);
    engine.registerFunction("meshgrid",   &::numkit::builtin::detail::builtin_meshgrid);
    engine.registerFunction("ndgrid",     &::numkit::builtin::detail::builtin_ndgrid);
    engine.registerFunction("cumsum",     &::numkit::builtin::detail::builtin_cumsum);
    engine.registerFunction("cumprod",    &::numkit::builtin::detail::builtin_cumprod);
    engine.registerFunction("cummax",     &::numkit::builtin::detail::builtin_cummax);
    engine.registerFunction("cummin",     &::numkit::builtin::detail::builtin_cummin);
    engine.registerFunction("diff",       &::numkit::builtin::detail::builtin_diff);
    engine.registerFunction("any",        &::numkit::builtin::detail::builtin_any);
    engine.registerFunction("all",        &::numkit::builtin::detail::builtin_all);
    engine.registerFunction("xor",        &::numkit::builtin::detail::builtin_xor);
}

} // namespace numkit::builtin::detail
