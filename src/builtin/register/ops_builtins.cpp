// src/builtin/register/ops_builtins.cpp
//
// Declarative registration for numkit::builtin operators and bitwise math.

#include <keel/ref.h>
#include <numkit/builtin/library.hpp>
#include <numkit/builtin/ops.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/sys/bind.hpp>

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

namespace {

static constexpr BuiltinEntry kOpsBuiltins[] = {
    // Arithmetic & matrix operators
    sys::entry<"plus",     &numkit::builtin::plus>(),
    sys::entry<"minus",    &numkit::builtin::minus>(),
    sys::entry<"times",    &numkit::builtin::times>(),
    sys::entry<"mtimes",   &numkit::builtin::mtimes>(),
    sys::entry<"rdivide",  &numkit::builtin::rdivide>(),
    sys::entry<"mrdivide", &numkit::builtin::mrdivide>(),
    sys::entry<"mldivide", &numkit::builtin::mldivide>(),
    sys::entry<"ldivide",  &numkit::builtin::ldivide>(),
    sys::entry<"power",    &numkit::builtin::elementPower>(),
    sys::entry<"mpower",   &numkit::builtin::power>(),

    // Relational & logical operators
    sys::entry<"eq",  &numkit::builtin::eq>(),
    sys::entry<"ne",  &numkit::builtin::ne>(),
    sys::entry<"lt",  &numkit::builtin::lt>(),
    sys::entry<"le",  &numkit::builtin::le>(),
    sys::entry<"gt",  &numkit::builtin::gt>(),
    sys::entry<"ge",  &numkit::builtin::ge>(),
    sys::entry<"and", &numkit::builtin::logicalAnd>(),
    sys::entry<"or",  &numkit::builtin::logicalOr>(),
    sys::entry<"xor", &numkit::builtin::logicalXor>(),

    // Unary operators
    sys::entry<"uminus",     &numkit::builtin::uminus>(),
    sys::entry<"uplus",      &numkit::builtin::uplus>(),
    sys::entry<"not",        &numkit::builtin::logicalNot>(),
    sys::entry<"ctranspose", &numkit::builtin::ctranspose>(),

    // Bitwise math
    sys::entryN<"bitand",   2u, 3u, &numkit::builtin::bitand_>(),
    sys::entryN<"bitor",    2u, 3u, &numkit::builtin::bitor_>(),
    sys::entryN<"bitxor",   2u, 3u, &numkit::builtin::bitxor_>(),
    sys::entryN<"bitshift", 2u, 3u, &numkit::builtin::bitshift>(),
    sys::entryN<"bitcmp",   1u, 2u, &numkit::builtin::bitcmp>(),
    sys::entryN<"bitset",   2u, 4u, &numkit::builtin::bitset>(),
    sys::entryN<"bitget",   2u, 3u, &numkit::builtin::bitget>(),
};

} // namespace

void register_ops(Engine &engine)
{
    BuiltinLibrary::registerBinaryOps(engine);
    BuiltinLibrary::registerUnaryOps(engine);
    engine.registerFunctions(keel::ArrayRef<BuiltinEntry>(kOpsBuiltins));
}

} // namespace numkit::builtin::detail
