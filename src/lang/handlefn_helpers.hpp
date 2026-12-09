// toolboxes/builtin/src/datatypes/_handlefn_helpers.hpp
//
// Shared cellfun / structfun helpers — built-in fast-path dispatch for
// common function handles (numel, length, isnumeric, sum, ...) plus the
// callback fallback for anonymous handles. Header-only so cell.cpp and
// struct.cpp can share it without risking ODR violations.
//
// Everything is `inline` to keep this header-only.

#pragma once

#include <keel/core.h>
#include <keel/math.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/sys/datafun.hpp>   // sys::sum / sys::prod / sys::mean
#include <numkit/core/engine.hpp>
#include <numkit/core/types.hpp>
#include <numkit/value/value.hpp>

namespace numkit::lang::detail::handlefn {

using ::numkit::Engine;

enum class BuiltinFn {
    // shape
    Numel, Length, Ndims, IsEmpty,
    // type predicates
    IsNumeric, IsChar, IsLogical, IsCell, IsStruct, IsReal,
    IsNan, IsInf, IsFinite,
    // numeric reductions
    Sum, Prod, Mean,
    // text
    ClassName,
};

inline bool builtinReturnsString(BuiltinFn f)
{
    return f == BuiltinFn::ClassName;
}

// Returns true with `out` set if the handle is a recognised built-in.
// Returns false otherwise (caller routes through engine callback).
// Accepts both raw funcHandle and the {handle, captures...} closure
// cell that VM produces for anonymous functions.
inline bool tryParseBuiltinHandle(const Value &h, BuiltinFn &out, const char *fn)
{
    if (!h.isFuncHandle())
        throw Error(keel::format("{}: fn argument must be a function handle", fn),
                     0, 0, fn, "", keel::format("numkit:{}:fnType", fn));
    const keel::StringRef s = h.funcHandleNameRef();
    if (s.equals_ignore_ascii_case("numel"))     { out = BuiltinFn::Numel;     return true; }
    if (s.equals_ignore_ascii_case("length"))    { out = BuiltinFn::Length;    return true; }
    if (s.equals_ignore_ascii_case("ndims"))     { out = BuiltinFn::Ndims;     return true; }
    if (s.equals_ignore_ascii_case("isempty"))   { out = BuiltinFn::IsEmpty;   return true; }
    if (s.equals_ignore_ascii_case("isnumeric")) { out = BuiltinFn::IsNumeric; return true; }
    if (s.equals_ignore_ascii_case("ischar"))    { out = BuiltinFn::IsChar;    return true; }
    if (s.equals_ignore_ascii_case("islogical")) { out = BuiltinFn::IsLogical; return true; }
    if (s.equals_ignore_ascii_case("iscell"))    { out = BuiltinFn::IsCell;    return true; }
    if (s.equals_ignore_ascii_case("isstruct"))  { out = BuiltinFn::IsStruct;  return true; }
    if (s.equals_ignore_ascii_case("isreal"))    { out = BuiltinFn::IsReal;    return true; }
    if (s.equals_ignore_ascii_case("isnan"))     { out = BuiltinFn::IsNan;     return true; }
    if (s.equals_ignore_ascii_case("isinf"))     { out = BuiltinFn::IsInf;     return true; }
    if (s.equals_ignore_ascii_case("isfinite"))  { out = BuiltinFn::IsFinite;  return true; }
    if (s.equals_ignore_ascii_case("sum"))       { out = BuiltinFn::Sum;       return true; }
    if (s.equals_ignore_ascii_case("prod"))      { out = BuiltinFn::Prod;      return true; }
    if (s.equals_ignore_ascii_case("mean"))      { out = BuiltinFn::Mean;      return true; }
    if (s.equals_ignore_ascii_case("class"))     { out = BuiltinFn::ClassName; return true; }
    return false;
}

inline keel::StringRef classNameOf(const Value &v)
{
    if (v.isObject())
        return v.objectClassNameRef();
    if (v.type() == ValueType::EMPTY)
        return "double";
    return mtypeName(v.type());
}

inline Value applyBuiltin(keel::Allocator *mr, BuiltinFn f, const Value &v,
                           const char *fn)
{
    switch (f) {
    case BuiltinFn::Numel:
        return Value::scalar(keel::as<keel::f64>(v.numel()), mr);
    case BuiltinFn::Length: {
        const Dims &d = v.dims();
        keel::usize mx = 0;
        for (keel::i32 i = 0; i < d.ndim(); ++i) {
            if (d.dim(i) == 0) { mx = 0; break; }
            mx = keel::max(mx, d.dim(i));
        }
        return Value::scalar(keel::as<keel::f64>(mx), mr);
    }
    case BuiltinFn::Ndims:
        return Value::scalar(keel::as<keel::f64>(keel::max<keel::i32>(2, v.dims().ndim())), mr);
    case BuiltinFn::IsEmpty:
        return Value::logicalScalar(v.isEmpty() || v.numel() == 0, mr);
    case BuiltinFn::IsNumeric:
        return Value::logicalScalar(v.isNumeric(), mr);
    case BuiltinFn::IsChar:
        return Value::logicalScalar(v.isChar(), mr);
    case BuiltinFn::IsLogical:
        return Value::logicalScalar(v.isLogical(), mr);
    case BuiltinFn::IsCell:
        return Value::logicalScalar(v.isCell(), mr);
    case BuiltinFn::IsStruct:
        return Value::logicalScalar(v.isStruct(), mr);
    case BuiltinFn::IsReal:
        return Value::logicalScalar(!v.isComplex(), mr);
    case BuiltinFn::IsNan: {
        if (!v.isScalar())
            throw Error(keel::format("{}: @isnan requires each cell to be scalar in uniform mode", fn),
                         0, 0, fn, "", keel::format("numkit:{}:notScalar", fn));
        return Value::logicalScalar(keel::is_nan(v.toScalar()), mr);
    }
    case BuiltinFn::IsInf: {
        if (!v.isScalar())
            throw Error(keel::format("{}: @isinf requires each cell to be scalar in uniform mode", fn),
                         0, 0, fn, "", keel::format("numkit:{}:notScalar", fn));
        return Value::logicalScalar(keel::is_inf(v.toScalar()), mr);
    }
    case BuiltinFn::IsFinite: {
        if (!v.isScalar())
            throw Error(keel::format("{}: @isfinite requires each cell to be scalar in uniform mode", fn),
                         0, 0, fn, "", keel::format("numkit:{}:notScalar", fn));
        return Value::logicalScalar(keel::is_finite(v.toScalar()), mr);
    }
    case BuiltinFn::Sum:  return ::numkit::sys::sum(v, mr);
    case BuiltinFn::Prod: return ::numkit::sys::prod(v, mr);
    case BuiltinFn::Mean: return ::numkit::sys::mean(v, mr);
    case BuiltinFn::ClassName:
        return Value::fromString(classNameOf(v), mr);
    }
    throw Error(keel::format("{}: internal: unhandled builtin", fn),
                 0, 0, fn, "", keel::format("numkit:{}:internal", fn));
}

inline bool parseUniformOutputFlag(keel::ArrayRef<Value> args, keel::usize dataArgCount,
                                   const char *fn)
{
    bool uniform = true;
    for (keel::usize i = dataArgCount; i + 1 < args.size(); i += 2) {
        if (!args[i].isText())
            throw Error(keel::format("{}: expected option name (string)", fn),
                         0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
        const keel::String key = args[i].toString();
        if (key.equals_ignore_ascii_case("uniformoutput")) {
            uniform = args[i + 1].toBool();
        } else {
            throw Error(keel::format("{}: unsupported option '{}'", fn, key),
                         0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
        }
    }
    if ((args.size() - dataArgCount) % 2 != 0)
        throw Error(keel::format("{}: option name without value", fn),
                     0, 0, fn, "", keel::format("numkit:{}:badFlag", fn));
    return uniform;
}

} // namespace numkit::lang::detail::handlefn
