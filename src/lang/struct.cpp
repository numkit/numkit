// toolboxes/builtin/src/datatypes/struct/struct.cpp
//
// Struct construction (struct, fieldnames, isfield, rmfield) + structfun.
// Shares function-handle dispatch helpers with cell.cpp via the inline
// header below.

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include "lang/lang_internal.hpp"
#include <numkit/value/fn_handle.hpp>
#include <numkit/core/engine.hpp>

#include "engine/callback_builtin.hpp"
#include <numkit/core/types.hpp>
#include "vm/vm.hpp"

#include "lang/handlefn_helpers.hpp"

namespace numkit::lang {

namespace hf = ::numkit::lang::detail::handlefn;

[[nodiscard]] Value structure(keel::Allocator *mr = nullptr);
[[nodiscard]] Value structure(keel::ArrayRef<Value> nameValuePairs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value fieldnames(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isfield(const Value &s, const Value &name, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rmfield(const Value &s, const Value &name, keel::Allocator *mr = nullptr);
[[nodiscard]] Value structfun(FnHandle fn, const Value &s, bool uniformOutput, keel::Allocator *mr = nullptr);
[[nodiscard]] Value getfield(const Value &s, const Value &name, keel::Allocator *mr = nullptr);
[[nodiscard]] Value setfield(const Value &s, const Value &name, const Value &value, keel::Allocator *mr = nullptr);
[[nodiscard]] Value orderfields(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value struct2cell(const Value &s, keel::Allocator *mr = nullptr);

// ════════════════════════════════════════════════════════════════════════
// Public API
// ════════════════════════════════════════════════════════════════════════

Value structure(keel::Allocator *)
{
    return Value::structure();
}

Value structure(keel::ArrayRef<Value> nameValuePairs, keel::Allocator *mr)
{
    // First pass: validate names and determine array shape. If any value
    // is a CELL, struct() unwraps cells; non-scalar cells define the
    // struct array shape and must all match, while scalar (1x1) cells
    // broadcast their single element across the struct array (or produce
    // a scalar struct when all cells are 1x1). Non-cell values are
    // broadcast to every element.
    keel::usize arrRows = 1;
    keel::usize arrCols = 1;
    bool hasCell = false;
    bool hasNonScalarCell = false;
    for (keel::usize i = 0; i + 1 < nameValuePairs.size(); i += 2) {
        const Value &name = nameValuePairs[i];
        if (!name.isText())
            throw Error("struct: field names must be char arrays", 0, 0, "struct", "",
                         "numkit:struct:invalidFieldName");
        const Value &v = nameValuePairs[i + 1];
        if (v.isCell()) {
            hasCell = true;
            const keel::usize r = v.dims().rows();
            const keel::usize c = v.dims().cols();
            if (r != 1 || c != 1) {
                if (!hasNonScalarCell) {
                    arrRows = r;
                    arrCols = c;
                    hasNonScalarCell = true;
                } else if (arrRows != r || arrCols != c) {
                    throw Error("struct: cell-array values must all have the same shape",
                                 0, 0, "struct", "", "numkit:struct:cellShape");
                }
            }
        }
    }

    if (!hasNonScalarCell) {
        // Scalar struct path (either no cells, or only 1x1 scalar cells).
        auto s = Value::structure(mr);
        for (keel::usize i = 0; i + 1 < nameValuePairs.size(); i += 2) {
            const Value &v = nameValuePairs[i + 1];
            s.field(nameValuePairs[i].asStringRef()) = (hasCell && v.isCell()) ? v.cellAt(0) : v;
        }
        return s;
    }

    // Struct array.
    auto s = Value::structArray(arrRows, arrCols, mr);
    const keel::usize numel = arrRows * arrCols;
    for (keel::usize i = 0; i + 1 < nameValuePairs.size(); i += 2) {
        const keel::StringRef fname = nameValuePairs[i].asStringRef();
        const Value &v = nameValuePairs[i + 1];
        if (v.isCell()) {
            if (v.numel() == 1) {
                s.setFieldAll(fname, v.cellAt(0));
            } else {
                // Per-element assignment from cell — use setField (preserves order)
                for (keel::usize k = 0; k < numel; ++k)
                    s.setField(k, fname, v.cellAt(k));
            }
        } else {
            s.setFieldAll(fname, v);
        }
    }
    return s;
}

Value fieldnames(const Value &s, keel::Allocator *mr)
{
    if (!s.isStruct())
        throw Error("fieldnames requires a struct", 0, 0, "fieldnames", "",
                     "numkit:fieldnames:notStruct");
    // BUG #15 fix: iterate insertion order (fieldNamesInOrder) instead
    // of std::map alphabetical iteration. fieldNamesInOrder() falls back
    // to map iteration for legacy/cloned structs missing fieldOrder.
    const auto names = s.fieldNamesInOrder();
    auto c = Value::cell(names.size(), names.empty() ? 0 : 1, mr);
    for (keel::usize i = 0; i < names.size(); ++i)
        c.cellAt(i) = Value::fromString(names[i], mr);
    return c;
}

Value isfield(const Value &s, const Value &name, keel::Allocator *mr)
{
    if (!s.isStruct())
        return Value::logicalScalar(false, mr);
    if (s.isStructArray()) {
        const keel::StringRef n = name.asStringRef();
        if (s.numel() == 0)
            return Value::logicalScalar(false, mr);
        const auto &elem0 = s.structArrayElem(0);
        return Value::logicalScalar(elem0.contains(n), mr);
    }
    return Value::logicalScalar(s.hasField(name.asStringRef()), mr);
}

Value rmfield(const Value &s, const Value &name, keel::Allocator *)
{
    if (!s.isStruct())
        throw Error("rmfield requires a struct", 0, 0, "rmfield", "",
                     "numkit:rmfield:notStruct");
    Value out = s;
    out.removeField(name.asStringRef());  // BUG #15: also clears fieldOrder
    return out;
}

Value structfun(FnHandle fn, const Value &s, bool uniformOutput,
                keel::Allocator *mr)
{
    if (!s.isStruct())
        throw Error("structfun: second argument must be a scalar struct",
                     0, 0, "structfun", "", "numkit:structfun:notStruct");

    const auto &fields = s.structFields();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto ordered = s.fieldNamesInOrder(scratch.allocator());
    const keel::usize n = ordered.size();
    keel::Array<Value> results(scratch.allocator());
    results.reserve(n);
    for (keel::usize i = 0; i < n; ++i) {
        const auto *valPtr = fields.get(ordered[i]);
        Value arg = valPtr ? *valPtr : Value();
        Value out;
        keel::ArrayRef<Value> ar(&arg, 1);
        keel::MutArrayRef<Value> ou(&out, 1);
        fn(ar, ou, mr);
        results.push_back(keel::move(out));
    }

    if (uniformOutput) {
        // Uniform: column vector of length n.
        // Output type follows the first result.
        const ValueType outT = (n > 0 && results[0].isLogical())
                                  ? ValueType::LOGICAL : ValueType::DOUBLE;
        auto out = Value::matrix(n, 1, outT, mr);
        for (keel::usize i = 0; i < n; ++i) {
            const Value &v = results[i];
            if (!v.isScalar())
                throw Error("structfun: fn returned a non-scalar; pass 'UniformOutput', false",
                             0, 0, "structfun", "", "numkit:structfun:notScalar");
            if (outT == ValueType::LOGICAL)
                out.logicalDataMut()[i] = v.toBool() ? 1 : 0;
            else
                out.doubleDataMut()[i]  = v.toScalar();
        }
        return out;
    }

    // Cell output, column vector (1 entry per field).
    auto out = Value::cell(n, 1);
    for (keel::usize i = 0; i < n; ++i)
        out.cellAt(i) = keel::move(results[i]);
    return out;
}

// ════════════════════════════════════════════════════════════════════════
// Pack 14: getfield / setfield / orderfields / struct2cell / cell2struct
// ════════════════════════════════════════════════════════════════════════

Value getfield(const Value &s, const Value &name, keel::Allocator *)
{
    if (!s.isStruct())
        throw Error("getfield requires a struct", 0, 0, "getfield", "",
                     "numkit:getfield:notStruct");
    const keel::StringRef n = name.asStringRef();
    if (s.isStructArray()) {
        if (s.numel() == 0)
            throw Error("getfield: struct array is empty", 0, 0, "getfield", "",
                         "numkit:getfield:emptyArray");
        const auto &elem0 = s.structArrayElem(0);
        const Value *val = elem0.get(n);
        if (!val)
            throw Error(keel::format("getfield: no such field '{}'", n),
                         0, 0, "getfield", "", "numkit:getfield:noField");
        return *val;
    }
    if (!s.hasField(n))
        throw Error(keel::format("getfield: no such field '{}'", n),
                     0, 0, "getfield", "", "numkit:getfield:noField");
    return s.field(n);
}

Value setfield(const Value &s, const Value &name, const Value &value, keel::Allocator *mr)
{
    Value out;
    if (s.isStruct()) {
        out = s;
    } else if (s.isEmpty()) {
        out = Value::structure(mr);
    } else {
        throw Error("setfield: first argument must be a struct or []",
                     0, 0, "setfield", "", "numkit:setfield:notStruct");
    }
    if (out.isStructArray()) {
        out.setFieldAll(name.asStringRef(), value);  // BUG #15
    } else {
        out.field(name.asStringRef()) = value;       // tracks order via field()
    }
    return out;
}

Value isfield(const Value &s, keel::StringRef field, keel::Allocator *mr) {
    return isfield(s, Value::fromString(field, mr), mr);
}

Value getfield(const Value &s, keel::StringRef field, keel::Allocator *mr) {
    return getfield(s, Value::fromString(field, mr), mr);
}

Value setfield(const Value &s, keel::StringRef field, const Value &val, keel::Allocator *mr) {
    return setfield(s, Value::fromString(field, mr), val, mr);
}

Value rmfield(const Value &s, keel::StringRef field, keel::Allocator *mr) {
    return rmfield(s, Value::fromString(field, mr), mr);
}

Value orderfields(const Value &s, keel::Allocator *mr)
{
    if (!s.isStruct())
        throw Error("orderfields requires a struct", 0, 0, "orderfields", "",
                     "numkit:orderfields:notStruct");
    // BUG #15 follow-up: orderfields explicitly sorts alphabetically
    // (documented reference behaviour). Now that fieldOrder defaults to
    // insertion order, build a copy with the order tracker re-sorted.
    Value out = s;
    if (out.isStructArray() ? out.numel() > 0 : true) {
        // Collect keys and sort alphabetically to seed a fresh tracker.
        keel::Array<keel::String> sorted;
        if (out.isStructArray()) {
            sorted.reserve(out.structArrayElem(0).size());
            for (auto [key, val] : out.structArrayElem(0)) {
                (void)val;
                sorted.push_back(key.clone());
            }
        } else {
            sorted.reserve(out.structFields().size());
            for (auto [key, val] : out.structFields()) {
                (void)val;
                sorted.push_back(key.clone());
            }
        }
        keel::sort(sorted);
        // Build a fresh struct preserving values but in alphabetical order.
        const auto rows = out.dims().rows();
        const auto cols = out.dims().cols();
        Value re = Value::structArray(rows, cols, mr);
        for (const auto &name : sorted) {
            for (keel::usize i = 0; i < re.numel(); ++i) {
                const auto &srcMap = out.structArrayElem(i);
                if (const Value *val = srcMap.get(name)) re.setField(i, name, *val);
            }
        }
        return re;
    }
    return out;
}

// orderfields(S, NAMES) — reorder S's fields to the order given by the
// cell array NAMES (2-arg form). Provided names that exist are
// placed first in the given order; any existing field not listed is
// appended (never drop data). Used by the Variable Editor's rename to
// keep a renamed field in its original slot.
Value orderfieldsByNames(const Value &s, const Value &names,
                         keel::Allocator *mr)
{
    using numkit::ValueType;
    if (!s.isStruct())
        throw Error("orderfields requires a struct", 0, 0, "orderfields", "",
                     "numkit:orderfields:notStruct");
    // Empty struct array: no element 0 to read field names from; nothing
    // to reorder. Mirror the 1-arg form's "return unchanged" guard.
    if (s.isStructArray() && s.numel() == 0)
        return s;

    keel::Array<keel::StringRef> order;
    if (names.isCell()) {
        order.reserve(names.numel());
        for (keel::usize i = 0; i < names.numel(); ++i)
            order.push_back(names.cellAt(i).asStringRef());
    } else if (names.type() == ValueType::CHAR) {
        order.push_back(names.asStringRef());
    } else {
        throw Error("orderfields: second argument must be a cell array of names",
                     0, 0, "orderfields", "", "numkit:orderfields:badPerm");
    }

    // Existing field names (from element 0 / the single struct).
    keel::Array<keel::StringRef> existing;
    if (s.isStructArray()) {
        existing.reserve(s.structArrayElem(0).size());
        for (auto [key, val] : s.structArrayElem(0)) {
            (void)val;
            existing.push_back(key.as_ref());
        }
    } else {
        existing.reserve(s.structFields().size());
        for (auto [key, val] : s.structFields()) {
            (void)val;
            existing.push_back(key.as_ref());
        }
    }
    auto contains = [](const keel::Array<keel::StringRef> &v, keel::StringRef x) {
        for (const auto &e : v) if (e == x) return true;
        return false;
    };

    // Final order: requested names that exist (deduped), then leftovers.
    keel::Array<keel::StringRef> finalOrder;
    for (const auto &n : order)
        if (contains(existing, n) && !contains(finalOrder, n)) finalOrder.push_back(n);
    for (const auto &n : existing)
        if (!contains(finalOrder, n)) finalOrder.push_back(n);

    const auto rows = s.dims().rows();
    const auto cols = s.dims().cols();
    Value re = Value::structArray(rows, cols, mr);
    for (const auto &name : finalOrder)
        for (keel::usize i = 0; i < re.numel(); ++i) {
            const auto &srcMap = s.structArrayElem(i);
            if (const Value *val = srcMap.get(name)) re.setField(i, name, *val);
        }
    return re;
}

Value struct2cell(const Value &s, keel::Allocator *mr)
{
    if (!s.isStruct())
        throw Error("struct2cell requires a struct", 0, 0, "struct2cell", "",
                     "numkit:struct2cell:notStruct");
    const auto names = s.fieldNamesInOrder();
    const keel::usize F = names.size();
    if (!s.isStructArray()) {
        auto c = Value::cell(F, 1, mr);
        const auto &fields = s.structFields();
        for (keel::usize f = 0; f < F; ++f) {
            const Value *val = fields.get(names[f]);
            c.cellAt(f) = val ? *val : Value::Empty;
        }
        return c;
    }
    const keel::usize M = s.dims().rows();
    const keel::usize N = s.dims().cols();
    auto c = (N == 1) ? Value::cell(F, M, mr) : Value::cell3D(F, M, N, mr);
    const keel::usize numel = s.numel();
    for (keel::usize k = 0; k < numel; ++k) {
        const auto &elemMap = s.structArrayElem(k);
        for (keel::usize f = 0; f < F; ++f) {
            const Value *val = elemMap.get(names[f]);
            c.cellAt(f + k * F) = val ? *val : Value::Empty;
        }
    }
    return c;
}

Value cell2struct(const Value &c, const Value &fields, keel::Allocator *mr)
{
    if (!c.isCell())
        throw Error("cell2struct: first argument must be a cell array",
                     0, 0, "cell2struct", "", "numkit:cell2struct:notCell");
    if (!fields.isCell() && !fields.isString())
        throw Error("cell2struct: fields must be a cell of strings",
                     0, 0, "cell2struct", "", "numkit:cell2struct:fieldsType");
    const keel::usize nFields = fields.numel();
    if (c.numel() != nFields)
        throw Error("cell2struct: cell size must equal number of fields",
                     0, 0, "cell2struct", "", "numkit:cell2struct:shape");
    auto out = Value::structure(mr);
    for (keel::usize i = 0; i < nFields; ++i) {
        const keel::StringRef name = fields.isString() ? fields.stringElemRef(i)
                                                       : fields.cellAt(i).asStringRef();
        out.field(name) = c.cellAt(i);
    }
    return out;
}

// ════════════════════════════════════════════════════════════════════════
// Adapters
// ════════════════════════════════════════════════════════════════════════

namespace detail {

void rt_struct(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    outs[0] = structure(args, ctx.engine->allocator());
}

void rt_fieldnames(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw Error("fieldnames: requires 1 argument", 0, 0, "fieldnames", "",
                     "numkit:fieldnames:nargin");
    outs[0] = fieldnames(args[0], ctx.engine->allocator());
}

void rt_isfield(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw Error("isfield requires 2 arguments", 0, 0, "isfield", "",
                     "numkit:isfield:nargin");
    outs[0] = isfield(args[0], args[1], ctx.engine->allocator());
}

void rt_rmfield(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw Error("rmfield requires 2 arguments", 0, 0, "rmfield", "",
                     "numkit:rmfield:nargin");
    outs[0] = rmfield(args[0], args[1], ctx.engine->allocator());
}

// ── State-machine structfun (vm_callbacks_plan.md) ───────────────────────────
// Drives structfun(@userfunc, S [, 'UniformOutput', tf]) one field at a time
// (field order = structFields() map order, matching the synchronous helper) via
// the shared LoopContinuation, as pausable VM frames. Builtin handles,
// multi-output, non-scalar-struct and unsupported options fall back to the
// synchronous structfun.
struct StructfunCallbackBuiltin : CallbackBuiltin
{
    keel::Arc<VmContinuation> tryStart(keel::ArrayRef<Value> args, keel::usize nargout,
                                       Value *dest, Engine &eng) override
    {
        if (args.size() < 2 || nargout > 1)
            return nullptr;
        if (!eng.isUserCodeHandle(args[0]))
            return nullptr; // builtin handle → fast synchronous path
        if (!args[1].isStruct() || args[1].isStructArray())
            return nullptr; // non-scalar-struct → synchronous path reports it
        const bool uniform = hf::parseUniformOutputFlag(args, 2, "structfun");
        auto *mr = eng.allocator();
        const auto &fields = args[1].structFields();
        const auto ordered = args[1].fieldNamesInOrder();
        auto fieldVals = keel::make_arc<keel::Array<Value>>();
        fieldVals->reserve(ordered.size());
        for (keel::usize i = 0; i < ordered.size(); ++i) {
            const auto *valPtr = fields.get(ordered[i]);
            fieldVals->push_back(valPtr ? *valPtr : Value());
        }
        auto cont = keel::make_arc<LoopContinuation>();
        cont->handle = args[0];
        cont->n = fieldVals->size();
        cont->dest = dest;
        cont->makeArgs = [fieldVals](keel::usize i) -> keel::Array<Value> {
            keel::Array<Value> callArgs;
            callArgs.push_back((*fieldVals)[i]);
            return callArgs;
        };
        cont->pack = [uniform, mr](keel::Array<Value> &results) -> Value {
            const keel::usize n = results.size();
            if (uniform) {
                const ValueType outT = (n > 0 && results[0].isLogical()) ? ValueType::LOGICAL
                                                                         : ValueType::DOUBLE;
                Value out = Value::matrix(n, 1, outT, mr);
                for (keel::usize k = 0; k < n; ++k) {
                    const Value &v = results[k];
                    if (!v.isScalar())
                        throw Error("structfun: fn returned a non-scalar; pass 'UniformOutput', "
                                    "false",
                                    0, 0, "structfun", "", "numkit:structfun:notScalar");
                    if (outT == ValueType::LOGICAL)
                        out.logicalDataMut()[k] = v.toBool() ? 1 : 0;
                    else
                        out.doubleDataMut()[k] = v.toScalar();
                }
                return out;
            }
            Value out = Value::cell(n, 1);
            for (keel::usize k = 0; k < n; ++k)
                out.cellAt(k) = results[k];
            return out;
        };
        cont->results.reserve(cont->n);
        return cont;
    }
};

void rt_structfun(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw Error("structfun: requires at least 2 arguments (fn, S)",
                     0, 0, "structfun", "", "numkit:structfun:nargin");
    bool uniform = hf::parseUniformOutputFlag(args, 2, "structfun");

    auto *mr = ctx.engine->allocator();
    hf::BuiltinFn f = hf::BuiltinFn::Numel;
    const bool isBuiltin = hf::tryParseBuiltinHandle(args[0], f, "structfun");

    if (uniform && isBuiltin && hf::builtinReturnsString(f))
        throw Error("structfun: @class output must use UniformOutput=false",
                     0, 0, "structfun", "", "numkit:structfun:nonUniform");

    if (isBuiltin) {
        auto cb = [f](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                      keel::Allocator *mr_) {
            ou[0] = hf::applyBuiltin(mr_, f, ar[0], "structfun");
        };
        outs[0] = structfun(cb, args[1], uniform, mr);
    } else {
        const auto &handle = args[0];
        auto cb = [&ctx, &handle](keel::ArrayRef<Value> ar, keel::MutArrayRef<Value> ou,
                                   keel::Allocator * /*mr*/) {
            auto r = ctx.engine->callFunctionHandleMulti(handle, ar, ou.size());
            for (keel::usize i = 0; i < ou.size() && i < r.size(); ++i)
                ou[i] = keel::move(r[i]);
        };
        outs[0] = structfun(cb, args[1], uniform, mr);
    }
}

void rt_getfield(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw Error("getfield requires (S, name)",
                     0, 0, "getfield", "", "numkit:getfield:nargin");
    Value cur = args[0];
    for (keel::usize i = 1; i < args.size(); ++i) {
        if (args[i].isCell()) {
            keel::usize idx = args[i].numel() > 0
                             ? Value::checkedScalarIndex(args[i].cellAt(0).toScalar())
                             : 0;
            if (cur.isStructArray()) {
                if (idx >= cur.numel())
                    throw Error("Index exceeds array bounds.", 0, 0, "getfield", "",
                                "numkit:getfield:indexOutOfBounds");
                Value single = Value::structure(ctx.engine->allocator());
                const auto &m = cur.structArrayElem(idx);
                for (const auto &fn : cur.fieldNamesInOrder()) {
                    const Value *val = m.get(fn);
                    single.field(fn) = val ? *val : Value();
                }
                cur = keel::move(single);
            }
        } else {
            cur = getfield(cur, args[i], ctx.engine->allocator());
        }
    }
    outs[0] = keel::move(cur);
}

void rt_setfield(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 3)
        throw Error("setfield requires (S, name, value)",
                     0, 0, "setfield", "", "numkit:setfield:nargin");
    outs[0] = setfield(args[0], args[1], args[2], ctx.engine->allocator());
}

void rt_orderfields(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw Error("orderfields requires 1 argument",
                     0, 0, "orderfields", "", "numkit:orderfields:nargin");
    // 1-arg → alphabetical sort; 2-arg → reorder to the given name list.
    if (args.size() >= 2)
        outs[0] = orderfieldsByNames(args[0], args[1], ctx.engine->allocator());
    else
        outs[0] = orderfields(args[0], ctx.engine->allocator());
}

void rt_struct2cell(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty())
        throw Error("struct2cell requires 1 argument",
                     0, 0, "struct2cell", "", "numkit:struct2cell:nargin");
    outs[0] = struct2cell(args[0], ctx.engine->allocator());
}

void rt_cell2struct(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 2)
        throw Error("cell2struct requires (C, fields)",
                     0, 0, "cell2struct", "", "numkit:cell2struct:nargin");
    outs[0] = cell2struct(args[0], args[1], ctx.engine->allocator());
}

} // namespace detail

void registerStructfunCallbackBuiltin(Engine &engine)
{
    engine.registerCallbackBuiltin("structfun",
                                   keel::make_arc<detail::StructfunCallbackBuiltin>());
}

void registerStructuresRuntime(Engine &engine)
{
    engine.registerFunction("struct",      &detail::rt_struct);
    engine.registerFunction("fieldnames",  &detail::rt_fieldnames);
    engine.registerFunction("isfield",     &detail::rt_isfield);
    engine.registerFunction("rmfield",     &detail::rt_rmfield);
    engine.registerFunction("structfun",   &detail::rt_structfun);
    engine.registerFunction("getfield",    &detail::rt_getfield);
    engine.registerFunction("setfield",    &detail::rt_setfield);
    engine.registerFunction("orderfields", &detail::rt_orderfields);
    engine.registerFunction("struct2cell", &detail::rt_struct2cell);
    engine.registerFunction("cell2struct", &detail::rt_cell2struct);

    registerStructfunCallbackBuiltin(engine);
}

} // namespace numkit::lang
