// src/bundle/src/register/builtin/builtin_iofun.cpp

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/math.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/builtin/iofun.hpp>
#include <numkit/builtin/strfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/core/types.hpp>
#include <numkit/runtime/io.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

static void jsonEscapeAppend(keel::StringRef s, keel::String &out) {
    out.push_back('\"');
    for (keel::u8 c : s) {
        if (c == '\"') out.append("\\\"");
        else if (c == '\\') out.append("\\\\");
        else if (c == '\n') out.append("\\n");
        else if (c == '\r') out.append("\\r");
        else if (c == '\t') out.append("\\t");
        else out.push_back(keel::as<char>(c));
    }
    out.push_back('\"');
}

static void jsonEncodeValAppend(const Value &v, keel::String &out) {
    if (v.isText()) {
        jsonEscapeAppend(v.toString(), out);
        return;
    }
    if (v.isLogical() && v.numel() == 1) {
        out.append(v.toBool() ? "true" : "false");
        return;
    }
    if (v.isCell()) {
        out.push_back('[');
        for (keel::usize i = 0; i < v.numel(); ++i) {
            if (i > 0) out.push_back(',');
            jsonEncodeValAppend(v.cellAt(i), out);
        }
        out.push_back(']');
        return;
    }
    if (v.isStruct() && v.numel() == 1) {
        out.push_back('{');
        const auto &fields = v.fieldNamesInOrder();
        for (keel::usize i = 0; i < fields.size(); ++i) {
            if (i > 0) out.push_back(',');
            jsonEscapeAppend(fields[i], out);
            out.push_back(':');
            jsonEncodeValAppend(v.field(fields[i]), out);
        }
        out.push_back('}');
        return;
    }
    if (v.isNumeric() || v.isLogical()) {
        if (v.isEmpty()) {
            out.append("[]");
            return;
        }
        if (v.numel() == 1) {
            keel::f64 d = v.toComplexScalar().real();
            if (!keel::is_finite(d)) {
                out.append("null");
                return;
            }
            char buf[64];
            out.append(keel::format_f64_general_to(d, 15, buf));
            return;
        }
        keel::ArenaTemp scratch = keel::get_scratch();
        const auto dv = v.viewDouble(scratch);
        keel::usize R = v.dims().rows();
        keel::usize C = v.dims().cols();
        if (R == 1 || C == 1) {
            out.push_back('[');
            for (keel::usize i = 0; i < v.numel(); ++i) {
                if (i > 0) out.push_back(',');
                keel::f64 d = dv[i];
                if (!keel::is_finite(d)) out.append("null");
                else {
                    char buf[64];
                    out.append(keel::format_f64_general_to(d, 15, buf));
                }
            }
            out.push_back(']');
            return;
        }
        out.push_back('[');
        for (keel::usize r = 0; r < R; ++r) {
            if (r > 0) out.push_back(',');
            out.push_back('[');
            for (keel::usize c = 0; c < C; ++c) {
                if (c > 0) out.push_back(',');
                keel::f64 d = dv[r + c * R];
                if (!keel::is_finite(d)) out.append("null");
                else {
                    char buf[64];
                    out.append(keel::format_f64_general_to(d, 15, buf));
                }
            }
            out.push_back(']');
        }
        out.push_back(']');
        return;
    }
    out.append("null");
}

static keel::String jsonEncodeVal(const Value &v, keel::Allocator *mr) {
    keel::String out(mr);
    jsonEncodeValAppend(v, out);
    return out;
}

struct JsonParser {
    keel::StringRef s;
    keel::usize pos = 0;
    keel::Allocator *mr;

    void skipWs() {
        while (pos < s.size() && keel::is_ascii_space(s[pos])) ++pos;
    }

    Value parseValue() {
        skipWs();
        if (pos >= s.size()) return Value::matrix(0, 0, ValueType::DOUBLE, mr);
        char c = s[pos];
        if (c == '"') return Value::fromString(parseString(), mr);
        if (c == '[') return parseArray();
        if (c == '{') return parseObject();
        if (pos + 4 <= s.size() && s.substr(pos, 4) == "true") { pos += 4; return Value::logicalScalar(true, mr); }
        if (pos + 5 <= s.size() && s.substr(pos, 5) == "false") { pos += 5; return Value::logicalScalar(false, mr); }
        if (pos + 4 <= s.size() && s.substr(pos, 4) == "null") { pos += 4; return Value::matrix(0, 0, ValueType::DOUBLE, mr); }
        return parseNumber();
    }

    keel::String parseString() {
        if (pos < s.size() && s[pos] == '"') ++pos;
        keel::String out(mr);
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                ++pos;
                char e = s[pos++];
                if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else {
                out.push_back(s[pos++]);
            }
        }
        if (pos < s.size() && s[pos] == '"') ++pos;
        return out;
    }

    Value parseNumber() {
        keel::usize start = pos;
        while (pos < s.size() && (keel::is_ascii_digit(s[pos]) || s[pos] == '-' || s[pos] == '+' || s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
        }
        keel::f64 d = keel::parse_f64(s.substr(start, pos - start)).value_or(0.0);
        return Value::scalar(d, mr);
    }

    Value parseArray() {
        ++pos; // '['
        skipWs();
        keel::Array<Value> elems(mr);
        if (pos < s.size() && s[pos] == ']') {
            ++pos;
            return Value::matrix(0, 0, ValueType::DOUBLE, mr);
        }
        while (pos < s.size()) {
            elems.push_back(parseValue());
            skipWs();
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == ']') { ++pos; break; }
            break;
        }
        bool allScalarNum = !elems.empty();
        for (const auto &e : elems) {
            if (!(e.isNumeric() && e.numel() == 1)) { allScalarNum = false; break; }
        }
        if (allScalarNum) {
            Value v = Value::matrix(elems.size(), 1, ValueType::DOUBLE, mr);
            for (keel::usize i = 0; i < elems.size(); ++i) v.doubleDataMut()[i] = elems[i].toScalar();
            return v;
        }
        bool allVecNumSameLen = !elems.empty() && elems[0].isNumeric() && elems[0].numel() >= 1 && (elems[0].dims().rows() == 1 || elems[0].dims().cols() == 1);
        keel::usize C = allVecNumSameLen ? elems[0].numel() : 0;
        for (const auto &e : elems) {
            if (!(e.isNumeric() && e.numel() == C && (e.dims().rows() == 1 || e.dims().cols() == 1))) {
                allVecNumSameLen = false;
                break;
            }
        }
        if (allVecNumSameLen && C > 0) {
            keel::usize R = elems.size();
            Value v = Value::matrix(R, C, ValueType::DOUBLE, mr);
            keel::f64 *dst = v.doubleDataMut();
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            for (keel::usize r = 0; r < R; ++r) {
                const auto rv = elems[r].viewDouble(scratch);
                for (keel::usize c = 0; c < C; ++c)
                    dst[r + c * R] = rv[c];
            }
            return v;
        }
        bool allSameStruct = !elems.empty() && elems[0].isStruct() && elems[0].numel() == 1;
        if (allSameStruct) {
            keel::Array<keel::String> f0 = elems[0].fieldNamesInOrder(mr);
            for (keel::usize i = 1; i < elems.size(); ++i) {
                if (!elems[i].isStruct() || elems[i].numel() != 1
                    || elems[i].structFields().size() != f0.size()) {
                    allSameStruct = false;
                    break;
                }
                for (keel::usize k = 0; k < f0.size(); ++k) {
                    if (!elems[i].hasField(f0[k])) {
                        allSameStruct = false;
                        break;
                    }
                }
                if (!allSameStruct) break;
            }
            if (allSameStruct) {
                Value sa = Value::structArray(elems.size(), 1, mr);
                for (keel::usize i = 0; i < elems.size(); ++i) {
                    for (keel::usize k = 0; k < f0.size(); ++k)
                        sa.setField(i, f0[k], elems[i].field(f0[k]));
                }
                return sa;
            }
        }
        Value cell = Value::cell(elems.size(), 1, mr);
        for (keel::usize i = 0; i < elems.size(); ++i) cell.cellAt(i) = keel::move(elems[i]);
        return cell;
    }

    Value parseObject() {
        ++pos; // '{'
        skipWs();
        keel::Array<keel::String> fields(mr);
        keel::Array<Value> vals(mr);
        if (pos < s.size() && s[pos] == '}') {
            ++pos;
            return Value::structure(mr);
        }
        while (pos < s.size()) {
            skipWs();
            keel::String key = parseString();
            skipWs();
            if (pos < s.size() && s[pos] == ':') ++pos;
            Value val = parseValue();
            fields.push_back(keel::move(key));
            vals.push_back(keel::move(val));
            skipWs();
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == '}') { ++pos; break; }
            break;
        }
        Value st = Value::structure(mr);
        for (keel::usize i = 0; i < fields.size(); ++i) st.setField(0, fields[i], keel::move(vals[i]));
        return st;
    }
};

static void builtin_jsonencode(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 3, "jsonencode");
    auto *mr = ctx.engine->allocator();
    outs[0] = Value::fromString(jsonEncodeVal(args[0], mr), mr);
}

Value parseJsonString(keel::StringRef raw, keel::Allocator *mr) {
    JsonParser jp{raw, 0, mr};
    return jp.parseValue();
}

static void builtin_jsondecode(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 3, "jsondecode");
    keel::String raw = args[0].toString();
    outs[0] = parseJsonString(raw.as_ref(), ctx.engine->allocator());
}

void register_web_io(Engine &engine);
void register_archive_io(Engine &engine);
void register_hdf5_io(Engine &engine);

namespace {

inline keel::MutArrayRef<Value> sliceRequestedOuts(keel::MutArrayRef<Value> outs, keel::usize nargout) noexcept
{
    const keel::usize want = (nargout == 0u) ? 1u : nargout;
    return keel::MutArrayRef<Value>(outs.data(), want < outs.size() ? want : outs.size());
}

void builtin_disp(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "disp");
    if (args[0].isObject()) {
        coreEngine(ctx).outputText(coreEngine(ctx).formatObjectDisplay("", args[0]));
        return;
    }
    coreEngine(ctx).outputText(::numkit::builtin::dispFormat(args[0]));
}

void builtin_display(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "display");
    keel::String name = (args.size() >= 2 && args[1].isText())
                            ? args[1].toString()
                            : keel::String("ans", ctx.engine->allocator());
    if (args[0].isObject()) {
        coreEngine(ctx).displayObject(name, args[0]);
        return;
    }
    coreEngine(ctx).outputText(args[0].formatDisplay(name));
}

void builtin_fprintf(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                     CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "fprintf");
    const bool toFile = (args.size() >= 2 && args[0].isNumeric() && args[0].numel() == 1
                         && args[0].toScalar() >= 3.0);
    keel::usize count = ::numkit::runtime::fprintf(coreEngine(ctx), args);
    if ((nargout >= 1 || toFile) && !outs.empty())
        outs[0] = Value::scalar(keel::as<keel::f64>(count), ctx.engine->allocator());
}

void builtin_fscanf(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "fscanf");
    ::numkit::runtime::fscanf(coreEngine(ctx), args, sliceRequestedOuts(outs, nargout));
}

void builtin_textscan(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    ::numkit::runtime::textscan(coreEngine(ctx), args, sliceRequestedOuts(outs, nargout));
}

void builtin_textread(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "textread");
    ::numkit::runtime::textread(coreEngine(ctx), args, sliceRequestedOuts(outs, nargout));
}

} // namespace

void register_iofun(Engine &engine) {
    engine.registerFunction("sprintf",    &::numkit::sys::bindOpts<"sprintf", 0u, 0u, &::numkit::builtin::sprintfCall>);
    engine.registerFunction("disp",       &builtin_disp);
    engine.registerFunction("display",    &builtin_display);
    engine.registerFunction("fprintf",    &builtin_fprintf);
    engine.registerFunction("fscanf",     &builtin_fscanf);
    engine.registerFunction("sscanf",     &::numkit::sys::bindMultiOpts<"sscanf", 1u, 0u, 4u, &::numkit::builtin::sscanf>);
    engine.registerFunction("textscan",   &builtin_textscan);
    engine.registerFunction("textread",   &builtin_textread);
    engine.registerFunction("jsonencode", &::numkit::builtin::detail::builtin_jsonencode);
    engine.registerFunction("jsondecode", &::numkit::builtin::detail::builtin_jsondecode);
    register_web_io(engine);
    register_archive_io(engine);
    register_hdf5_io(engine);
}

} // namespace numkit::builtin::detail
