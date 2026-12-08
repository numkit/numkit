// toolboxes/builtin/src/language/strings/builtin_strings.cpp
//
// CallContext register half (Phase 2b multi-block split).
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/core/engine.hpp>
#include <numkit/builtin/strfun.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <keel/algo.h>
#include <keel/atomic.h>
#include <keel/bits.h>
#include <keel/complex.h>
#include <keel/format.h>
#include <keel/vmath.h>
#include <numkit/sys/coercions.hpp>
#include <numkit/sys/parallel_for.hpp>
#include <numkit/sys/tensor_dispatch.hpp>
#include <numkit/value/dims_args.hpp>
#include <numkit/value/shape_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include "builtin/strfun/strings_internal.hpp"


namespace numkit::builtin {
using namespace numkit::builtin;  // C4c localized (umbrella removed)

namespace detail {

using namespace strfun;

void builtin_num2str(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "num2str");
    auto *mr = ctx.engine->allocator();
    if (args.size() < 2) {
        outs[0] = num2str(args[0], mr);
        return;
    }
    const Value &spec = args[1];
    if (spec.isText())
        outs[0] = num2str(args[0], spec.toString(), mr);
    else
        outs[0] = num2str(args[0], argcheck::expectedInteger(
        argcheck::expectedReal(spec, 1, "precision", "num2str"), 1, "precision", "num2str"), mr);
}

void builtin_int2str(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "int2str");
    outs[0] = int2str(args[0], ctx.engine->allocator());
}

void builtin_validatestring(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "validatestring");
    // validatestring(str, validStrings [, funcName, varName, position]).
    // The trailing args only customise the error text; they don't change the
    // match, so we accept and ignore them.
    argcheck::checkNargin(args.size(), 2, 5, "validatestring");
    outs[0] = validatestring(args[0], args[1], ctx.engine->allocator());
}

void builtin_str2num(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "str2num");
    // reference engine str2num evaluates the (bracket-wrapped) string as an expression,
    // so it parses matrices, ranges and arithmetic — str2num('[1 2;3 4]')=
    // [1 2;3 4], '1:5'=1..5, '2+3'=5. For a multi-row char matrix, each row
    // forms a row of the numeric output (separated by ';'). Any parse/eval
    // failure (or a non-numeric result) yields [] (0x0 double); the optional
    // 2nd output is a logical success flag: [X, tf] = str2num(s).
    bool ok = false;
    Value result = Value::Empty;
    auto *mr = ctx.engine->allocator();
    if (args[0].isText()) {
        const Value &s = args[0];
        const keel::usize rows = s.dims().rows();
        const keel::usize cols = s.dims().cols();
        if (s.isChar() && !s.dims().is3D() && rows > 1 && cols == 1) {
            const char *cd = s.charData();
            bool allDigits = true;
            for (keel::usize r = 0; r < rows; ++r) {
                if (cd[r] < '0' || cd[r] > '9') {
                    allDigits = false;
                    break;
                }
            }
            if (allDigits) {
                result = Value::matrix(rows, 1, ValueType::DOUBLE, mr);
                keel::f64 *dd = result.doubleDataMut();
                for (keel::usize r = 0; r < rows; ++r)
                    dd[r] = keel::as<keel::f64>(cd[r] - '0');
                ok = true;
            }
        }
        if (!ok) {
            try {
                keel::String expr = keel::String::from("[", mr);
                if (s.isChar() && !s.dims().is3D() && rows > 1) {
                    const char *cd = s.charData();
                    expr.reserve(rows * (cols + 1) + 2);
                    for (keel::usize r = 0; r < rows; ++r) {
                        if (r > 0) expr.push_back(';');
                        for (keel::usize c = 0; c < cols; ++c)
                            expr.push_back(cd[r + c * rows]);
                    }
                } else {
                    const keel::String ts = s.toString();
                    expr.append(ts.as_ref());
                }
                expr.push_back(']');
                Value v = coreEngine(ctx).eval(expr, /*suppressTopLevelDisplay=*/true);
                if (v.isNumeric() || v.isLogical()) {
                    result = keel::move(v);
                    ok = true;
                }
            } catch (...) {
                ok = false;
            }
        }
    }
    outs[0] = ok ? keel::move(result) : Value::Empty;
    if (nargout >= 2 && outs.size() >= 2)
        outs[1] = Value::logicalScalar(ok, mr);
}

void builtin_str2double(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "str2double");
    outs[0] = str2double(args[0], ctx.engine->allocator());
}

void builtin_string(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    keel::Allocator *mr = ctx.engine->allocator();
    if (args.empty()) {
        outs[0] = Value::stringScalar("", mr);
        return;
    }
    outs[0] = toString(args[0], mr);
}

void builtin_char(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "char");
    outs[0] = toChar(args[0], ctx.engine->allocator());
}

void builtin_strcmp(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "strcmp");
    argcheck::checkNargin(args.size(), 2, 2, "strcmp");
    outs[0] = strcmp(args[0], args[1], ctx.engine->allocator());
}

void builtin_strcmpi(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "strcmpi");
    argcheck::checkNargin(args.size(), 2, 2, "strcmpi");
    outs[0] = strcmpi(args[0], args[1], ctx.engine->allocator());
}

void builtin_upper(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "upper");
    outs[0] = upper(args[0], ctx.engine->allocator());
}

void builtin_lower(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "lower");
    outs[0] = lower(args[0], ctx.engine->allocator());
}

void builtin_strtrim(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "strtrim");
    outs[0] = strtrim(args[0], ctx.engine->allocator());
}

void builtin_strsplit(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "strsplit");
    auto *mr = ctx.engine->allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::String> delims(scratch.allocator());
    bool collapse = true;
    // arg 1 (optional) is the delimiter: a string or cell array of strings.
    // Name-Value pairs (CollapseDelimiters) follow at arg 2+.
    keel::usize optStart = 1;
    if (args.size() >= 2) {
        appendDelims(args[1], delims);
        optStart = 2;
    } else {
        appendDefaultWhitespace(delims);
    }
    for (keel::usize k = optStart; k + 1 < args.size(); k += 2) {
        keel::String name = args[k].toString();
        name.to_ascii_lower_in_place();
        if (name == "collapsedelimiters")
            collapse = !args[k + 1].isEmpty() && args[k + 1].toScalar() != 0.0;
        // DelimiterType='RegularExpression' is not supported (literal only).
    }
    if (nargout >= 2) {
        // [tokens, matches] = strsplit(...): also return the matched
        // delimiters (1×(numel(tokens)-1) cell of strings).
        keel::Array<keel::String> matched(scratch.allocator());
        outs[0] = strsplitImpl(args[0].toString(), delims, collapse, mr, &matched);
        auto mc = Value::cell(1, matched.size(), mr);
        for (keel::usize k = 0; k < matched.size(); ++k)
            mc.cellAt(k) = Value::fromString(matched[k], mr);
        outs[1] = mc;
    } else {
        outs[0] = strsplitImpl(args[0].toString(), delims, collapse, mr);
    }
}

void builtin_strcat(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    outs[0] = strcat(args, ctx.engine->allocator());
}

void builtin_strlength(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "strlength");
    outs[0] = strlength(args[0], ctx.engine->allocator());
}

void builtin_strrep(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "strrep");
    argcheck::checkNargin(args.size(), 3, 3, "strrep");
    outs[0] = strrep(args[0], args[1], args[2], ctx.engine->allocator());
}

// Parse a trailing 'IgnoreCase', <logical> name-value pair (reference engine option
// shared by contains/startsWith/endsWith). Other name-value pairs are left
// alone. Returns the flag; absent → false.
static bool parseIgnoreCaseOption(keel::ArrayRef<Value> args, keel::usize optStart)
{
    for (keel::usize i = optStart; i + 1 < args.size(); ++i) {
        if (!args[i].isText()) continue;
        keel::String k = args[i].toString();
        k.to_ascii_lower_in_place();
        if (k == "ignorecase")
            return args[i + 1].toBool();
    }
    return false;
}

void builtin_contains(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "contains");
    outs[0] = contains(args[0], args[1], parseIgnoreCaseOption(args, 2),
                       ctx.engine->allocator());
}

void builtin_startsWith(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "startsWith");
    outs[0] = startsWith(args[0], args[1], parseIgnoreCaseOption(args, 2),
                         ctx.engine->allocator());
}

void builtin_endsWith(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "endsWith");
    outs[0] = endsWith(args[0], args[1], parseIgnoreCaseOption(args, 2),
                       ctx.engine->allocator());
}

void builtin_strncmp(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "strncmp");
    argcheck::checkNargin(args.size(), 3, 3, "strncmp");
    const keel::usize n = argcheck::roundLength(args[2], 3, "n", "strncmp");
    outs[0] = strncmp(args[0], args[1], n, ctx.engine->allocator());
}

void builtin_strncmpi(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "strncmpi");
    argcheck::checkNargin(args.size(), 3, 3, "strncmpi");
    const keel::usize n = argcheck::roundLength(args[2], 3, "n", "strncmpi");
    outs[0] = strncmpi(args[0], args[1], n, ctx.engine->allocator());
}

void builtin_strfind(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "strfind");
    argcheck::checkNargin(args.size(), 2, 2, "strfind");
    outs[0] = strfind(args[0], args[1], ctx.engine->allocator());
}

void builtin_blanks(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "blanks");
    const keel::usize n = argcheck::arrayDim(args[0], "blanks");
    outs[0] = blanks(n, ctx.engine->allocator());
}

void builtin_deblank(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "deblank");
    outs[0] = deblank(args[0], ctx.engine->allocator());
}

void builtin_mat2str(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "mat2str");
    auto *mr = ctx.engine->allocator();
    keel::i32 prec = 15;
    bool withClass = false;
    // Trailing args (in any order): a numeric precision, and/or the literal
    // 'class' flag which wraps the output with the class name
    // (mat2str(int8([1 2]),'class') -> "int8([1 2])").
    for (keel::usize k = 1; k < args.size(); ++k) {
        const Value &a = args[k];
        if (a.isText()) {
            keel::String s = a.toString();
            s.to_ascii_lower_in_place();
            if (s == "class") withClass = true;
        } else if (!a.isEmpty()) {
            prec = argcheck::expectedInteger(
                argcheck::expectedReal(a, 2, "precision", "mat2str"), 2, "precision", "mat2str");
        }
    }
    Value r = mat2str(args[0], prec, mr);
    if (withClass) {
        keel::String wrapped = keel::format("{}({})", mtypeName(args[0].type()), r.toString());
        r = Value::fromString(wrapped, mr);
    }
    outs[0] = r;
}

void builtin_strjoin(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "strjoin");
    const Value &delim = (args.size() >= 2) ? args[1] : Value::Empty;
    outs[0] = strjoin(args[0], delim, ctx.engine->allocator());
}

void builtin_append(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    outs[0] = append(args, ctx.engine->allocator());
}

void builtin_count(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "count");
    outs[0] = count(args[0], args[1], ctx.engine->allocator());
}

void builtin_erase(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "erase");
    argcheck::checkNargin(args.size(), 2, 2, "erase");
    outs[0] = erase(args[0], args[1], ctx.engine->allocator());
}

void builtin_replace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "replace");
    argcheck::checkNargin(args.size(), 3, 3, "replace");
    outs[0] = replace(args[0], args[1], args[2], ctx.engine->allocator());
}

void builtin_reverse(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "reverse");
    outs[0] = reverse(args[0], ctx.engine->allocator());
}

void builtin_splitlines(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "splitlines");
    outs[0] = splitlines(args[0], ctx.engine->allocator());
}

// Default pad width: the longest element of a cell str, or the length of a
// char/string scalar (so pad(s) with no width is a no-op for a scalar but
// right-pads every cell element to the longest, matching reference engine).
static keel::usize defaultPadWidth(const Value &s)
{
    if (s.isCell()) {
        keel::usize mx = 0;
        const keel::usize nn = s.numel();
        for (keel::usize i = 0; i < nn; ++i)
            mx = keel::max(mx, s.cellAt(i).toString().size());
        return mx;
    }
    if (s.isString()) {
        // A string array defaults to the longest element (s.toString() would
        // collapse the array to its first element).
        keel::usize mx = 0;
        const keel::usize nn = s.numel();
        for (keel::usize i = 0; i < nn; ++i)
            mx = keel::max(mx, s.stringElem(i).size());
        return mx;
    }
    return s.toString().size();
}

void builtin_pad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "pad");
    // The 2nd arg is the width n when numeric; a string there is the side
    // (with the width defaulting to the longest element). pad(s) with no
    // 2nd arg also uses the default width.
    const bool haveN = args.size() >= 2 && !args[1].isEmpty()
                       && !args[1].isText();
    keel::usize n, sideIdx, chIdx;
    if (haveN) {
        n = argcheck::arrayDim(args[1], "pad");
        sideIdx = 2;
        chIdx = 3;
    } else {
        n = defaultPadWidth(args[0]);
        sideIdx = 1;   // a string 2nd arg is the side
        chIdx = 2;
    }
    const Value &side = (args.size() > sideIdx && !args[sideIdx].isEmpty()) ? args[sideIdx] : Value::Empty;
    const Value &ch   = (args.size() > chIdx   && !args[chIdx].isEmpty())   ? args[chIdx]   : Value::Empty;
    outs[0] = pad(args[0], n, side, ch, ctx.engine->allocator());
}

void builtin_strip(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "strip");
    const Value &side = (args.size() >= 2 && !args[1].isEmpty()) ? args[1] : Value::Empty;
    const Value &ch   = (args.size() >= 3 && !args[2].isEmpty()) ? args[2] : Value::Empty;
    outs[0] = strip(args[0], side, ch, ctx.engine->allocator());
}

void builtin_matches(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "matches");
    outs[0] = matches(args[0], args[1], ctx.engine->allocator());
}

void builtin_convertCharsToStrings(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "convertCharsToStrings");
    outs[0] = convertCharsToStrings(args[0], ctx.engine->allocator());
}

void builtin_convertStringsToChars(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "convertStringsToChars");
    outs[0] = convertStringsToChars(args[0], ctx.engine->allocator());
}

void builtin_isstringscalar(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "isstringscalar");
    outs[0] = isstringscalar(args[0], ctx.engine->allocator());
}

void builtin_isstrprop(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "isstrprop");
    argcheck::checkNargin(args.size(), 2, 2, "isstrprop");
    outs[0] = isstrprop(args[0], args[1], ctx.engine->allocator());
}

void builtin_isletter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "isletter");
    outs[0] = isletter(args[0], ctx.engine->allocator());
}

void builtin_isspace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "isspace");
    outs[0] = isspaceFn(args[0], ctx.engine->allocator());
}

#define NUMKIT_STR_BIN_REG(FN)                                                       \
    void builtin_##FN(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,             \
                  CallContext &ctx)                                              \
    {                                                                             \
        argcheck::checkNargin(args.size(), 2, 2, #FN); \
        outs[0] = FN(args[0], args[1], ctx.engine->allocator());                  \
    }

NUMKIT_STR_BIN_REG(extractAfter)
NUMKIT_STR_BIN_REG(extractBefore)

#undef NUMKIT_STR_BIN_REG

bool parseBetweenBoundaries(keel::ArrayRef<Value> args, keel::usize startIdx, const char *fn)
{
    if (args.size() <= startIdx) return false;
    if ((args.size() - startIdx) != 2) {
        argcheck::checkNargin(args.size(), startIdx, startIdx, fn);
    }
    argcheck::expectedChoice(args[startIdx], {"boundaries"},
                             keel::as<keel::i32>(startIdx + 1), "Name", fn);
    const keel::usize b = argcheck::expectedChoice(
        args[startIdx + 1], {"inclusive", "exclusive"},
        keel::as<keel::i32>(startIdx + 2), "Boundaries", fn);
    return b == 0;
}

void builtin_extractBetween(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 5, "extractBetween");
    const bool inc = parseBetweenBoundaries(args, 3, "extractBetween");
    outs[0] = extractBetween(args[0], args[1], args[2], inc, ctx.engine->allocator());
}

#define NUMKIT_STR_TRI_REG(FN)                                                       \
    void builtin_##FN(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,             \
                  CallContext &ctx)                                              \
    {                                                                             \
        argcheck::checkNargin(args.size(), 3, 3, #FN); \
        outs[0] = FN(args[0], args[1], args[2], ctx.engine->allocator());         \
    }

NUMKIT_STR_TRI_REG(insertAfter)
NUMKIT_STR_TRI_REG(insertBefore)

#undef NUMKIT_STR_TRI_REG

void builtin_eraseBetween(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 5, "eraseBetween");
    const bool inc = parseBetweenBoundaries(args, 3, "eraseBetween");
    outs[0] = eraseBetween(args[0], args[1], args[2], inc, ctx.engine->allocator());
}

void builtin_replaceBetween(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 6, "replaceBetween");
    const bool inc = parseBetweenBoundaries(args, 4, "replaceBetween");
    outs[0] = replaceBetween(args[0], args[1], args[2], args[3], inc, ctx.engine->allocator());
}

void builtin_dec2bin(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "dec2bin");
    keel::i32 n = (args.size() >= 2 && !args[1].isEmpty())
              ? argcheck::expectedInteger(
        argcheck::expectedReal(args[1], 2, "n", "dec2bin"), 2, "n", "dec2bin") : 0;
    outs[0] = dec2bin(args[0], n, ctx.engine->allocator());
}

void builtin_dec2hex(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "dec2hex");
    keel::i32 n = (args.size() >= 2 && !args[1].isEmpty())
              ? argcheck::expectedInteger(
        argcheck::expectedReal(args[1], 2, "n", "dec2hex"), 2, "n", "dec2hex") : 0;
    outs[0] = dec2hex(args[0], n, ctx.engine->allocator());
}

void builtin_bin2dec(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "bin2dec");
    outs[0] = bin2dec(args[0], ctx.engine->allocator());
}

void builtin_hex2dec(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "hex2dec");
    outs[0] = hex2dec(args[0], ctx.engine->allocator());
}

void builtin_hex2num(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "hex2num");
    outs[0] = hex2num(args[0], ctx.engine->allocator());
}

void builtin_num2hex(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "num2hex");
    outs[0] = num2hex(args[0], ctx.engine->allocator());
}

void builtin_dec2base(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "dec2base");
    argcheck::checkNargin(args.size(), 2, 3, "dec2base");
    const keel::f64 bv = argcheck::expectedReal(args[1], 2, "base", "dec2base");
    argcheck::expectedInteger(bv, 2, "base", "dec2base");
    argcheck::expectedBetween(bv, 2, 36, 2, "base", "dec2base");
    const keel::i32 base = keel::as<keel::i32>(bv);
    const keel::i32 len  = (args.size() >= 3 && !args[2].isEmpty())
                       ? argcheck::expectedInteger(
        argcheck::expectedReal(args[2], 3, "len", "dec2base"), 3, "len", "dec2base") : 0;
    outs[0] = dec2base(args[0], base, len, ctx.engine->allocator());
}

void builtin_base2dec(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "base2dec");
    argcheck::checkNargin(args.size(), 2, 2, "base2dec");
    const keel::f64 bv = argcheck::expectedReal(args[1], 2, "base", "base2dec");
    argcheck::expectedInteger(bv, 2, "base", "base2dec");
    argcheck::expectedBetween(bv, 2, 36, 2, "base", "base2dec");
    const keel::i32 base = keel::as<keel::i32>(bv);
    outs[0] = base2dec(args[0], base, ctx.engine->allocator());
}

void builtin_rat(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "rat");
    auto *mr = ctx.engine->allocator();
    const Value &x = args[0];
    const keel::f64 user_tol = (args.size() >= 2 && !args[1].isEmpty())
                            ? args[1].toScalar() : -1.0;  // -1 ⇒ defaultRatTol per element

    if (nargout <= 1) {
        // 1-output form: continued-fraction string. the reference engine's vector
        // version returns a multi-line char array; nk only emits
        // the scalar form for now (matrix-of-strings is a separate
        // edge — never hit by realistic call sites).
        outs[0] = rat(x, user_tol > 0 ? user_tol : 0.0, mr);
        return;
    }

    // 2-output form: [N, D] = rat(x[, tol]) — numeric, vectorised.
    const auto &dims = x.dims();
    const keel::usize n = x.numel();
    Value N = dims.is3D()
        ? Value::matrix3d(dims.rows(), dims.cols(), dims.pages(), ValueType::DOUBLE, mr)
        : Value::matrix(dims.rows(), dims.cols(), ValueType::DOUBLE, mr);
    Value D = dims.is3D()
        ? Value::matrix3d(dims.rows(), dims.cols(), dims.pages(), ValueType::DOUBLE, mr)
        : Value::matrix(dims.rows(), dims.cols(), ValueType::DOUBLE, mr);
    keel::f64 *Nd = N.doubleDataMut();
    keel::f64 *Dd = D.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xv = x.viewDouble(scratch);
    for (keel::usize i = 0; i < n; ++i) {
        const keel::f64 v = xv[i];
        if (!keel::is_finite(v)) {
            // reference engine returns NaN/NaN for NaN input, ±Inf/0 for ±Inf? Empirically
            // [n, d] = rat(NaN) → n=NaN, d=NaN; [n, d] = rat(Inf) → n=Inf, d=1.
            if (keel::is_nan(v)) {
                Nd[i] = keel::Limits<keel::f64>::quiet_nan();
                Dd[i] = keel::Limits<keel::f64>::quiet_nan();
            } else {
                Nd[i] = v;  // ±Inf
                Dd[i] = 1.0;
            }
            continue;
        }
        const keel::f64 tol = (user_tol > 0) ? user_tol : defaultRatTol(v);
        const auto exp = ratExpansion(v, tol);
        Nd[i] = keel::as<keel::f64>(exp.p);
        Dd[i] = keel::as<keel::f64>(exp.q);
    }
    outs[0] = keel::move(N);
    outs[1] = keel::move(D);
}

void builtin_rats(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "rats");
    keel::i32 len = (args.size() >= 2 && !args[1].isEmpty())
                  ? argcheck::expectedInteger(
        argcheck::expectedReal(args[1], 2, "len", "rats"), 2, "len", "rats") : 13;
    outs[0] = rats(args[0], len, ctx.engine->allocator());
}

// strtok(s, delim?) — split at first delim char. Returns [token, rem].
// Default delim is ASCII whitespace.
void builtin_strtok(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "strtok");
    const keel::String delim = (args.size() >= 2)
                                   ? args[1].toString()
                                   : keel::String::from(" \t\r\n\f\v");
    auto [tok, rem] = numkit::builtin::strtok(args[0], delim,
                                              ctx.engine->allocator());
    outs[0] = keel::move(tok);
    if (nargout > 1) outs[1] = keel::move(rem);
}

// ── Pack 36 adapters ─────────────────────────────────────────────────
void builtin_newline(keel::ArrayRef<Value> /*args*/, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    outs[0] = newlineFn(ctx.engine->allocator());
}

void builtin_strings(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    auto *mr = ctx.engine->allocator();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto d = parseDimsArgsND(args, "strings", scratch.allocator());
    outs[0] = stringsND(keel::ArrayRef<keel::usize>(d.data(), d.size()), mr);
}

void builtin_compose(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "compose");
    outs[0] = compose(args[0], args[1], ctx.engine->allocator());
}

void builtin_strjust(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "strjust");
    keel::String side = keel::String::from("right");
    if (args.size() >= 2) {
        if (!args[1].isText())
            throw Error("strjust: side must be a char or string",
                         0, 0, "strjust", "", "numkit:strjust:badSide");
        side = args[1].toString();
    }
    outs[0] = strjust(args[0], side, ctx.engine->allocator());
}

void builtin_extract(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "extract");
    argcheck::checkNargin(args.size(), 2, 2, "extract");
    outs[0] = extract(args[0], args[1], ctx.engine->allocator());
}

void builtin_split(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "split");
    auto *mr = ctx.engine->allocator();
    if (args.size() == 1) {
        // Default delimiter is whitespace per reference engine; we use ' '.
        Value sp = Value::fromString(" ", mr);
        outs[0] = split(args[0], sp, mr);
        return;
    }
    outs[0] = split(args[0], args[1], mr);
}

void builtin_join(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
              CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "join");
    const Value &delim = (args.size() >= 2) ? args[1] : Value::Empty;
    outs[0] = join(args[0], delim, ctx.engine->allocator());
}

} // namespace detail

} // namespace numkit::builtin
