// src/bundle/src/register/builtin/builtin_strfun.cpp

#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/builtin/strfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>


namespace numkit::builtin::detail {

void builtin_append(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_base2dec(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_bin2dec(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_blanks(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_char(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_compose(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_contains(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_convertCharsToStrings(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_convertStringsToChars(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_count(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_deblank(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_dec2base(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_dec2bin(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_dec2hex(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_endsWith(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_erase(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_eraseBetween(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_extract(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_extractAfter(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_extractBefore(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_extractBetween(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_hex2dec(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_hex2num(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_insertAfter(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_insertBefore(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_int2str(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isletter(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isspace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isstringscalar(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_isstrprop(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_join(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_lower(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_mat2str(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_matches(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_newline(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_num2hex(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_num2str(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_pad(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rat(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_rats(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_regexp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_regexpi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_regexprep(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_regexptranslate(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_replace(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_replaceBetween(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_reverse(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_split(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_splitlines(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_startsWith(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_str2double(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_str2num(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strcat(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strcmp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strcmpi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strfind(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_string(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strings(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strip(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strjoin(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strjust(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strlength(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strncmp(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strncmpi(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strrep(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strsplit(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strtok(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_strtrim(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_upper(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);
void builtin_validatestring(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext&);

} // namespace numkit::builtin::detail

namespace numkit::builtin::detail {

namespace {

void builtin_convertContainedStringsToChars(keel::ArrayRef<Value> args, keel::usize,
                                        keel::MutArrayRef<Value> outs, CallContext &ctx) {
    argcheck::checkNargin(args.size(), 1, 1, "convertContainedStringsToChars");
    outs[0] = numkit::builtin::convertContainedStringsToChars(args[0], ctx.engine->allocator());
}

void builtin_strmatch(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                  CallContext &ctx) {
    argcheck::checkNargin(args.size(), 2, 3, "strmatch");
    auto *mr = ctx.engine->allocator();
    keel::String pat = args[0].toString();
    bool exact = (args.size() >= 3 && args[2].isText() && args[2].toString() == "exact");
    keel::Array<keel::f64> hits(mr);
    const Value &arr = args[1];
    if (arr.isCell() || arr.isString()) {
        for (keel::usize i = 0; i < arr.numel(); ++i) {
            keel::String s = arr.isCell() ? arr.cellAt(i).toString() : arr.stringElem(i);
            bool m = exact ? (s == pat) : s.as_ref().starts_with(pat);
            if (m) hits.push_back(keel::as<keel::f64>(i + 1));
        }
    } else if (arr.isChar()) {
        keel::usize R = arr.dims().rows(), C = arr.dims().cols();
        for (keel::usize r = 0; r < R; ++r) {
            keel::String s(mr);
            s.reserve(C);
            for (keel::usize c = 0; c < C; ++c)
                s.push_back(keel::as<char>(arr.charData()[c * R + r]));
            while (exact && !s.empty() && s.back() == ' ') s.pop_back();
            bool m = exact ? (s == pat) : s.as_ref().starts_with(pat);
            if (m) hits.push_back(keel::as<keel::f64>(r + 1));
        }
    }
    if (hits.empty()) {
        outs[0] = Value::matrix(0, 0, ValueType::DOUBLE, mr);
    } else {
        auto out = Value::matrix(hits.size(), 1, ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < hits.size(); ++i) out.doubleDataMut()[i] = hits[i];
        outs[0] = keel::move(out);
    }
}

void builtin_strvcat(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    keel::Array<Value> nonEmpty(ctx.engine->allocator());
    for (const auto &a : args) {
        if (!a.isEmpty())
            nonEmpty.push_back(a);
    }
    if (nonEmpty.empty()) {
        outs[0] = Value::matrix(0, 0, ValueType::CHAR, ctx.engine->allocator());
        return;
    }
    builtin_char(keel::ArrayRef<Value>(nonEmpty.data(), nonEmpty.size()), nargout, outs, ctx);
}

void builtin_findstr(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                 CallContext &ctx) {
    argcheck::checkNargin(args.size(), 2, 2, "findstr");
    if (args[0].numel() < args[1].numel()) {
        Value swapped[2] = {args[1], args[0]};
        builtin_strfind(keel::ArrayRef<Value>(swapped, 2), nargout, outs, ctx);
    } else {
        builtin_strfind(args, nargout, outs, ctx);
    }
}

} // namespace

void register_strfun(Engine &engine) {
    engine.registerFunction("convertContainedStringsToChars", &builtin_convertContainedStringsToChars);
    engine.registerFunction("num2str",    &::numkit::builtin::detail::builtin_num2str);
    engine.registerFunction("int2str",    &::numkit::builtin::detail::builtin_int2str);
    engine.registerFunction("validatestring", &::numkit::builtin::detail::builtin_validatestring);
    engine.registerFunction("str2num",    &::numkit::builtin::detail::builtin_str2num);
    engine.registerFunction("str2double", &::numkit::builtin::detail::builtin_str2double);
    engine.registerFunction("string",     &::numkit::builtin::detail::builtin_string);
    engine.registerFunction("char",       &::numkit::builtin::detail::builtin_char);
    engine.registerFunction("strcmp",     &::numkit::builtin::detail::builtin_strcmp);
    engine.registerFunction("strcmpi",    &::numkit::builtin::detail::builtin_strcmpi);
    engine.registerFunction("strmatch",   &builtin_strmatch);
    engine.registerFunction("upper",      &::numkit::builtin::detail::builtin_upper);
    engine.registerFunction("lower",      &::numkit::builtin::detail::builtin_lower);
    engine.registerFunction("strtrim",    &::numkit::builtin::detail::builtin_strtrim);
    engine.registerFunction("strsplit",   &::numkit::builtin::detail::builtin_strsplit);
    engine.registerFunction("strcat",     &::numkit::builtin::detail::builtin_strcat);
    engine.registerFunction("strlength",  &::numkit::builtin::detail::builtin_strlength);
    engine.registerFunction("strrep",     &::numkit::builtin::detail::builtin_strrep);
    engine.registerFunction("contains",   &::numkit::builtin::detail::builtin_contains);
    engine.registerFunction("startsWith", &::numkit::builtin::detail::builtin_startsWith);
    engine.registerFunction("endsWith",   &::numkit::builtin::detail::builtin_endsWith);
    engine.registerFunction("extractafter",   &::numkit::builtin::detail::builtin_extractAfter);
    engine.registerFunction("extractbefore",  &::numkit::builtin::detail::builtin_extractBefore);
    engine.registerFunction("extractbetween", &::numkit::builtin::detail::builtin_extractBetween);
    engine.registerFunction("erasebetween",   &::numkit::builtin::detail::builtin_eraseBetween);
    engine.registerFunction("insertafter",    &::numkit::builtin::detail::builtin_insertAfter);
    engine.registerFunction("insertbefore",   &::numkit::builtin::detail::builtin_insertBefore);
    engine.registerFunction("replacebetween", &::numkit::builtin::detail::builtin_replaceBetween);
    engine.registerFunction("strncmp",    &::numkit::builtin::detail::builtin_strncmp);
    engine.registerFunction("strncmpi",   &::numkit::builtin::detail::builtin_strncmpi);
    engine.registerFunction("strfind",    &::numkit::builtin::detail::builtin_strfind);
    engine.registerFunction("blanks",     &::numkit::builtin::detail::builtin_blanks);
    engine.registerFunction("newline",    &::numkit::builtin::detail::builtin_newline);
    engine.registerFunction("strings",    &::numkit::builtin::detail::builtin_strings);
    engine.registerFunction("compose",    &::numkit::builtin::detail::builtin_compose);
    engine.registerFunction("strjust",    &::numkit::builtin::detail::builtin_strjust);
    engine.registerFunction("extract",    &::numkit::builtin::detail::builtin_extract);
    engine.registerFunction("split",      &::numkit::builtin::detail::builtin_split);
    engine.registerFunction("join",       &::numkit::builtin::detail::builtin_join);
    engine.registerFunction("deblank",    &::numkit::builtin::detail::builtin_deblank);
    engine.registerFunction("mat2str",    &::numkit::builtin::detail::builtin_mat2str);
    engine.registerFunction("strjoin",    &::numkit::builtin::detail::builtin_strjoin);
    engine.registerFunction("strtok",     &::numkit::builtin::detail::builtin_strtok);
    engine.registerFunction("append",     &::numkit::builtin::detail::builtin_append);
    engine.registerFunction("count",      &::numkit::builtin::detail::builtin_count);
    engine.registerFunction("erase",      &::numkit::builtin::detail::builtin_erase);
    engine.registerFunction("replace",    &::numkit::builtin::detail::builtin_replace);
    engine.registerFunction("reverse",    &::numkit::builtin::detail::builtin_reverse);
    engine.registerFunction("splitlines", &::numkit::builtin::detail::builtin_splitlines);
    engine.registerFunction("pad",        &::numkit::builtin::detail::builtin_pad);
    engine.registerFunction("strip",      &::numkit::builtin::detail::builtin_strip);
    engine.registerFunction("matches",    &::numkit::builtin::detail::builtin_matches);
    engine.registerFunction("convertCharsToStrings",
                                          &::numkit::builtin::detail::builtin_convertCharsToStrings);
    engine.registerFunction("convertStringsToChars",
                                          &::numkit::builtin::detail::builtin_convertStringsToChars);
    engine.registerFunction("isstringscalar",
                                          &::numkit::builtin::detail::builtin_isstringscalar);
    engine.registerFunction("isStringScalar",
                                          &::numkit::builtin::detail::builtin_isstringscalar);
    engine.registerFunction("isstrprop",  &::numkit::builtin::detail::builtin_isstrprop);
    engine.registerFunction("isletter",   &::numkit::builtin::detail::builtin_isletter);
    engine.registerFunction("isspace",    &::numkit::builtin::detail::builtin_isspace);
    engine.registerFunction("extractAfter",   &::numkit::builtin::detail::builtin_extractAfter);
    engine.registerFunction("extractBefore",  &::numkit::builtin::detail::builtin_extractBefore);
    engine.registerFunction("extractBetween", &::numkit::builtin::detail::builtin_extractBetween);
    engine.registerFunction("insertAfter",    &::numkit::builtin::detail::builtin_insertAfter);
    engine.registerFunction("insertBefore",   &::numkit::builtin::detail::builtin_insertBefore);
    engine.registerFunction("eraseBetween",   &::numkit::builtin::detail::builtin_eraseBetween);
    engine.registerFunction("replaceBetween", &::numkit::builtin::detail::builtin_replaceBetween);
    engine.registerFunction("dec2bin",    &::numkit::builtin::detail::builtin_dec2bin);
    engine.registerFunction("dec2hex",    &::numkit::builtin::detail::builtin_dec2hex);
    engine.registerFunction("dec2base",   &::numkit::builtin::detail::builtin_dec2base);
    engine.registerFunction("base2dec",   &::numkit::builtin::detail::builtin_base2dec);
    engine.registerFunction("bin2dec",    &::numkit::builtin::detail::builtin_bin2dec);
    engine.registerFunction("hex2dec",    &::numkit::builtin::detail::builtin_hex2dec);
    engine.registerFunction("hex2num",    &::numkit::builtin::detail::builtin_hex2num);
    engine.registerFunction("num2hex",    &::numkit::builtin::detail::builtin_num2hex);
    engine.registerFunction("rat",        &::numkit::builtin::detail::builtin_rat);
    engine.registerFunction("rats",       &::numkit::builtin::detail::builtin_rats);
    engine.registerFunction("regexp",     &::numkit::builtin::detail::builtin_regexp);
    engine.registerFunction("regexpi",    &::numkit::builtin::detail::builtin_regexpi);
    engine.registerFunction("regexprep",  &::numkit::builtin::detail::builtin_regexprep);
    engine.registerFunction("regexptranslate", &::numkit::builtin::detail::builtin_regexptranslate);
    engine.registerFunction("setstr",     &::numkit::builtin::detail::builtin_char);
    engine.registerFunction("strvcat",    &builtin_strvcat);
    engine.registerFunction("findstr",    &builtin_findstr);
}

} // namespace numkit::builtin::detail
