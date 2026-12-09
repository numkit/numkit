// src/builtin/register/strfun_builtins.cpp
//
// Pure declarative BuiltinEntry registration table for numkit::builtin strfun.

#include "lang/lang_internal.hpp"
#include <keel/arena.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/text_format.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/sys/bind.hpp>

namespace numkit::lang {

namespace {

void rt_sscanf(const Value &str,
               const Value &fmt,
               keel::ArrayRef<Value> opts,
               keel::MutArrayRef<Value> outs,
               keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<Value> fullArgs(scratch.allocator());
    fullArgs.reserve(2u + opts.size());
    fullArgs.push_back(str);
    fullArgs.push_back(fmt);
    for (const auto &v : opts)
        fullArgs.push_back(v);
    numkit::sscanf(fullArgs.as_ref(), outs, mr);
}

static constexpr BuiltinEntry kStrfunBuiltins[] = {
    sys::entry<"sprintf", &numkit::sprintfCall, 1u>(),
    sys::entry<"sscanf", &rt_sscanf, 2u, 4u>(),
    sys::entry<"convertContainedStringsToChars", &lang::convertContainedStringsToChars>(),
    sys::entryN<"num2str", 1u, 2u, &lang::num2str>(),
    sys::entry<"int2str", &lang::int2str>(),
    sys::entryOpts<"validatestring", 2u, 2u, &lang::validatestring>(),
    sys::entry<"str2double", &lang::str2double>(),
    sys::entryOpts<"string", 0u, 0u, &::numkit::string>(),
    sys::entryOpts<"char", 1u, 1u, &::numkit::charArray>(),
    sys::entry<"strcmp", &lang::strcmp>(),
    sys::entry<"strcmpi", &lang::strcmpi>(),
    sys::entry<"strmatch", &lang::strmatch, 2u>(),
    sys::entry<"upper", &lang::upper>(),
    sys::entry<"lower", &lang::lower>(),
    sys::entry<"strtrim", &lang::strtrim>(),
    sys::entryMultiOpts<"strsplit", 1u, 1u, 2u, &lang::strsplit>(),
    sys::entryOpts<"strcat", 0u, 0u, &lang::strcat>(),
    sys::entry<"strlength", &lang::strlength>(),
    sys::entry<"strrep", &lang::strrep>(),
    sys::entryOpts<"contains", 2u, 2u, &lang::contains>(),
    sys::entryOpts<"startsWith", 2u, 2u, &lang::startsWith>(),
    sys::entryOpts<"endsWith", 2u, 2u, &lang::endsWith>(),
    sys::entry<"extractafter", &lang::extractAfter>(),
    sys::entry<"extractbefore", &lang::extractBefore>(),
    sys::entryOpts<"extractbetween", 3u, 3u, &lang::extractBetween>(),
    sys::entryOpts<"erasebetween", 3u, 3u, &lang::eraseBetween>(),
    sys::entry<"insertafter", &lang::insertAfter>(),
    sys::entry<"insertbefore", &lang::insertBefore>(),
    sys::entryOpts<"replacebetween", 4u, 4u, &lang::replaceBetween>(),
    sys::entryN<"strncmp", 3u, 3u, &lang::strncmp>(),
    sys::entryN<"strncmpi", 3u, 3u, &lang::strncmpi>(),
    sys::entry<"strfind", &lang::strfind>(),
    sys::entryN<"blanks", 1u, 1u, &lang::blanks>(),
    sys::entry<"newline", &lang::newlineFn>(),
    sys::entryOpts<"strings", 0u, 0u, &lang::strings>(),
    sys::entryOpts<"compose", 2u, 2u, &lang::compose>(),
    sys::entryN<"strjust", 1u, 2u, &lang::strjust>(),
    sys::entry<"extract", &lang::extract>(),
    sys::entryN<"split", 1u, 3u, &lang::split>(),
    sys::entryN<"join", 1u, 3u, &lang::join>(),
    sys::entry<"deblank", &lang::deblank>(),
    sys::entryN<"mat2str", 1u, 3u, &lang::mat2str>(),
    sys::entryN<"strjoin", 1u, 2u, &lang::strjoin>(),
    sys::entryMulti<"strtok", 1u, 2u, 2u, &lang::strtok>(),
    sys::entryOpts<"append", 0u, 0u, &lang::append>(),
    sys::entryOpts<"count", 2u, 2u, &lang::count>(),
    sys::entry<"erase", &lang::erase>(),
    sys::entry<"replace", &lang::replace>(),
    sys::entry<"reverse", &lang::reverse>(),
    sys::entry<"splitlines", &lang::splitlines>(),
    sys::entryN<"pad", 1u, 4u, &lang::pad>(),
    sys::entryN<"strip", 1u, 3u, &lang::strip>(),
    sys::entryOpts<"matches", 2u, 2u, &lang::matches>(),
    sys::entryOpts<"convertCharsToStrings", 1u, 1u, &lang::convertCharsToStrings>(),
    sys::entryOpts<"convertStringsToChars", 1u, 1u, &lang::convertStringsToChars>(),
    sys::entry<"isstringscalar", &lang::isstringscalar>(),
    sys::entry<"isStringScalar", &lang::isstringscalar>(),
    sys::entryN<"isstrprop", 2u, 2u, &lang::isstrprop>(),
    sys::entry<"isletter", &lang::isletter>(),
    sys::entry<"isspace", &lang::isspaceFn>(),
    sys::entry<"extractAfter", &lang::extractAfter>(),
    sys::entry<"extractBefore", &lang::extractBefore>(),
    sys::entryOpts<"extractBetween", 3u, 3u, &lang::extractBetween>(),
    sys::entry<"insertAfter", &lang::insertAfter>(),
    sys::entry<"insertBefore", &lang::insertBefore>(),
    sys::entryOpts<"eraseBetween", 3u, 3u, &lang::eraseBetween>(),
    sys::entryOpts<"replaceBetween", 4u, 4u, &lang::replaceBetween>(),
    sys::entryN<"dec2bin", 1u, 2u, &lang::dec2bin>(),
    sys::entryN<"dec2hex", 1u, 2u, &lang::dec2hex>(),
    sys::entryN<"dec2base", 2u, 3u, &lang::dec2base>(),
    sys::entryN<"base2dec", 2u, 2u, &lang::base2dec>(),
    sys::entry<"bin2dec", &lang::bin2dec>(),
    sys::entry<"hex2dec", &lang::hex2dec>(),
    sys::entry<"hex2num", &lang::hex2num>(),
    sys::entry<"num2hex", &lang::num2hex>(),
    sys::entryMulti<"rat", 1u, 2u, 2u, &lang::rat>(),
    sys::entryN<"rats", 1u, 2u, &lang::rats>(),
    sys::entryMultiOpts<"regexp", 2u, 2u, 7u, &lang::regexp>(),
    sys::entryMultiOpts<"regexpi", 2u, 2u, 7u, &lang::regexpi>(),
    sys::entryOpts<"regexprep", 3u, 3u, &lang::regexprep>(),
    sys::entryN<"regexptranslate", 2u, 3u, &lang::regexptranslate>(),
    sys::entryOpts<"setstr", 1u, 1u, &::numkit::charArray>(),
    sys::entryOpts<"strvcat", 0u, 0u, &::numkit::strvcat>(),
    sys::entry<"findstr", &lang::findstr>(),
};

} // namespace

void registerStrfunBuiltins(Engine &engine)
{
    engine.registerFunctions(kStrfunBuiltins);
}

} // namespace numkit::lang
