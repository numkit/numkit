// src/builtin/register/strfun_builtins.cpp
//
// Pure declarative BuiltinEntry registration table for numkit::builtin strfun.

#include <numkit/builtin/strfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/sys/bind.hpp>

namespace numkit::builtin::detail {

namespace {

static constexpr BuiltinEntry kStrfunBuiltins[] = {
    sys::entry<"convertContainedStringsToChars", &builtin::convertContainedStringsToChars>(),
    sys::entryN<"num2str", 1u, 2u, &builtin::num2str>(),
    sys::entry<"int2str", &builtin::int2str>(),
    sys::entryOpts<"validatestring", 2u, 2u, &builtin::validatestring>(),
    sys::entry<"str2double", &builtin::str2double>(),
    sys::entryOpts<"string", 0u, 0u, &builtin::string>(),
    sys::entryOpts<"char", 1u, 1u, &builtin::charArray>(),
    sys::entry<"strcmp", &builtin::strcmp>(),
    sys::entry<"strcmpi", &builtin::strcmpi>(),
    sys::entry<"strmatch", &builtin::strmatch, 2u>(),
    sys::entry<"upper", &builtin::upper>(),
    sys::entry<"lower", &builtin::lower>(),
    sys::entry<"strtrim", &builtin::strtrim>(),
    sys::entryMultiOpts<"strsplit", 1u, 1u, 2u, &builtin::strsplit>(),
    sys::entryOpts<"strcat", 0u, 0u, &builtin::strcat>(),
    sys::entry<"strlength", &builtin::strlength>(),
    sys::entry<"strrep", &builtin::strrep>(),
    sys::entryOpts<"contains", 2u, 2u, &builtin::contains>(),
    sys::entryOpts<"startsWith", 2u, 2u, &builtin::startsWith>(),
    sys::entryOpts<"endsWith", 2u, 2u, &builtin::endsWith>(),
    sys::entry<"extractafter", &builtin::extractAfter>(),
    sys::entry<"extractbefore", &builtin::extractBefore>(),
    sys::entryOpts<"extractbetween", 3u, 3u, &builtin::extractBetween>(),
    sys::entryOpts<"erasebetween", 3u, 3u, &builtin::eraseBetween>(),
    sys::entry<"insertafter", &builtin::insertAfter>(),
    sys::entry<"insertbefore", &builtin::insertBefore>(),
    sys::entryOpts<"replacebetween", 4u, 4u, &builtin::replaceBetween>(),
    sys::entryN<"strncmp", 3u, 3u, &builtin::strncmp>(),
    sys::entryN<"strncmpi", 3u, 3u, &builtin::strncmpi>(),
    sys::entry<"strfind", &builtin::strfind>(),
    sys::entryN<"blanks", 1u, 1u, &builtin::blanks>(),
    sys::entry<"newline", &builtin::newlineFn>(),
    sys::entryOpts<"strings", 0u, 0u, &builtin::strings>(),
    sys::entryOpts<"compose", 2u, 2u, &builtin::compose>(),
    sys::entryN<"strjust", 1u, 2u, &builtin::strjust>(),
    sys::entry<"extract", &builtin::extract>(),
    sys::entryN<"split", 1u, 3u, &builtin::split>(),
    sys::entryN<"join", 1u, 3u, &builtin::join>(),
    sys::entry<"deblank", &builtin::deblank>(),
    sys::entryN<"mat2str", 1u, 3u, &builtin::mat2str>(),
    sys::entryN<"strjoin", 1u, 2u, &builtin::strjoin>(),
    sys::entryMulti<"strtok", 1u, 2u, 2u, &builtin::strtok>(),
    sys::entryOpts<"append", 0u, 0u, &builtin::append>(),
    sys::entryOpts<"count", 2u, 2u, &builtin::count>(),
    sys::entry<"erase", &builtin::erase>(),
    sys::entry<"replace", &builtin::replace>(),
    sys::entry<"reverse", &builtin::reverse>(),
    sys::entry<"splitlines", &builtin::splitlines>(),
    sys::entryN<"pad", 1u, 4u, &builtin::pad>(),
    sys::entryN<"strip", 1u, 3u, &builtin::strip>(),
    sys::entryOpts<"matches", 2u, 2u, &builtin::matches>(),
    sys::entryOpts<"convertCharsToStrings", 1u, 1u, &builtin::convertCharsToStrings>(),
    sys::entryOpts<"convertStringsToChars", 1u, 1u, &builtin::convertStringsToChars>(),
    sys::entry<"isstringscalar", &builtin::isstringscalar>(),
    sys::entry<"isStringScalar", &builtin::isstringscalar>(),
    sys::entryN<"isstrprop", 2u, 2u, &builtin::isstrprop>(),
    sys::entry<"isletter", &builtin::isletter>(),
    sys::entry<"isspace", &builtin::isspaceFn>(),
    sys::entry<"extractAfter", &builtin::extractAfter>(),
    sys::entry<"extractBefore", &builtin::extractBefore>(),
    sys::entryOpts<"extractBetween", 3u, 3u, &builtin::extractBetween>(),
    sys::entry<"insertAfter", &builtin::insertAfter>(),
    sys::entry<"insertBefore", &builtin::insertBefore>(),
    sys::entryOpts<"eraseBetween", 3u, 3u, &builtin::eraseBetween>(),
    sys::entryOpts<"replaceBetween", 4u, 4u, &builtin::replaceBetween>(),
    sys::entryN<"dec2bin", 1u, 2u, &builtin::dec2bin>(),
    sys::entryN<"dec2hex", 1u, 2u, &builtin::dec2hex>(),
    sys::entryN<"dec2base", 2u, 3u, &builtin::dec2base>(),
    sys::entryN<"base2dec", 2u, 2u, &builtin::base2dec>(),
    sys::entry<"bin2dec", &builtin::bin2dec>(),
    sys::entry<"hex2dec", &builtin::hex2dec>(),
    sys::entry<"hex2num", &builtin::hex2num>(),
    sys::entry<"num2hex", &builtin::num2hex>(),
    sys::entryMulti<"rat", 1u, 2u, 2u, &builtin::rat>(),
    sys::entryN<"rats", 1u, 2u, &builtin::rats>(),
    sys::entryMultiOpts<"regexp", 2u, 2u, 7u, &builtin::regexp>(),
    sys::entryMultiOpts<"regexpi", 2u, 2u, 7u, &builtin::regexpi>(),
    sys::entryOpts<"regexprep", 3u, 3u, &builtin::regexprep>(),
    sys::entryN<"regexptranslate", 2u, 3u, &builtin::regexptranslate>(),
    sys::entryOpts<"setstr", 1u, 1u, &builtin::charArray>(),
    sys::entryOpts<"strvcat", 0u, 0u, &builtin::strvcat>(),
    sys::entry<"findstr", &builtin::findstr>(),
};

} // namespace

void register_strfun(Engine &engine)
{
    engine.registerFunctions(kStrfunBuiltins);
}

} // namespace numkit::builtin::detail
