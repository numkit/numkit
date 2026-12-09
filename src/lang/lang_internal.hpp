// Internal shared declarations for src/lang/*.cpp translation units.
#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

namespace numkit {
class Engine;
struct CallContext;
}

namespace numkit::lang {

// ── Per-cluster installers implemented across src/lang/*.cpp ───────────────
void registerEvalFamily(Engine &engine);              // eval.cpp
void registerWorkspaceRuntime(Engine &engine);        // workspace.cpp
void registerFunctionHandles(Engine &engine);         // function_handles.cpp
void registerContainersRuntime(Engine &engine);       // dictionary_map.cpp / table_*.cpp
void registerCellsRuntime(Engine &engine);            // cell.cpp
void registerStructuresRuntime(Engine &engine);       // struct.cpp
void registerReflectionRuntime(Engine &engine);       // reflection.cpp
void registerDiagnosticsRuntime(Engine &engine);      // diagnostics.cpp
void registerEnvAndProcessRuntime(Engine &engine);    // env_process.cpp
void registerStrfunBuiltins(Engine &engine);          // strfun_builtins.cpp
void registerTimefunBuiltins(Engine &engine);         // timefun_builtins.cpp
void registerSplitapplyCallbackBuiltin(Engine &engine); // vm/splitapply_callback.cpp

// ── Regex helpers shared by regex.cpp and workspace.cpp ────────────────────
void regexValidate(keel::StringRef pat, bool ignoreCase = false);
bool regexSearch(keel::StringRef text, keel::StringRef pat, bool ignoreCase = false);

// ── Strfun internal C++ overloads ──────────────────────────────────────────
[[nodiscard]] Value num2str(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value num2str(const Value &x, keel::i32 N, keel::Allocator *mr = nullptr);
[[nodiscard]] Value num2str(const Value &x, keel::StringRef fmt, keel::Allocator *mr = nullptr);
[[nodiscard]] Value num2str(const Value &x, const Value &spec, keel::Allocator *mr = nullptr);
[[nodiscard]] Value int2str(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value mat2str(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value mat2str(const Value &x, keel::i32 precision, keel::Allocator *mr = nullptr);
[[nodiscard]] Value mat2str(const Value &x, const Value &opt1, const Value &opt2, keel::Allocator *mr = nullptr);
[[nodiscard]] Value str2num(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value str2double(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value blanks(keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value blanks(const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value newline(keel::Allocator *mr = nullptr);
[[nodiscard]] Value newlineFn(keel::Allocator *mr = nullptr);

[[nodiscard]] Value strcmp(const Value &s1, const Value &s2, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strncmp(const Value &s1, const Value &s2, keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strncmp(const Value &s1, const Value &s2, const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strcmpi(const Value &s1, const Value &s2, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strncmpi(const Value &s1, const Value &s2, keel::usize n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strncmpi(const Value &s1, const Value &s2, const Value &n, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strmatch(const Value &pat, const Value &arr, const Value &mode = Value(), keel::Allocator *mr = nullptr);
[[nodiscard]] Value matches(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);
[[nodiscard]] Value matches(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

[[nodiscard]] Value upper(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value lower(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strtrim(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value deblank(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strip(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strip(const Value &s, const Value &side, const Value &ch, keel::Allocator *mr = nullptr);

[[nodiscard]] Value strcat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strjoin(const Value &c, keel::StringRef delim = " ", keel::Allocator *mr = nullptr);
[[nodiscard]] Value strjoin(const Value &arr, const Value &delim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value join(const Value &arr, const Value &delim = Value::Empty, keel::Allocator *mr = nullptr);
[[nodiscard]] Value join(const Value &arr, const Value &delim, const Value &dim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value append(keel::ArrayRef<Value> parts, keel::Allocator *mr = nullptr);

[[nodiscard]] Value strsplit(const Value &s, keel::StringRef delim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strsplit(const Value &s, const Value &delim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strsplit(const Value &s, keel::Allocator *mr = nullptr);
void strsplit(const Value &s, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value split(const Value &s, const Value &delim = Value::Empty, keel::Allocator *mr = nullptr);
[[nodiscard]] Value split(const Value &s, const Value &delim, const Value &dim, keel::Allocator *mr = nullptr);
[[nodiscard]] Value splitlines(const Value &s, keel::Allocator *mr = nullptr);

[[nodiscard]] Value strfind(const Value &text, const Value &pattern, keel::Allocator *mr = nullptr);
[[nodiscard]] Value findstr(const Value &s1, const Value &s2, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strrep(const Value &orig, const Value &oldStr, const Value &newStr, keel::Allocator *mr = nullptr);
[[nodiscard]] Value contains(const Value &str, const Value &pat, bool ignoreCase = false, keel::Allocator *mr = nullptr);
[[nodiscard]] Value contains(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value startsWith(const Value &str, const Value &pat, bool ignoreCase = false, keel::Allocator *mr = nullptr);
[[nodiscard]] Value startsWith(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value endsWith(const Value &str, const Value &pat, bool ignoreCase = false, keel::Allocator *mr = nullptr);
[[nodiscard]] Value endsWith(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strlength(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value count(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);
[[nodiscard]] Value count(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value reverse(const Value &str, keel::Allocator *mr = nullptr);
[[nodiscard]] Value erase(const Value &s, const Value &pat, keel::Allocator *mr = nullptr);
[[nodiscard]] Value replace(const Value &s, const Value &oldPat, const Value &newPat, keel::Allocator *mr = nullptr);
[[nodiscard]] Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, keel::Allocator *mr = nullptr);
[[nodiscard]] Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, bool inclusive, keel::Allocator *mr = nullptr);
[[nodiscard]] Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value extractAfter(const Value &s, const Value &p, keel::Allocator *mr = nullptr);
[[nodiscard]] Value extractBefore(const Value &s, const Value &p, keel::Allocator *mr = nullptr);
[[nodiscard]] Value extractBetween(const Value &s, const Value &start, const Value &end, keel::Allocator *mr = nullptr);
[[nodiscard]] Value extractBetween(const Value &s, const Value &start, const Value &end, bool inclusive, keel::Allocator *mr = nullptr);
[[nodiscard]] Value extractBetween(const Value &s, const Value &start, const Value &end, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value insertAfter(const Value &s, const Value &p, const Value &newText, keel::Allocator *mr = nullptr);
[[nodiscard]] Value insertBefore(const Value &s, const Value &p, const Value &newText, keel::Allocator *mr = nullptr);
[[nodiscard]] Value eraseBetween(const Value &s, const Value &start, const Value &end, keel::Allocator *mr = nullptr);
[[nodiscard]] Value eraseBetween(const Value &s, const Value &start, const Value &end, bool inclusive, keel::Allocator *mr = nullptr);
[[nodiscard]] Value eraseBetween(const Value &s, const Value &start, const Value &end, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value extract(const Value &s, const Value &pat, keel::Allocator *mr = nullptr);
[[nodiscard]] Value pad(const Value &s, keel::usize n, const Value &side = Value(), const Value &padChar = Value(), keel::Allocator *mr = nullptr);
[[nodiscard]] Value pad(const Value &s, const Value &opt1, const Value &opt2, const Value &opt3, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strjust(const Value &M, keel::StringRef side = "left", keel::Allocator *mr = nullptr);
[[nodiscard]] Value strjust(const Value &M, const Value &side, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isletter(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isspace(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isspaceFn(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isstrprop(const Value &s, keel::StringRef category, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isstrprop(const Value &s, const Value &category, keel::Allocator *mr = nullptr);
[[nodiscard]] Value isstringscalar(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value validatestring(const Value &str, const Value &validStrings, keel::Allocator *mr = nullptr);
[[nodiscard]] Value validatestring(const Value &str, const Value &validStrings, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value convertCharsToStrings(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value convertCharsToStrings(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value convertStringsToChars(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value convertStringsToChars(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value convertContainedStringsToChars(const Value &v, keel::Allocator *mr = nullptr);
[[nodiscard]] Value stringsND(keel::ArrayRef<keel::usize> dims, keel::Allocator *mr = nullptr);
[[nodiscard]] Value strings(keel::ArrayRef<Value> dimsArgs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value dec2bin(const Value &d, keel::i32 minDigits = 0, keel::Allocator *mr = nullptr);
[[nodiscard]] Value dec2bin(const Value &d, const Value &minDigits, keel::Allocator *mr = nullptr);
[[nodiscard]] Value dec2hex(const Value &d, keel::i32 minDigits = 0, keel::Allocator *mr = nullptr);
[[nodiscard]] Value dec2hex(const Value &d, const Value &minDigits, keel::Allocator *mr = nullptr);
[[nodiscard]] Value dec2base(const Value &d, keel::i32 base, keel::i32 minDigits = 0, keel::Allocator *mr = nullptr);
[[nodiscard]] Value dec2base(const Value &d, const Value &base, const Value &minDigits, keel::Allocator *mr = nullptr);
[[nodiscard]] Value base2dec(const Value &s, keel::i32 base, keel::Allocator *mr = nullptr);
[[nodiscard]] Value base2dec(const Value &s, const Value &base, keel::Allocator *mr = nullptr);
[[nodiscard]] Value bin2dec(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value hex2dec(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value hex2num(const Value &s, keel::Allocator *mr = nullptr);
[[nodiscard]] Value num2hex(const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rat(const Value &x, keel::f64 tol = 0.0, keel::Allocator *mr = nullptr);
void rat(const Value &x, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rats(const Value &x, keel::i32 len = 13, keel::Allocator *mr = nullptr);
[[nodiscard]] Value rats(const Value &x, const Value &len, keel::Allocator *mr = nullptr);
keel::Pair<Value, Value> strtok(const Value &str, keel::StringRef delim = " \t\n\r", keel::Allocator *mr = nullptr);
void strtok(const Value &str, const Value &delim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexp(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);
void regexp(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexpi(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);
void regexpi(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexpFind(const Value &s, const Value &pat, keel::StringRef option, bool ignoreCase, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexpFindOnce(const Value &s, const Value &pat, keel::StringRef option, bool ignoreCase, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexprep(const Value &str, const Value &pat, const Value &rep, bool ignoreCase = false, bool once = false, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexprep(const Value &str, const Value &pat, const Value &rep, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexptranslate(keel::StringRef type, keel::StringRef str, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexptranslate(keel::StringRef type, const Value &str, keel::Allocator *mr = nullptr);
[[nodiscard]] Value regexptranslate(const Value &op, const Value &str, const Value &opt3, keel::Allocator *mr = nullptr);
[[nodiscard]] Value compose(const Value &fmt, const Value &x, keel::Allocator *mr = nullptr);
[[nodiscard]] Value compose(const Value &fmt, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

// ── Timefun internal C++ overloads ─────────────────────────────────────────
keel::f64 cputime();
void pause(keel::f64 seconds);
keel::f64 now();
keel::String date();
[[nodiscard]] Value clock(keel::Allocator *mr = nullptr);
[[nodiscard]] Value etime(const Value &t2, const Value &t1, keel::Allocator *mr = nullptr);
[[nodiscard]] Value datenum(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value datestr(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value datevec(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value weekday(const Value &d, keel::Allocator *mr = nullptr);
[[nodiscard]] Value eomday(const Value &y, const Value &m, keel::Allocator *mr = nullptr);
[[nodiscard]] Value calendar(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value juliandate(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value mjuliandate(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value weeknum(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);
[[nodiscard]] Value addtodate(const Value &d, keel::f64 quantity, keel::StringRef unit, keel::Allocator *mr = nullptr);
[[nodiscard]] Value yyyymmdd(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

// ── Process ops internal helpers ───────────────────────────────────────────
void systemCmd(const Value &cmd, const Value &echoOpt, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);
void runNative(const Value &script, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

} // namespace numkit::lang
