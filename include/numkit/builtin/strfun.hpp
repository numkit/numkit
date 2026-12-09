// src/builtin/include/numkit/builtin/strfun.hpp
//
// Pure C++ String and character array manipulation functions (reference engine parity).
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/builtin/datatypes.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

/// @addtogroup group_strfun
/// @{


/// @file strfun.hpp
/// @ingroup group_strfun
/// @brief String, character vector, and regular expression operations.
///
/// Provides a clean, engine-free C++ API for string comparisons, formatting,
/// pattern searching, regex replacements, base conversions, and predicates.

// ── Conversion & Construction ───────────────────────────────────────────────

/// @brief Formats numeric array into character vector (`num2str(x)`).
/// @param x Input numeric array or scalar.
/// @param mr Memory resource for allocations (nullptr for default).
/// @return Character vector representation.
/// @see int2str, mat2str, str2num
[[nodiscard]] Value num2str(const Value &x, keel::Allocator *mr = nullptr);
/// @brief Formats numeric array into character vector with specified precision digits (`num2str(x, N)`).
/// @param x Input numeric array or scalar.
/// @param N Maximum number of significant digits.
/// @param mr Memory resource.
/// @return Character vector representation.
/// @see int2str, mat2str, str2num
[[nodiscard]] Value num2str(const Value &x, keel::i32 N, keel::Allocator *mr = nullptr);

/// @brief Formats numeric array into character vector with format specification (`num2str(x, fmt)`).
/// @param x Input numeric array or scalar.
/// @param fmt C-style printf format string (e.g. `"%10.5f"`).
/// @param mr Memory resource.
/// @return Character vector representation.
/// @see int2str, mat2str, str2num
[[nodiscard]] Value num2str(const Value &x, keel::StringRef fmt, keel::Allocator *mr = nullptr);

/// @brief Formats numeric array into character vector with optional precision or format Value (`num2str(x, spec)`).
/// @param x Input numeric array or scalar.
/// @param spec Unset, numeric precision, or printf format string Value.
/// @param mr Memory resource.
/// @return Character vector representation.
[[nodiscard]] Value num2str(const Value &x, const Value &spec, keel::Allocator *mr = nullptr);

/// @brief Formats integer into character vector (`int2str(x)`).
/// @param x Input integer or numeric value.
/// @param mr Memory resource.
/// @return Character vector representation.
/// @see num2str, mat2str
[[nodiscard]] Value int2str(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Formats matrix into reference engine syntax string (`mat2str(x)`).
/// @param x Input matrix.
/// @param mr Memory resource.
/// @return Character vector formatted as reference engine matrix literal `[1, 2; 3, 4]`.
/// @see num2str
[[nodiscard]] Value mat2str(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Formats matrix into reference engine syntax string with precision (`mat2str(x, precision)`).
/// @param x Input matrix.
/// @param precision Number of digits of precision.
/// @param mr Memory resource.
/// @return Formatted character vector.
/// @see num2str
[[nodiscard]] Value mat2str(const Value &x, keel::i32 precision, keel::Allocator *mr = nullptr);

/// @brief Formats matrix into reference engine syntax string with optional precision and `'class'` flag (`mat2str(x, ...)`).
/// @param x Input matrix.
/// @param opt1 Optional precision or `'class'` flag.
/// @param opt2 Optional precision or `'class'` flag.
/// @param mr Memory resource.
/// @return Formatted character vector.
[[nodiscard]] Value mat2str(const Value &x, const Value &opt1, const Value &opt2, keel::Allocator *mr = nullptr);

/// @brief Converts string representation to numeric matrix (`str2num(s)`).
/// @param s Character vector or string.
/// @param mr Memory resource.
/// @return Parsed numeric matrix or empty array on parse failure.
/// @see str2double, num2str
[[nodiscard]] Value str2num(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Converts text to double precision numeric values (`str2double(s)`).
/// @param s Text scalar or string array.
/// @param mr Memory resource.
/// @return Double-precision numeric values (NaN for non-convertible elements).
/// @see str2num
[[nodiscard]] Value str2double(const Value &s, keel::Allocator *mr = nullptr);

// toChar / toString live in <numkit/builtin/datatypes.hpp> (re-exported above).

/// @brief Converts argument list to string scalar/array (`string(...)`, `string()` -> `""`).
/// @param args Input argument span.
/// @param mr Memory resource.
/// @return String scalar or array.
[[nodiscard]] Value string(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Converts input to character array (`char(x, ...)` / `setstr(x, ...)`).
/// @param x Input value.
/// @param opts Trailing optional arguments (accepted and ignored).
/// @param mr Memory resource.
/// @return Character array.
[[nodiscard]] Value charArray(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Vertically concatenates non-empty text arguments into a character array (`strvcat(...)`).
/// @param args Input argument span.
/// @param mr Memory resource.
/// @return Character array.
[[nodiscard]] Value strvcat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Creates character vector of blank spaces (`blanks(n)`).
/// @param n Number of spaces.
/// @param mr Memory resource.
/// @return `1 x n` character vector containing ASCII space characters.
[[nodiscard]] Value blanks(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Creates character vector of blank spaces from dimension Value (`blanks(n)`).
/// @param n Dimension Value.
/// @param mr Memory resource.
/// @return `1 x n` character vector containing ASCII space characters.
[[nodiscard]] Value blanks(const Value &n, keel::Allocator *mr = nullptr);

/// @brief Creates newline character string (`newline`).
/// @param mr Memory resource.
/// @return `1 x 1` string scalar containing `"\n"`.
[[nodiscard]] Value newline(keel::Allocator *mr = nullptr);

/// @brief Generates newline character as string Value.
/// @param mr Memory resource.
/// @return Newline string value.
[[nodiscard]] Value newlineFn(keel::Allocator *mr = nullptr);

// ── Comparison ─────────────────────────────────────────────────────────────

/// @brief Compares strings for exact equality (case-sensitive) (`strcmp(s1, s2)`).
/// @param s1 First string or cell/array.
/// @param s2 Second string or cell/array.
/// @param mr Memory resource.
/// @return Logical array or boolean indicating exact elementwise equality.
/// @see strcmpi, strncmp, strncmpi
[[nodiscard]] Value strcmp(const Value &s1, const Value &s2, keel::Allocator *mr = nullptr);

/// @brief Compares first `n` characters of strings (case-sensitive) (`strncmp(s1, s2, n)`).
/// @param s1 First string.
/// @param s2 Second string.
/// @param n Number of characters to compare.
/// @param mr Memory resource.
/// @return Logical result.
/// @see strcmp, strncmpi
[[nodiscard]] Value strncmp(const Value &s1, const Value &s2, keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Compares first `n` characters of strings with Value length (`strncmp(s1, s2, n)`).
/// @param s1 First string.
/// @param s2 Second string.
/// @param n Length Value.
/// @param mr Memory resource.
/// @return Logical result.
[[nodiscard]] Value strncmp(const Value &s1, const Value &s2, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Compares strings for equality ignoring case (`strcmpi(s1, s2)`).
/// @param s1 First string.
/// @param s2 Second string.
/// @param mr Memory resource.
/// @return Logical result.
/// @see strcmp, strncmpi
[[nodiscard]] Value strcmpi(const Value &s1, const Value &s2, keel::Allocator *mr = nullptr);

/// @brief Compares first `n` characters of strings ignoring case (`strncmpi(s1, s2, n)`).
/// @param s1 First string.
/// @param s2 Second string.
/// @param n Number of characters to compare.
/// @param mr Memory resource.
/// @return Logical result.
/// @see strcmpi, strncmp
[[nodiscard]] Value strncmpi(const Value &s1, const Value &s2, keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Compares first `n` characters of strings ignoring case with Value length (`strncmpi(s1, s2, n)`).
/// @param s1 First string.
/// @param s2 Second string.
/// @param n Length Value.
/// @param mr Memory resource.
/// @return Logical result.
[[nodiscard]] Value strncmpi(const Value &s1, const Value &s2, const Value &n, keel::Allocator *mr = nullptr);

/// @brief Finds rows matching pattern in char matrix or cell/string array (`strmatch(pat, arr, mode)`).
/// @param pat Pattern string.
/// @param arr Candidate text array.
/// @param mode Optional `'exact'` flag.
/// @param mr Memory resource.
/// @return Column vector of 1-based matching row indices, or empty matrix.
[[nodiscard]] Value strmatch(const Value &pat, const Value &arr, const Value &mode = Value(), keel::Allocator *mr = nullptr);

/// @brief Tests if strings match pattern (`matches(str, pat)`).
/// @param str Text array.
/// @param pat Pattern string.
/// @param mr Memory resource.
/// @return Logical array.
/// @see contains, startsWith, endsWith
[[nodiscard]] Value matches(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);

/// @brief Tests if strings match pattern with optional trailing options (`matches(str, pat, ...)`).
/// @param str Text array.
/// @param pat Pattern string.
/// @param opts Trailing options span.
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value matches(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

// ── Case & Trimming ─────────────────────────────────────────────────────────

/// @brief Converts string to uppercase (`upper(s)`).
/// @param s Input text.
/// @param mr Memory resource.
/// @return Uppercase text.
/// @see lower
[[nodiscard]] Value upper(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Converts string to lowercase (`lower(s)`).
/// @param s Input text.
/// @param mr Memory resource.
/// @return Lowercase text.
/// @see upper
[[nodiscard]] Value lower(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Removes leading and trailing whitespace (`strtrim(s)`).
/// @param s Input text.
/// @param mr Memory resource.
/// @return Trimmed text.
/// @see deblank, strip
[[nodiscard]] Value strtrim(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Removes trailing whitespace (`deblank(s)`).
/// @param s Input text.
/// @param mr Memory resource.
/// @return Deblanked text.
/// @see strtrim
[[nodiscard]] Value deblank(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Strips leading and trailing whitespace from string array (`strip(s)`).
/// @param s Input string array.
/// @param mr Memory resource.
/// @return Stripped string array.
/// @see strtrim
[[nodiscard]] Value strip(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Strips specified characters from side of string array (`strip(s, side, ch)`).
/// @param s Input string array.
/// @param side Direction (`"left"`, `"right"`, or `"both"`).
/// @param ch Characters to strip.
/// @param mr Memory resource.
/// @return Stripped string array.
[[nodiscard]] Value strip(const Value &s, const Value &side, const Value &ch, keel::Allocator *mr = nullptr);

// ── Joining & Splitting ─────────────────────────────────────────────────────

/// @brief Concatenates strings horizontally (`strcat(s1, s2, ...)`).
/// @param args Span of string arguments.
/// @param mr Memory resource.
/// @return Concatenated string.
/// @see strjoin
[[nodiscard]] Value strcat(keel::ArrayRef<Value> args, keel::Allocator *mr = nullptr);

/// @brief Joins string array or cell array of strings with delimiter (`strjoin(c, delim)`).
/// @param c Cell array or string array.
/// @param delim Delimiter string (default: `" "`).
/// @param mr Memory resource.
/// @return Joined character vector.
/// @see strsplit, strcat
[[nodiscard]] Value strjoin(const Value &c, keel::StringRef delim = " ", keel::Allocator *mr = nullptr);

/// @brief Joins string array with Value delimiter (`strjoin(arr, delim)`).
/// @param arr String array or cell array.
/// @param delim Delimiter Value.
/// @param mr Memory resource.
/// @return Joined character vector.
[[nodiscard]] Value strjoin(const Value &arr, const Value &delim, keel::Allocator *mr = nullptr);

/// @brief Combines elements of string array into single string (`join(arr, delim)`).
/// @param arr Input string array.
/// @param delim Delimiter (default: empty).
/// @param mr Memory resource.
/// @return Joined string scalar.
/// @see split, strjoin
[[nodiscard]] Value join(const Value &arr, const Value &delim = Value::Empty, keel::Allocator *mr = nullptr);

/// @brief Combines elements of string array with optional dimension argument (`join(arr, delim, dim)`).
/// @param arr Input string array.
/// @param delim Delimiter (default: unset -> space).
/// @param dim Optional dimension Value.
/// @param mr Memory resource.
/// @return Joined string array or scalar.
[[nodiscard]] Value join(const Value &arr, const Value &delim, const Value &dim, keel::Allocator *mr = nullptr);

/// @brief Appends multiple strings element-wise (`append(s1, s2, ...)`).
/// @param parts Span of input string arrays.
/// @param mr Memory resource.
/// @return Element-wise concatenated string array.
[[nodiscard]] Value append(keel::ArrayRef<Value> parts, keel::Allocator *mr = nullptr);

/// @brief Splits string by delimiter string (`strsplit(s, delim)`).
/// @param s Input string.
/// @param delim Delimiter string.
/// @param mr Memory resource.
/// @return Cell array of split substrings.
/// @see strjoin, splitlines, split
[[nodiscard]] Value strsplit(const Value &s, keel::StringRef delim, keel::Allocator *mr = nullptr);

/// @brief Splits string by Value delimiter (`strsplit(s, delim)`).
/// @param s Input string.
/// @param delim Delimiter value.
/// @param mr Memory resource.
/// @return Cell array of split substrings.
[[nodiscard]] Value strsplit(const Value &s, const Value &delim, keel::Allocator *mr = nullptr);

/// @brief Splits string by whitespace (`strsplit(s)`).
/// @param s Input string.
/// @param mr Memory resource.
/// @return Cell array of split substrings.
[[nodiscard]] Value strsplit(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Splits string with optional delimiter/name-value options and multi-output support (`[tokens, matches] = strsplit(s, ...)`).
/// @param s Input string.
/// @param opts Optional delimiter and name-value options.
/// @param outs Output spans (`[tokens]` or `[tokens, matches]`).
/// @param mr Memory resource.
void strsplit(const Value &s, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Splits string array elements by delimiter (`split(s, delim)`).
/// @param s Input string array.
/// @param delim Delimiter pattern.
/// @param mr Memory resource.
/// @return Split string array or cell array.
/// @see join, strsplit
[[nodiscard]] Value split(const Value &s, const Value &delim = Value::Empty, keel::Allocator *mr = nullptr);

/// @brief Splits string array elements with optional delimiter and dimension (`split(s, delim, dim)`).
/// @param s Input string array.
/// @param delim Delimiter pattern (unset defaults to space).
/// @param dim Optional dimension Value.
/// @param mr Memory resource.
/// @return Split string array or cell array.
[[nodiscard]] Value split(const Value &s, const Value &delim, const Value &dim, keel::Allocator *mr = nullptr);

/// @brief Splits string into separate lines (`splitlines(s)`).
/// @param s Input string.
/// @param mr Memory resource.
/// @return String array or cell array of individual lines.
/// @see strsplit
[[nodiscard]] Value splitlines(const Value &s, keel::Allocator *mr = nullptr);

// ── Search & Replace ────────────────────────────────────────────────────────

/// @brief Finds occurrences of substring within string (`strfind(text, pattern)`).
/// @param text Input text.
/// @param pattern Substring to find.
/// @param mr Memory resource.
/// @return 1-based start indices of matches.
/// @see strrep, contains
[[nodiscard]] Value strfind(const Value &text, const Value &pattern, keel::Allocator *mr = nullptr);

/// @brief Finds occurrences of shorter string inside longer string (`findstr(s1, s2)`).
/// @param s1 First string.
/// @param s2 Second string.
/// @param mr Memory resource.
/// @return 1-based start indices of matches.
[[nodiscard]] Value findstr(const Value &s1, const Value &s2, keel::Allocator *mr = nullptr);

/// @brief Replaces occurrences of substring within string (`strrep(orig, old, new)`).
/// @param orig Original string.
/// @param oldStr Pattern to replace.
/// @param newStr Replacement string.
/// @param mr Memory resource.
/// @return Modified string.
/// @see regexprep, strfind
[[nodiscard]] Value strrep(const Value &orig, const Value &oldStr, const Value &newStr, keel::Allocator *mr = nullptr);

/// @brief Checks if string contains pattern (`contains(str, pat)`).
/// @param str Text to search.
/// @param pat Substring pattern.
/// @param ignoreCase Case-insensitive flag.
/// @param mr Memory resource.
/// @return Logical scalar or array.
/// @see startsWith, endsWith, matches
[[nodiscard]] Value contains(const Value &str, const Value &pat, bool ignoreCase = false, keel::Allocator *mr = nullptr);

/// @brief Checks if string contains pattern with optional trailing options (`contains(str, pat, ...)`).
/// @param str Text to search.
/// @param pat Substring pattern.
/// @param opts Trailing name-value options span (e.g. `'IgnoreCase', true`).
/// @param mr Memory resource.
/// @return Logical scalar or array.
[[nodiscard]] Value contains(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Checks if string starts with pattern (`startsWith(str, pat)`).
/// @param str Text to search.
/// @param pat Prefix pattern.
/// @param ignoreCase Case-insensitive flag.
/// @param mr Memory resource.
/// @return Logical scalar or array.
/// @see endsWith, contains
[[nodiscard]] Value startsWith(const Value &str, const Value &pat, bool ignoreCase = false, keel::Allocator *mr = nullptr);

/// @brief Checks if string starts with pattern with optional trailing options (`startsWith(str, pat, ...)`).
/// @param str Text to search.
/// @param pat Prefix pattern.
/// @param opts Trailing name-value options span.
/// @param mr Memory resource.
/// @return Logical scalar or array.
[[nodiscard]] Value startsWith(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Checks if string ends with pattern (`endsWith(str, pat)`).
/// @param str Text to search.
/// @param pat Suffix pattern.
/// @param ignoreCase Case-insensitive flag.
/// @param mr Memory resource.
/// @return Logical scalar or array.
/// @see startsWith, contains
[[nodiscard]] Value endsWith(const Value &str, const Value &pat, bool ignoreCase = false, keel::Allocator *mr = nullptr);

/// @brief Checks if string ends with pattern with optional trailing options (`endsWith(str, pat, ...)`).
/// @param str Text to search.
/// @param pat Suffix pattern.
/// @param opts Trailing name-value options span.
/// @param mr Memory resource.
/// @return Logical scalar or array.
[[nodiscard]] Value endsWith(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Returns number of characters in each string element (`strlength(s)`).
/// @param s Input string array.
/// @param mr Memory resource.
/// @return Array of element string lengths.
[[nodiscard]] Value strlength(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Counts occurrences of pattern in string (`count(str, pat)`).
/// @param str Text to search.
/// @param pat Substring pattern.
/// @param mr Memory resource.
/// @return Count of occurrences.
/// @see contains, strfind
[[nodiscard]] Value count(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);

/// @brief Counts occurrences of pattern in string with optional trailing options (`count(str, pat, ...)`).
/// @param str Text to search.
/// @param pat Substring pattern.
/// @param opts Trailing options span.
/// @param mr Memory resource.
/// @return Count of occurrences.
[[nodiscard]] Value count(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Reverses characters in string (`reverse(str)`).
/// @param str Input string.
/// @param mr Memory resource.
/// @return Reversed string.
[[nodiscard]] Value reverse(const Value &str, keel::Allocator *mr = nullptr);

/// @brief Erases occurrences of substring pattern from string (`erase(s, pat)`).
/// @param s Input string.
/// @param pat Pattern to erase.
/// @param mr Memory resource.
/// @return String with pattern removed.
[[nodiscard]] Value erase(const Value &s, const Value &pat, keel::Allocator *mr = nullptr);

/// @brief Replaces substring pattern with new pattern in string array (`replace(s, oldPat, newPat)`).
/// @param s Input string array.
/// @param oldPat Pattern to replace.
/// @param newPat Replacement text.
/// @param mr Memory resource.
/// @return String array with replacements applied.
[[nodiscard]] Value replace(const Value &s, const Value &oldPat, const Value &newPat, keel::Allocator *mr = nullptr);

/// @brief Replaces text between specified start and end boundaries (`replaceBetween(s, start, end, newText)`).
/// @param s Original text.
/// @param start 1-based start index or substring pattern.
/// @param end 1-based end index or substring pattern.
/// @param newText Replacement text.
/// @param mr Memory resource.
/// @return Text with range replaced.
/// @see extractBetween, eraseBetween
[[nodiscard]] Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, keel::Allocator *mr = nullptr);
/// @brief Replaces substrings between boundaries with explicit boundary inclusion (`replaceBetween(s, start, end, newText, inclusive)`).
/// @param s Input string array.
/// @param start 1-based start index or substring pattern.
/// @param end 1-based end index or substring pattern.
/// @param newText Replacement text.
/// @param inclusive True to include boundary patterns in replacement range.
/// @param mr Memory resource.
/// @return Text with range replaced.
[[nodiscard]] Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, bool inclusive, keel::Allocator *mr = nullptr);

/// @brief Replaces substrings between boundaries with optional `'Boundaries'` option (`replaceBetween(s, start, end, newText, ...)`).
/// @param s Input string array.
/// @param start 1-based start index or substring pattern.
/// @param end 1-based end index or substring pattern.
/// @param newText Replacement text.
/// @param opts Optional `'Boundaries', 'inclusive'|'exclusive'` pair.
/// @param mr Memory resource.
/// @return Text with range replaced.
[[nodiscard]] Value replaceBetween(const Value &s, const Value &start, const Value &end, const Value &newText, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Extracts substrings after specified pattern or position (`extractAfter(s, p)`).
/// @param s Input string array.
/// @param p Position index or pattern.
/// @param mr Memory resource.
/// @return Substring after boundary.
[[nodiscard]] Value extractAfter(const Value &s, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Extracts substrings before specified pattern or position (`extractBefore(s, p)`).
/// @param s Input string array.
/// @param p Position index or pattern.
/// @param mr Memory resource.
/// @return Substring before boundary.
[[nodiscard]] Value extractBefore(const Value &s, const Value &p, keel::Allocator *mr = nullptr);

/// @brief Extracts substrings between specified boundaries (`extractBetween(s, start, end)`).
/// @param s Input string array.
/// @param start 1-based start index or start pattern.
/// @param end 1-based end index or end pattern.
/// @param mr Memory resource.
/// @return Extracted substring.
[[nodiscard]] Value extractBetween(const Value &s, const Value &start, const Value &end, keel::Allocator *mr = nullptr);
/// @brief Extracts substrings between boundaries with explicit boundary inclusion (`extractBetween(s, start, end, inclusive)`).
/// @param s Input string array.
/// @param start 1-based start index or start pattern.
/// @param end 1-based end index or end pattern.
/// @param inclusive True to include boundary patterns in extracted result.
/// @param mr Memory resource.
/// @return Extracted substring.
[[nodiscard]] Value extractBetween(const Value &s, const Value &start, const Value &end, bool inclusive, keel::Allocator *mr = nullptr);

/// @brief Extracts substrings between boundaries with optional `'Boundaries'` option (`extractBetween(s, start, end, ...)`).
/// @param s Input string array.
/// @param start 1-based start index or start pattern.
/// @param end 1-based end index or end pattern.
/// @param opts Optional `'Boundaries', 'inclusive'|'exclusive'` pair.
/// @param mr Memory resource.
/// @return Extracted substring.
[[nodiscard]] Value extractBetween(const Value &s, const Value &start, const Value &end, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Inserts text after specified position or pattern (`insertAfter(s, p, newText)`).
/// @param s Original string.
/// @param p Position index or pattern.
/// @param newText Text to insert.
/// @param mr Memory resource.
/// @return Modified string.
[[nodiscard]] Value insertAfter(const Value &s, const Value &p, const Value &newText, keel::Allocator *mr = nullptr);

/// @brief Inserts text before specified position or pattern (`insertBefore(s, p, newText)`).
/// @param s Original string.
/// @param p Position index or pattern.
/// @param newText Text to insert.
/// @param mr Memory resource.
/// @return Modified string.
[[nodiscard]] Value insertBefore(const Value &s, const Value &p, const Value &newText, keel::Allocator *mr = nullptr);

/// @brief Erases text between specified boundaries (`eraseBetween(s, start, end)`).
/// @param s Original string.
/// @param start 1-based start position or pattern.
/// @param end 1-based end position or pattern.
/// @param mr Memory resource.
/// @return Modified string.
[[nodiscard]] Value eraseBetween(const Value &s, const Value &start, const Value &end, keel::Allocator *mr = nullptr);
/// @brief Erases text between boundaries with explicit boundary inclusion (`eraseBetween(s, start, end, inclusive)`).
/// @param s Original string.
/// @param start 1-based start position or pattern.
/// @param end 1-based end position or pattern.
/// @param inclusive True to erase boundary patterns as well.
/// @param mr Memory resource.
/// @return Modified string.
[[nodiscard]] Value eraseBetween(const Value &s, const Value &start, const Value &end, bool inclusive, keel::Allocator *mr = nullptr);

/// @brief Erases text between boundaries with optional `'Boundaries'` option (`eraseBetween(s, start, end, ...)`).
/// @param s Original string.
/// @param start 1-based start position or pattern.
/// @param end 1-based end position or pattern.
/// @param opts Optional `'Boundaries', 'inclusive'|'exclusive'` pair.
/// @param mr Memory resource.
/// @return Modified string.
[[nodiscard]] Value eraseBetween(const Value &s, const Value &start, const Value &end, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Extracts substring matching pattern (`extract(s, pat)`).
/// @param s Input string.
/// @param pat Pattern to extract.
/// @param mr Memory resource.
/// @return Extracted matching substring.
[[nodiscard]] Value extract(const Value &s, const Value &pat, keel::Allocator *mr = nullptr);

/// @brief Pads string to fixed length (`pad(s, n, side, padChar)`).
/// @param s Input string array.
/// @param n Target minimum length.
/// @param side Direction (`"left"`, `"right"`, or `"both"`).
/// @param padChar Character used to pad (default space).
/// @param mr Memory resource.
/// @return Padded string array.
[[nodiscard]] Value pad(const Value &s, keel::usize n, const Value &side = Value(), const Value &padChar = Value(), keel::Allocator *mr = nullptr);

/// @brief Pads string with flexible positional arguments (`pad(s, [n,] [side,] [padChar])`).
/// @param s Input string array.
/// @param opt1 Optional target length or side string.
/// @param opt2 Optional side string or pad character.
/// @param opt3 Optional pad character.
/// @param mr Memory resource.
/// @return Padded string array.
[[nodiscard]] Value pad(const Value &s, const Value &opt1, const Value &opt2, const Value &opt3, keel::Allocator *mr = nullptr);

/// @brief Justifies character matrix (`strjust(M, side)`).
/// @param M Input character matrix.
/// @param side Justification side (`"left"`, `"right"`, `"center"`).
/// @param mr Memory resource.
/// @return Justified character matrix.
[[nodiscard]] Value strjust(const Value &M, keel::StringRef side = "left", keel::Allocator *mr = nullptr);

/// @brief Justifies character matrix with Value side argument (`strjust(M, side)`).
/// @param M Input character matrix.
/// @param side Justification side Value (unset defaults to `"right"`).
/// @param mr Memory resource.
/// @return Justified character matrix.
[[nodiscard]] Value strjust(const Value &M, const Value &side, keel::Allocator *mr = nullptr);

// ── Classification & Validation ─────────────────────────────────────────────

/// @brief Tests if characters are letters (`isletter(s)`).
/// @param s Input text.
/// @param mr Memory resource.
/// @return Logical array matching shape of `s`.
/// @see isspace, isstrprop
[[nodiscard]] Value isletter(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Tests if characters are whitespace (`isspace(s)`).
/// @param s Input text.
/// @param mr Memory resource.
/// @return Logical array.
/// @see isletter, isstrprop
[[nodiscard]] Value isspace(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Tests if characters are whitespace (internal helper returning Value).
/// @param s Input text.
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value isspaceFn(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Tests if characters have specified string property (`isstrprop(s, category)`).
/// @param s Input text.
/// @param category Property name (e.g. `'alpha'`, `'digit'`, `'alphanum'`, `'punct'`, `'upper'`, `'lower'`).
/// @param mr Memory resource.
/// @return Logical array.
/// @see isletter, isspace
[[nodiscard]] Value isstrprop(const Value &s, keel::StringRef category, keel::Allocator *mr = nullptr);

/// @brief Tests if characters have specified string property via Value category (`isstrprop(s, category)`).
/// @param s Input text.
/// @param category Property name value.
/// @param mr Memory resource.
/// @return Logical array.
[[nodiscard]] Value isstrprop(const Value &s, const Value &category, keel::Allocator *mr = nullptr);

/// @brief Tests if input is a scalar string (`isstringscalar(s)`).
/// @param s Input value.
/// @param mr Memory resource.
/// @return True if `s` is a 1x1 string array.
[[nodiscard]] Value isstringscalar(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Validates text against list of valid strings (`validatestring(str, validStrings)`).
/// @param str Query string.
/// @param validStrings Cell or array of valid candidate strings.
/// @param mr Memory resource.
/// @return Unambiguous matched string from `validStrings`.
[[nodiscard]] Value validatestring(const Value &str, const Value &validStrings, keel::Allocator *mr = nullptr);

/// @brief Validates text against list of valid strings with optional diagnostic context (`validatestring(str, validStrings, ...)`).
/// @param str Query string.
/// @param validStrings Cell or array of valid candidate strings.
/// @param opts Trailing optional `[funcName, varName, position]` arguments.
/// @param mr Memory resource.
/// @return Unambiguous matched string from `validStrings`.
[[nodiscard]] Value validatestring(const Value &str, const Value &validStrings, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Converts character arrays in input to string arrays (`convertCharsToStrings(x)`).
/// @param x Input value.
/// @param mr Memory resource.
/// @return Converted string value.
[[nodiscard]] Value convertCharsToStrings(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Converts character arrays in input to string arrays (`convertCharsToStrings(x, ...)`).
/// @param x Input value.
/// @param opts Trailing optional arguments.
/// @param mr Memory resource.
/// @return Converted string value.
[[nodiscard]] Value convertCharsToStrings(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Converts string arrays in input to character vectors (`convertStringsToChars(x)`).
/// @param x Input value.
/// @param mr Memory resource.
/// @return Converted character array value.
[[nodiscard]] Value convertStringsToChars(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Converts string arrays in input to character vectors (`convertStringsToChars(x, ...)`).
/// @param x Input value.
/// @param opts Trailing optional arguments.
/// @param mr Memory resource.
/// @return Converted character array value.
[[nodiscard]] Value convertStringsToChars(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Recursively converts all contained strings in cells/structs to character vectors.
/// @param v Container value.
/// @param mr Memory resource.
/// @return Container with strings converted to char vectors.
[[nodiscard]] Value convertContainedStringsToChars(const Value &v, keel::Allocator *mr = nullptr);

/// @brief Constructs an N-dimensional array of empty strings.
/// @param dims Dimensions of the target string array.
/// @param mr Memory resource.
/// @return N-D string array initialized to empty strings.
[[nodiscard]] Value stringsND(keel::ArrayRef<keel::usize> dims, keel::Allocator *mr = nullptr);

/// @brief Constructs an N-dimensional array of empty strings from dimension Value arguments (`strings(...)`).
/// @param dimsArgs Dimension arguments span.
/// @param mr Memory resource.
/// @return N-D string array initialized to empty strings.
[[nodiscard]] Value strings(keel::ArrayRef<Value> dimsArgs, keel::Allocator *mr = nullptr);

// ── Base & Hex Conversions ──────────────────────────────────────────────────

/// @brief Decimal to binary string (`dec2bin(d, minDigits)`).
/// @param d Non-negative integer value(s).
/// @param minDigits Minimum number of binary digits to output.
/// @param mr Memory resource.
/// @return Character array of binary representations.
/// @see bin2dec, dec2hex
[[nodiscard]] Value dec2bin(const Value &d, keel::i32 minDigits = 0, keel::Allocator *mr = nullptr);

/// @brief Decimal to binary string with Value digit count (`dec2bin(d, minDigits)`).
/// @param d Non-negative integer value(s).
/// @param minDigits Minimum digit count Value.
/// @param mr Memory resource.
/// @return Character array of binary representations.
[[nodiscard]] Value dec2bin(const Value &d, const Value &minDigits, keel::Allocator *mr = nullptr);

/// @brief Decimal to hexadecimal string (`dec2hex(d, minDigits)`).
/// @param d Non-negative integer value(s).
/// @param minDigits Minimum number of hex digits to output.
/// @param mr Memory resource.
/// @return Character array of hex representations.
/// @see hex2dec, dec2bin
[[nodiscard]] Value dec2hex(const Value &d, keel::i32 minDigits = 0, keel::Allocator *mr = nullptr);

/// @brief Decimal to hexadecimal string with Value digit count (`dec2hex(d, minDigits)`).
/// @param d Non-negative integer value(s).
/// @param minDigits Minimum digit count Value.
/// @param mr Memory resource.
/// @return Character array of hex representations.
[[nodiscard]] Value dec2hex(const Value &d, const Value &minDigits, keel::Allocator *mr = nullptr);

/// @brief Decimal to base-N string (`dec2base(d, base, minDigits)`).
/// @param d Non-negative integer value(s).
/// @param base Radix base (2 to 36).
/// @param minDigits Minimum digits.
/// @param mr Memory resource.
/// @return Base-N character array.
/// @see base2dec
[[nodiscard]] Value dec2base(const Value &d, keel::i32 base, keel::i32 minDigits = 0, keel::Allocator *mr = nullptr);

/// @brief Decimal to base-N string with Value parameters (`dec2base(d, base, minDigits)`).
/// @param d Non-negative integer value(s).
/// @param base Radix base Value (2 to 36).
/// @param minDigits Minimum digit count Value.
/// @param mr Memory resource.
/// @return Base-N character array.
[[nodiscard]] Value dec2base(const Value &d, const Value &base, const Value &minDigits, keel::Allocator *mr = nullptr);

/// @brief Base-N string to decimal (`base2dec(s, base)`).
/// @param s Base-N text.
/// @param base Radix base (2 to 36).
/// @param mr Memory resource.
/// @return Decimal double.
/// @see dec2base
[[nodiscard]] Value base2dec(const Value &s, keel::i32 base, keel::Allocator *mr = nullptr);

/// @brief Base-N string to decimal with Value base (`base2dec(s, base)`).
/// @param s Base-N text.
/// @param base Radix base Value (2 to 36).
/// @param mr Memory resource.
/// @return Decimal double.
[[nodiscard]] Value base2dec(const Value &s, const Value &base, keel::Allocator *mr = nullptr);

/// @brief Binary string to decimal (`bin2dec(s)`).
/// @param s Binary text.
/// @param mr Memory resource.
/// @return Decimal value.
/// @see dec2bin
[[nodiscard]] Value bin2dec(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Hexadecimal string to decimal (`hex2dec(s)`).
/// @param s Hexadecimal text.
/// @param mr Memory resource.
/// @return Decimal value.
/// @see dec2hex
[[nodiscard]] Value hex2dec(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Converts 16-character hexadecimal string to IEEE double-precision floating-point number (`hex2num(s)`).
/// @param s Hexadecimal character vector or string array.
/// @param mr Memory resource.
/// @return IEEE 754 double precision floating-point number.
/// @see num2hex, hex2dec
[[nodiscard]] Value hex2num(const Value &s, keel::Allocator *mr = nullptr);

/// @brief Converts double-precision floating-point number to 16-character hexadecimal string (`num2hex(x)`).
/// @param x Numeric scalar or array.
/// @param mr Memory resource.
/// @return 16-character hexadecimal string representation.
/// @see hex2num, dec2hex
[[nodiscard]] Value num2hex(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Rational approximation as fraction / continued fraction (`rat(x, tol)`).
/// @param x Input floating-point value.
/// @param tol Error tolerance (default: 0.0 for 1e-6 * norm(x,1)).
/// @param mr Memory resource.
/// @return Cell array `{N, D}` containing numerator and denominator.
/// @see rats
[[nodiscard]] Value rat(const Value &x, keel::f64 tol = 0.0, keel::Allocator *mr = nullptr);

/// @brief Rational approximation with multi-output support (`[N, D] = rat(x, tol)`).
/// @param x Input floating-point value or array.
/// @param tol Error tolerance Value (unset/empty uses default per element).
/// @param outs Output spans (`[cfStr]` or `[N, D]`).
/// @param mr Memory resource.
void rat(const Value &x, const Value &tol, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Formats numbers as rational string representations (`rats(x, len)`).
/// @param x Input numeric array.
/// @param len Field length for each rational string (default: 13).
/// @param mr Memory resource.
/// @return Character array of formatted rational strings.
/// @see rat
[[nodiscard]] Value rats(const Value &x, keel::i32 len = 13, keel::Allocator *mr = nullptr);

/// @brief Formats numbers as rational string representations with Value length (`rats(x, len)`).
/// @param x Input numeric array.
/// @param len Field length Value (unset/empty defaults to 13).
/// @param mr Memory resource.
/// @return Character array of formatted rational strings.
[[nodiscard]] Value rats(const Value &x, const Value &len, keel::Allocator *mr = nullptr);

/// @brief Extracts first token from character vector up to delimiter (`[token, rem] = strtok(str, delim)`).
/// @param str Input string.
/// @param delim Delimiter characters (default: `" \t\n\r"`).
/// @param mr Memory resource.
/// @return Pair of `{token, remainder}` character vectors.
keel::Pair<Value, Value> strtok(const Value &str, keel::StringRef delim = " \t\n\r", keel::Allocator *mr = nullptr);

/// @brief Extracts first token from character vector with multi-output support (`[token, rem] = strtok(str, delim)`).
/// @param str Input string.
/// @param delim Delimiter Value (unset defaults to ASCII whitespace).
/// @param outs Output spans (`[token]` or `[token, rem]`).
/// @param mr Memory resource.
void strtok(const Value &str, const Value &delim, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

// ── Regular Expressions ─────────────────────────────────────────────────────

/// @brief Regular expression matching (`regexp(str, pat)`).
/// @param str Text to search.
/// @param pat Regular expression pattern.
/// @param mr Memory resource.
/// @return 1-based match start indices or match tokens.
/// @see regexpi, regexprep
[[nodiscard]] Value regexp(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);

/// @brief Regular expression matching with option flags and multi-output support (`regexp(str, pat, ...)`).
/// @param str Text to search.
/// @param pat Regular expression pattern.
/// @param opts Trailing option flags/selectors.
/// @param outs Output spans.
/// @param mr Memory resource.
void regexp(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Case-insensitive regular expression matching (`regexpi(str, pat)`).
/// @param str Text to search.
/// @param pat Regular expression pattern.
/// @param mr Memory resource.
/// @return Match start indices.
/// @see regexp, regexprep
[[nodiscard]] Value regexpi(const Value &str, const Value &pat, keel::Allocator *mr = nullptr);

/// @brief Case-insensitive regular expression matching with option flags and multi-output support (`regexpi(str, pat, ...)`).
/// @param str Text to search.
/// @param pat Regular expression pattern.
/// @param opts Trailing option flags/selectors.
/// @param outs Output spans.
/// @param mr Memory resource.
void regexpi(const Value &str, const Value &pat, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Regular expression search helper.
/// @param s Input text.
/// @param pat Regular expression pattern.
/// @param option Match option string.
/// @param ignoreCase Case-insensitive match flag.
/// @param mr Memory resource.
/// @return Match results Value.
[[nodiscard]] Value regexpFind(const Value &s, const Value &pat, keel::StringRef option, bool ignoreCase, keel::Allocator *mr = nullptr);

/// @brief Regular expression search once helper.
/// @param s Input text.
/// @param pat Regular expression pattern.
/// @param option Match option string.
/// @param ignoreCase Case-insensitive match flag.
/// @param mr Memory resource.
/// @return First match result Value.
[[nodiscard]] Value regexpFindOnce(const Value &s, const Value &pat, keel::StringRef option, bool ignoreCase, keel::Allocator *mr = nullptr);

/// @brief Regular expression replacement (`regexprep(str, pat, rep, ignoreCase, once)`).
/// @param str Original text.
/// @param pat Regex pattern.
/// @param rep Replacement string.
/// @param ignoreCase Case-insensitive match flag.
/// @param once Replace first match only flag.
/// @param mr Memory resource.
/// @return Text with matches replaced.
/// @see regexp, strrep
[[nodiscard]] Value regexprep(const Value &str, const Value &pat, const Value &rep, bool ignoreCase = false, bool once = false, keel::Allocator *mr = nullptr);

/// @brief Regular expression replacement with option flags (`regexprep(str, pat, rep, ...)`).
/// @param str Original text.
/// @param pat Regex pattern.
/// @param rep Replacement string.
/// @param opts Trailing option flags (`'ignorecase'`, `'once'`).
/// @param mr Memory resource.
/// @return Text with matches replaced.
[[nodiscard]] Value regexprep(const Value &str, const Value &pat, const Value &rep, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Translates wildcard strings to regular expressions (`regexptranslate(type, str)`).
/// @param type Translation type (`"wildcard"` or `"escape"`).
/// @param str Input string.
/// @param mr Memory resource.
/// @return Regex pattern string.
/// @see regexp
[[nodiscard]] Value regexptranslate(keel::StringRef type, keel::StringRef str, keel::Allocator *mr = nullptr);

/// @brief Translates wildcard Value to regular expression (`regexptranslate(type, str)`).
/// @param type Translation type (`"wildcard"` or `"escape"`).
/// @param str Input string value.
/// @param mr Memory resource.
/// @return Regex pattern Value.
[[nodiscard]] Value regexptranslate(keel::StringRef type, const Value &str, keel::Allocator *mr = nullptr);

/// @brief Translates wildcard or escaped string from Value inputs (`regexptranslate(op, str [, opt3])`).
/// @param op Translation type Value (`"wildcard"` or `"escape"`).
/// @param str Input string Value.
/// @param opt3 Optional third argument.
/// @param mr Memory resource.
/// @return Regex pattern Value.
[[nodiscard]] Value regexptranslate(const Value &op, const Value &str, const Value &opt3, keel::Allocator *mr = nullptr);

/// @brief Validates a regular expression pattern, throwing Error on syntax failure.
void regexValidate(keel::StringRef pattern, bool ignoreCase = false);

/// @brief Returns true if `pattern` matches anywhere in `text`.
bool regexSearch(keel::StringRef text, keel::StringRef pattern, bool ignoreCase = false);

/// @brief Formats data into string array (`compose(fmt, x)`).
/// @param fmt Format string.
/// @param x Input arguments.
/// @param mr Memory resource.
/// @return Formatted string array.
[[nodiscard]] Value compose(const Value &fmt, const Value &x, keel::Allocator *mr = nullptr);

/// @brief Formats data into string array with trailing options (`compose(fmt, x, ...)`).
/// @param fmt Format string.
/// @param x First input array.
/// @param opts Trailing arguments span.
/// @param mr Memory resource.
/// @return Formatted string array.
[[nodiscard]] Value compose(const Value &fmt, const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Formats variable argument list into character vector (`sprintf(fmt, ...)`).
/// @param opts Argument span (`[]` or `[fmt, args...]`).
/// @param mr Memory resource.
/// @return Formatted character vector.
[[nodiscard]] Value sprintfCall(keel::ArrayRef<Value> opts, keel::Allocator *mr = nullptr);

/// @brief Formats single pass of format specification.
/// @param fmt Format string.
/// @param args Span of arguments.
/// @param argStart Starting index in args.
/// @param literalWhenShort Format literal string flag when short.
/// @return Formatted string.
keel::String formatOnce(keel::StringRef fmt, keel::ArrayRef<Value> args, keel::usize argStart = 0, bool literalWhenShort = false);

/// @brief Formats cyclic repetition of format specification across array elements.
/// @param fmt Format string.
/// @param args Span of arguments.
/// @param argStart Starting index in args.
/// @param mr Memory resource.
/// @return Formatted string.
keel::String formatCyclic(keel::StringRef fmt, keel::ArrayRef<Value> args, keel::usize argStart = 0, keel::Allocator *mr = nullptr);

/// @brief Counts number of conversion specifiers in format string.
/// @param fmt Format string.
/// @return Count of `%` conversion specifiers.
keel::usize countFormatSpecs(keel::StringRef fmt);

/// @brief Formats Value for terminal display via `disp`.
/// @param a Input value.
/// @return Rendered string for display.
keel::String dispFormat(const Value &a);


/// @}
} // namespace numkit::builtin
