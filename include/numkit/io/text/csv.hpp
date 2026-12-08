// toolboxes/io/include/numkit/io/text/csv.hpp
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

#include <numkit/sys/fs_context.hpp>

namespace numkit::io {

/// @addtogroup group_iofun
/// @{

/// @file csv.hpp
/// @ingroup group_iofun
/// @brief CSV text I/O.

/// @brief Parse CSV text into a numeric DOUBLE matrix — **Engine-free** C++ API.
///
/// Pure text→Value: no Engine, no VFS (mirrors `image::imreadFromBytes`). The
/// reference-compatible `csvread` adds VFS path resolution + file read on top of this.
/// Missing / non-numeric cells read as 0.
/// @param content CSV text content.
/// @param mr Memory resource (nullptr -> process default).
/// @return DOUBLE matrix.
[[nodiscard]] Value csvreadFromString(keel::StringRef content,
                        keel::Allocator *mr = nullptr);

/// @brief As above, skipping leading rows/columns (0-based origin). Engine-free.
/// @param content CSV text content.
/// @param skipRows Number of leading rows to skip.
/// @param skipCols Number of leading columns to skip.
/// @param mr Memory resource (nullptr -> process default).
/// @return DOUBLE matrix.
[[nodiscard]] Value csvreadFromString(keel::StringRef content, keel::usize skipRows, keel::usize skipCols,
                        keel::Allocator *mr = nullptr);

/// @brief Serialize a numeric matrix to CSV text — **Engine-free** C++ API.
/// `offR`/`offC` prepend blank rows/cols.
/// @param M Numeric matrix to serialize.
/// @param offR Number of leading blank rows.
/// @param offC Number of leading blank columns.
/// @return Serialized CSV string.
keel::String csvwriteToString(const Value &M, keel::usize offR = 0, keel::usize offC = 0);

/// Both routes go through the VirtualFS via `FsContext::resolvePath` +
/// `readFile` / `writeFile`, so a `FsContext &` is required (NOT an Engine —
/// path resolution is Engine-free; registration adapters pass
/// `engine.fsContext()`). Signatures are Span-based because `csvread` /
/// `csvwrite` are inherently variadic (range arg, offsets).

/// @brief `csvread` (`M = csvread(filename, R0, C0, range)`).
///
/// Reads a comma-delimited text file into a numeric matrix. Variadic
/// forms supported via `args`:
/// - `(filename)`                       — whole file from origin.
/// - `(filename, R0, C0)`               — start at row `R0`, col `C0`
///                                        (0-based).
/// - `(filename, R0, C0, [R1 C1 R2 C2])` — explicit range.
///
/// @param fs    Filesystem session (VFS registry + resolver).
/// @param args  Variadic arguments as documented above.
/// @param mr    Allocator for the result Value (defaults to default resource).
/// @return        DOUBLE matrix.
/// @throws Error  Bad args / file not found / parse failure.
/// @see csvwrite, readmatrix
[[nodiscard]] Value csvread(FsContext &fs, keel::ArrayRef<Value> args,
              keel::Allocator *mr = nullptr);

/// @brief `dlmread` (`M = dlmread(filename[, delimiter[, R1, C1[, range]]])`).
///
/// Reads an ASCII-delimited numeric file into a DOUBLE matrix. When
/// `delimiter` is omitted or empty, infers comma/tab/semicolon or whitespace.
///
/// @param fs    Filesystem session (VFS registry + resolver).
/// @param args  Variadic arguments as documented above.
/// @param mr    Allocator for the result Value (defaults to default resource).
/// @return        DOUBLE matrix.
/// @throws Error  Bad args / file not found / parse failure.
/// @see csvread, readmatrix
[[nodiscard]] Value dlmread(FsContext &fs, keel::ArrayRef<Value> args,
              keel::Allocator *mr = nullptr);

/// @brief `csvwrite` (`csvwrite(filename, M, R0, C0)`).
///
/// Writes a numeric matrix as comma-delimited text. Variadic forms:
/// - `(filename, M)`              — whole matrix at origin.
/// - `(filename, M, R0, C0)`      — start writing at `(R0, C0)`
///   (file is overwritten; offsets prepend blank columns / rows).
///
/// @param fs    Filesystem session (VFS registry + resolver).
/// @param args  Variadic arguments as documented above.
/// @throws Error  Bad args / write failure.
/// @see csvread, writematrix
void csvwrite(FsContext &fs, keel::ArrayRef<Value> args);

/// @}
} // namespace numkit::io
