// toolboxes/io/include/numkit/io/text/extras.hpp
//
// Modern text-file helpers.

#pragma once

#include <keel/function_ref.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

#include <numkit/sys/fs_context.hpp>

namespace numkit::io {

/// @addtogroup group_iofun
/// @{

/// @file extras.hpp
/// @ingroup group_iofun
/// @brief Modern text-file helpers.

using ::numkit::FsContext;

/// @brief Read a file's entire content through the FsContext VFS — shared by
/// fileread / readlines / readmatrix and by `type`. Engine-free.
/// @param fs Filesystem session (VFS registry + resolver).
/// @param filename Path to file.
/// @param fnName Calling builtin name for error diagnostics.
/// @return File text contents.
/// @throws Error  on a read failure (`fnName` names the calling builtin).
keel::String slurpFile(FsContext &fs, keel::StringRef filename,
                       const char *fnName);

/// File routes go through the VFS via `FsContext` so callers see consistent
/// path resolution (script origin, `NUMKIT_FS`, native fallback). Every helper
/// here is Engine-free — `type` takes an output-sink callback for emission.

/// @brief Parse delimited text into a numeric DOUBLE matrix — **Engine-free**.
///
/// Pure text→Value (no Engine, no VFS), mirroring `csvreadFromString` /
/// `image::imreadFromBytes`. Comma / semicolon / tab delimited; a leading
/// all-non-numeric header row is skipped automatically; unparseable cells
/// read as 0. The reference-compatible `readmatrix` adds VFS read on top of this.
///
/// @param content  Delimited text.
/// @param mr       Memory resource (nullptr → process default).
/// @return         DOUBLE matrix.
[[nodiscard]] Value readmatrixFromString(keel::StringRef content,
                           keel::Allocator *mr = nullptr);

/// @brief Serialize a numeric matrix to CSV text — **Engine-free**.
///
/// Comma-delimited; integer-valued doubles printed without decimals. Pure
/// Value→text (no Engine); `writematrix` adds VFS write on top.
///
/// @param m  Numeric (non-complex, ≤2-D) matrix.
/// @return   CSV text, one row per line, trailing newline.
/// @throws Error  Complex or 3-D input.
keel::String writematrixToString(const Value &m);

/// @brief Read entire file into a CHAR row (`s = fileread(filename)`).
///
/// @param fs        Filesystem session (VFS registry + resolver).
/// @param filename  Path to file.
/// @param mr        Memory resource (nullptr → process default).
/// @return          `1 × N` CHAR row containing the file contents.
/// @throws Error    File not found / read error.
/// @see readlines, readmatrix
[[nodiscard]] Value fileread(FsContext &fs, keel::StringRef filename,
               keel::Allocator *mr = nullptr);

/// @brief Read file as STRING array (`L = readlines(filename)`).
///
/// One string per line. LF / CRLF normalised. Trailing empty line dropped.
///
/// @param fs        Filesystem session (VFS registry + resolver).
/// @param filename  Path to file.
/// @param mr        Memory resource (nullptr → process default).
/// @return          STRING column array.
/// @see fileread, writelines
[[nodiscard]] Value readlines(FsContext &fs, keel::StringRef filename,
                keel::Allocator *mr = nullptr);

/// @brief Write a STRING array as text lines (`writelines(lines, filename)`).
///
/// Each entry of `lines` becomes one line with a host-native ending.
/// File is overwritten if it exists.
///
/// @param fs        Filesystem session (VFS registry + resolver).
/// @param lines     STRING array or CELL of CHAR rows.
/// @param filename  Output path.
/// @throws Error    Write failure / unsupported `lines` type.
/// @see readlines
void writelines(FsContext &fs, const Value &lines, keel::StringRef filename);

/// @brief Read numeric matrix from text file (`M = readmatrix(filename)`).
///
/// Like `csvread` but skips a leading header row of non-numeric tokens
/// automatically.
///
/// @param fs        Filesystem session (VFS registry + resolver).
/// @param filename  Path to file.
/// @param mr        Memory resource (nullptr → process default).
/// @return          Numeric matrix (DOUBLE).
/// @throws Error    File not found / parse failure.
/// @see writematrix, fileread
[[nodiscard]] Value readmatrix(FsContext &fs, keel::StringRef filename,
                 keel::Allocator *mr = nullptr);

/// @brief Write numeric matrix as CSV (`writematrix(M, filename)`).
///
/// Default delimiter is comma; integer-valued doubles printed without
/// decimals.
///
/// @param fs        Filesystem session (VFS registry + resolver).
/// @param m         Numeric matrix to write.
/// @param filename  Output path.
/// @throws Error    Write failure / non-numeric input.
/// @see readmatrix
void writematrix(FsContext &fs, const Value &m, keel::StringRef filename);

/// @brief Print file content to a caller-provided output sink (`type(filename)`).
///
/// Reads the file via the VFS (`slurpFile`) and writes it to `out`, appending a
/// trailing newline when the content lacks one. Core-free: the Engine coupling
/// (its output sink) is injected by the caller — the bundle type adapter
/// binds `out` to `engine.outputText`. No return value.
///
/// @param fs        Filesystem context (VFS read).
/// @param out       Output sink — invoked with each chunk of text to emit.
/// @param filename  Path to file.
/// @throws Error    File not found (from slurpFile).
void type(FsContext &fs,
          keel::FunctionRef<void(keel::StringRef)> out,
          keel::StringRef filename);

/// @}
} // namespace numkit::io
