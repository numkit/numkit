// toolboxes/io/include/numkit/io/file_io/fileio.hpp
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <numkit/value/value.hpp>
#include <numkit/sys/fs_context.hpp>

namespace numkit::io {

/// @addtogroup group_iofun
/// @{

/// @file fileio.hpp
/// @ingroup group_iofun
/// @brief File I/O builtins — thin C++ API over the FsContext file-handle table
/// (fopen/findFile).
///
/// Each function takes the FsContext (VFS + fid table) and argument span; results
/// are written into `outs`. Callers slice `outs` to the requested output count
/// (`1` or `2` for `[fid, errmsg]` in `fopen`, `[msg, code]` in `ferror`, etc.).

/// @brief Open a file (`[fid, errmsg] = fopen(filename, permission, machineformat)`).
///
/// Resolves `filename` through the engine VFS, creates a new fid in
/// the fid table, and returns it. On failure `fid = -1` and `errmsg` is populated.
///
/// @param fs       FsContext (VFS + fid table).
/// @param args     Args: `(filename [, permission [, machineformat]])`.
/// @param outs     Output slot(s) (`1` = fid only, `2` = `[fid, errmsg]`).
/// @param mr       Memory resource (nullptr -> process default).
/// @see fclose, fread, fwrite
void fopen(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Close a file (`status = fclose(fid)` or `fclose('all')`).
///
/// Releases the fid back to the fid table.
///
/// @param fs       FsContext.
/// @param args     `(fid)` or `('all')`.
/// @param outs     Output slot for the status code.
/// @param mr       Memory resource (nullptr -> process default).
/// @see fopen
void fclose(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Read one line, **without** the trailing newline (`line = fgetl(fid)`).
///
/// @param fs       FsContext.
/// @param args     `(fid)`.
/// @param outs     Output slot for the line string (or -1 on EOF).
/// @param mr       Memory resource (nullptr -> process default).
/// @see fgets, feof
void fgetl(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Read one line, **including** the trailing newline (`line = fgets(fid [, nchar])`).
///
/// Optional second argument caps the number of characters read.
///
/// @param fs       FsContext.
/// @param args     `(fid [, nchar])`.
/// @param outs     Output slot for the line string (or -1 on EOF).
/// @param mr       Memory resource (nullptr -> process default).
/// @see fgetl, feof
void fgets(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief End-of-file test (`tf = feof(fid)`).
///
/// @param fs       FsContext.
/// @param args     `(fid)`.
/// @param outs     Output slot for the boolean status.
/// @param mr       Memory resource (nullptr -> process default).
/// @see fgetl, fgets
void feof(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Last I/O error for a fid (`[msg, code] = ferror(fid [, 'clear'])`).
///
/// @param fs       FsContext.
/// @param args     `(fid [, 'clear'])`.
/// @param outs     Output slots (`1` = msg, `2` = `[msg, code]`).
/// @param mr       Memory resource (nullptr -> process default).
void ferror(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Current byte position in a file (`pos = ftell(fid)`).
///
/// @param fs       FsContext.
/// @param args     `(fid)`.
/// @param outs     Output slot for the byte offset.
/// @param mr       Memory resource (nullptr -> process default).
/// @see fseek, frewind
void ftell(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Reposition a file pointer (`status = fseek(fid, offset, origin)`).
///
/// `origin` is `'bof'`, `'cof'`, `'eof'`, or the corresponding
/// numeric codes (-1, 0, 1).
///
/// @param fs       FsContext.
/// @param args     `(fid, offset, origin)`.
/// @param outs     Output slot for the status code.
/// @param mr       Memory resource (nullptr -> process default).
/// @see ftell, frewind
void fseek(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Rewind a file pointer to the beginning (`frewind(fid)`).
///
/// Equivalent to `fseek(fid, 0, 'bof')`.
///
/// @param fs       FsContext.
/// @param args     `(fid)`.
/// @param outs     Unused output slot.
/// @param mr       Memory resource (nullptr -> process default).
/// @see fseek
void frewind(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

// ── Binary I/O ───────────────────────────────────────────────────────

/// @brief Read raw binary data (`A = fread(fid, size, precision, machineformat)`).
///
/// `size` may be `Inf` (read all remaining) or `[m n]` (matrix-shaped
/// output). `precision` selects the raw binary format;
/// `machineformat` picks big/little-endian.
///
/// @param fs       FsContext.
/// @param args     `(fid [, size [, precision [, machineformat]]])`.
/// @param outs     Output slot(s) (`1` = array, `2` = `[array, count]`).
/// @param mr       Memory resource (nullptr -> process default).
/// @see fwrite
void fread(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @brief Write raw binary data (`count = fwrite(fid, array, precision, machineformat)`).
///
/// Writes a `Value` as a packed binary stream into the fid's buffer.
///
/// @param fs       FsContext.
/// @param args     `(fid, array [, precision [, machineformat]])`.
/// @param outs     Output slot for the count of items written.
/// @param mr       Memory resource (nullptr -> process default).
/// @see fread
void fwrite(FsContext &fs, keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @}
} // namespace numkit::io
