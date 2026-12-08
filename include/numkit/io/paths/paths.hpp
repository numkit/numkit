// toolboxes/io/include/numkit/io/paths/paths.hpp
//
// File-name construction utilities.

#pragma once

#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

#include <keel/tuple.h>

#include <numkit/sys/fs_context.hpp>

namespace numkit::io {

/// @addtogroup group_iofun
/// @{

using ::numkit::FsContext;

/// @file paths.hpp
/// @ingroup group_iofun
/// @brief Pure path-string manipulation + host temp-area access.
///
/// `filesep` / `fullfile` / `fileparts` are path-string ops; `tempdir`
/// and `tempname` reach into the host's temp area via the VFS (FsContext).
/// All work on the host's native path conventions.

/// @brief Host path separator (`s = filesep()`).
///
/// Returns the single-character separator: `"\\"` on Windows, `"/"`
/// elsewhere.
///
/// @param mr  Memory resource (nullptr → process default).
/// @return    `1 × 1` CHAR.
/// @see fullfile
[[nodiscard]] Value filesep(keel::Allocator *mr = nullptr);

/// @brief Concatenate path segments (`p = fullfile(parts)`).
///
/// Joins `parts` with @ref filesep. Trailing separators on individual
/// parts are normalised; absolute segments (after the first) are
/// appended literally with a separator, matching the platform convention.
///
/// @param parts  Path segments to join.
/// @param mr     Memory resource (nullptr → process default).
/// @return       CHAR path.
/// @see filesep, fileparts
[[nodiscard]] Value fullfile(keel::ArrayRef<keel::String> parts,
               keel::Allocator *mr = nullptr);
/// @brief Overload accepting non-owning string slices (`p = fullfile(parts)`).
/// @param parts  Path segments to join.
/// @param mr     Memory resource (nullptr → process default).
/// @return       CHAR path.
[[nodiscard]] Value fullfile(keel::ArrayRef<keel::StringRef> parts,
               keel::Allocator *mr = nullptr);

/// @brief Split a path into folder / name / ext
/// (`[folder, name, ext] = fileparts(path)`).
///
/// `ext` includes the leading dot. `folder` has no trailing separator.
///
/// @param path  Input path string.
/// @param mr    Memory resource (nullptr → process default).
/// @return      `(folder, name, ext)` triple of CHAR values.
/// @see fullfile
keel::Tuple<Value, Value, Value>
fileparts(keel::StringRef path,
          keel::Allocator *mr = nullptr);

/// @brief Host temp directory (`d = tempdir()`).
///
/// Includes a trailing separator. Routes through the engine VFS.
///
/// @param fs      Filesystem session (VFS registry + resolver).
/// @param mr      Memory resource (nullptr → process default).
/// @return        CHAR path.
/// @see tempname
[[nodiscard]] Value tempdir(FsContext &fs, keel::Allocator *mr = nullptr);

/// @brief Unique temp file path (`p = tempname()`).
///
/// Returns a path inside @ref tempdir. Does NOT create the file.
/// Uses a process-static counter combined with a random element so
/// consecutive calls don't collide.
///
/// @param fs      Filesystem session (VFS registry + resolver).
/// @param mr      Memory resource (nullptr → process default).
/// @return        CHAR path.
/// @see tempdir
[[nodiscard]] Value tempname(FsContext &fs, keel::Allocator *mr = nullptr);

/// @}
} // namespace numkit::io
