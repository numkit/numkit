/// @file cell.hpp
/// @ingroup group_datatypes
// toolboxes/builtin/include/numkit/builtin/language/cells/cell.hpp
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <numkit/value/fn_handle.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

/// @addtogroup group_datatypes
/// @{

class Engine;
}

namespace numkit::runtime {

void registerCellsRuntime(Engine &engine);
void registerCellfunCallbackBuiltin(Engine &engine);

/// @brief Square cell array (`c = cell(n)`).
///
/// `cell(n)` builds an `n × n` cell of empty matrices.
///
/// @param n   Side length.
/// @param mr  Memory resource (nullptr → process default).
/// @return    `n × n` empty cell array.
/// @see cell(rows, cols, mr), cell(rows, cols, pages, mr)
[[nodiscard]] Value cell(keel::usize n, keel::Allocator *mr = nullptr);

/// @brief Rectangular cell array (`c = cell(rows, cols)`).
///
/// @param rows  Number of rows.
/// @param cols  Number of columns.
/// @param mr    Memory resource (nullptr → process default).
/// @return      `rows × cols` empty cell array.
[[nodiscard]] Value cell(keel::usize rows, keel::usize cols, keel::Allocator *mr = nullptr);

/// @brief 3-D cell array (`c = cell(rows, cols, pages)`).
///
/// `pages > 0` produces a 3-D cell; `pages == 0` returns the 2-D form.
///
/// @param rows   Number of rows.
/// @param cols   Number of columns.
/// @param pages  Number of pages (0 → 2-D).
/// @param mr     Memory resource (nullptr → process default).
/// @return       Empty cell array.
[[nodiscard]] Value cell(keel::usize rows, keel::usize cols, keel::usize pages, keel::Allocator *mr = nullptr);

/// @brief Apply a callback to each cell
/// (`y = cellfun(fn, c, uniformOutput)`).
///
/// The callback is invoked once per cell with a 1-element `args`
/// holding `c.cellAt(i)` and writes a single Value into `outs[0]`.
///
/// `uniformOutput = true` packs scalar results into a numeric or
/// LOGICAL array of the same shape as `c` (type chosen from the
/// first result). `uniformOutput = false` packs results into a cell
/// of the same shape.
///
/// Engine-side fast path for built-in handles (`@numel`,
/// `@isempty`, `@sum`, `@class`, …) is handled by the engine
/// adapter — it pre-resolves to a direct C++ helper and wraps that
/// in the same callback signature before calling this function.
///
/// @param fn             Callback.
/// @param c              Cell array input.
/// @param uniformOutput  See above.
/// @param mr             Memory resource (nullptr → process default).
/// @return               Per-cell results (shape depends on
///                       `uniformOutput`).
/// @throws Error         Non-cell `c`, or non-scalar result in
///                       uniform mode.
[[nodiscard]] Value cellfun(FnHandle fn, const Value &c, bool uniformOutput,
              keel::Allocator *mr = nullptr);

/// @brief Wrap each element in a scalar cell (`c = num2cell(A)`).
///
/// @param x   Input array.
/// @param mr  Memory resource (nullptr → process default).
/// @return    Cell array of the same shape, each cell holding one element.
/// @see cell2mat
[[nodiscard]] Value num2cell(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Concatenate cells into a matrix (`A = cell2mat(c)`).
///
/// Fast path for cells of DOUBLE scalars; general case is `horzcat`
/// of each row followed by `vertcat`.
///
/// @param c   Cell array (each cell numeric, shape-compatible).
/// @param mr  Memory resource (nullptr → process default).
/// @return    Concatenated matrix.
/// @see num2cell, mat2cell
[[nodiscard]] Value cell2mat(const Value &c, keel::Allocator *mr = nullptr);

/// @brief Test whether a cell array holds only char rows
/// (`tf = iscellstr(c)`).
///
/// @param c   Input Value.
/// @param mr  Memory resource (nullptr → process default).
/// @return    LOGICAL scalar.
[[nodiscard]] Value iscellstr(const Value &c, keel::Allocator *mr = nullptr);

/// @brief Convert to cell-of-strings (`c = cellstr(x)`).
///
/// - Char row → `1 × 1` cell containing the row.
/// - String array → `N × 1` cell of strings.
/// - Cell-of-strings → identity passthrough.
///
/// @param x   Input Value.
/// @param mr  Memory resource (nullptr → process default).
/// @return    Cell-of-strings.
[[nodiscard]] Value cellstr(const Value &x, keel::Allocator *mr = nullptr);

/// @brief Split a matrix into a cell array of blocks
/// (`c = mat2cell(A, R, C)`).
///
/// Vector input: split into a `1 × N` cell where element `i` is
/// `A(..., R(i))`. 2-D input: split rows by `R` and columns by `C`.
/// `sum(R) == size(A, 1)`, `sum(C) == size(A, 2)`. Block `(i, j)`
/// has shape `R(i) × C(j)`.
///
/// @param x         Input matrix.
/// @param rowSizes  Row partition sizes (non-negative vector).
/// @param colSizes  Column partition sizes (`Value::Empty` for vector mode).
/// @param mr        Memory resource (nullptr → process default).
/// @return          Cell array of blocks.
/// @throws Error  Partition sums don't match input size
///                (`m:mat2cell:rowSum` / `m:mat2cell:colSum`).
/// @see cell2mat
[[nodiscard]] Value mat2cell(const Value &x, const Value &rowSizes,
               const Value &colSizes = Value::Empty,
               keel::Allocator *mr = nullptr);


/// @}
} // namespace numkit::runtime
