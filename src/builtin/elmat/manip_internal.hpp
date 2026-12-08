// src/builtin/elmat/manip_internal.hpp — private shared declarations across elmat manip TUs.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <numkit/value/value.hpp>

namespace numkit::builtin::detail {

inline bool isCellOrString(ValueType t) noexcept
{
    return t == ValueType::CELL || t == ValueType::STRING;
}

inline Value makeCellOrString(ValueType t, keel::usize rows, keel::usize cols,
                              keel::Allocator *mr)
{
    return (t == ValueType::STRING) ? Value::stringArray(rows, cols, mr)
                                    : Value::cell(rows, cols, mr);
}

inline void copyCellElem(Value &dst, keel::usize dstIdx, const Value &src, keel::usize srcIdx)
{
    if (src.type() == ValueType::STRING)
        dst.stringElemSet(dstIdx, src.stringElem(srcIdx));
    else
        dst.cellAt(dstIdx) = src.cellAt(srcIdx);
}

Value flipCellStr(const Value &x, keel::i32 axis, const char *fn, keel::Allocator *mr);
Value flipNDAlongAxis(const Value &x, keel::i32 axis, const char *fn, keel::Allocator *mr);

} // namespace numkit::builtin::detail
