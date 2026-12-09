// src/builtin/datatypes/validateattributes.cpp
//
// Engine-free validateattributes implementation.

#include <keel/arena.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/builtin/datatypes.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::builtin {

namespace {

bool matchesClassSpec(const Value &val, keel::StringRef cls)
{
    if (cls.equals_ignore_ascii_case("numeric"))
        return val.isNumeric();
    if (cls.equals_ignore_ascii_case("float"))
        return isFloatType(val.type());
    if (cls.equals_ignore_ascii_case("double"))
        return val.type() == ValueType::DOUBLE || val.type() == ValueType::COMPLEX;
    if (cls.equals_ignore_ascii_case("single"))
        return val.type() == ValueType::SINGLE || val.type() == ValueType::COMPLEX_SINGLE;
    if (cls.equals_ignore_ascii_case("integer"))
        return isIntegerType(val.type());
    if (cls.equals_ignore_ascii_case("int8"))
        return val.type() == ValueType::INT8;
    if (cls.equals_ignore_ascii_case("int16"))
        return val.type() == ValueType::INT16;
    if (cls.equals_ignore_ascii_case("int32"))
        return val.type() == ValueType::INT32;
    if (cls.equals_ignore_ascii_case("int64"))
        return val.type() == ValueType::INT64;
    if (cls.equals_ignore_ascii_case("uint8"))
        return val.type() == ValueType::UINT8;
    if (cls.equals_ignore_ascii_case("uint16"))
        return val.type() == ValueType::UINT16;
    if (cls.equals_ignore_ascii_case("uint32"))
        return val.type() == ValueType::UINT32;
    if (cls.equals_ignore_ascii_case("uint64"))
        return val.type() == ValueType::UINT64;
    if (cls.equals_ignore_ascii_case("logical"))
        return val.isLogical();
    if (cls.equals_ignore_ascii_case("char"))
        return val.isChar();
    if (cls.equals_ignore_ascii_case("string"))
        return val.isString();
    if (cls.equals_ignore_ascii_case("cell"))
        return val.isCell();
    if (cls.equals_ignore_ascii_case("struct"))
        return val.isStruct();
    if (cls.equals_ignore_ascii_case("function_handle"))
        return val.isFuncHandle();
    if (val.isObject())
        return val.objectClassNameRef().equals_ignore_ascii_case(cls);
    return keel::StringRef(mtypeName(val.type())).equals_ignore_ascii_case(cls);
}

keel::String formatValidatePrefix(keel::StringRef funcName, keel::StringRef varName,
                                  keel::i64 argIndex)
{
    keel::String out;
    if (!funcName.empty()) {
        out.append("Expected ");
        if (!varName.empty()) {
            out.append(varName);
        } else if (argIndex > 0) {
            out.append(keel::format("input number {}", argIndex));
        } else {
            out.append("input");
        }
        out.append(" in ");
        out.append(funcName);
        out.append(" ");
    } else if (!varName.empty()) {
        out.append(keel::format("Expected {} ", varName));
    } else if (argIndex > 0) {
        out.append(keel::format("Expected input number {} ", argIndex));
    } else {
        out.append("Expected input ");
    }
    return out;
}

[[noreturn]] void throwValidateAttrError(keel::StringRef prefix, keel::StringRef detail,
                                         keel::StringRef idSuffix)
{
    throw Error(keel::format("{}{}", prefix, detail), 0, 0, "validateattributes", "",
                keel::format("numkit:validateattributes:{}", idSuffix));
}

bool isNumericOrLogical(const Value &val) noexcept
{
    return val.isNumeric() || val.isLogical();
}

} // namespace

void validateattributes(const Value &val, const Value &classes, const Value &attrs,
                        const Value &arg4, const Value &arg5, const Value &arg6,
                        keel::Allocator *mr)
{
    keel::String funcName;
    keel::String varName;
    keel::i64 argIndex = 0;

    if (!arg4.isUnset()) {
        if (arg5.isUnset() && arg6.isUnset() && arg4.isNumeric() && arg4.isScalar()) {
            argIndex = static_cast<keel::i64>(arg4.toScalar());
        } else if (arg4.isText()) {
            funcName = arg4.toString();
        } else if (!arg4.isEmpty()) {
            throw Error("validateattributes: fourth argument must be a function name or argument index",
                        0, 0, "validateattributes", "", "numkit:validateattributes:badInput");
        }
    }
    if (!arg5.isUnset()) {
        if (arg5.isText()) {
            varName = arg5.toString();
        } else if (!arg5.isEmpty()) {
            throw Error("validateattributes: fifth argument must be a variable name",
                        0, 0, "validateattributes", "", "numkit:validateattributes:badInput");
        }
    }
    if (!arg6.isUnset()) {
        if (!arg6.isNumeric() || !arg6.isScalar()) {
            throw Error("validateattributes: argument index must be a positive integer scalar",
                        0, 0, "validateattributes", "", "numkit:validateattributes:badInput");
        }
        argIndex = static_cast<keel::i64>(arg6.toScalar());
    }

    const keel::String prefix = formatValidatePrefix(funcName, varName, argIndex);

    // 1. Validate classes (empty cell/string accepts any class).
    if (!classes.isEmpty()) {
        bool classOk = false;
        if (classes.isCell()) {
            for (keel::usize i = 0; i < classes.numel(); ++i) {
                const Value &elem = classes.cellAt(i);
                if (!elem.isText()) {
                    throw Error("validateattributes: classes must be a cell array of character vectors or string array",
                                0, 0, "validateattributes", "", "numkit:validateattributes:badClasses");
                }
                if (matchesClassSpec(val, elem.toString())) {
                    classOk = true;
                    break;
                }
            }
        } else if (classes.isString()) {
            for (keel::usize i = 0; i < classes.numel(); ++i) {
                if (matchesClassSpec(val, classes.stringElemRef(i))) {
                    classOk = true;
                    break;
                }
            }
        } else {
            throw Error("validateattributes: classes must be a cell array of character vectors or string array",
                        0, 0, "validateattributes", "", "numkit:validateattributes:badClasses");
        }
        if (!classOk) {
            throwValidateAttrError(prefix, "to be one of the expected classes.", "invalidType");
        }
    }

    // 2. Validate attributes.
    if (attrs.isEmpty())
        return;

    const bool attrsIsCell = attrs.isCell();
    const bool attrsIsString = attrs.isString();
    if (!attrsIsCell && !attrsIsString) {
        throw Error("validateattributes: attributes must be a cell array or string array",
                    0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    bool haveValD = false;
    keel::ArrayRef<keel::f64> valD;
    auto getValD = [&]() -> keel::ArrayRef<keel::f64> {
        if (!haveValD) {
            valD = val.viewDouble(scratch);
            haveValD = true;
        }
        return valD;
    };

    const keel::usize nAttrs = attrs.numel();
    for (keel::usize i = 0; i < nAttrs; ++i) {
        keel::String attrName;
        if (attrsIsCell) {
            const Value &elem = attrs.cellAt(i);
            if (!elem.isText()) {
                throw Error("validateattributes: attribute name must be a string or character vector",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            attrName = elem.toString();
        } else {
            attrName = attrs.stringElem(i);
        }
        const keel::StringRef a = attrName.as_ref();

        // ── Shape / size attributes ──
        if (a.equals_ignore_ascii_case("2d")) {
            if (val.dims().ndims() > 2)
                throwValidateAttrError(prefix, "to be two-dimensional.", "expected2D");
        } else if (a.equals_ignore_ascii_case("3d")) {
            if (val.dims().ndims() > 3)
                throwValidateAttrError(prefix, "to be at most three-dimensional.", "expected3D");
        } else if (a.equals_ignore_ascii_case("column")) {
            if (val.dims().ndims() != 2 || val.dims().cols() != 1)
                throwValidateAttrError(prefix, "to be a column vector.", "expectedColumn");
        } else if (a.equals_ignore_ascii_case("row")) {
            if (val.dims().ndims() != 2 || val.dims().rows() != 1)
                throwValidateAttrError(prefix, "to be a row vector.", "expectedRow");
        } else if (a.equals_ignore_ascii_case("scalar")) {
            if (!val.isScalar())
                throwValidateAttrError(prefix, "to be a scalar.", "expectedScalar");
        } else if (a.equals_ignore_ascii_case("vector")) {
            if (val.dims().ndims() != 2
                || (val.dims().rows() != 1 && val.dims().cols() != 1))
                throwValidateAttrError(prefix, "to be a vector.", "expectedVector");
        } else if (a.equals_ignore_ascii_case("square")) {
            if (val.dims().ndims() != 2 || val.dims().rows() != val.dims().cols())
                throwValidateAttrError(prefix, "to be a square matrix.", "expectedSquare");
        } else if (a.equals_ignore_ascii_case("nonempty")) {
            if (val.isEmpty())
                throwValidateAttrError(prefix, "to be nonempty.", "expectedNonempty");
        } else if (a.equals_ignore_ascii_case("nonsparse")) {
            // Dense storage in numkit; always nonsparse.
        } else if (a.equals_ignore_ascii_case("scalartext")) {
            const bool ok = (val.isChar() && (val.isEmpty() || (val.dims().ndims() == 2 && val.dims().rows() == 1)))
                            || (val.isString() && val.isScalar());
            if (!ok)
                throwValidateAttrError(prefix, "to be a character vector or string scalar.", "expectedScalarText");
        } else if (a.equals_ignore_ascii_case("size")) {
            if (!attrsIsCell || i + 1 >= nAttrs) {
                throw Error("validateattributes: 'size' attribute requires a size vector",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            const Value &szVal = attrs.cellAt(++i);
            if (!szVal.isNumeric()) {
                throw Error("validateattributes: 'size' argument must be numeric",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            const keel::ArrayRef<keel::f64> szD = szVal.viewDouble(scratch);
            const keel::usize k = szD.size();
            if (static_cast<keel::usize>(val.dims().ndims()) > k)
                throwValidateAttrError(prefix, "to have the expected size.", "incorrectSize");
            for (keel::usize d = 0; d < k; ++d) {
                const keel::f64 expected = szD[d];
                if (keel::is_nan(expected))
                    continue;
                const keel::usize actual = val.dims().dim(static_cast<keel::i32>(d));
                if (static_cast<keel::f64>(actual) != expected)
                    throwValidateAttrError(prefix, "to have the expected size.", "incorrectSize");
            }
        } else if (a.equals_ignore_ascii_case("numel")) {
            if (!attrsIsCell || i + 1 >= nAttrs) {
                throw Error("validateattributes: 'numel' attribute requires a scalar value",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            const Value &nVal = attrs.cellAt(++i);
            if (!nVal.isNumeric() || !nVal.isScalar()) {
                throw Error("validateattributes: 'numel' argument must be a numeric scalar",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            if (static_cast<keel::f64>(val.numel()) != nVal.toScalar())
                throwValidateAttrError(prefix, "to have the expected number of elements.", "incorrectNumel");
        } else if (a.equals_ignore_ascii_case("ncols")) {
            if (!attrsIsCell || i + 1 >= nAttrs) {
                throw Error("validateattributes: 'ncols' attribute requires a scalar value",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            const Value &nVal = attrs.cellAt(++i);
            if (!nVal.isNumeric() || !nVal.isScalar()) {
                throw Error("validateattributes: 'ncols' argument must be a numeric scalar",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            if (static_cast<keel::f64>(val.dims().cols()) != nVal.toScalar())
                throwValidateAttrError(prefix, "to have the expected number of columns.", "incorrectNcols");
        } else if (a.equals_ignore_ascii_case("nrows")) {
            if (!attrsIsCell || i + 1 >= nAttrs) {
                throw Error("validateattributes: 'nrows' attribute requires a scalar value",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            const Value &nVal = attrs.cellAt(++i);
            if (!nVal.isNumeric() || !nVal.isScalar()) {
                throw Error("validateattributes: 'nrows' argument must be a numeric scalar",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            if (static_cast<keel::f64>(val.dims().rows()) != nVal.toScalar())
                throwValidateAttrError(prefix, "to have the expected number of rows.", "incorrectNrows");
        } else if (a.equals_ignore_ascii_case("ndims")) {
            if (!attrsIsCell || i + 1 >= nAttrs) {
                throw Error("validateattributes: 'ndims' attribute requires a scalar value",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            const Value &nVal = attrs.cellAt(++i);
            if (!nVal.isNumeric() || !nVal.isScalar()) {
                throw Error("validateattributes: 'ndims' argument must be a numeric scalar",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            if (static_cast<keel::f64>(val.dims().ndims()) != nVal.toScalar())
                throwValidateAttrError(prefix, "to have the expected number of dimensions.", "incorrectNdims");
        } else if (a.equals_ignore_ascii_case("real")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real.", "expectedReal");
        } else if (a.equals_ignore_ascii_case("finite")) {
            if (isNumericOrLogical(val)) {
                if (val.isComplex()) {
                    const keel::ArrayRef<keel::c64> cd = val.viewComplex(scratch);
                    for (keel::usize k = 0; k < cd.size(); ++k) {
                        if (!keel::is_finite(cd[k].real()) || !keel::is_finite(cd[k].imag()))
                            throwValidateAttrError(prefix, "to be finite.", "expectedFinite");
                    }
                } else {
                    const keel::ArrayRef<keel::f64> vd = getValD();
                    for (keel::usize k = 0; k < vd.size(); ++k) {
                        if (!keel::is_finite(vd[k]))
                            throwValidateAttrError(prefix, "to be finite.", "expectedFinite");
                    }
                }
            }
        } else if (a.equals_ignore_ascii_case("nonnan")) {
            if (isNumericOrLogical(val)) {
                if (val.isComplex()) {
                    const keel::ArrayRef<keel::c64> cd = val.viewComplex(scratch);
                    for (keel::usize k = 0; k < cd.size(); ++k) {
                        if (keel::is_nan(cd[k].real()) || keel::is_nan(cd[k].imag()))
                            throwValidateAttrError(prefix, "to be non-NaN.", "expectedNonNaN");
                    }
                } else {
                    const keel::ArrayRef<keel::f64> vd = getValD();
                    for (keel::usize k = 0; k < vd.size(); ++k) {
                        if (keel::is_nan(vd[k]))
                            throwValidateAttrError(prefix, "to be non-NaN.", "expectedNonNaN");
                    }
                }
            }
        } else if (a.equals_ignore_ascii_case("nonzero")) {
            if (isNumericOrLogical(val)) {
                if (val.isComplex()) {
                    const keel::ArrayRef<keel::c64> cd = val.viewComplex(scratch);
                    for (keel::usize k = 0; k < cd.size(); ++k) {
                        if (cd[k].real() == 0.0 && cd[k].imag() == 0.0)
                            throwValidateAttrError(prefix, "to be nonzero.", "expectedNonZero");
                    }
                } else {
                    const keel::ArrayRef<keel::f64> vd = getValD();
                    for (keel::usize k = 0; k < vd.size(); ++k) {
                        if (vd[k] == 0.0)
                            throwValidateAttrError(prefix, "to be nonzero.", "expectedNonZero");
                    }
                }
            }
        } else if (a.equals_ignore_ascii_case("zero")) {
            if (isNumericOrLogical(val)) {
                if (val.isComplex()) {
                    const keel::ArrayRef<keel::c64> cd = val.viewComplex(scratch);
                    for (keel::usize k = 0; k < cd.size(); ++k) {
                        if (cd[k].real() != 0.0 || cd[k].imag() != 0.0)
                            throwValidateAttrError(prefix, "to be zero.", "expectedZero");
                    }
                } else {
                    const keel::ArrayRef<keel::f64> vd = getValD();
                    for (keel::usize k = 0; k < vd.size(); ++k) {
                        if (vd[k] != 0.0)
                            throwValidateAttrError(prefix, "to be zero.", "expectedZero");
                    }
                }
            }
        } else if (a.equals_ignore_ascii_case("positive")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real and positive.", "expectedPositive");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                for (keel::usize k = 0; k < vd.size(); ++k) {
                    if (!(vd[k] > 0.0))
                        throwValidateAttrError(prefix, "to be positive.", "expectedPositive");
                }
            }
        } else if (a.equals_ignore_ascii_case("nonnegative")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real and nonnegative.", "expectedNonnegative");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                for (keel::usize k = 0; k < vd.size(); ++k) {
                    if (!(vd[k] >= 0.0))
                        throwValidateAttrError(prefix, "to be nonnegative.", "expectedNonnegative");
                }
            }
        } else if (a.equals_ignore_ascii_case("integer")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be integer-valued.", "expectedInteger");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                for (keel::usize k = 0; k < vd.size(); ++k) {
                    if (!keel::is_integer(vd[k]))
                        throwValidateAttrError(prefix, "to be integer-valued.", "expectedInteger");
                }
            }
        } else if (a.equals_ignore_ascii_case("even")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be even.", "expectedEven");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                for (keel::usize k = 0; k < vd.size(); ++k) {
                    const keel::f64 v = vd[k];
                    if (!keel::is_integer(v) || !keel::is_integer(v * 0.5))
                        throwValidateAttrError(prefix, "to be even.", "expectedEven");
                }
            }
        } else if (a.equals_ignore_ascii_case("odd")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be odd.", "expectedOdd");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                for (keel::usize k = 0; k < vd.size(); ++k) {
                    const keel::f64 v = vd[k];
                    if (!keel::is_integer(v) || keel::is_integer(v * 0.5))
                        throwValidateAttrError(prefix, "to be odd.", "expectedOdd");
                }
            }
        } else if (a.equals_ignore_ascii_case("binary")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be binary.", "expectedBinary");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                for (keel::usize k = 0; k < vd.size(); ++k) {
                    const keel::f64 v = vd[k];
                    if (v != 0.0 && v != 1.0)
                        throwValidateAttrError(prefix, "to be binary.", "expectedBinary");
                }
            }
        } else if (a.equals_ignore_ascii_case("increasing")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real and increasing.", "notIncreasing");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                if (!vd.empty() && keel::is_nan(vd[0]))
                    throwValidateAttrError(prefix, "to be strictly increasing.", "notIncreasing");
                for (keel::usize k = 1; k < vd.size(); ++k) {
                    if (!(vd[k] > vd[k - 1]))
                        throwValidateAttrError(prefix, "to be strictly increasing.", "notIncreasing");
                }
            }
        } else if (a.equals_ignore_ascii_case("decreasing")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real and decreasing.", "notDecreasing");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                if (!vd.empty() && keel::is_nan(vd[0]))
                    throwValidateAttrError(prefix, "to be strictly decreasing.", "notDecreasing");
                for (keel::usize k = 1; k < vd.size(); ++k) {
                    if (!(vd[k] < vd[k - 1]))
                        throwValidateAttrError(prefix, "to be strictly decreasing.", "notDecreasing");
                }
            }
        } else if (a.equals_ignore_ascii_case("nondecreasing")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real and nondecreasing.", "notNondecreasing");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                if (!vd.empty() && keel::is_nan(vd[0]))
                    throwValidateAttrError(prefix, "to be nondecreasing.", "notNondecreasing");
                for (keel::usize k = 1; k < vd.size(); ++k) {
                    if (!(vd[k] >= vd[k - 1]))
                        throwValidateAttrError(prefix, "to be nondecreasing.", "notNondecreasing");
                }
            }
        } else if (a.equals_ignore_ascii_case("nonincreasing")) {
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real and nonincreasing.", "notNonincreasing");
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                if (!vd.empty() && keel::is_nan(vd[0]))
                    throwValidateAttrError(prefix, "to be nonincreasing.", "notNonincreasing");
                for (keel::usize k = 1; k < vd.size(); ++k) {
                    if (!(vd[k] <= vd[k - 1]))
                        throwValidateAttrError(prefix, "to be nonincreasing.", "notNonincreasing");
                }
            }
        } else if (a.equals_ignore_ascii_case("diag")) {
            if (val.dims().ndims() != 2)
                throwValidateAttrError(prefix, "to be diagonal.", "expectedDiag");
            if (isNumericOrLogical(val)) {
                const keel::usize nr = val.dims().rows();
                const keel::usize nc = val.dims().cols();
                if (val.isComplex()) {
                    const keel::ArrayRef<keel::c64> cd = val.viewComplex(scratch);
                    for (keel::usize c = 0; c < nc; ++c) {
                        for (keel::usize r = 0; r < nr; ++r) {
                            if (r == c) continue;
                            const keel::c64 v = cd[c * nr + r];
                            if (v.real() != 0.0 || v.imag() != 0.0)
                                throwValidateAttrError(prefix, "to be diagonal.", "expectedDiag");
                        }
                    }
                } else {
                    const keel::ArrayRef<keel::f64> vd = getValD();
                    for (keel::usize c = 0; c < nc; ++c) {
                        for (keel::usize r = 0; r < nr; ++r) {
                            if (r == c) continue;
                            if (vd[c * nr + r] != 0.0)
                                throwValidateAttrError(prefix, "to be diagonal.", "expectedDiag");
                        }
                    }
                }
            }
        } else if (a == ">" || a == ">=" || a == "<" || a == "<=") {
            if (!attrsIsCell || i + 1 >= nAttrs) {
                throw Error("validateattributes: relational attribute requires a numeric scalar bound",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            const Value &bVal = attrs.cellAt(++i);
            if (!bVal.isNumeric() || !bVal.isScalar() || bVal.isComplex()) {
                throw Error("validateattributes: relational bound must be a real numeric scalar",
                            0, 0, "validateattributes", "", "numkit:validateattributes:badAttributes");
            }
            if (val.isComplex())
                throwValidateAttrError(prefix, "to be real.", "expectedReal");
            const keel::f64 b = bVal.toScalar();
            if (isNumericOrLogical(val)) {
                const keel::ArrayRef<keel::f64> vd = getValD();
                for (keel::usize k = 0; k < vd.size(); ++k) {
                    const keel::f64 v = vd[k];
                    bool ok = false;
                    if (a == ">")       ok = (v > b);
                    else if (a == ">=") ok = (v >= b);
                    else if (a == "<")  ok = (v < b);
                    else                ok = (v <= b);
                    if (!ok) {
                        throwValidateAttrError(prefix,
                                               keel::format("to be {} {}.", a, b),
                                               "notInRange");
                    }
                }
            }
        } else {
            throw Error(keel::format("validateattributes: unrecognized attribute '{}'", a),
                        0, 0, "validateattributes", "", "numkit:validateattributes:unknownAttribute");
        }
    }
}

} // namespace numkit::builtin
