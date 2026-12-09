// runtime/src/saveload_mat.cpp
//
// Binary .mat save/load adapter over keel::matfile (Level 4, Level 5 -v6, Level 5 -v7).

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/matfile.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/core/engine.hpp>
#include <numkit/core/environment.hpp>
#include <numkit/core/types.hpp>
#include <numkit/sys/vfs.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <exception>

namespace numkit::runtime {

struct SaveMatFlags {
    keel::i32 matVersion = 5;
    bool explicitVersion = false;
    bool noCompression = false;
    bool appendMode = false;
    keel::String structVarName;
};

namespace {

Value createMatrix(const Dims &dims, ValueType vt, keel::Allocator *mr)
{
    if (dims.ndims() <= 2) {
        return Value::matrix(dims.rows(), dims.cols(), vt, mr);
    } else if (dims.ndims() == 3) {
        return Value::matrix3d(dims.dim(0), dims.dim(1), dims.dim(2), vt, mr);
    } else {
        keel::usize d[Dims::kMaxRank];
        for (keel::i32 i = 0; i < dims.ndims(); ++i) d[i] = dims.dim(i);
        return Value::matrixND(d, dims.ndims(), vt, mr);
    }
}

Value createComplexMatrix(const Dims &dims, keel::Allocator *mr)
{
    if (dims.ndims() <= 2) {
        return Value::complexMatrix(dims.rows(), dims.cols(), mr);
    } else {
        Value v = createMatrix(dims, ValueType::DOUBLE, mr);
        v.promoteToComplex(mr);
        return v;
    }
}

Value createCell(const Dims &dims, keel::Allocator *mr)
{
    if (dims.ndims() <= 2) {
        return Value::cell(dims.rows(), dims.cols(), mr);
    } else if (dims.ndims() == 3) {
        return Value::cell3D(dims.dim(0), dims.dim(1), dims.dim(2), mr);
    } else {
        keel::usize d[Dims::kMaxRank];
        for (keel::i32 i = 0; i < dims.ndims(); ++i) d[i] = dims.dim(i);
        return Value::cellND(d, dims.ndims(), mr);
    }
}

keel::matfile::MatClass valueTypeToMatClass(ValueType vt) noexcept
{
    switch (vt) {
        case ValueType::DOUBLE:  return keel::matfile::MatClass::Double;
        case ValueType::SINGLE:  return keel::matfile::MatClass::Single;
        case ValueType::INT8:    return keel::matfile::MatClass::Int8;
        case ValueType::UINT8:   return keel::matfile::MatClass::Uint8;
        case ValueType::INT16:   return keel::matfile::MatClass::Int16;
        case ValueType::UINT16:  return keel::matfile::MatClass::Uint16;
        case ValueType::INT32:   return keel::matfile::MatClass::Int32;
        case ValueType::UINT32:  return keel::matfile::MatClass::Uint32;
        case ValueType::INT64:   return keel::matfile::MatClass::Int64;
        case ValueType::UINT64:  return keel::matfile::MatClass::Uint64;
        case ValueType::LOGICAL: return keel::matfile::MatClass::Logical;
        case ValueType::CHAR:    return keel::matfile::MatClass::Char;
        case ValueType::COMPLEX:        return keel::matfile::MatClass::Double;
        case ValueType::COMPLEX_SINGLE: return keel::matfile::MatClass::Single;
        case ValueType::CELL:    return keel::matfile::MatClass::Cell;
        case ValueType::STRUCT:  return keel::matfile::MatClass::Struct;
        case ValueType::OBJECT:  return keel::matfile::MatClass::Object;
        default:                 return keel::matfile::MatClass::Double;
    }
}

ValueType matClassToValueType(keel::matfile::MatClass kind) noexcept
{
    switch (kind) {
        case keel::matfile::MatClass::Double:  return ValueType::DOUBLE;
        case keel::matfile::MatClass::Single:  return ValueType::SINGLE;
        case keel::matfile::MatClass::Int8:    return ValueType::INT8;
        case keel::matfile::MatClass::Uint8:   return ValueType::UINT8;
        case keel::matfile::MatClass::Int16:   return ValueType::INT16;
        case keel::matfile::MatClass::Uint16:  return ValueType::UINT16;
        case keel::matfile::MatClass::Int32:   return ValueType::INT32;
        case keel::matfile::MatClass::Uint32:  return ValueType::UINT32;
        case keel::matfile::MatClass::Int64:   return ValueType::INT64;
        case keel::matfile::MatClass::Uint64:  return ValueType::UINT64;
        case keel::matfile::MatClass::Logical: return ValueType::LOGICAL;
        case keel::matfile::MatClass::Char:    return ValueType::CHAR;
        default:                      return ValueType::DOUBLE;
    }
}

keel::matfile::MatArray valueToMatArray(const Value &v, keel::Allocator *alloc)
{
    if (v.type() == ValueType::STRING) {
        if (v.numel() <= 1) {
            return keel::matfile::MatArray::from_string(
                v.numel() == 1 ? v.stringElem(0).as_ref() : keel::StringRef(""), alloc);
        }
        const Dims &d = v.dims();
        keel::usize dimsBuf[Dims::kMaxRank];
        const keel::i32 nd = d.ndims();
        for (keel::i32 i = 0; i < nd; ++i) dimsBuf[i] = d.dim(i);
        keel::matfile::MatArray cell = keel::matfile::MatArray::make_cell(
            keel::ArrayRef<keel::usize>(dimsBuf, keel::as<keel::usize>(nd)), alloc);
        for (keel::usize i = 0; i < v.numel(); ++i) {
            *cell.cell_mut(i) = keel::matfile::MatArray::from_string(v.stringElem(i).as_ref(), alloc);
        }
        return cell;
    }

    if (v.isFuncHandle()) {
        const keel::usize zdims[2] = {0, 0};
        return keel::matfile::MatArray::make_dense(
            keel::matfile::MatClass::Double, keel::ArrayRef<keel::usize>(zdims, 2), false, alloc);
    }

    const Dims &d = v.dims();
    keel::usize dimsBuf[Dims::kMaxRank];
    keel::i32 nd = d.ndims();
    while (nd > 2 && d.dim(nd - 1) == 1) --nd;
    if (nd < 2) nd = 2;
    for (keel::i32 i = 0; i < nd; ++i) dimsBuf[i] = d.dim(i);
    const keel::ArrayRef<keel::usize> dimsRef(dimsBuf, keel::as<keel::usize>(nd));
    const keel::usize numElems = d.numel();

    if (v.type() == ValueType::CELL) {
        keel::matfile::MatArray cell = keel::matfile::MatArray::make_cell(dimsRef, alloc);
        for (keel::usize i = 0; i < numElems; ++i) {
            *cell.cell_mut(i) = valueToMatArray(v.cellAt(i), alloc);
        }
        return cell;
    }

    if (v.type() == ValueType::STRUCT || v.type() == ValueType::OBJECT) {
        keel::Array<keel::String> fnames(alloc);
        if (v.type() == ValueType::OBJECT) {
            if (const auto *st = v.objectStateConst()) {
                fnames.reserve(st->props.size());
                for (auto [key, val] : st->props) {
                    (void)val;
                    fnames.push_back(key.clone(alloc));
                }
                keel::sort(fnames);
            }
        } else {
            auto fnOrder = v.fieldNamesInOrder();
            fnames.reserve(fnOrder.size());
            for (const auto &fn : fnOrder) fnames.push_back(fn.clone(alloc));
        }

        keel::Array<keel::StringRef> fnameRefs(alloc);
        fnameRefs.reserve(fnames.size());
        for (keel::usize fi = 0; fi < fnames.size(); ++fi) fnameRefs.push_back(fnames[fi].as_ref());

        keel::matfile::MatArray out = (v.type() == ValueType::OBJECT)
            ? keel::matfile::MatArray::make_object(v.objectClassNameRef(), dimsRef,
                                          keel::ArrayRef<keel::StringRef>(fnameRefs.data(), fnameRefs.size()), alloc)
            : keel::matfile::MatArray::make_struct(dimsRef,
                                          keel::ArrayRef<keel::StringRef>(fnameRefs.data(), fnameRefs.size()), alloc);

        for (keel::usize ei = 0; ei < numElems; ++ei) {
            for (keel::usize fi = 0; fi < fnames.size(); ++fi) {
                Value fval;
                if (v.type() == ValueType::OBJECT) {
                    if (const auto *st = v.objectStateAt(ei)) {
                        if (const Value *fv = st->props.get(fnames[fi])) fval = *fv;
                    }
                } else if (v.isStructArray()) {
                    const auto &m = v.structArrayElem(ei);
                    if (const Value *fv = m.get(fnames[fi])) fval = *fv;
                } else {
                    const auto &m = v.structFields();
                    if (const Value *fv = m.get(fnames[fi])) fval = *fv;
                }
                *out.field_mut(ei, fi) = valueToMatArray(fval, alloc);
            }
        }
        return out;
    }

    if (v.type() == ValueType::CHAR) {
        const keel::StringRef rawStr(v.charData(), numElems);
        if (nd == 2 && dimsBuf[0] == 1) {
            bool nonAscii = false;
            for (keel::usize i = 0; i < numElems; ++i) {
                if (keel::as<keel::u8>(rawStr[i]) >= 0x80u) {
                    nonAscii = true;
                    break;
                }
            }
            if (nonAscii) return keel::matfile::MatArray::from_utf8(rawStr, alloc);
        }
        return keel::matfile::MatArray::from_ascii(dimsRef, rawStr, alloc);
    }

    if (v.type() == ValueType::COMPLEX) {
        return keel::matfile::MatArray::from_c64(dimsRef, keel::ArrayRef<keel::c64>(v.complexData(), numElems), alloc);
    }

    if (v.type() == ValueType::COMPLEX_SINGLE) {
        return keel::matfile::MatArray::from_c32(dimsRef, keel::ArrayRef<keel::c32>(v.complexSingleData(), numElems), alloc);
    }

    if (v.type() == ValueType::LOGICAL) {
        return keel::matfile::MatArray::from_logical(dimsRef, keel::ArrayRef<keel::u8>(v.logicalData(), numElems), alloc);
    }

    keel::matfile::MatArray out = keel::matfile::MatArray::make_dense(valueTypeToMatClass(v.type()), dimsRef, false, alloc);
    if (v.rawBytes() > 0 && out.data.size() >= v.rawBytes()) {
        keel::mem_copy(out.data.data(), v.rawData(), v.rawBytes());
    }
    return out;
}

keel::f64 readMatScalarAsDouble(const keel::matfile::MatArray &arr, const keel::Array<keel::u8> &buf, keel::usize idx) noexcept
{
    switch (arr.kind) {
        case keel::matfile::MatClass::Double:
            return reinterpret_cast<const keel::f64 *>(buf.data())[idx];
        case keel::matfile::MatClass::Single:
            return keel::as<keel::f64>(reinterpret_cast<const keel::f32 *>(buf.data())[idx]);
        case keel::matfile::MatClass::Int8:
            return keel::as<keel::f64>(reinterpret_cast<const keel::i8 *>(buf.data())[idx]);
        case keel::matfile::MatClass::Uint8:
        case keel::matfile::MatClass::Logical:
            return keel::as<keel::f64>(buf[idx]);
        case keel::matfile::MatClass::Int16:
            return keel::as<keel::f64>(reinterpret_cast<const keel::i16 *>(buf.data())[idx]);
        case keel::matfile::MatClass::Uint16:
            return keel::as<keel::f64>(reinterpret_cast<const keel::u16 *>(buf.data())[idx]);
        case keel::matfile::MatClass::Int32:
            return keel::as<keel::f64>(reinterpret_cast<const keel::i32 *>(buf.data())[idx]);
        case keel::matfile::MatClass::Uint32:
            return keel::as<keel::f64>(reinterpret_cast<const keel::u32 *>(buf.data())[idx]);
        case keel::matfile::MatClass::Int64:
            return keel::as<keel::f64>(reinterpret_cast<const keel::i64 *>(buf.data())[idx]);
        case keel::matfile::MatClass::Uint64:
            return keel::as<keel::f64>(reinterpret_cast<const keel::u64 *>(buf.data())[idx]);
        default:
            return 0.0;
    }
}

Value matArrayToValue(const keel::matfile::MatArray &arr, keel::Allocator *mr)
{
    if (arr.rank() > keel::as<keel::usize>(Dims::kMaxRank)) {
        throw Error("load: MAT5 array rank exceeds maximum supported rank");
    }
    const keel::i32 nd = arr.rank() < 2 ? 2 : keel::as<keel::i32>(arr.rank());
    keel::usize d[Dims::kMaxRank];
    for (keel::i32 i = 0; i < nd; ++i) {
        d[i] = (keel::as<keel::usize>(i) < arr.rank()) ? arr.dims[keel::as<keel::usize>(i)] : keel::usize{1};
    }
    const Dims shape(d, nd);
    const keel::usize numElems = shape.numel();

    if (arr.kind == keel::matfile::MatClass::Cell) {
        Value result = createCell(shape, mr);
        for (keel::usize i = 0; i < numElems; ++i) {
            if (auto c = arr.cell(i)) {
                result.cellAt(i) = matArrayToValue(*c, mr);
            }
        }
        return result;
    }

    if (arr.kind == keel::matfile::MatClass::Struct) {
        Value result;
        if (numElems == 1 && shape.ndims() <= 2) {
            result = Value::structure(mr);
        } else if (shape.ndims() <= 2) {
            result = Value::structArray(shape.rows(), shape.cols(), mr);
        } else {
            result = Value::structArray(0, 0, mr);
            result.resizeND(d, nd, mr);
        }
        const auto fnames = arr.field_names();
        for (keel::usize fi = 0; fi < fnames.size(); ++fi) {
            if (numElems == 0) {
                result.setFieldAll(fnames[fi], Value{});
            } else {
                for (keel::usize ei = 0; ei < numElems; ++ei) {
                    if (auto fv = arr.field(ei, fi)) {
                        result.setField(ei, fnames[fi], matArrayToValue(*fv, mr));
                    }
                }
            }
        }
        return result;
    }

    if (arr.kind == keel::matfile::MatClass::Object) {
        auto *res = mr ? mr : keel::default_allocator();
        const keel::String className = keel::String::from(arr.object_class_name(), res);
        const auto fnames = arr.field_names();
        if (numElems == 0) {
            return Value::objectArray(className, shape, keel::Array<keel::Arc<ObjectState>>(res), false, mr);
        }
        if (numElems == 1 && shape.ndims() <= 2) {
            auto st = keel::make_arc_in<ObjectState>(res, res);
            for (keel::usize fi = 0; fi < fnames.size(); ++fi) {
                if (auto fv = arr.field(0, fi)) {
                    st->props.put(fnames[fi].clone(res), matArrayToValue(*fv, mr));
                }
            }
            return Value::object(className, keel::move(st), false, mr);
        }
        keel::Array<keel::Arc<ObjectState>> states(res);
        states.reserve(numElems);
        for (keel::usize ei = 0; ei < numElems; ++ei) {
            auto st = keel::make_arc_in<ObjectState>(res, res);
            for (keel::usize fi = 0; fi < fnames.size(); ++fi) {
                if (auto fv = arr.field(ei, fi)) {
                    st->props.put(fnames[fi].clone(res), matArrayToValue(*fv, mr));
                }
            }
            states.push_back(keel::move(st));
        }
        return Value::objectArray(className, shape, keel::move(states), false, mr);
    }

    if (arr.kind == keel::matfile::MatClass::Sparse) {
        const keel::usize nrows = shape.rows();
        const keel::usize ncols = shape.cols();
        if (!arr.composite || arr.composite->sparse_jc.size() < ncols + 1u) {
            return createMatrix(shape, ValueType::DOUBLE, mr);
        }
        const auto &ir = arr.composite->sparse_ir;
        const auto &jc = arr.composite->sparse_jc;
        const keel::usize nnz = keel::as<keel::usize>(jc[ncols]);
        const bool isLogicalSparse = (nnz > 0u && arr.data.size() == nnz && !arr.is_complex);

        if (isLogicalSparse) {
            Value result = createMatrix(shape, ValueType::LOGICAL, mr);
            keel::u8 *dst = result.logicalDataMut();
            for (keel::usize col = 0u; col < ncols; ++col) {
                for (keel::u32 k = jc[col]; k < jc[col + 1u] && keel::as<keel::usize>(k) < ir.size(); ++k) {
                    const keel::usize row = keel::as<keel::usize>(ir[keel::as<keel::usize>(k)]);
                    if (row < nrows) dst[col * nrows + row] = (arr.data[keel::as<keel::usize>(k)] != 0u) ? 1u : 0u;
                }
            }
            return result;
        }

        if (arr.is_complex) {
            Value result = createComplexMatrix(shape, mr);
            keel::c64 *dst = result.complexDataMut();
            const auto *rePtr = reinterpret_cast<const keel::f64 *>(arr.data.data());
            const auto *imPtr = reinterpret_cast<const keel::f64 *>(arr.imag_data.data());
            const keel::usize reCnt = arr.data.size() / sizeof(keel::f64);
            const keel::usize imCnt = arr.imag_data.size() / sizeof(keel::f64);
            for (keel::usize col = 0u; col < ncols; ++col) {
                for (keel::u32 k = jc[col]; k < jc[col + 1u] && keel::as<keel::usize>(k) < ir.size(); ++k) {
                    const keel::usize ki = keel::as<keel::usize>(k);
                    const keel::usize row = keel::as<keel::usize>(ir[ki]);
                    if (row < nrows) {
                        dst[col * nrows + row] = keel::c64((ki < reCnt) ? rePtr[ki] : 0.0,
                                                           (ki < imCnt) ? imPtr[ki] : 0.0);
                    }
                }
            }
            return result;
        }

        Value result = createMatrix(shape, ValueType::DOUBLE, mr);
        keel::f64 *dst = result.doubleDataMut();
        const auto *rePtr = reinterpret_cast<const keel::f64 *>(arr.data.data());
        const keel::usize reCnt = arr.data.size() / sizeof(keel::f64);
        for (keel::usize col = 0u; col < ncols; ++col) {
            for (keel::u32 k = jc[col]; k < jc[col + 1u] && keel::as<keel::usize>(k) < ir.size(); ++k) {
                const keel::usize ki = keel::as<keel::usize>(k);
                const keel::usize row = keel::as<keel::usize>(ir[ki]);
                if (row < nrows && ki < reCnt) dst[col * nrows + row] = rePtr[ki];
            }
        }
        return result;
    }

    if (arr.kind == keel::matfile::MatClass::Char) {
        const auto u16s = arr.as_utf16();
        if (shape.ndims() == 2 && shape.rows() == 1) {
            bool nonAscii = false;
            for (keel::usize i = 0; i < u16s.size(); ++i) {
                if (u16s[i] >= 0x80u) {
                    nonAscii = true;
                    break;
                }
            }
            if (nonAscii) return Value::fromString(arr.to_utf8(mr), mr);
        }
        Value result = createMatrix(shape, ValueType::CHAR, mr);
        char *out = result.charDataMut();
        const keel::usize n = keel::min(numElems, u16s.size());
        for (keel::usize i = 0; i < n; ++i) out[i] = keel::as<char>(u16s[i] & 0xFFu);
        return result;
    }

    if (arr.is_complex) {
        if (arr.kind == keel::matfile::MatClass::Single) {
            Value result = createMatrix(shape, ValueType::COMPLEX_SINGLE, mr);
            if (numElems > 0u) {
                if (arr.as_f32().size() >= numElems) {
                    (void)arr.to_c32_into(keel::MutArrayRef<keel::c32>(result.complexSingleDataMut(), numElems));
                } else {
                    const keel::ArrayRef<keel::f32> re = arr.as_f32();
                    const keel::ArrayRef<keel::f32> im = arr.imag_f32();
                    keel::c32 *cdata = result.complexSingleDataMut();
                    for (keel::usize i = 0; i < re.size(); ++i) {
                        cdata[i] = keel::c32(re[i], (i < im.size()) ? im[i] : 0.0f);
                    }
                }
            }
            return result;
        }
        Value result = createComplexMatrix(shape, mr);
        auto *cdata = result.complexDataMut();
        for (keel::usize i = 0; i < numElems; ++i) {
            cdata[i] = keel::c64(readMatScalarAsDouble(arr, arr.data, i),
                                 readMatScalarAsDouble(arr, arr.imag_data, i));
        }
        return result;
    }

    const ValueType vt = matClassToValueType(arr.kind);
    Value result = createMatrix(shape, vt, mr);
    const keel::usize copyBytes = keel::min(result.rawBytes(), arr.data.size());
    if (copyBytes > 0) {
        keel::mem_copy(result.rawDataMut(), arr.data.data(), copyBytes);
    }
    return result;
}

} // anonymous namespace

// ============================================================================
// Public saveMat & loadMat API
// ============================================================================

void saveMat(Engine &engine, Environment &env,
             keel::StringRef filename,
             keel::ArrayRef<keel::String> varnames,
             const SaveMatFlags &flags)
{
    auto resolved = engine.resolvePath(filename);
    if (!resolved.fs)
        throw Error(keel::format("save: cannot resolve '{}'", filename));

    keel::Allocator *mr = engine.allocator();
    keel::Array<keel::matfile::MatVar> vars(mr);

    keel::matfile::MatVersion targetVer = keel::matfile::MatVersion::V6;
    if (flags.matVersion == 4) {
        targetVer = keel::matfile::MatVersion::V4;
    } else if (flags.matVersion == 7) {
        targetVer = keel::matfile::MatVersion::V7;
    } else if (flags.matVersion == 73) {
        targetVer = keel::matfile::MatVersion::V73;
    }

    // If `-append` is requested and the destination `.mat` file already exists, load & merge!
    if (flags.appendMode && resolved.fs->exists(resolved.path.as_ref())) {
        try {
            keel::String existingBytes = resolved.fs->readFileBytes(resolved.path);
            keel::matfile::MatReadOptions ropts;
            ropts.max_rank = keel::as<keel::usize>(Dims::kMaxRank);
            auto prev = keel::matfile::decode(
                keel::ByteRef(reinterpret_cast<const keel::u8 *>(existingBytes.data()), existingBytes.size()),
                ropts, mr);
            if (prev.is_ok()) {
                if (!flags.explicitVersion) targetVer = prev->version;
                vars = keel::move(prev->vars);
            }
        } catch (...) {
            // Fall through to fresh file write if unreadable
        }
    }

    auto upsertVar = [&](keel::StringRef nm, const Value &val) {
        keel::matfile::MatArray encodedVal = valueToMatArray(val, mr);
        for (keel::usize k = 0; k < vars.size(); ++k) {
            if (vars[k].name.as_ref() == nm) {
                vars[k].value = keel::move(encodedVal);
                return;
            }
        }
        vars.push_back(keel::matfile::MatVar(keel::String::from(nm, mr), keel::move(encodedVal)));
    };

    if (!flags.structVarName.empty()) {
        Value *sv = env.get(flags.structVarName);
        if (!sv || !sv->isStruct() || sv->numel() != 1) {
            throw Error(keel::format("save: '{}' is not a scalar struct", flags.structVarName));
        }
        if (varnames.empty()) {
            const auto &fnames = sv->fieldNamesInOrder();
            for (const auto &fn : fnames) upsertVar(fn.as_ref(), sv->field(fn));
        } else {
            for (const auto &fn : varnames) {
                if (!sv->hasField(fn)) throw Error(keel::format("save: field '{}' not found", fn));
                upsertVar(fn.as_ref(), sv->field(fn));
            }
        }
    } else {
        keel::Array<keel::String> names;
        if (varnames.empty()) {
            names = env.localNames();
        } else {
            names.reserve(varnames.size());
            for (const auto &vn : varnames) names.push_back(vn.clone());
        }
        for (const auto &nm : names) {
            Value *v = env.get(nm);
            if (!v) throw Error(keel::format("save: variable '{}' not found", nm));
            upsertVar(nm.as_ref(), *v);
        }
    }

    keel::matfile::MatWriteOptions opts;
    opts.version = targetVer;
    if (flags.noCompression) opts.compression_level = 0;

    auto encoded = keel::matfile::encode(
        keel::ArrayRef<keel::matfile::MatVar>(vars.data(), vars.size()),
        opts,
        mr);
    if (!encoded.is_ok()) {
        throw Error("save: failed to encode .mat file");
    }

    // Binary channel: MAT bytes contain values >= 0x80 that the text
    // writeFile path would UTF-8-mangle crossing the JS<->WASM boundary.
    const auto &buf = encoded.value();
    resolved.fs->writeFileBytes(
        resolved.path,
        keel::StringRef(reinterpret_cast<const char *>(buf.data()), buf.size()));
}

void loadMat(Engine &engine, Environment &env,
             keel::StringRef filename,
             keel::ArrayRef<keel::String> varnames,
             keel::MutArrayRef<Value> outs)
{
    keel::Allocator *mr = engine.allocator();
    auto resolved = engine.resolvePath(filename);
    if (!resolved.fs)
        throw Error(keel::format("load: cannot resolve '{}'", filename));

    keel::String bytes;
    try {
        bytes = resolved.fs->readFileBytes(resolved.path);
    } catch (const std::exception &e) {
        throw Error(keel::format("load: {}", e.what()));
    }

    if (bytes.size() < 8)
        throw Error("load: file too short or empty");

    keel::matfile::MatReadOptions opts;
    opts.max_rank = keel::as<keel::usize>(Dims::kMaxRank);

    auto decoded = keel::matfile::decode(
        keel::ByteRef(reinterpret_cast<const keel::u8 *>(bytes.data()), bytes.size()),
        opts,
        mr);
    if (!decoded.is_ok()) {
        throw Error("load: invalid or corrupted .mat file");
    }

    Value asStruct;
    if (!outs.empty()) asStruct = Value::structure(mr);

    const auto &file = decoded.value();
    for (keel::usize i = 0; i < file.vars.size(); ++i) {
        const auto &var = file.vars[i];
        if (var.name.empty()) continue;
        if (!varnames.empty()) {
            bool requested = false;
            for (const auto &req : varnames) {
                if (req.as_ref() == var.name.as_ref()) {
                    requested = true;
                    break;
                }
            }
            if (!requested) continue;
        }
        Value val = matArrayToValue(var.value, mr);
        if (!outs.empty()) {
            asStruct.setField(0, var.name, keel::move(val));
        } else {
            env.set(var.name, val);
            engine.assignToCaller(0, var.name, keel::move(val));
        }
    }

    if (!outs.empty()) outs[0] = keel::move(asStruct);
}

} // namespace numkit::runtime
