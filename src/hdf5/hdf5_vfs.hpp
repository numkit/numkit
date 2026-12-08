// modules/numkit/src/builtin/register/hdf5/hdf5_vfs.hpp
//
// Shared VFS <-> keel::hdf5 bridge, Fortran/C dimension adapters, and
// Value <-> HDF5 Datatype marshaling shared by `h5*` and `H5*` APIs.
#pragma once

#include <keel/array.h>
#include <keel/bits.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/hdf5.h>
#include <keel/math.h>
#include <keel/number.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/core/engine.hpp>
#include <numkit/sys/fs_context.hpp>
#include <numkit/sys/vfs.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin::hdf5_detail {

// ReadWriteStore adapter for non-native VirtualFS (e.g. WASM CallbackFS / in-memory FS):
// mutates an in-memory buffer and writes back through `fs->writeFileBytes(path, ...)` on flush/destroy.
class VfsMemoryWriteStore final : public keel::hdf5::ReadWriteStore {
public:
    VfsMemoryWriteStore(numkit::sys::VirtualFS *fs, keel::String path, keel::Array<keel::u8> initial,
                        keel::Allocator *alloc = nullptr) noexcept
        : fs_(fs), path_(keel::move(path)), mem_(keel::move(initial)), alloc_(alloc)
    {
        (void)alloc_;
    }

    ~VfsMemoryWriteStore() noexcept override
    {
        if (dirty_ && fs_) {
            try {
                const keel::ByteRef b = mem_.bytes();
                fs_->writeFileBytes(path_.as_ref(),
                                    keel::StringRef(reinterpret_cast<const char *>(b.data()), b.size()));
                dirty_ = false;
            } catch (...) {
            }
        }
    }

    [[nodiscard]] keel::u64 size() const noexcept override { return mem_.size(); }

    [[nodiscard]] keel::Result<keel::usize> read_at(keel::u64 offset,
                                                    keel::MutByteRef buf) const noexcept override
    {
        return mem_.read_at(offset, buf);
    }

    [[nodiscard]] keel::ByteRef contiguous_view() const noexcept override { return mem_.contiguous_view(); }

    [[nodiscard]] bool is_writable() const noexcept override { return true; }

    [[nodiscard]] keel::Error write_at(keel::u64 offset, keel::ByteRef data) noexcept override
    {
        dirty_ = true;
        return mem_.write_at(offset, data);
    }

    [[nodiscard]] keel::Error truncate(keel::u64 new_size) noexcept override
    {
        dirty_ = true;
        return mem_.truncate(new_size);
    }

    [[nodiscard]] keel::Error flush() noexcept override
    {
        if (!dirty_ || !fs_) return keel::Error::ok();
        try {
            const keel::ByteRef b = mem_.bytes();
            fs_->writeFileBytes(path_.as_ref(),
                                keel::StringRef(reinterpret_cast<const char *>(b.data()), b.size()));
            dirty_ = false;
            return keel::Error::ok();
        } catch (...) {
            return keel::Error{keel::ErrorCode::IoError, 0};
        }
    }

private:
    numkit::sys::VirtualFS *fs_ = nullptr;
    keel::String path_;
    keel::hdf5::MemoryStore mem_;
    keel::Allocator *alloc_ = nullptr;
    bool dirty_ = false;
};

[[noreturn]] inline void throwH5Error(keel::StringRef fnName, keel::StringRef msg,
                                      keel::StringRef errIdSuffix = "hdf5libError")
{
    throw numkit::Error(keel::format("{}: {}", fnName, msg), 0, 0, fnName, "",
                        keel::format("MATLAB:imagesci:{}:{}", fnName, errIdSuffix));
}

[[noreturn]] inline void throwFromKeelError(keel::StringRef fnName, keel::Error err,
                                            keel::StringRef context = {})
{
    keel::StringRef reason = "HDF5 operation failed";
    switch (err.code) {
        case keel::ErrorCode::NotFound:           reason = "object, group, dataset, or attribute not found"; break;
        case keel::ErrorCode::AlreadyExists:      reason = "target already exists"; break;
        case keel::ErrorCode::InvalidArgument:    reason = "invalid argument"; break;
        case keel::ErrorCode::InvalidData:        reason = "invalid or corrupted HDF5 format"; break;
        case keel::ErrorCode::OutOfRange:         reason = "selection or index out of range"; break;
        case keel::ErrorCode::PermissionDenied:   reason = "file is not open for writing"; break;
        case keel::ErrorCode::VerificationFailed: reason = "HDF5 metadata or filter checksum mismatch"; break;
        case keel::ErrorCode::EndOfFile:          reason = "unexpected end of HDF5 file"; break;
        case keel::ErrorCode::NotSupported:       reason = "unsupported HDF5 feature"; break;
        default: break;
    }
    if (!context.empty()) {
        throwH5Error(fnName, keel::format("{} ({})", reason, context));
    }
    throwH5Error(fnName, reason);
}

inline keel::String requireScalarText(const Value &v, keel::StringRef fnName, keel::StringRef argLabel)
{
    if (v.isChar()) {
        return v.toString();
    }
    if (v.isString() && v.numel() == 1) {
        return v.stringElem(0);
    }
    throwH5Error(fnName, keel::format("{} must be a character vector or string scalar", argLabel), "badTextArg");
}

inline bool eqIgnoreCase(keel::StringRef a, keel::StringRef b) noexcept
{
    if (a.size() != b.size()) return false;
    for (keel::usize i = 0; i < a.size(); ++i) {
        keel::u8 ca = keel::as<keel::u8>(a[i]);
        keel::u8 cb = keel::as<keel::u8>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = keel::as<keel::u8>(ca + 32u);
        if (cb >= 'A' && cb <= 'Z') cb = keel::as<keel::u8>(cb + 32u);
        if (ca != cb) return false;
    }
    return true;
}

inline keel::hdf5::File openHdf5Read(CallContext &ctx, keel::StringRef userPath, keel::StringRef fnName,
                                     keel::String *outResolvedPath = nullptr,
                                     const keel::hdf5::FileAccessProps &fapl = {})
{
    auto *mr = ctx.engine->allocator();
    auto resolved = ctx.engine->resolvePath(userPath);
    if (!resolved.fs || !resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error(fnName, keel::format("unable to open file '{}': file does not exist", userPath),
                     "fileOpenError");
    }
    if (outResolvedPath) {
        *outResolvedPath = resolved.path.clone(mr);
    }
    if (resolved.fs->name() == "native") {
        auto fres = keel::hdf5::File::open(resolved.path.as_ref(), keel::hdf5::OpenMode::ReadOnly, fapl, mr);
        if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
        return keel::move(fres.value());
    }
    auto reader = resolved.fs->openRead(resolved.path.as_ref());
    auto fres = keel::hdf5::File::open_owned_reader(keel::move(reader), fapl, mr);
    if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
    return keel::move(fres.value());
}

inline keel::hdf5::File openHdf5ReadWrite(CallContext &ctx, keel::StringRef userPath, keel::StringRef fnName,
                                          const keel::hdf5::FileAccessProps &fapl = {})
{
    auto *mr = ctx.engine->allocator();
    auto resolved = ctx.engine->resolvePath(userPath);
    if (!resolved.fs || !resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error(fnName, keel::format("unable to open file '{}' for writing", userPath), "fileOpenError");
    }
    if (resolved.fs->name() == "native") {
        auto fres = keel::hdf5::File::open(resolved.path.as_ref(), keel::hdf5::OpenMode::ReadWrite, fapl, mr);
        if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
        return keel::move(fres.value());
    }
    keel::String raw = resolved.fs->readFileBytes(resolved.path.as_ref());
    keel::Array<keel::u8> init(mr);
    init.resize(raw.size());
    if (!raw.empty()) keel::mem_copy(init.data(), raw.data(), raw.size());
    keel::UniquePtr<keel::hdf5::ReadWriteStore> store =
        keel::make_unique_in<VfsMemoryWriteStore>(mr, resolved.fs, resolved.path.clone(mr), keel::move(init), mr);
    auto fres = keel::hdf5::File::open_store(keel::move(store), keel::hdf5::OpenMode::ReadWrite, fapl, mr);
    if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
    return keel::move(fres.value());
}

inline keel::hdf5::File createNewHdf5(CallContext &ctx, keel::StringRef userPath, keel::hdf5::CreateMode mode,
                                      const keel::hdf5::FileCreateProps &fcpl,
                                      const keel::hdf5::FileAccessProps &fapl, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    auto resolved = ctx.engine->resolvePath(userPath);
    if (!resolved.fs) {
        throwH5Error(fnName, keel::format("cannot resolve path '{}'", userPath), "fileCreateError");
    }
    if (mode == keel::hdf5::CreateMode::Exclusive && resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error(fnName, keel::format("file '{}' already exists", userPath), "fileExists");
    }
    if (resolved.fs->name() == "native") {
        auto fres = keel::hdf5::File::create(resolved.path.as_ref(), mode, fcpl, fapl, mr);
        if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
        return keel::move(fres.value());
    }
    keel::Array<keel::u8> empty(mr);
    keel::UniquePtr<keel::hdf5::ReadWriteStore> store =
        keel::make_unique_in<VfsMemoryWriteStore>(mr, resolved.fs, resolved.path.clone(mr), keel::move(empty), mr);
    auto fres = keel::hdf5::File::create_in_store(keel::move(store), fcpl, fapl, mr);
    if (!fres.is_ok()) throwFromKeelError(fnName, fres.error(), userPath);
    return keel::move(fres.value());
}

inline keel::hdf5::File openOrCreateHdf5ForWrite(CallContext &ctx, keel::StringRef userPath, keel::StringRef fnName)
{
    auto resolved = ctx.engine->resolvePath(userPath);
    if (resolved.fs && resolved.fs->exists(resolved.path.as_ref())) {
        return openHdf5ReadWrite(ctx, userPath, fnName);
    }
    keel::hdf5::FileCreateProps fcpl{};
    keel::hdf5::FileAccessProps fapl{};
    fapl.libver_low = keel::hdf5::LibVer::V18;
    fapl.libver_high = keel::hdf5::LibVer::Latest;
    return createNewHdf5(ctx, userPath, keel::hdf5::CreateMode::Truncate, fcpl, fapl, fnName);
}

// Reverses C-order HDF5 dimensions `[c0, c1, ..., c_{R-1}]` into MATLAB column-major dims `[c_{R-1}, ..., c0]`.
// For 0D scalar -> `[1, 1]`; for 1D `[N]` -> `[N, 1]` column vector.
inline keel::SmallArray<keel::usize, 8> cDimsToMatlabDims(keel::ArrayRef<keel::u64> cDims, keel::Allocator *alloc)
{
    keel::SmallArray<keel::usize, 8> mDims(alloc);
    if (cDims.empty()) {
        mDims.push_back(1u);
        mDims.push_back(1u);
        return mDims;
    }
    if (cDims.size() == 1u) {
        mDims.push_back(keel::as<keel::usize>(cDims[0]));
        mDims.push_back(1u);
        return mDims;
    }
    mDims.resize(cDims.size());
    for (keel::usize i = 0; i < cDims.size(); ++i) {
        mDims[i] = keel::as<keel::usize>(cDims[cDims.size() - 1u - i]);
    }
    return mDims;
}

// Builds a `1xR` double row vector reversing `cDims` (mapping `kUnlimitedDim` -> `+Inf`), or `[]` when `cDims.empty()`.
inline Value cDimsToInfoRowVector(keel::ArrayRef<keel::u64> cDims, keel::Allocator *mr)
{
    if (cDims.empty()) {
        return Value::Empty;
    }
    Value out = Value::matrix(1u, cDims.size(), ValueType::DOUBLE, mr);
    keel::f64 *dst = out.doubleDataMut();
    for (keel::usize i = 0; i < cDims.size(); ++i) {
        const keel::u64 v = cDims[cDims.size() - 1u - i];
        dst[i] = (v == keel::hdf5::kUnlimitedDim) ? keel::Limits<keel::f64>::infinity() : keel::as<keel::f64>(v);
    }
    return out;
}

// Maps primitive numeric HDF5 Datatype to `(ValueType, keel::hdf5::Datatype memType)`
inline bool classifyNumericHdf5Type(const keel::hdf5::Datatype &dt, ValueType &outVt, keel::hdf5::Datatype &outMem)
{
    using keel::hdf5::Datatype;
    using keel::hdf5::TypeClass;
    if (dt.kind == TypeClass::FloatingPoint) {
        if (dt.byte_size <= 4u) {
            outVt = ValueType::SINGLE;
            outMem = Datatype::float32();
        } else {
            outVt = ValueType::DOUBLE;
            outMem = Datatype::float64();
        }
        return true;
    }
    if (dt.kind == TypeClass::FixedPoint) {
        if (dt.fixed.is_signed) {
            if (dt.byte_size == 1u) { outVt = ValueType::INT8; outMem = Datatype::int8(); return true; }
            if (dt.byte_size == 2u) { outVt = ValueType::INT16; outMem = Datatype::int16(); return true; }
            if (dt.byte_size <= 4u) { outVt = ValueType::INT32; outMem = Datatype::int32(); return true; }
            outVt = ValueType::INT64;
            outMem = Datatype::int64();
            return true;
        }
        if (dt.byte_size == 1u) { outVt = ValueType::UINT8; outMem = Datatype::uint8(); return true; }
        if (dt.byte_size == 2u) { outVt = ValueType::UINT16; outMem = Datatype::uint16(); return true; }
        if (dt.byte_size <= 4u) { outVt = ValueType::UINT32; outMem = Datatype::uint32(); return true; }
        outVt = ValueType::UINT64;
        outMem = Datatype::uint64();
        return true;
    }
    return false;
}

// Decodes `count` raw elements (`rawBytes` in `dt` representation) into a NumKit `Value` of shape `mDims`.
inline Value decodeMemoryElementsToValue(const keel::hdf5::Datatype &dt, keel::ByteRef rawBytes,
                                         keel::ArrayRef<keel::usize> mDims,
                                         const keel::hdf5::Dataset *optDataset,
                                         const keel::hdf5::Dataspace *optFileSpace,
                                         const keel::hdf5::Attribute *optAttr,
                                         bool scalarFixedStrAsChar,
                                         keel::Allocator *mr, keel::StringRef fnName)
{
    using namespace keel::hdf5;

    keel::usize numel = 1u;
    for (keel::usize i = 0; i < mDims.size(); ++i) numel *= mDims[i];
    const keel::i32 nd = keel::as<keel::i32>(mDims.size());

    // 1. Numeric (Integer & Float, incl. Float16 -> SINGLE)
    ValueType vt = ValueType::DOUBLE;
    Datatype memDt;
    if (classifyNumericHdf5Type(dt, vt, memDt)) {
        Value out = Value::matrixND(mDims.data(), nd, vt, mr);
        if (numel == 0u) return out;
        keel::MutByteRef dstBuf(static_cast<keel::u8 *>(out.rawDataMut()), out.rawBytes());
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            if (!msp.is_ok()) throwFromKeelError(fnName, msp.error());
            auto err = optDataset->read(memDt, *msp, *optFileSpace, dstBuf);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else if (optAttr) {
            auto err = optAttr->read_into(memDt, dstBuf);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else {
            auto err = convert_elements(dt, rawBytes, memDt, dstBuf, numel);
            if (err.is_err()) throwFromKeelError(fnName, err);
        }
        return out;
    }

    // 2. Fixed & VLen Strings
    if (dt.is_fixed_string() || dt.is_vlen_string()) {
        keel::Array<keel::String> strs(mr);
        if (optDataset && optFileSpace) {
            auto sres = optDataset->read_strings(*optFileSpace, mr);
            if (!sres.is_ok()) throwFromKeelError(fnName, sres.error());
            strs = keel::move(sres.value());
        } else if (optAttr) {
            auto sres = optAttr->read_strings(mr);
            if (!sres.is_ok()) throwFromKeelError(fnName, sres.error());
            strs = keel::move(sres.value());
        } else if (dt.is_fixed_string()) {
            const keel::usize stride = dt.byte_size;
            for (keel::usize i = 0; i < numel && (i + 1u) * stride <= rawBytes.size(); ++i) {
                const keel::u8 *p = rawBytes.data() + i * stride;
                keel::usize len = stride;
                if (dt.str.pad == StringPad::SpacePad) {
                    while (len > 0u && p[len - 1u] == keel::as<keel::u8>(' ')) --len;
                } else {
                    keel::usize nul = 0u;
                    while (nul < len && p[nul] != 0u) ++nul;
                    len = nul;
                }
                strs.push_back(keel::String::from(keel::StringRef(reinterpret_cast<const char *>(p), len), mr));
            }
        }
        if (scalarFixedStrAsChar && dt.is_fixed_string() && numel == 1u) {
            return Value::fromString(strs.empty() ? keel::StringRef{} : strs[0].as_ref(), mr);
        }
        Value out = Value::stringArrayND(mDims.data(), nd, mr);
        for (keel::usize i = 0; i < numel && i < strs.size(); ++i) {
            out.stringElemSet(i, strs[i].as_ref());
        }
        return out;
    }

    // 3. Compound -> scalar MATLAB `struct` where each member is an `mDims`-shaped array!
    if (dt.kind == TypeClass::Compound) {
        keel::Array<keel::u8> rawBuf(mr);
        keel::ByteRef src = rawBytes;
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            if (!msp.is_ok()) throwFromKeelError(fnName, msp.error());
            rawBuf.resize(numel * dt.byte_size);
            if (numel > 0u) {
                auto err = optDataset->read(dt, *msp, *optFileSpace, rawBuf.as_mut_ref());
                if (err.is_err()) throwFromKeelError(fnName, err);
            }
            src = rawBuf.as_ref();
        } else if (optAttr) {
            auto rres = optAttr->read_raw(mr);
            if (!rres.is_ok()) throwFromKeelError(fnName, rres.error());
            rawBuf = keel::move(rres.value());
            src = rawBuf.as_ref();
        }

        Value st = Value::structure(mr);
        const keel::usize recStride = dt.byte_size;
        for (keel::usize m = 0; m < dt.members.size(); ++m) {
            const CompoundMember &cm = dt.members[m];
            if (!cm.type) continue;
            const keel::usize fSz = cm.type->byte_size;
            keel::Array<keel::u8> fieldBytes(mr);
            fieldBytes.resize(numel * fSz);
            for (keel::usize i = 0; i < numel; ++i) {
                if (i * recStride + cm.byte_offset + fSz <= src.size()) {
                    keel::mem_copy(fieldBytes.data() + i * fSz, src.data() + i * recStride + cm.byte_offset, fSz);
                }
            }
            Value fVal = decodeMemoryElementsToValue(*cm.type, fieldBytes.as_ref(), mDims, nullptr, nullptr, nullptr,
                                                     false, mr, fnName);
            st.setField(0, cm.name.as_ref(), keel::move(fVal));
        }
        return st;
    }

    // 4. Enum -> string array of matching enum member names (or base integer fallback)
    if (dt.kind == TypeClass::Enum && dt.base_type) {
        keel::Array<keel::u8> rawBuf(mr);
        keel::ByteRef src = rawBytes;
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            rawBuf.resize(numel * dt.byte_size);
            if (numel > 0u) {
                auto err = optDataset->read(dt, *msp, *optFileSpace, rawBuf.as_mut_ref());
                if (err.is_err()) throwFromKeelError(fnName, err);
            }
            src = rawBuf.as_ref();
        } else if (optAttr) {
            auto rres = optAttr->read_raw(mr);
            if (!rres.is_ok()) throwFromKeelError(fnName, rres.error());
            rawBuf = keel::move(rres.value());
            src = rawBuf.as_ref();
        }
        Value out = Value::cellND(mDims.data(), nd, mr);
        const keel::usize esz = dt.byte_size;
        for (keel::usize i = 0; i < numel; ++i) {
            keel::StringRef matched = "";
            if ((i + 1u) * esz <= src.size()) {
                for (keel::usize k = 0; k < dt.enum_members.size(); ++k) {
                    if (dt.enum_members[k].raw_value.size() == esz &&
                        keel::mem_eq(dt.enum_members[k].raw_value.data(), src.data() + i * esz, esz)) {
                        matched = dt.enum_members[k].name.as_ref();
                        break;
                    }
                }
            }
            out.cellAt(i) = Value::fromString(matched, mr);
        }
        return out;
    }

    // 5. Array datatype -> prepend reversed array dimensions before dataset MATLAB dimensions
    if (dt.kind == TypeClass::Array && dt.base_type) {
        keel::Array<keel::u8> rawBuf(mr);
        keel::ByteRef src = rawBytes;
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            rawBuf.resize(numel * dt.byte_size);
            if (numel > 0u) {
                auto err = optDataset->read(dt, *msp, *optFileSpace, rawBuf.as_mut_ref());
                if (err.is_err()) throwFromKeelError(fnName, err);
            }
            src = rawBuf.as_ref();
        } else if (optAttr) {
            auto rres = optAttr->read_raw(mr);
            if (!rres.is_ok()) throwFromKeelError(fnName, rres.error());
            rawBuf = keel::move(rres.value());
            src = rawBuf.as_ref();
        }
        keel::SmallArray<keel::usize, 8> combined(mr);
        for (keel::usize a = 0; a < dt.array_dims.size(); ++a) {
            combined.push_back(keel::as<keel::usize>(dt.array_dims[dt.array_dims.size() - 1u - a]));
        }
        if (!(mDims.size() == 2u && mDims[0] == 1u && mDims[1] == 1u)) {
            for (keel::usize d = 0; d < mDims.size(); ++d) {
                if (d + 1u == mDims.size() && mDims.size() == 2u && mDims[1] == 1u) break;
                combined.push_back(mDims[d]);
            }
        }
        if (combined.size() == 1u) combined.push_back(1u);
        return decodeMemoryElementsToValue(*dt.base_type, src, combined.as_ref(), nullptr, nullptr, nullptr, false, mr,
                                           fnName);
    }

    // 6. Variable-Length numeric sequence -> Cell array of typed column vectors
    if (dt.kind == TypeClass::VarLen && dt.base_type && optDataset && optFileSpace) {
        auto seqsRes = optDataset->read_vlen_sequences(*optFileSpace, mr);
        if (!seqsRes.is_ok()) throwFromKeelError(fnName, seqsRes.error());
        const auto &seqs = seqsRes.value();
        Value cell = Value::cellND(mDims.data(), nd, mr);
        const keel::usize baseSz = dt.base_type->byte_size;
        for (keel::usize i = 0; i < numel && i < seqs.size(); ++i) {
            const keel::usize cnt = (baseSz > 0u) ? (seqs[i].size() / baseSz) : 0u;
            const keel::usize seqDims[2] = {cnt, (cnt == 0u) ? 0u : 1u};
            cell.cellAt(i) = decodeMemoryElementsToValue(
                *dt.base_type, seqs[i].as_ref(), keel::ArrayRef<const keel::usize>(seqDims, 2u), nullptr, nullptr,
                nullptr, false, mr, fnName);
        }
        return cell;
    }

    // 7. Reference / Opaque / Bitfield -> uint8 raw bytes (`[byte_size, mDims...]`)
    const keel::usize elemBytes = dt.byte_size;
    keel::SmallArray<keel::usize, 8> byteDims(mr);
    byteDims.push_back(elemBytes);
    if (!(mDims.size() == 2u && mDims[0] == 1u && mDims[1] == 1u)) {
        for (keel::usize d = 0; d < mDims.size(); ++d) {
            if (d + 1u == mDims.size() && mDims.size() == 2u && mDims[1] == 1u) break;
            byteDims.push_back(mDims[d]);
        }
    } else {
        byteDims.push_back(1u);
    }
    Value out = Value::matrixND(byteDims.data(), keel::as<keel::i32>(byteDims.size()), ValueType::UINT8, mr);
    if (numel > 0u && elemBytes > 0u) {
        keel::MutByteRef dst(out.uint8DataMut(), out.rawBytes());
        if (optDataset && optFileSpace) {
            const keel::u64 flatN = keel::as<keel::u64>(numel);
            auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
            auto err = optDataset->read(dt, *msp, *optFileSpace, dst);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else if (optAttr) {
            auto err = optAttr->read_into(dt, dst);
            if (err.is_err()) throwFromKeelError(fnName, err);
        } else if (rawBytes.size() >= dst.size()) {
            keel::mem_copy(dst.data(), rawBytes.data(), dst.size());
        }
    }
    return out;
}

// Converts a MATLAB numeric/logical ValueType to its canonical `keel::hdf5::Datatype`.
inline keel::hdf5::Datatype valueTypeToHdf5Datatype(const Value &v)
{
    using keel::hdf5::Datatype;
    if (v.isLogical()) return Datatype::uint8();
    switch (v.type()) {
        case ValueType::DOUBLE: return Datatype::float64();
        case ValueType::SINGLE: return Datatype::float32();
        case ValueType::INT8:   return Datatype::int8();
        case ValueType::UINT8:  return Datatype::uint8();
        case ValueType::INT16:  return Datatype::int16();
        case ValueType::UINT16: return Datatype::uint16();
        case ValueType::INT32:  return Datatype::int32();
        case ValueType::UINT32: return Datatype::uint32();
        case ValueType::INT64:  return Datatype::int64();
        case ValueType::UINT64: return Datatype::uint64();
        default:                return Datatype::float64();
    }
}

// Canonical HDF5 standard type name (used by `h5info` and `h5disp`, e.g. `'H5T_IEEE_F64LE'`, `'H5T_STD_I32LE'`).
inline keel::String hdf5StandardTypeName(const keel::hdf5::Datatype &dt, keel::Allocator *mr)
{
    using namespace keel::hdf5;
    const bool le = (dt.fixed.endian == Endian::Little);
    const bool fltLe = (dt.flt.endian == Endian::Little);
    if (dt.kind == TypeClass::FloatingPoint) {
        if (dt.byte_size == 2u && dt.flt.bit_precision == 16u)
            return keel::String::from(fltLe ? "H5T_IEEE_F16LE" : "H5T_IEEE_F16BE", mr);
        if (dt.byte_size == 4u && dt.flt.bit_precision == 32u)
            return keel::String::from(fltLe ? "H5T_IEEE_F32LE" : "H5T_IEEE_F32BE", mr);
        if (dt.byte_size == 8u && dt.flt.bit_precision == 64u)
            return keel::String::from(fltLe ? "H5T_IEEE_F64LE" : "H5T_IEEE_F64BE", mr);
        return keel::String(keel::format("{}-bit floating-point", dt.flt.bit_precision), mr);
    }
    if (dt.kind == TypeClass::FixedPoint) {
        const keel::u32 bits = dt.byte_size * 8u;
        if (dt.fixed.bit_precision == bits && dt.fixed.bit_offset == 0u) {
            if (dt.fixed.is_signed) {
                if (dt.byte_size == 1u) return keel::String::from(le ? "H5T_STD_I8LE" : "H5T_STD_I8BE", mr);
                if (dt.byte_size == 2u) return keel::String::from(le ? "H5T_STD_I16LE" : "H5T_STD_I16BE", mr);
                if (dt.byte_size == 4u) return keel::String::from(le ? "H5T_STD_I32LE" : "H5T_STD_I32BE", mr);
                if (dt.byte_size == 8u) return keel::String::from(le ? "H5T_STD_I64LE" : "H5T_STD_I64BE", mr);
            } else {
                if (dt.byte_size == 1u) return keel::String::from(le ? "H5T_STD_U8LE" : "H5T_STD_U8BE", mr);
                if (dt.byte_size == 2u) return keel::String::from(le ? "H5T_STD_U16LE" : "H5T_STD_U16BE", mr);
                if (dt.byte_size == 4u) return keel::String::from(le ? "H5T_STD_U32LE" : "H5T_STD_U32BE", mr);
                if (dt.byte_size == 8u) return keel::String::from(le ? "H5T_STD_U64LE" : "H5T_STD_U64BE", mr);
            }
        }
        return keel::String(
            keel::format("{}-bit {} integer", bits, dt.fixed.is_signed ? "signed" : "unsigned"), mr);
    }
    if (dt.kind == TypeClass::Reference) {
        return keel::String::from(
            (dt.ref_kind == RefType::DatasetRegion1 || dt.ref_kind == RefType::DatasetRegion2)
                ? "H5R_DATASET_REGION"
                : "H5R_OBJECT",
            mr);
    }
    if (dt.kind == TypeClass::Bitfield) {
        if (dt.byte_size == 1u) return keel::String::from(le ? "H5T_STD_B8LE" : "H5T_STD_B8BE", mr);
        if (dt.byte_size == 2u) return keel::String::from(le ? "H5T_STD_B16LE" : "H5T_STD_B16BE", mr);
        if (dt.byte_size == 4u) return keel::String::from(le ? "H5T_STD_B32LE" : "H5T_STD_B32BE", mr);
        if (dt.byte_size == 8u) return keel::String::from(le ? "H5T_STD_B64LE" : "H5T_STD_B64BE", mr);
    }
    return keel::String(mr);
}

inline keel::StringRef hdf5TypeClassString(const keel::hdf5::Datatype &dt) noexcept
{
    using keel::hdf5::TypeClass;
    if (dt.is_vlen_string()) return "H5T_STRING";
    switch (dt.kind) {
        case TypeClass::FixedPoint:    return "H5T_INTEGER";
        case TypeClass::FloatingPoint: return "H5T_FLOAT";
        case TypeClass::Time:          return "H5T_TIME";
        case TypeClass::String:        return "H5T_STRING";
        case TypeClass::Bitfield:      return "H5T_BITFIELD";
        case TypeClass::Opaque:        return "H5T_OPAQUE";
        case TypeClass::Compound:      return "H5T_COMPOUND";
        case TypeClass::Reference:     return "H5T_REFERENCE";
        case TypeClass::Enum:          return "H5T_ENUM";
        case TypeClass::VarLen:        return "H5T_VLEN";
        case TypeClass::Array:         return "H5T_ARRAY";
    }
    return "H5T_NO_CLASS";
}

} // namespace numkit::builtin::hdf5_detail
