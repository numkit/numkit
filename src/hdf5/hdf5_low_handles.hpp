// modules/numkit/src/builtin/register/hdf5/hdf5_low_handles.hpp
//
// Shared `H5ML.id` handle object model, constant registry, property-list state,
// and location/type resolution helpers for NumKit's low-level MATLAB `H5*` suite.
#pragma once

#include "hdf5/hdf5_vfs.hpp"

#include <keel/arena.h>
#include <keel/atomic.h>

namespace numkit::builtin::hdf5_low {

using namespace numkit::builtin::hdf5_detail;

enum class H5IdKind : keel::u8 {
    Invalid = 0,
    File = 1,
    Group = 2,
    Datatype = 3,
    Dataspace = 4,
    Dataset = 5,
    Attr = 6,
    PropList = 7,
};

enum class PListKind : keel::u8 {
    FileCreate = 0,
    FileAccess = 1,
    GroupCreate = 2,
    LinkCreate = 3,
    LinkAccess = 4,
    DatasetCreate = 5,
    DatasetAccess = 6,
    DatasetXfer = 7,
    AttributeCreate = 8,
    ObjectCopy = 9,
    DatatypeCreate = 10,
};

struct H5IdPayload;

struct MountedFileEntry {
    keel::hdf5::Addr parentGroupAddr = keel::hdf5::kUndefAddr;
    keel::String mountName;
    keel::Arc<struct SharedFileBox> childFile;

    explicit MountedFileEntry(keel::Allocator *alloc = nullptr) noexcept : mountName(alloc) {}
};

struct SharedFileBox {
    keel::hdf5::File file;
    keel::String path;
    bool writable = false;
    bool swmrWrite = false;
    Value mdcConfig;
    keel::Array<H5IdPayload *> openHandles;
    keel::Array<MountedFileEntry> mounts;

    explicit SharedFileBox(keel::Allocator *alloc = nullptr) noexcept
        : path(alloc), mdcConfig(Value::Empty), openHandles(alloc), mounts(alloc)
    {}

    void registerHandle(H5IdPayload *p)
    {
        if (!p) return;
        for (keel::usize i = 0; i < openHandles.size(); ++i) {
            if (openHandles[i] == p) return;
        }
        openHandles.push_back(p);
    }

    void unregisterHandle(H5IdPayload *p) noexcept
    {
        for (keel::usize i = 0; i < openHandles.size(); ++i) {
            if (openHandles[i] == p) {
                openHandles[i] = openHandles.back();
                openHandles.pop_back();
                return;
            }
        }
    }
};

struct CustomPropEntry {
    keel::String name;
    Value value;

    explicit CustomPropEntry(keel::Allocator *alloc = nullptr) noexcept : name(alloc), value(Value::Empty) {}

    CustomPropEntry clone(keel::Allocator *alloc = nullptr) const
    {
        CustomPropEntry out(alloc);
        out.name = name.clone(alloc);
        out.value = value;
        return out;
    }
};

struct PropListBox {
    PListKind cls = PListKind::DatasetCreate;
    keel::hdf5::FileCreateProps fcpl{};
    keel::hdf5::FileAccessProps fapl{};
    keel::hdf5::GroupCreateProps gcpl{};
    keel::hdf5::LinkCreateProps lcpl{};
    keel::hdf5::LinkAccessProps lapl;
    keel::hdf5::DatasetCreateProps dcpl;
    keel::hdf5::DatasetAccessProps dapl;
    keel::hdf5::DatasetTransferProps dxpl{};
    keel::hdf5::AttributeCreateProps acpl{};

    // Extended FAPL / FCPL / DCPL / DAPL / OCPL / DXPL & generic properties
    keel::i64 driverId = 0; // 0=sec2, 1=stdio, 2=core, 3=family, 4=multi, 5=split, 6=log
    keel::usize coreIncrement = 65536u;
    bool coreBackingStore = false;
    keel::u64 familyMembSize = 0u;
    keel::u64 familyOffset = 0u;
    keel::i64 multiMembMap[6] = {0, 1, 2, 3, 4, 5};
    keel::u64 multiMembAddr[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    bool multiRelax = false;
    keel::i64 multiType = 0;
    keel::i64 fcloseDegree = 0;
    keel::usize sieveBufSize = 65536u;
    keel::u64 smallDataBlockSize = 2048u;
    bool gcReferences = false;
    keel::u32 metadataReadAttempts = 1u;
    keel::u64 relaxIntegrityFlags = 0u;
    keel::usize pageBufSize = 0u;
    keel::u32 pageMinMetaPerc = 0u;
    keel::u32 pageMinRawPerc = 0u;
    keel::f64 cacheW0 = 0.75;
    keel::i32 cacheMdcNelmts = 0;
    Value mdcConfig;

    keel::i64 fileSpaceStrategy = 0;
    bool fileSpacePersist = false;
    keel::u64 fileSpaceThreshold = 1u;
    keel::u64 fileSpacePageSize = 4096u;

    keel::u32 chunkOpts = 0u;
    keel::i64 virtualView = 1; // H5D_VDS_LAST_AVAILABLE = 1
    keel::u64 virtualPrintfGap = 0u;

    keel::i64 edcCheck = 1; // H5Z_ENABLE_EDC = 1
    keel::f64 btreeRatioLeft = 0.1;
    keel::f64 btreeRatioMiddle = 0.5;
    keel::f64 btreeRatioRight = 0.9;
    keel::usize hyperVectorSize = 1024u;
    bool preserve = false;
    keel::u32 copyObjectFlags = 0u;

    keel::Array<CustomPropEntry> customProps;

    explicit PropListBox(keel::Allocator *alloc = nullptr) noexcept
        : lapl(alloc), dcpl(alloc), dapl(alloc), mdcConfig(Value::Empty), customProps(alloc)
    {}

    PropListBox clone(keel::Allocator *alloc = nullptr) const
    {
        PropListBox out(alloc);
        out.cls = cls;
        out.fcpl = fcpl;
        out.fapl = fapl;
        out.gcpl = gcpl;
        out.lcpl = lcpl;
        out.lapl = lapl.clone(alloc);
        out.dcpl = dcpl.clone(alloc);
        out.dapl = dapl.clone(alloc);
        out.dxpl = dxpl;
        out.acpl = acpl;
        out.driverId = driverId;
        out.coreIncrement = coreIncrement;
        out.coreBackingStore = coreBackingStore;
        out.familyMembSize = familyMembSize;
        out.familyOffset = familyOffset;
        for (keel::usize i = 0; i < 6u; ++i) {
            out.multiMembMap[i] = multiMembMap[i];
            out.multiMembAddr[i] = multiMembAddr[i];
        }
        out.multiRelax = multiRelax;
        out.multiType = multiType;
        out.fcloseDegree = fcloseDegree;
        out.sieveBufSize = sieveBufSize;
        out.smallDataBlockSize = smallDataBlockSize;
        out.gcReferences = gcReferences;
        out.metadataReadAttempts = metadataReadAttempts;
        out.relaxIntegrityFlags = relaxIntegrityFlags;
        out.pageBufSize = pageBufSize;
        out.pageMinMetaPerc = pageMinMetaPerc;
        out.pageMinRawPerc = pageMinRawPerc;
        out.cacheW0 = cacheW0;
        out.cacheMdcNelmts = cacheMdcNelmts;
        out.mdcConfig = mdcConfig;
        out.fileSpaceStrategy = fileSpaceStrategy;
        out.fileSpacePersist = fileSpacePersist;
        out.fileSpaceThreshold = fileSpaceThreshold;
        out.fileSpacePageSize = fileSpacePageSize;
        out.chunkOpts = chunkOpts;
        out.virtualView = virtualView;
        out.virtualPrintfGap = virtualPrintfGap;
        out.edcCheck = edcCheck;
        out.btreeRatioLeft = btreeRatioLeft;
        out.btreeRatioMiddle = btreeRatioMiddle;
        out.btreeRatioRight = btreeRatioRight;
        out.hyperVectorSize = hyperVectorSize;
        out.preserve = preserve;
        out.copyObjectFlags = copyObjectFlags;
        out.customProps.reserve(customProps.size());
        for (keel::usize i = 0; i < customProps.size(); ++i) {
            out.customProps.push_back(customProps[i].clone(alloc));
        }
        return out;
    }
};

struct H5IdPayload final : NativePayload {
    keel::i64 id = -1;
    keel::i32 userRefCount = 1;
    H5IdKind kind = H5IdKind::Invalid;
    bool typeLocked = false;
    bool isCommittedType = false;
    bool mdcFlushesDisabled = false;

    // Optional H5T bit-padding / normalization tags
    keel::u8 lsbPad = 0u;   // H5T_PAD_ZERO = 0
    keel::u8 msbPad = 0u;   // H5T_PAD_ZERO = 0
    keel::u8 inPad = 0u;    // H5T_PAD_ZERO = 0
    keel::u8 mantNorm = 0u; // H5T_NORM_IMPLIED = 0

    keel::Arc<SharedFileBox> fileBox;
    keel::String objPath;
    keel::hdf5::Group group;
    keel::hdf5::Dataset dataset;
    keel::hdf5::CommittedDatatype committedType;
    keel::hdf5::Datatype datatype;
    keel::hdf5::Dataspace dataspace;
    keel::hdf5::Attribute attribute;
    PropListBox plist;

    explicit H5IdPayload(keel::Allocator *alloc = nullptr) noexcept
        : objPath(alloc), datatype(alloc), dataspace(alloc), plist(alloc)
    {}

    ~H5IdPayload() noexcept override { closeNow(); }

    [[nodiscard]] bool isValid() const noexcept { return id > 0 && kind != H5IdKind::Invalid; }

    void closeNow() noexcept
    {
        if (!isValid()) return;
        if (fileBox) {
            fileBox->unregisterHandle(this);
        }
        switch (kind) {
            case H5IdKind::File:
                if (fileBox && fileBox->file.is_open()) {
                    (void)fileBox->file.flush();
                    if (fileBox.use_count() == 1u) {
                        (void)fileBox->file.close();
                    }
                }
                fileBox.reset();
                break;
            case H5IdKind::Group:
                group.close();
                fileBox.reset();
                break;
            case H5IdKind::Dataset:
                dataset.close();
                fileBox.reset();
                break;
            case H5IdKind::Datatype:
                committedType.close();
                fileBox.reset();
                break;
            case H5IdKind::Dataspace:
                break;
            case H5IdKind::Attr:
                attribute.close();
                fileBox.reset();
                break;
            case H5IdKind::PropList:
                break;
            case H5IdKind::Invalid:
                break;
        }
        id = -1;
        userRefCount = 0;
        kind = H5IdKind::Invalid;
    }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto *a = alloc ? alloc : keel::default_allocator();
        auto p = keel::make_arc_in<H5IdPayload>(a, a);
        p->id = id;
        p->userRefCount = userRefCount;
        p->kind = kind;
        p->typeLocked = typeLocked;
        p->isCommittedType = isCommittedType;
        p->mdcFlushesDisabled = mdcFlushesDisabled;
        p->lsbPad = lsbPad;
        p->msbPad = msbPad;
        p->inPad = inPad;
        p->mantNorm = mantNorm;
        p->fileBox = fileBox;
        p->objPath = objPath.clone(a);
        p->datatype = datatype.clone(a);
        p->dataspace = dataspace.clone(a);
        p->plist = plist.clone(a);
        if (p->isValid() && p->fileBox) {
            p->fileBox->registerHandle(p.get());
        }
        return p;
    }

    keel::f64 asDouble() const override { return keel::as<keel::f64>(id); }

    keel::StringRef concreteClassName() const noexcept override { return "H5ML.id"; }
};

inline keel::i64 allocNextH5Id(H5IdKind kind) noexcept
{
    static keel::Atomic<keel::i64> sCounter{1000};
    const keel::i64 seq = sCounter.fetch_add(1, keel::MemoryOrder::Relaxed);
    return (keel::as<keel::i64>(keel::to_underlying(kind)) << 48) | seq;
}

inline Value wrapH5Payload(keel::Arc<H5IdPayload> payload, keel::Allocator *mr)
{
    if (payload && payload->id <= 0 && payload->kind != H5IdKind::Invalid) {
        payload->id = allocNextH5Id(payload->kind);
    }
    if (payload && payload->isValid() && payload->fileBox) {
        payload->fileBox->registerHandle(payload.get());
    }
    auto st = keel::make_arc_in<ObjectState>(mr, mr);
    st->className = keel::String("H5ML.id", mr);
    st->native = keel::move(payload);
    return Value::object("H5ML.id", keel::move(st), /*isHandle=*/true, mr);
}

inline Value reopenHandleForPayload(const H5IdPayload &src, keel::Allocator *mr)
{
    auto p = keel::make_arc_in<H5IdPayload>(mr, mr);
    p->kind = src.kind;
    p->typeLocked = src.typeLocked;
    p->isCommittedType = src.isCommittedType;
    p->mdcFlushesDisabled = src.mdcFlushesDisabled;
    p->fileBox = src.fileBox;
    p->objPath = src.objPath.clone(mr);
    if (src.fileBox && src.fileBox->file.is_open()) {
        if (src.kind == H5IdKind::Group && src.group.is_valid()) {
            if (auto g = src.fileBox->file.deref_group(keel::hdf5::ObjectRef{src.group.addr()}); g.is_ok()) {
                p->group = keel::move(*g);
            }
        } else if (src.kind == H5IdKind::Dataset && src.dataset.is_valid()) {
            if (auto d = src.fileBox->file.deref_dataset(keel::hdf5::ObjectRef{src.dataset.addr()}); d.is_ok()) {
                p->dataset = keel::move(*d);
            }
        } else if (src.kind == H5IdKind::Datatype && src.isCommittedType && src.committedType.is_valid()) {
            if (auto t = src.fileBox->file.deref_datatype(keel::hdf5::ObjectRef{src.committedType.addr()}); t.is_ok()) {
                p->committedType = keel::move(*t);
                p->datatype = src.datatype.clone(mr);
            }
        } else if (src.kind == H5IdKind::Attr && src.attribute.is_valid()) {
            const keel::hdf5::Addr owner = src.attribute.owner_addr();
            if (auto oi = src.fileBox->file.deref_info(keel::hdf5::ObjectRef{owner}); oi.is_ok()) {
                if (oi->type == keel::hdf5::ObjectType::Group) {
                    if (auto g = src.fileBox->file.deref_group(keel::hdf5::ObjectRef{owner}); g.is_ok()) {
                        if (auto a = g->open_attribute(src.attribute.name(), mr); a.is_ok()) p->attribute = keel::move(*a);
                    }
                } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
                    if (auto d = src.fileBox->file.deref_dataset(keel::hdf5::ObjectRef{owner}); d.is_ok()) {
                        if (auto a = d->open_attribute(src.attribute.name(), mr); a.is_ok()) p->attribute = keel::move(*a);
                    }
                } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
                    if (auto t = src.fileBox->file.deref_datatype(keel::hdf5::ObjectRef{owner}); t.is_ok()) {
                        if (auto a = t->open_attribute(src.attribute.name(), mr); a.is_ok()) p->attribute = keel::move(*a);
                    }
                }
            }
        }
    }
    return wrapH5Payload(keel::move(p), mr);
}

inline H5IdPayload *tryGetH5Id(const Value &v) noexcept
{
    if (!v.isObject() || v.objectClassNameRef() != "H5ML.id") return nullptr;
    const ObjectState *st = v.objectStateConst();
    if (!st || st->deleted || !st->native) return nullptr;
    return static_cast<H5IdPayload *>(st->native.get());
}

inline H5IdPayload &requireValidH5Id(const Value &v, keel::StringRef fnName,
                                     H5IdKind expected = H5IdKind::Invalid)
{
    H5IdPayload *p = tryGetH5Id(v);
    if (!p || !p->isValid()) {
        throwH5Error(fnName, "invalid or closed H5ML.id identifier", "invalidId");
    }
    if (expected != H5IdKind::Invalid && p->kind != expected) {
        throwH5Error(fnName, "unexpected HDF5 identifier type", "wrongIdType");
    }
    return *p;
}

// ============================================================================
// Symbolic Constant Table (`H5ML.get_constant_value` / `get_constant_names`)
// ============================================================================

struct H5ConstEntry {
    keel::StringRef name;
    keel::i64 value;
};

// Sentinel integer codes for built-in default handles & predefined types
inline constexpr keel::i64 kH5P_DEFAULT          = 0;
inline constexpr keel::i64 kH5S_ALL              = 0;
inline constexpr keel::i64 kH5ML_DEFAULT         = -100;
inline constexpr keel::i64 kH5S_UNLIMITED        = -1;

// Predefined H5T type sentinels (`-1000 .. -1099`)
inline constexpr keel::i64 kH5T_IEEE_F64LE       = -1001;
inline constexpr keel::i64 kH5T_IEEE_F64BE       = -1002;
inline constexpr keel::i64 kH5T_IEEE_F32LE       = -1003;
inline constexpr keel::i64 kH5T_IEEE_F32BE       = -1004;
inline constexpr keel::i64 kH5T_IEEE_F16LE       = -1005;
inline constexpr keel::i64 kH5T_IEEE_F16BE       = -1006;
inline constexpr keel::i64 kH5T_STD_I8LE         = -1010;
inline constexpr keel::i64 kH5T_STD_I8BE         = -1011;
inline constexpr keel::i64 kH5T_STD_U8LE         = -1012;
inline constexpr keel::i64 kH5T_STD_U8BE         = -1013;
inline constexpr keel::i64 kH5T_STD_I16LE        = -1014;
inline constexpr keel::i64 kH5T_STD_I16BE        = -1015;
inline constexpr keel::i64 kH5T_STD_U16LE        = -1016;
inline constexpr keel::i64 kH5T_STD_U16BE        = -1017;
inline constexpr keel::i64 kH5T_STD_I32LE        = -1018;
inline constexpr keel::i64 kH5T_STD_I32BE        = -1019;
inline constexpr keel::i64 kH5T_STD_U32LE        = -1020;
inline constexpr keel::i64 kH5T_STD_U32BE        = -1021;
inline constexpr keel::i64 kH5T_STD_I64LE        = -1022;
inline constexpr keel::i64 kH5T_STD_I64BE        = -1023;
inline constexpr keel::i64 kH5T_STD_U64LE        = -1024;
inline constexpr keel::i64 kH5T_STD_U64BE        = -1025;
inline constexpr keel::i64 kH5T_C_S1             = -1030;
inline constexpr keel::i64 kH5T_STD_REF_OBJ      = -1031;
inline constexpr keel::i64 kH5T_STD_REF_DSETREG  = -1032;
inline constexpr keel::i64 kH5T_STD_B8LE         = -1033;
inline constexpr keel::i64 kH5T_STD_B16LE        = -1034;
inline constexpr keel::i64 kH5T_STD_B32LE        = -1035;
inline constexpr keel::i64 kH5T_STD_B64LE        = -1036;
inline constexpr keel::i64 kH5T_VARIABLE         = -1;

// Property list class sentinels (`-2000 .. -2025`)
inline constexpr keel::i64 kH5P_ROOT             = -1999;
inline constexpr keel::i64 kH5P_FILE_CREATE      = -2000;
inline constexpr keel::i64 kH5P_FILE_ACCESS      = -2001;
inline constexpr keel::i64 kH5P_GROUP_CREATE     = -2002;
inline constexpr keel::i64 kH5P_LINK_CREATE      = -2003;
inline constexpr keel::i64 kH5P_LINK_ACCESS      = -2004;
inline constexpr keel::i64 kH5P_DATASET_CREATE   = -2005;
inline constexpr keel::i64 kH5P_DATASET_ACCESS   = -2006;
inline constexpr keel::i64 kH5P_DATASET_XFER     = -2007;
inline constexpr keel::i64 kH5P_ATTRIBUTE_CREATE = -2008;
inline constexpr keel::i64 kH5P_OBJECT_COPY      = -2009;
inline constexpr keel::i64 kH5P_DATATYPE_CREATE  = -2010;
inline constexpr keel::i64 kH5P_OBJECT_CREATE    = -2011;
inline constexpr keel::i64 kH5P_FILE_MOUNT       = -2012;
inline constexpr keel::i64 kH5P_GROUP_ACCESS     = -2013;
inline constexpr keel::i64 kH5P_DATATYPE_ACCESS  = -2014;
inline constexpr keel::i64 kH5P_STRING_CREATE    = -2015;

inline keel::ArrayRef<const H5ConstEntry> allH5Constants() noexcept
{
    static constexpr H5ConstEntry kTable[] = {
        // File flags, close degree, space strategy & scope
        {"H5F_ACC_RDONLY", 0},
        {"H5F_ACC_RDWR", 1},
        {"H5F_ACC_TRUNC", 2},
        {"H5F_ACC_EXCL", 4},
        {"H5F_ACC_SWMR_WRITE", 32},
        {"H5F_ACC_SWMR_READ", 64},
        {"H5F_ACC_DEFAULT", 0},
        {"H5F_SCOPE_LOCAL", 0},
        {"H5F_SCOPE_GLOBAL", 1},
        {"H5F_CLOSE_DEFAULT", 0},
        {"H5F_CLOSE_WEAK", 1},
        {"H5F_CLOSE_SEMI", 2},
        {"H5F_CLOSE_STRONG", 3},
        {"H5F_FSPACE_STRATEGY_FSM_AGGR", 0},
        {"H5F_FSPACE_STRATEGY_PAGE", 1},
        {"H5F_FSPACE_STRATEGY_AGGR", 2},
        {"H5F_FSPACE_STRATEGY_NONE", 3},
        {"H5F_OBJ_FILE", 0x0001},
        {"H5F_OBJ_DATASET", 0x0002},
        {"H5F_OBJ_GROUP", 0x0004},
        {"H5F_OBJ_DATATYPE", 0x0008},
        {"H5F_OBJ_ATTR", 0x0010},
        {"H5F_OBJ_ALL", 0x001F},
        {"H5F_OBJ_LOCAL", 0x0020},
        {"H5F_UNLIMITED", -1},
        {"H5F_LIBVER_EARLIEST", 0},
        {"H5F_LIBVER_V18", 1},
        {"H5F_LIBVER_V110", 2},
        {"H5F_LIBVER_V112", 3},
        {"H5F_LIBVER_V114", 4},
        {"H5F_LIBVER_LATEST", 4},
        {"H5FD_MEM_DEFAULT", 0},
        {"H5FD_MEM_SUPER", 1},
        {"H5FD_MEM_BTREE", 2},
        {"H5FD_MEM_DRAW", 3},
        {"H5FD_MEM_GHEAP", 4},
        {"H5FD_MEM_LHEAP", 5},
        {"H5FD_MEM_OHDR", 6},
        {"H5FD_SEC2", 0},
        {"H5FD_STDIO", 1},
        {"H5FD_CORE", 2},
        {"H5FD_FAMILY", 3},
        {"H5FD_MULTI", 4},
        {"H5FD_SPLIT", 5},
        {"H5FD_LOG", 6},

        // Defaults
        {"H5P_DEFAULT", kH5P_DEFAULT},
        {"H5ML_DEFAULT", kH5ML_DEFAULT},

        // Property list classes
        {"H5P_ROOT", kH5P_ROOT},
        {"H5P_OBJECT_CREATE", kH5P_OBJECT_CREATE},
        {"H5P_FILE_CREATE", kH5P_FILE_CREATE},
        {"H5P_FILE_ACCESS", kH5P_FILE_ACCESS},
        {"H5P_GROUP_CREATE", kH5P_GROUP_CREATE},
        {"H5P_GROUP_ACCESS", kH5P_GROUP_ACCESS},
        {"H5P_LINK_CREATE", kH5P_LINK_CREATE},
        {"H5P_LINK_ACCESS", kH5P_LINK_ACCESS},
        {"H5P_DATASET_CREATE", kH5P_DATASET_CREATE},
        {"H5P_DATASET_ACCESS", kH5P_DATASET_ACCESS},
        {"H5P_DATASET_XFER", kH5P_DATASET_XFER},
        {"H5P_ATTRIBUTE_CREATE", kH5P_ATTRIBUTE_CREATE},
        {"H5P_OBJECT_COPY", kH5P_OBJECT_COPY},
        {"H5P_DATATYPE_CREATE", kH5P_DATATYPE_CREATE},
        {"H5P_DATATYPE_ACCESS", kH5P_DATATYPE_ACCESS},
        {"H5P_STRING_CREATE", kH5P_STRING_CREATE},
        {"H5P_FILE_MOUNT", kH5P_FILE_MOUNT},
        {"H5P_CRT_ORDER_TRACKED", 0x0001},
        {"H5P_CRT_ORDER_INDEXED", 0x0002},

        // Dataspace & Selection
        {"H5S_ALL", kH5S_ALL},
        {"H5S_UNLIMITED", kH5S_UNLIMITED},
        {"H5S_SCALAR", 0},
        {"H5S_SIMPLE", 1},
        {"H5S_NULL", 2},
        {"H5S_NO_CLASS", -1},
        {"H5S_SEL_NONE", 0},
        {"H5S_SEL_POINTS", 1},
        {"H5S_SEL_HYPERSLABS", 2},
        {"H5S_SEL_ALL", 3},
        {"H5S_SELECT_SET", 0},
        {"H5S_SELECT_OR", 1},
        {"H5S_SELECT_AND", 2},
        {"H5S_SELECT_XOR", 3},
        {"H5S_SELECT_NOTB", 4},
        {"H5S_SELECT_NOTA", 5},
        {"H5S_SELECT_APPEND", 6},
        {"H5S_SELECT_PREPEND", 7},

        // Dataset layout, alloc, fill, VDS & chunk opts
        {"H5D_COMPACT", 0},
        {"H5D_CONTIGUOUS", 1},
        {"H5D_CHUNKED", 2},
        {"H5D_VIRTUAL", 3},
        {"H5D_ALLOC_TIME_DEFAULT", 0},
        {"H5D_ALLOC_TIME_EARLY", 1},
        {"H5D_ALLOC_TIME_LATE", 2},
        {"H5D_ALLOC_TIME_INCR", 3},
        {"H5D_FILL_TIME_ALLOC", 0},
        {"H5D_FILL_TIME_NEVER", 1},
        {"H5D_FILL_TIME_IFSET", 2},
        {"H5D_FILL_VALUE_UNDEFINED", 0},
        {"H5D_FILL_VALUE_DEFAULT", 1},
        {"H5D_FILL_VALUE_USER_DEFINED", 2},
        {"H5D_SPACE_STATUS_NOT_ALLOCATED", 0},
        {"H5D_SPACE_STATUS_PART_ALLOCATED", 1},
        {"H5D_SPACE_STATUS_ALLOCATED", 2},
        {"H5D_VDS_FIRST_MISSING", 0},
        {"H5D_VDS_LAST_AVAILABLE", 1},
        {"H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS", 0x0002},

        // Datatype classes, orders, signs, pads, norms, charsets
        {"H5T_NO_CLASS", -1},
        {"H5T_INTEGER", 0},
        {"H5T_FLOAT", 1},
        {"H5T_TIME", 2},
        {"H5T_STRING", 3},
        {"H5T_BITFIELD", 4},
        {"H5T_OPAQUE", 5},
        {"H5T_COMPOUND", 6},
        {"H5T_REFERENCE", 7},
        {"H5T_ENUM", 8},
        {"H5T_VLEN", 9},
        {"H5T_ARRAY", 10},
        {"H5T_ORDER_LE", 0},
        {"H5T_ORDER_BE", 1},
        {"H5T_ORDER_VAX", 2},
        {"H5T_SGN_NONE", 0},
        {"H5T_SGN_2", 1},
        {"H5T_PAD_ZERO", 0},
        {"H5T_PAD_ONE", 1},
        {"H5T_PAD_BACKGROUND", 2},
        {"H5T_NORM_IMPLIED", 0},
        {"H5T_NORM_MSBSET", 1},
        {"H5T_NORM_NONE", 2},
        {"H5T_STR_NULLTERM", 0},
        {"H5T_STR_NULLPAD", 1},
        {"H5T_STR_SPACEPAD", 2},
        {"H5T_CSET_ASCII", 0},
        {"H5T_CSET_UTF8", 1},
        {"H5T_VARIABLE", kH5T_VARIABLE},
        {"H5T_DIR_DEFAULT", 0},
        {"H5T_DIR_ASCEND", 1},
        {"H5T_DIR_DESCEND", 2},

        // Predefined standard & native datatypes
        {"H5T_IEEE_F64LE", kH5T_IEEE_F64LE},
        {"H5T_IEEE_F64BE", kH5T_IEEE_F64BE},
        {"H5T_IEEE_F32LE", kH5T_IEEE_F32LE},
        {"H5T_IEEE_F32BE", kH5T_IEEE_F32BE},
        {"H5T_IEEE_F16LE", kH5T_IEEE_F16LE},
        {"H5T_IEEE_F16BE", kH5T_IEEE_F16BE},
        {"H5T_NATIVE_DOUBLE", kH5T_IEEE_F64LE},
        {"H5T_NATIVE_FLOAT", kH5T_IEEE_F32LE},
        {"H5T_STD_I8LE", kH5T_STD_I8LE},
        {"H5T_STD_I8BE", kH5T_STD_I8BE},
        {"H5T_STD_U8LE", kH5T_STD_U8LE},
        {"H5T_STD_U8BE", kH5T_STD_U8BE},
        {"H5T_STD_I16LE", kH5T_STD_I16LE},
        {"H5T_STD_I16BE", kH5T_STD_I16BE},
        {"H5T_STD_U16LE", kH5T_STD_U16LE},
        {"H5T_STD_U16BE", kH5T_STD_U16BE},
        {"H5T_STD_I32LE", kH5T_STD_I32LE},
        {"H5T_STD_I32BE", kH5T_STD_I32BE},
        {"H5T_STD_U32LE", kH5T_STD_U32LE},
        {"H5T_STD_U32BE", kH5T_STD_U32BE},
        {"H5T_STD_I64LE", kH5T_STD_I64LE},
        {"H5T_STD_I64BE", kH5T_STD_I64BE},
        {"H5T_STD_U64LE", kH5T_STD_U64LE},
        {"H5T_STD_U64BE", kH5T_STD_U64BE},
        {"H5T_NATIVE_SCHAR", kH5T_STD_I8LE},
        {"H5T_NATIVE_CHAR", kH5T_STD_I8LE},
        {"H5T_NATIVE_UCHAR", kH5T_STD_U8LE},
        {"H5T_NATIVE_SHORT", kH5T_STD_I16LE},
        {"H5T_NATIVE_USHORT", kH5T_STD_U16LE},
        {"H5T_NATIVE_INT", kH5T_STD_I32LE},
        {"H5T_NATIVE_UINT", kH5T_STD_U32LE},
        {"H5T_NATIVE_INT8", kH5T_STD_I8LE},
        {"H5T_NATIVE_UINT8", kH5T_STD_U8LE},
        {"H5T_NATIVE_INT16", kH5T_STD_I16LE},
        {"H5T_NATIVE_UINT16", kH5T_STD_U16LE},
        {"H5T_NATIVE_INT32", kH5T_STD_I32LE},
        {"H5T_NATIVE_UINT32", kH5T_STD_U32LE},
        {"H5T_NATIVE_INT64", kH5T_STD_I64LE},
        {"H5T_NATIVE_UINT64", kH5T_STD_U64LE},
        {"H5T_NATIVE_LONG", kH5T_STD_I64LE},
        {"H5T_NATIVE_ULONG", kH5T_STD_U64LE},
        {"H5T_NATIVE_LLONG", kH5T_STD_I64LE},
        {"H5T_NATIVE_ULLONG", kH5T_STD_U64LE},
        {"H5T_C_S1", kH5T_C_S1},
        {"H5T_STD_REF_OBJ", kH5T_STD_REF_OBJ},
        {"H5T_STD_REF_DSETREG", kH5T_STD_REF_DSETREG},
        {"H5T_STD_B8LE", kH5T_STD_B8LE},
        {"H5T_STD_B16LE", kH5T_STD_B16LE},
        {"H5T_STD_B32LE", kH5T_STD_B32LE},
        {"H5T_STD_B64LE", kH5T_STD_B64LE},
        {"H5T_NATIVE_B8", kH5T_STD_B8LE},
        {"H5T_NATIVE_B16", kH5T_STD_B16LE},
        {"H5T_NATIVE_B32", kH5T_STD_B32LE},
        {"H5T_NATIVE_B64", kH5T_STD_B64LE},

        // Identifiers, Objects, Groups, Copy flags, Links, References, Indexes, Filters
        {"H5I_BADID", -1},
        {"H5I_FILE", 1},
        {"H5I_GROUP", 2},
        {"H5I_DATATYPE", 3},
        {"H5I_DATASPACE", 4},
        {"H5I_DATASET", 5},
        {"H5I_ATTR", 6},
        {"H5I_GENPROP_CLS", 9},
        {"H5I_GENPROP_LST", 10},
        {"H5G_SAME_LOC", 0},
        {"H5G_GROUP", 0},
        {"H5G_DATASET", 1},
        {"H5G_TYPE", 2},
        {"H5G_LINK", 3},
        {"H5G_LINK_HARD", 0},
        {"H5G_LINK_SOFT", 1},
        {"H5O_TYPE_UNKNOWN", -1},
        {"H5O_TYPE_GROUP", 0},
        {"H5O_TYPE_DATASET", 1},
        {"H5O_TYPE_NAMED_DATATYPE", 2},
        {"H5O_INFO_BASIC", 0x0001},
        {"H5O_INFO_TIME", 0x0002},
        {"H5O_INFO_NUM_ATTRS", 0x0004},
        {"H5O_INFO_HDR", 0x0008},
        {"H5O_INFO_META_SIZE", 0x0010},
        {"H5O_INFO_ALL", 0x001F},
        {"H5O_COPY_SHALLOW_HIERARCHY_FLAG", 0x0001},
        {"H5O_COPY_EXPAND_SOFT_LINK_FLAG", 0x0002},
        {"H5O_COPY_EXPAND_EXT_LINK_FLAG", 0x0004},
        {"H5O_COPY_EXPAND_REFERENCE_FLAG", 0x0008},
        {"H5O_COPY_WITHOUT_ATTR_FLAG", 0x0010},
        {"H5O_COPY_PRESERVE_NULL_FLAG", 0x0020},
        {"H5L_TYPE_HARD", 0},
        {"H5L_TYPE_SOFT", 1},
        {"H5L_TYPE_EXTERNAL", 64},
        {"H5L_SAME_LOC", 0},
        {"H5R_OBJECT", 0},
        {"H5R_DATASET_REGION", 1},
        {"H5_INDEX_NAME", 0},
        {"H5_INDEX_CRT_ORDER", 1},
        {"H5_ITER_INC", 0},
        {"H5_ITER_DEC", 1},
        {"H5_ITER_NATIVE", 2},
        {"H5Z_DISABLE_EDC", 0},
        {"H5Z_ENABLE_EDC", 1},
        {"H5Z_FLAG_OPTIONAL", 0x0001},
        {"H5Z_FLAG_MANDATORY", 0x0000},
        {"H5Z_FILTER_ALL", 0},
        {"H5Z_FILTER_DEFLATE", 1},
        {"H5Z_FILTER_SHUFFLE", 2},
        {"H5Z_FILTER_FLETCHER32", 3},
        {"H5Z_FILTER_SZIP", 4},
        {"H5Z_FILTER_NBIT", 5},
        {"H5Z_FILTER_SCALEOFFSET", 6},
        {"H5_SZIP_ALLOW_K13_OPTION_MASK", 1},
        {"H5_SZIP_CHIP_OPTION_MASK", 2},
        {"H5_SZIP_EC_OPTION_MASK", 4},
        {"H5_SZIP_NN_OPTION_MASK", 32},
        {"H5Z_SO_FLOAT_DSCALE", 0},
        {"H5Z_SO_FLOAT_ESCALE", 1},
        {"H5Z_SO_INT", 2},
        {"H5Z_FILTER_CONFIG_ENCODE_ENABLED", 0x0001},
        {"H5Z_FILTER_CONFIG_DECODE_ENABLED", 0x0002},
        {"H5E_WALK_UPWARD", 0},
        {"H5E_WALK_DOWNWARD", 1},
        {"H5AC_METADATA_WRITE_STRATEGY__PROCESS_0_ONLY", 0},
        {"H5AC_METADATA_WRITE_STRATEGY__DISTRIBUTED", 1},
    };
    return keel::ArrayRef<const H5ConstEntry>(kTable, sizeof(kTable) / sizeof(kTable[0]));
}

inline keel::Optional<keel::i64> lookupH5Constant(keel::StringRef name) noexcept
{
    const auto tbl = allH5Constants();
    for (keel::usize i = 0; i < tbl.size(); ++i) {
        if (tbl[i].name == name) return tbl[i].value;
    }
    return keel::kNullOpt;
}

inline keel::i64 resolveConstOrInt(const Value &v, keel::StringRef fnName)
{
    if (v.isChar() || (v.isString() && v.numel() == 1u)) {
        const keel::String s = requireScalarText(v, fnName, "constant");
        const auto c = lookupH5Constant(s.as_ref());
        if (!c.has_value()) {
            throwH5Error(fnName, keel::format("unrecognized HDF5 constant '{}'", s.as_ref()), "unknownConstant");
        }
        return *c;
    }
    if (const H5IdPayload *p = tryGetH5Id(v)) {
        return p->id;
    }
    if (v.isNumeric() && v.numel() == 1u) {
        const keel::f64 d = v.toScalar();
        if (!keel::is_finite(d)) return -1;
        return keel::as<keel::i64>(d);
    }
    throwH5Error(fnName, "expected HDF5 constant name or numeric value", "badConstant");
}

// Resolves a predefined `kH5T_*` sentinel or an `H5ML.id` Datatype handle into a `keel::hdf5::Datatype`.
inline keel::hdf5::Datatype resolveDatatypeArg(const Value &v, keel::Allocator *alloc, keel::StringRef fnName,
                                               bool *outIsMlDefault = nullptr)
{
    using namespace keel::hdf5;
    if (outIsMlDefault) *outIsMlDefault = false;

    if (const H5IdPayload *p = tryGetH5Id(v)) {
        if (!p->isValid() || p->kind != H5IdKind::Datatype) {
            throwH5Error(fnName, "expected a valid H5T datatype identifier", "badTypeId");
        }
        return p->datatype.clone(alloc);
    }

    const keel::i64 code = resolveConstOrInt(v, fnName);
    if (code == kH5ML_DEFAULT) {
        if (outIsMlDefault) {
            *outIsMlDefault = true;
            return Datatype::float64(native_endian(), alloc);
        }
        throwH5Error(fnName, "'H5ML_DEFAULT' is only valid as a memory datatype in H5D/H5A read/write",
                     "badDefaultType");
    }

    switch (code) {
        case kH5T_IEEE_F64LE:      return Datatype::float64(Endian::Little, alloc);
        case kH5T_IEEE_F64BE:      return Datatype::float64(Endian::Big, alloc);
        case kH5T_IEEE_F32LE:      return Datatype::float32(Endian::Little, alloc);
        case kH5T_IEEE_F32BE:      return Datatype::float32(Endian::Big, alloc);
        case kH5T_IEEE_F16LE:      return Datatype::float16(Endian::Little, alloc);
        case kH5T_IEEE_F16BE:      return Datatype::float16(Endian::Big, alloc);
        case kH5T_STD_I8LE:
        case kH5T_STD_I8BE:        return Datatype::int8(alloc);
        case kH5T_STD_U8LE:
        case kH5T_STD_U8BE:        return Datatype::uint8(alloc);
        case kH5T_STD_I16LE:       return Datatype::int16(Endian::Little, alloc);
        case kH5T_STD_I16BE:       return Datatype::int16(Endian::Big, alloc);
        case kH5T_STD_U16LE:       return Datatype::uint16(Endian::Little, alloc);
        case kH5T_STD_U16BE:       return Datatype::uint16(Endian::Big, alloc);
        case kH5T_STD_I32LE:       return Datatype::int32(Endian::Little, alloc);
        case kH5T_STD_I32BE:       return Datatype::int32(Endian::Big, alloc);
        case kH5T_STD_U32LE:       return Datatype::uint32(Endian::Little, alloc);
        case kH5T_STD_U32BE:       return Datatype::uint32(Endian::Big, alloc);
        case kH5T_STD_I64LE:       return Datatype::int64(Endian::Little, alloc);
        case kH5T_STD_I64BE:       return Datatype::int64(Endian::Big, alloc);
        case kH5T_STD_U64LE:       return Datatype::uint64(Endian::Little, alloc);
        case kH5T_STD_U64BE:       return Datatype::uint64(Endian::Big, alloc);
        case kH5T_C_S1:            return Datatype::fixed_string(1u, CharEncoding::Ascii, StringPad::NullTerm, alloc);
        case kH5T_STD_REF_OBJ:     return Datatype::object_ref(alloc);
        case kH5T_STD_REF_DSETREG: return Datatype::region_ref(alloc);
        case kH5T_STD_B8LE:        return Datatype::bitfield(1u, Endian::Little, alloc);
        case kH5T_STD_B16LE:       return Datatype::bitfield(2u, Endian::Little, alloc);
        case kH5T_STD_B32LE:       return Datatype::bitfield(4u, Endian::Little, alloc);
        case kH5T_STD_B64LE:       return Datatype::bitfield(8u, Endian::Little, alloc);
        default: break;
    }
    throwH5Error(fnName, "invalid HDF5 datatype identifier or constant", "badDatatype");
}

inline keel::hdf5::Datatype toNativeDatatype(const keel::hdf5::Datatype &src, keel::Allocator *alloc)
{
    using namespace keel::hdf5;
    Datatype out = src.clone(alloc);
    out.fixed.endian = native_endian();
    out.flt.endian = native_endian();
    out.fixed.bit_offset = 0u;
    out.flt.bit_offset = 0u;
    if (out.base_type) {
        auto nb = toNativeDatatype(*out.base_type, alloc);
        *out.base_type = keel::move(nb);
    }
    for (keel::usize i = 0; i < out.members.size(); ++i) {
        if (out.members[i].type) {
            auto nm = toNativeDatatype(*out.members[i].type, alloc);
            *out.members[i].type = keel::move(nm);
        }
    }
    return out;
}

inline bool isDefaultPlistArg(const Value &v, keel::StringRef fnName)
{
    if (tryGetH5Id(v) != nullptr) return false;
    return resolveConstOrInt(v, fnName) == kH5P_DEFAULT;
}

inline const PropListBox *resolveOptionalPlist(const Value &v, PListKind expectedCls, keel::StringRef fnName)
{
    if (isDefaultPlistArg(v, fnName)) return nullptr;
    const H5IdPayload &p = requireValidH5Id(v, fnName, H5IdKind::PropList);
    if (p.plist.cls != expectedCls) {
        throwH5Error(fnName, "wrong property list class", "wrongPlistClass");
    }
    return &p.plist;
}

inline keel::String joinH5ObjectPath(keel::StringRef basePath, keel::StringRef relPath, keel::Allocator *alloc);

inline void followActiveMountOnGroup(keel::Arc<SharedFileBox> &fbox, keel::hdf5::Group &grp)
{
    for (keel::usize depth = 0u; depth < 16u && fbox; ++depth) {
        bool redirected = false;
        for (keel::usize i = 0u; i < fbox->mounts.size(); ++i) {
            const auto &m = fbox->mounts[i];
            if (m.parentGroupAddr == grp.addr() && m.childFile && m.childFile->file.is_open()) {
                fbox = m.childFile;
                grp = fbox->file.root();
                redirected = true;
                break;
            }
        }
        if (!redirected) break;
    }
}

inline keel::Pair<keel::Arc<SharedFileBox>, keel::hdf5::Group>
resolveGroupLocation(const Value &locVal, keel::StringRef fnName, keel::String *outBasePath = nullptr,
                     bool followMount = true)
{
    H5IdPayload &loc = requireValidH5Id(locVal, fnName);
    if (!loc.fileBox || !loc.fileBox->file.is_open()) {
        throwH5Error(fnName, "underlying HDF5 file is closed", "closedFile");
    }
    if (loc.kind == H5IdKind::File) {
        if (outBasePath) *outBasePath = keel::String::from("/");
        keel::Arc<SharedFileBox> fb = loc.fileBox;
        keel::hdf5::Group rg = fb->file.root();
        if (followMount) followActiveMountOnGroup(fb, rg);
        return keel::make_pair(keel::move(fb), keel::move(rg));
    }
    if (loc.kind == H5IdKind::Group) {
        if (outBasePath) *outBasePath = loc.objPath.clone();
        auto g = loc.fileBox->file.deref_group(keel::hdf5::ObjectRef{loc.group.addr()});
        if (!g.is_ok()) throwFromKeelError(fnName, g.error());
        keel::Arc<SharedFileBox> fb = loc.fileBox;
        keel::hdf5::Group grp = keel::move(g.value());
        if (followMount) followActiveMountOnGroup(fb, grp);
        return keel::make_pair(keel::move(fb), keel::move(grp));
    }
    throwH5Error(fnName, "location identifier must be an H5F file or H5G group", "badLocationId");
}

struct ResolvedMountTarget {
    keel::Arc<SharedFileBox> fileBox;
    keel::hdf5::Group baseGroup;
    keel::String relPath;
    keel::String fullLogicalPath;

    explicit ResolvedMountTarget(keel::Allocator *alloc = nullptr) noexcept
        : relPath(alloc), fullLogicalPath(alloc) {}
};

inline ResolvedMountTarget resolveGroupAndRelPath(const Value &locVal, keel::StringRef rawPath, keel::StringRef fnName,
                                                  bool followLeafMount, keel::Allocator *alloc = nullptr)
{
    keel::String basePath(alloc);
    auto [fbox, curGrp] = resolveGroupLocation(locVal, fnName, &basePath, /*followMount=*/true);
    ResolvedMountTarget out(alloc);
    out.fullLogicalPath = joinH5ObjectPath(basePath.as_ref(), rawPath, alloc);

    if (!rawPath.empty() && rawPath[0] == '/') {
        H5IdPayload &origLoc = requireValidH5Id(locVal, fnName);
        fbox = origLoc.fileBox;
        curGrp = fbox->file.root();
        followActiveMountOnGroup(fbox, curGrp);
    }

    if (fbox->mounts.empty()) {
        out.fileBox = keel::move(fbox);
        out.baseGroup = keel::move(curGrp);
        out.relPath = keel::String::from(rawPath, alloc);
        return out;
    }

    keel::StringRef rem = rawPath;
    while (!rem.empty() && rem[0] == '/') rem = rem.substr(1u);
    while (rem.size() > 1u && rem[rem.size() - 1u] == '/') rem = rem.substr(0u, rem.size() - 1u);

    if (rem.empty() || rem == ".") {
        if (followLeafMount) followActiveMountOnGroup(fbox, curGrp);
        out.fileBox = keel::move(fbox);
        out.baseGroup = keel::move(curGrp);
        out.relPath = keel::String::from(".", alloc);
        return out;
    }

    while (!rem.empty() && !fbox->mounts.empty()) {
        keel::usize slash = 0u;
        while (slash < rem.size() && rem[slash] != '/') ++slash;
        const keel::StringRef seg = rem.substr(0u, slash);
        keel::StringRef rest = (slash < rem.size()) ? rem.substr(slash + 1u) : keel::StringRef{};
        while (!rest.empty() && rest[0] == '/') rest = rest.substr(1u);

        if (seg.empty() || seg == ".") {
            rem = rest;
            continue;
        }
        if (rest.empty() && !followLeafMount) {
            break;
        }

        auto subGrp = curGrp.open_group(seg);
        if (!subGrp.is_ok()) {
            break;
        }
        bool crossedMount = false;
        for (keel::usize i = 0u; i < fbox->mounts.size(); ++i) {
            const auto &m = fbox->mounts[i];
            if (m.parentGroupAddr == subGrp->addr() && m.childFile && m.childFile->file.is_open()) {
                fbox = m.childFile;
                curGrp = fbox->file.root();
                followActiveMountOnGroup(fbox, curGrp);
                crossedMount = true;
                break;
            }
        }
        if (rest.empty()) {
            if (crossedMount) {
                rem = ".";
            }
            break;
        }
        if (!crossedMount) {
            curGrp = keel::move(subGrp.value());
        }
        rem = rest;
    }

    out.fileBox = keel::move(fbox);
    out.baseGroup = keel::move(curGrp);
    out.relPath = keel::String::from(rem.empty() ? keel::StringRef(".") : rem, alloc);
    return out;
}

inline keel::hdf5::Addr extractPayloadObjectAddr(const H5IdPayload &p, keel::StringRef fnName)
{
    if (!p.fileBox || !p.fileBox->file.is_open()) {
        throwH5Error(fnName, "identifier is not associated with an open HDF5 file", "noFile");
    }
    switch (p.kind) {
        case H5IdKind::File:     return p.fileBox->file.root().addr();
        case H5IdKind::Group:    return p.group.addr();
        case H5IdKind::Dataset:  return p.dataset.addr();
        case H5IdKind::Datatype:
            if (p.isCommittedType) return p.committedType.addr();
            break;
        default: break;
    }
    throwH5Error(fnName, "expected an H5F, H5G, H5D, or committed H5T object identifier", "badObjectId");
}

inline keel::String joinH5ObjectPath(keel::StringRef basePath, keel::StringRef relPath, keel::Allocator *alloc)
{
    if (!relPath.empty() && relPath[0] == '/') {
        return keel::String::from(relPath, alloc);
    }
    if (relPath.empty() || relPath == ".") {
        return basePath.empty() ? keel::String::from("/", alloc) : keel::String::from(basePath, alloc);
    }
    keel::String out(alloc);
    if (basePath.empty() || basePath == "/") {
        out.push_back('/');
        out.append(relPath);
    } else {
        out.append(basePath);
        out.push_back('/');
        out.append(relPath);
    }
    return out;
}

inline Value buildDefaultMdcConfigStruct(keel::Allocator *mr)
{
    Value st = Value::structure(mr);
    st.setField(0, "version", Value::scalar(1.0, mr));
    st.setField(0, "rpt_fcn_enabled", Value::logicalScalar(false, mr));
    st.setField(0, "open_trace_file", Value::logicalScalar(false, mr));
    st.setField(0, "close_trace_file", Value::logicalScalar(false, mr));
    st.setField(0, "trace_file_name", Value::fromString("", mr));
    st.setField(0, "evictions_enabled", Value::logicalScalar(true, mr));
    st.setField(0, "set_initial_size", Value::logicalScalar(true, mr));
    st.setField(0, "initial_size", Value::scalar(2097152.0, mr));
    st.setField(0, "min_clean_fraction", Value::scalar(0.01, mr));
    st.setField(0, "max_size", Value::scalar(33554432.0, mr));
    st.setField(0, "min_size", Value::scalar(1048576.0, mr));
    st.setField(0, "epoch_length", Value::scalar(50000.0, mr));
    st.setField(0, "incr_mode", Value::scalar(1.0, mr));
    st.setField(0, "lower_hr_threshold", Value::scalar(0.9, mr));
    st.setField(0, "increment", Value::scalar(2.0, mr));
    st.setField(0, "apply_max_increment", Value::logicalScalar(true, mr));
    st.setField(0, "max_increment", Value::scalar(4194304.0, mr));
    st.setField(0, "flash_incr_mode", Value::scalar(1.0, mr));
    st.setField(0, "flash_multiple", Value::scalar(1.4, mr));
    st.setField(0, "flash_threshold", Value::scalar(0.25, mr));
    st.setField(0, "decr_mode", Value::scalar(2.0, mr));
    st.setField(0, "upper_hr_threshold", Value::scalar(0.999, mr));
    st.setField(0, "decrement", Value::scalar(0.9, mr));
    st.setField(0, "apply_max_decrement", Value::logicalScalar(true, mr));
    st.setField(0, "max_decrement", Value::scalar(1048576.0, mr));
    st.setField(0, "epochs_before_eviction", Value::scalar(3.0, mr));
    st.setField(0, "apply_empty_reserve", Value::logicalScalar(true, mr));
    st.setField(0, "empty_reserve", Value::scalar(0.1, mr));
    st.setField(0, "dirty_bytes_threshold", Value::scalar(262144.0, mr));
    st.setField(0, "metadata_write_strategy", Value::scalar(1.0, mr));
    return st;
}

inline keel::SmallArray<keel::u64, 8> extractH5DimsVec(const Value &v, keel::StringRef fnName, bool allowUnlimited,
                                                       keel::Allocator *alloc = nullptr)
{
    if (!v.isNumeric()) {
        throwH5Error(fnName, "dimensions argument must be numeric", "badDims");
    }
    keel::SmallArray<keel::u64, 8> out(alloc);
    out.resize(v.numel());
    keel::ArenaTemp scratch = keel::get_scratch(alloc);
    const auto vd = v.viewDouble(scratch);
    for (keel::usize i = 0; i < v.numel(); ++i) {
        const keel::f64 d = vd[i];
        if (keel::is_nan(d)) throwH5Error(fnName, "dimension cannot be NaN", "nanDim");
        if (!keel::is_finite(d) || d < 0.0) {
            if (!allowUnlimited) {
                throwH5Error(fnName, "dimension must be a non-negative integer", "negativeDim");
            }
            out[i] = keel::hdf5::kUnlimitedDim;
        } else {
            out[i] = keel::as<keel::u64>(d);
        }
    }
    return out;
}

inline keel::hdf5::IndexField toIndexField(keel::i64 idxCode) noexcept
{
    return (idxCode == 1) ? keel::hdf5::IndexField::CreationOrder : keel::hdf5::IndexField::Name;
}

inline keel::hdf5::IterOrder toIterOrder(keel::i64 ordCode) noexcept
{
    if (ordCode == 1) return keel::hdf5::IterOrder::Decreasing;
    if (ordCode == 2) return keel::hdf5::IterOrder::Native;
    return keel::hdf5::IterOrder::Increasing;
}

inline void stripTrailingTextEncoding(keel::ArrayRef<Value> &args, keel::usize minBaseArgs, keel::StringRef fnName)
{
    if (args.size() >= minBaseArgs + 2u) {
        const Value &kVal = args[args.size() - 2u];
        if ((kVal.isChar() || (kVal.isString() && kVal.numel() == 1u)) && tryGetH5Id(kVal) == nullptr) {
            const keel::String k = hdf5_detail::requireScalarText(kVal, fnName, "option");
            if (hdf5_detail::eqIgnoreCase(k.as_ref(), "TextEncoding")) {
                const keel::String enc = hdf5_detail::requireScalarText(args[args.size() - 1u], fnName, "TextEncoding");
                if (!hdf5_detail::eqIgnoreCase(enc.as_ref(), "UTF-8") &&
                    !hdf5_detail::eqIgnoreCase(enc.as_ref(), "system")) {
                    hdf5_detail::throwH5Error(fnName, "TextEncoding must be 'UTF-8' or 'system'", "badTextEncoding");
                }
                args = keel::ArrayRef<Value>(args.data(), args.size() - 2u);
            }
        }
    }
}

inline Value wrapOpenedObjectAtAddr(keel::Arc<SharedFileBox> fbox, keel::hdf5::Addr addr, keel::String objPath,
                                    keel::Allocator *mr, keel::StringRef fnName)
{
    auto oi = fbox->file.deref_info(keel::hdf5::ObjectRef{addr});
    if (!oi.is_ok()) hdf5_detail::throwFromKeelError(fnName, oi.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->fileBox = fbox;
    hp->objPath = keel::move(objPath);
    if (oi->type == keel::hdf5::ObjectType::Group) {
        hp->kind = H5IdKind::Group;
        hp->group = fbox->file.deref_group(keel::hdf5::ObjectRef{addr}).value();
    } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
        hp->kind = H5IdKind::Dataset;
        hp->dataset = fbox->file.deref_dataset(keel::hdf5::ObjectRef{addr}).value();
    } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        hp->kind = H5IdKind::Datatype;
        hp->isCommittedType = true;
        hp->typeLocked = true;
        hp->committedType = fbox->file.deref_datatype(keel::hdf5::ObjectRef{addr}).value();
        hp->datatype = hp->committedType.datatype(mr).value();
    } else {
        hdf5_detail::throwH5Error(fnName, "unsupported HDF5 object type");
    }
    return wrapH5Payload(keel::move(hp), mr);
}

void register_hdf5_low_plist(Engine &engine);
void register_hdf5_low_plist_ext(Engine &engine);
void register_hdf5_low_h5s(Engine &engine);
void register_hdf5_low_h5t(Engine &engine);
void register_hdf5_low_h5d_h5a(Engine &engine);
void register_hdf5_low_links_obj(Engine &engine);
void register_hdf5_low_refs_ds(Engine &engine);

} // namespace numkit::builtin::hdf5_low
