// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_plist.cpp
//
// Low-level MATLAB HDF5 `H5P` core, layout, filter, fill, external, virtual,
// and creation-order property list operations.

#include "hdf5/hdf5_low_handles.hpp"

#include <keel/arena.h>

namespace numkit::builtin::hdf5_low {

namespace {

// ============================================================================
// H5P — Core, Layout, Filter, Fill, External & Virtual Dataset Properties
// ============================================================================

PListKind parsePListClass(const Value &v, keel::StringRef fnName)
{
    if (const H5IdPayload *p = tryGetH5Id(v)) {
        if (p->isValid() && p->kind == H5IdKind::PropList) return p->plist.cls;
    }
    const keel::i64 c = resolveConstOrInt(v, fnName);
    switch (c) {
        case kH5P_FILE_CREATE:      return PListKind::FileCreate;
        case kH5P_FILE_ACCESS:      return PListKind::FileAccess;
        case kH5P_GROUP_CREATE:     return PListKind::GroupCreate;
        case kH5P_GROUP_ACCESS:     return PListKind::LinkAccess;
        case kH5P_LINK_CREATE:      return PListKind::LinkCreate;
        case kH5P_LINK_ACCESS:      return PListKind::LinkAccess;
        case kH5P_DATASET_CREATE:   return PListKind::DatasetCreate;
        case kH5P_DATASET_ACCESS:   return PListKind::DatasetAccess;
        case kH5P_DATASET_XFER:     return PListKind::DatasetXfer;
        case kH5P_ATTRIBUTE_CREATE: return PListKind::AttributeCreate;
        case kH5P_STRING_CREATE:    return PListKind::AttributeCreate;
        case kH5P_OBJECT_COPY:      return PListKind::ObjectCopy;
        case kH5P_OBJECT_CREATE:    return PListKind::DatasetCreate;
        case kH5P_DATATYPE_CREATE:  return PListKind::DatatypeCreate;
        case kH5P_DATATYPE_ACCESS:  return PListKind::LinkAccess;
        case kH5P_FILE_MOUNT:       return PListKind::LinkAccess;
        default: break;
    }
    throwH5Error(fnName, "unrecognized property list class", "badPlistClass");
}

void h5p_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.create");
    auto *mr = ctx.engine->allocator();
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = parsePListClass(args[0], "H5P.create");
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.copy");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &src = requireValidH5Id(args[0], "H5P.copy", H5IdKind::PropList);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist = src.plist.clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.close");
    if (isDefaultPlistArg(args[0], "H5P.close")) return;
    requireValidH5Id(args[0], "H5P.close", H5IdKind::PropList).closeNow();
}

void h5p_close_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.close_class");
    if (H5IdPayload *p = tryGetH5Id(args[0])) p->closeNow();
}

void h5p_equal(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.equal");
    if (tryGetH5Id(args[0]) == nullptr && tryGetH5Id(args[1]) == nullptr) {
        const keel::i64 ca = resolveConstOrInt(args[0], "H5P.equal");
        const keel::i64 cb = resolveConstOrInt(args[1], "H5P.equal");
        outs[0] = Value::scalar((ca == cb) ? 1.0 : 0.0, ctx.engine->allocator());
        return;
    }
    const H5IdPayload &a = requireValidH5Id(args[0], "H5P.equal", H5IdKind::PropList);
    const H5IdPayload &b = requireValidH5Id(args[1], "H5P.equal", H5IdKind::PropList);
    outs[0] = Value::scalar((a.plist.cls == b.plist.cls) ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_get_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_class");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_class", H5IdKind::PropList);
    const keel::i64 code = kH5P_FILE_CREATE - keel::as<keel::i64>(keel::to_underlying(p.plist.cls));
    outs[0] = Value::scalar(keel::as<keel::f64>(code), ctx.engine->allocator());
}

void h5p_get_class_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_class_name");
    const PListKind k = parsePListClass(args[0], "H5P.get_class_name");
    keel::StringRef nm = "dataset create";
    switch (k) {
        case PListKind::FileCreate:      nm = "file create"; break;
        case PListKind::FileAccess:      nm = "file access"; break;
        case PListKind::GroupCreate:     nm = "group create"; break;
        case PListKind::LinkCreate:      nm = "link create"; break;
        case PListKind::LinkAccess:      nm = "link access"; break;
        case PListKind::DatasetCreate:   nm = "dataset create"; break;
        case PListKind::DatasetAccess:   nm = "dataset access"; break;
        case PListKind::DatasetXfer:     nm = "data transfer"; break;
        case PListKind::AttributeCreate: nm = "attribute create"; break;
        case PListKind::ObjectCopy:      nm = "object copy"; break;
        case PListKind::DatatypeCreate:  nm = "datatype create"; break;
    }
    outs[0] = Value::fromString(nm, ctx.engine->allocator());
}

void h5p_get_class_parent(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_class_parent");
    const PListKind k = parsePListClass(args[0], "H5P.get_class_parent");
    keel::i64 parent = kH5P_ROOT;
    if (k == PListKind::FileCreate || k == PListKind::GroupCreate || k == PListKind::DatasetCreate ||
        k == PListKind::DatatypeCreate) {
        parent = kH5P_OBJECT_CREATE;
    } else if (k == PListKind::LinkCreate || k == PListKind::AttributeCreate) {
        parent = kH5P_STRING_CREATE;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(parent), ctx.engine->allocator());
}

void h5p_isa_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.isa_class");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.isa_class", H5IdKind::PropList);
    const PListKind want = parsePListClass(args[1], "H5P.isa_class");
    outs[0] = Value::scalar((p.plist.cls == want) ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_userblock(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_userblock");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_userblock", H5IdKind::PropList);
    const keel::u64 sz = keel::as<keel::u64>(args[1].toScalar());
    if (sz != 0u && (sz < 512u || (sz & (sz - 1u)) != 0u)) {
        throwH5Error("H5P.set_userblock", "userblock size must be 0 or a power of two >= 512", "badUserblock");
    }
    p.plist.fcpl.userblock_size = sz;
}

void h5p_get_userblock(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_userblock");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_userblock", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.userblock_size), ctx.engine->allocator());
}

void h5p_set_sizes(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_sizes");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_sizes", H5IdKind::PropList);
    p.plist.fcpl.sizeof_addr = keel::as<keel::u8>(args[1].toScalar());
    p.plist.fcpl.sizeof_size = keel::as<keel::u8>(args[2].toScalar());
}

void h5p_get_sizes(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_sizes");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_sizes", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.sizeof_addr), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.sizeof_size), mr);
    }
}

void h5p_set_sym_k(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_sym_k");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_sym_k", H5IdKind::PropList);
    p.plist.fcpl.group_btree_k = keel::as<keel::u16>(args[1].toScalar());
    p.plist.fcpl.sym_leaf_k = keel::as<keel::u16>(args[2].toScalar());
}

void h5p_get_sym_k(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_sym_k");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_sym_k", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.group_btree_k), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.sym_leaf_k), mr);
    }
}

void h5p_set_istore_k(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_istore_k");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_istore_k", H5IdKind::PropList);
    p.plist.fcpl.istore_k = keel::as<keel::u16>(args[1].toScalar());
}

void h5p_get_istore_k(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_istore_k");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_istore_k", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcpl.istore_k), ctx.engine->allocator());
}

void h5p_get_version(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_version");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_version", H5IdKind::PropList);
    const keel::u8 sbVer = (p.plist.fcpl.superblock_version_override != 0xFFu)
                               ? p.plist.fcpl.superblock_version_override
                               : 2u;
    outs[0] = Value::scalar(keel::as<keel::f64>(sbVer), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(0.0, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(0.0, mr);
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(0.0, mr);
}

void h5p_set_libver_bounds(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_libver_bounds");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_libver_bounds", H5IdKind::PropList);
    const keel::i64 lo = resolveConstOrInt(args[1], "H5P.set_libver_bounds");
    const keel::i64 hi = resolveConstOrInt(args[2], "H5P.set_libver_bounds");
    if (lo < 0 || lo > 4 || hi < 1 || hi > 4 || lo > hi) {
        throwH5Error("H5P.set_libver_bounds", "invalid libver bounds (high must be >= H5F_LIBVER_V18 and >= low)",
                     "badLibver");
    }
    p.plist.fapl.libver_low = keel::from_underlying<keel::hdf5::LibVer>(keel::as<keel::u8>(lo));
    p.plist.fapl.libver_high = keel::from_underlying<keel::hdf5::LibVer>(keel::as<keel::u8>(hi));
}

void h5p_get_libver_bounds(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                           CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_libver_bounds");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_libver_bounds", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.fapl.libver_low)), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.fapl.libver_high)), mr);
    }
}

void h5p_set_alignment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_alignment");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_alignment", H5IdKind::PropList);
    p.plist.fapl.alignment_threshold = keel::as<keel::u64>(args[1].toScalar());
    p.plist.fapl.alignment_value = keel::as<keel::u64>(args[2].toScalar());
}

void h5p_get_alignment(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_alignment");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_alignment", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fapl.alignment_threshold), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.fapl.alignment_value), mr);
    }
}

void h5p_set_chunk(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_chunk");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_chunk", H5IdKind::PropList);
    const auto cdims = extractH5DimsVec(args[1], "H5P.set_chunk", false, ctx.engine->allocator());
    p.plist.dcpl.set_chunk(cdims.as_ref());
}

void h5p_get_chunk(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_chunk");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_chunk", H5IdKind::PropList);
    const auto &cd = p.plist.dcpl.chunk_dims;
    outs[0] = Value::scalar(keel::as<keel::f64>(cd.size()), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        Value v = Value::matrix(1u, cd.size(), ValueType::DOUBLE, mr);
        keel::f64 *dst = v.doubleDataMut();
        for (keel::usize i = 0; i < cd.size(); ++i) dst[i] = keel::as<keel::f64>(cd[i]);
        outs[1] = keel::move(v);
    }
}

void h5p_set_chunk_opts(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_chunk_opts");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_chunk_opts", H5IdKind::PropList);
    p.plist.chunkOpts = keel::as<keel::u32>(resolveConstOrInt(args[1], "H5P.set_chunk_opts"));
}

void h5p_get_chunk_opts(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_chunk_opts");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_chunk_opts", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.chunkOpts), ctx.engine->allocator());
}

void h5p_set_layout(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_layout");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_layout", H5IdKind::PropList);
    const keel::i64 lc = resolveConstOrInt(args[1], "H5P.set_layout");
    if (lc < 0 || lc > 3) throwH5Error("H5P.set_layout", "invalid layout class");
    p.plist.dcpl.layout = keel::from_underlying<keel::hdf5::LayoutClass>(keel::as<keel::u8>(lc));
}

void h5p_get_layout(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_layout");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_layout", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.dcpl.layout)), ctx.engine->allocator());
}

void h5p_set_deflate(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_deflate");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_deflate", H5IdKind::PropList);
    p.plist.dcpl.filters.add_deflate(keel::as<keel::u32>(args[1].toScalar()));
}

void h5p_set_shuffle(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.set_shuffle");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_shuffle", H5IdKind::PropList);
    p.plist.dcpl.filters.add_shuffle();
}

void h5p_set_fletcher32(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.set_fletcher32");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fletcher32", H5IdKind::PropList);
    p.plist.dcpl.filters.add_fletcher32();
}

void h5p_set_nbit(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.set_nbit");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_nbit", H5IdKind::PropList);
    p.plist.dcpl.filters.add_nbit();
}

void h5p_set_scaleoffset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_scaleoffset");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_scaleoffset", H5IdKind::PropList);
    const keel::i64 st = resolveConstOrInt(args[1], "H5P.set_scaleoffset");
    const keel::i32 sf = keel::as<keel::i32>(args[2].toScalar());
    p.plist.dcpl.filters.add_scaleoffset(
        keel::from_underlying<keel::hdf5::ScaleOffsetType>(keel::as<keel::u32>(st)), sf);
}

void h5p_set_szip(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_szip");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_szip", H5IdKind::PropList);
    const keel::u32 optMask = keel::as<keel::u32>(resolveConstOrInt(args[1], "H5P.set_szip"));
    const keel::u32 ppb = keel::as<keel::u32>(args[2].toScalar());
    keel::hdf5::FilterSpec fs(mr);
    fs.id = keel::hdf5::FilterId::kSzip;
    fs.flags = 0u;
    fs.name = keel::String::from("szip", mr);
    fs.cd_values.push_back(optMask);
    fs.cd_values.push_back(ppb);
    p.plist.dcpl.filters.filters.push_back(keel::move(fs));
}

void h5p_set_filter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.set_filter");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_filter", H5IdKind::PropList);
    const keel::u16 fid = keel::as<keel::u16>(resolveConstOrInt(args[1], "H5P.set_filter"));
    const keel::u16 flags = keel::as<keel::u16>(resolveConstOrInt(args[2], "H5P.set_filter"));
    keel::hdf5::FilterSpec fs(mr);
    fs.id = fid;
    fs.flags = flags;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cdD = args[3].viewDouble(scratch);
    for (keel::usize i = 0; i < args[3].numel(); ++i) {
        fs.cd_values.push_back(keel::as<keel::u32>(cdD[i]));
    }
    p.plist.dcpl.filters.filters.push_back(keel::move(fs));
}

void h5p_modify_filter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.modify_filter");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.modify_filter", H5IdKind::PropList);
    const keel::u16 fid = keel::as<keel::u16>(resolveConstOrInt(args[1], "H5P.modify_filter"));
    const keel::u16 flags = keel::as<keel::u16>(resolveConstOrInt(args[2], "H5P.modify_filter"));
    for (keel::usize i = 0; i < p.plist.dcpl.filters.filters.size(); ++i) {
        auto &fs = p.plist.dcpl.filters.filters[i];
        if (fs.id == fid) {
            fs.flags = flags;
            fs.cd_values.clear();
            keel::ArenaTemp scratch = keel::get_scratch();
            const auto cdD = args[3].viewDouble(scratch);
            for (keel::usize k = 0; k < args[3].numel(); ++k) {
                fs.cd_values.push_back(keel::as<keel::u32>(cdD[k]));
            }
            return;
        }
    }
    throwH5Error("H5P.modify_filter", "filter not found in pipeline", "filterNotFound");
}

void h5p_remove_filter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.remove_filter");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.remove_filter", H5IdKind::PropList);
    const keel::i64 fid = resolveConstOrInt(args[1], "H5P.remove_filter");
    if (fid == 0) { // H5Z_FILTER_ALL
        p.plist.dcpl.filters.filters.clear();
        return;
    }
    auto &vec = p.plist.dcpl.filters.filters;
    for (keel::usize i = 0; i < vec.size(); ++i) {
        if (vec[i].id == keel::as<keel::u16>(fid)) {
            for (keel::usize j = i + 1u; j < vec.size(); ++j) vec[j - 1u] = keel::move(vec[j]);
            vec.pop_back();
            return;
        }
    }
    throwH5Error("H5P.remove_filter", "filter not found in pipeline", "filterNotFound");
}

void h5p_all_filters_avail(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.all_filters_avail");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.all_filters_avail", H5IdKind::PropList);
    bool allOk = true;
    for (keel::usize i = 0; i < p.plist.dcpl.filters.filters.size(); ++i) {
        if (!keel::hdf5::is_builtin_filter_available(p.plist.dcpl.filters.filters[i].id)) {
            allOk = false;
            break;
        }
    }
    outs[0] = Value::logicalScalar(allOk, ctx.engine->allocator());
}

void h5p_get_nfilters(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_nfilters");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_nfilters", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dcpl.filters.size()), ctx.engine->allocator());
}

void h5p_get_filter(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_filter");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_filter", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.filters.size()) throwH5Error("H5P.get_filter", "filter index out of range");
    const auto &fs = p.plist.dcpl.filters.filters[idx];

    outs[0] = Value::scalar(keel::as<keel::f64>(fs.id), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(fs.flags), mr);
    if (nargout >= 3u && outs.size() >= 3u) {
        Value cd = Value::matrix(1u, fs.cd_values.size(), ValueType::DOUBLE, mr);
        keel::f64 *dst = cd.doubleDataMut();
        for (keel::usize i = 0; i < fs.cd_values.size(); ++i) dst[i] = keel::as<keel::f64>(fs.cd_values[i]);
        outs[2] = keel::move(cd);
    }
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::fromString(fs.name.as_ref(), mr);
    if (nargout >= 5u && outs.size() >= 5u) outs[4] = Value::scalar(3.0, mr);
}

void h5p_get_filter_by_id(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                          CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_filter_by_id");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_filter_by_id", H5IdKind::PropList);
    const keel::u16 fid = keel::as<keel::u16>(resolveConstOrInt(args[1], "H5P.get_filter_by_id"));
    for (keel::usize idx = 0; idx < p.plist.dcpl.filters.size(); ++idx) {
        const auto &fs = p.plist.dcpl.filters.filters[idx];
        if (fs.id != fid) continue;
        outs[0] = Value::scalar(keel::as<keel::f64>(fs.flags), mr);
        if (nargout >= 2u && outs.size() >= 2u) {
            Value cd = Value::matrix(1u, fs.cd_values.size(), ValueType::DOUBLE, mr);
            keel::f64 *dst = cd.doubleDataMut();
            for (keel::usize i = 0; i < fs.cd_values.size(); ++i) dst[i] = keel::as<keel::f64>(fs.cd_values[i]);
            outs[1] = keel::move(cd);
        }
        if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::fromString(fs.name.as_ref(), mr);
        if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(3.0, mr);
        return;
    }
    throwH5Error("H5P.get_filter_by_id", "filter not found in pipeline", "filterNotFound");
}

void h5p_set_fill_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_fill_value");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fill_value", H5IdKind::PropList);
    bool isDef = false;
    keel::hdf5::Datatype dt = resolveDatatypeArg(args[1], mr, "H5P.set_fill_value", &isDef);
    if (isDef) dt = valueTypeToHdf5Datatype(args[2]);

    if (dt.is_vlen_string()) {
        const keel::String fv = requireScalarText(args[2], "H5P.set_fill_value", "value");
        p.plist.dcpl.set_fill_value_string(fv.as_ref());
        return;
    }
    if (dt.is_fixed_string()) {
        const keel::String fv = requireScalarText(args[2], "H5P.set_fill_value", "value");
        keel::Array<keel::u8> raw(mr);
        raw.resize(dt.byte_size, (dt.str.pad == keel::hdf5::StringPad::SpacePad) ? keel::u8{' '} : keel::u8{0u});
        const keel::usize n = keel::min(fv.size(), keel::as<keel::usize>(dt.byte_size));
        if (n > 0u) keel::mem_copy(raw.data(), fv.data(), n);
        p.plist.dcpl.set_fill_value_bytes(raw.as_ref());
        return;
    }

    const keel::f64 v = args[2].toScalar();
    keel::Array<keel::u8> raw(mr);
    raw.resize(dt.byte_size, 0u);
    auto cerr = keel::hdf5::convert_elements(
        keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&v), 8u), dt,
        raw.as_mut_ref(), 1u);
    if (cerr.is_err()) throwFromKeelError("H5P.set_fill_value", cerr);
    p.plist.dcpl.set_fill_value_bytes(raw.as_ref());
}

void h5p_get_fill_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_fill_value");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fill_value", H5IdKind::PropList);
    bool isDef = false;
    keel::hdf5::Datatype dt = resolveDatatypeArg(args[1], mr, "H5P.get_fill_value", &isDef);
    if (isDef) dt = keel::hdf5::Datatype::float64();

    if (dt.is_vlen_string()) {
        const keel::StringRef sr = p.plist.dcpl.has_string_fill_value ? p.plist.dcpl.string_fill_value.as_ref()
                                                                      : keel::StringRef{};
        Value c = Value::cell(1u, 1u, mr);
        c.cellAt(0) = Value::fromString(sr, mr);
        outs[0] = keel::move(c);
        return;
    }

    keel::Array<keel::u8> raw(mr);
    if (p.plist.dcpl.has_explicit_fill_value && !p.plist.dcpl.fill_value.empty()) {
        raw = p.plist.dcpl.fill_value.clone(mr);
    } else {
        raw.resize(dt.byte_size, 0u);
    }
    const keel::usize oneDims[2] = {1u, 1u};
    outs[0] = decodeMemoryElementsToValue(dt, raw.as_ref(), keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr,
                                          nullptr, nullptr, true, mr, "H5P.get_fill_value");
}

void h5p_fill_value_defined(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.fill_value_defined");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.fill_value_defined", H5IdKind::PropList);
    outs[0] = Value::scalar(p.plist.dcpl.has_explicit_fill_value ? 2.0 : 1.0, ctx.engine->allocator());
}

void h5p_set_fill_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_fill_time");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fill_time", H5IdKind::PropList);
    p.plist.dcpl.fill_time =
        keel::from_underlying<keel::hdf5::FillTime>(keel::as<keel::u8>(resolveConstOrInt(args[1], "H5P.set_fill_time")));
}

void h5p_get_fill_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_fill_time");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fill_time", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.dcpl.fill_time)), ctx.engine->allocator());
}

void h5p_set_alloc_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_alloc_time");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_alloc_time", H5IdKind::PropList);
    p.plist.dcpl.alloc_time = keel::from_underlying<keel::hdf5::AllocTime>(
        keel::as<keel::u8>(resolveConstOrInt(args[1], "H5P.set_alloc_time")));
}

void h5p_get_alloc_time(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_alloc_time");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_alloc_time", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(p.plist.dcpl.alloc_time)), ctx.engine->allocator());
}

void h5p_set_external(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.set_external");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_external", H5IdKind::PropList);
    keel::hdf5::ExternalSegment seg(mr);
    seg.file_name = requireScalarText(args[1], "H5P.set_external", "name").clone(mr);
    seg.offset = keel::as<keel::u64>(args[2].toScalar());
    const keel::i64 sz = resolveConstOrInt(args[3], "H5P.set_external");
    seg.byte_size = (sz < 0) ? keel::hdf5::kUnlimitedDim : keel::as<keel::u64>(sz);
    p.plist.dcpl.external_segments.push_back(keel::move(seg));
}

void h5p_get_external_count(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_external_count");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_external_count", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dcpl.external_segments.size()), ctx.engine->allocator());
}

void h5p_get_external(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_external");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_external", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.external_segments.size()) throwH5Error("H5P.get_external", "external index out of range");
    const auto &seg = p.plist.dcpl.external_segments[idx];
    outs[0] = Value::fromString(seg.file_name.as_ref(), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(seg.offset), mr);
    if (nargout >= 3u && outs.size() >= 3u) {
        outs[2] = Value::scalar(
            (seg.byte_size == keel::hdf5::kUnlimitedDim) ? -1.0 : keel::as<keel::f64>(seg.byte_size), mr);
    }
}

void h5p_set_virtual(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, 5, "H5P.set_virtual");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &dcpl = requireValidH5Id(args[0], "H5P.set_virtual", H5IdKind::PropList);
    const H5IdPayload &vspace = requireValidH5Id(args[1], "H5P.set_virtual", H5IdKind::Dataspace);
    const keel::String srcFile = requireScalarText(args[2], "H5P.set_virtual", "src_file_name");
    const keel::String srcDset = requireScalarText(args[3], "H5P.set_virtual", "src_dset_name");
    const H5IdPayload &srcSpace = requireValidH5Id(args[4], "H5P.set_virtual", H5IdKind::Dataspace);

    dcpl.plist.dcpl.layout = keel::hdf5::LayoutClass::Virtual;
    keel::hdf5::VirtualMapping vm(mr);
    vm.vspace = vspace.dataspace.clone(mr);
    vm.src_file_name = srcFile.clone(mr);
    vm.src_dset_name = srcDset.clone(mr);
    vm.src_space = srcSpace.dataspace.clone(mr);
    dcpl.plist.dcpl.virtual_mappings.push_back(keel::move(vm));
}

void h5p_get_virtual_count(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_virtual_count");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_count", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dcpl.virtual_mappings.size()), ctx.engine->allocator());
}

void h5p_get_virtual_filename(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_virtual_filename");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_filename", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_filename", "mapping index out of range");
    outs[0] = Value::fromString(p.plist.dcpl.virtual_mappings[idx].src_file_name.as_ref(), mr);
}

void h5p_get_virtual_dsetname(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_virtual_dsetname");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_dsetname", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_dsetname", "mapping index out of range");
    outs[0] = Value::fromString(p.plist.dcpl.virtual_mappings[idx].src_dset_name.as_ref(), mr);
}

void h5p_get_virtual_vspace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_virtual_vspace");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_vspace", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_vspace", "mapping index out of range");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = p.plist.dcpl.virtual_mappings[idx].vspace.clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_get_virtual_srcspace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_virtual_srcspace");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_srcspace", H5IdKind::PropList);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= p.plist.dcpl.virtual_mappings.size()) throwH5Error("H5P.get_virtual_srcspace", "mapping index out of range");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = p.plist.dcpl.virtual_mappings[idx].src_space.clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5p_set_virtual_view(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_virtual_view");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_virtual_view", H5IdKind::PropList);
    p.plist.virtualView = resolveConstOrInt(args[1], "H5P.set_virtual_view");
}

void h5p_get_virtual_view(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_virtual_view");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_view", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.virtualView), ctx.engine->allocator());
}

void h5p_set_virtual_printf_gap(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_virtual_printf_gap");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_virtual_printf_gap", H5IdKind::PropList);
    p.plist.virtualPrintfGap = keel::as<keel::u64>(args[1].toScalar());
}

void h5p_get_virtual_printf_gap(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_virtual_printf_gap");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_virtual_printf_gap", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.virtualPrintfGap), ctx.engine->allocator());
}

void h5p_set_create_intermediate_group(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_create_intermediate_group");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_create_intermediate_group", H5IdKind::PropList);
    p.plist.lcpl.create_intermediate_groups = (args[1].isLogical() ? args[1].toBool() : (args[1].toScalar() != 0.0));
}

void h5p_get_create_intermediate_group(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                       CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_create_intermediate_group");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_create_intermediate_group", H5IdKind::PropList);
    outs[0] = Value::scalar(p.plist.lcpl.create_intermediate_groups ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_char_encoding(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_char_encoding");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_char_encoding", H5IdKind::PropList);
    const keel::i64 enc = resolveConstOrInt(args[1], "H5P.set_char_encoding");
    const auto ce = (enc == 1) ? keel::hdf5::CharEncoding::Utf8 : keel::hdf5::CharEncoding::Ascii;
    p.plist.lcpl.char_encoding = ce;
    p.plist.acpl.char_encoding = ce;
}

void h5p_get_char_encoding(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_char_encoding");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_char_encoding", H5IdKind::PropList);
    const auto ce = (p.plist.cls == PListKind::AttributeCreate) ? p.plist.acpl.char_encoding : p.plist.lcpl.char_encoding;
    outs[0] = Value::scalar((ce == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_link_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_link_creation_order");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_link_creation_order", H5IdKind::PropList);
    const keel::i64 flags = resolveConstOrInt(args[1], "H5P.set_link_creation_order");
    p.plist.gcpl.track_link_creation_order = ((flags & 0x01) != 0);
    p.plist.gcpl.index_link_creation_order = ((flags & 0x02) != 0);
}

void h5p_get_link_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_link_creation_order");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_link_creation_order", H5IdKind::PropList);
    keel::u32 flags = 0u;
    if (p.plist.gcpl.track_link_creation_order) flags |= 0x01u;
    if (p.plist.gcpl.index_link_creation_order) flags |= 0x02u;
    outs[0] = Value::scalar(keel::as<keel::f64>(flags), ctx.engine->allocator());
}

void h5p_set_link_phase_change(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_link_phase_change");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_link_phase_change", H5IdKind::PropList);
    p.plist.gcpl.max_compact_links = keel::as<keel::u16>(args[1].toScalar());
    p.plist.gcpl.min_dense_links = keel::as<keel::u16>(args[2].toScalar());
}

void h5p_get_link_phase_change(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                               CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_link_phase_change");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_link_phase_change", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.gcpl.max_compact_links), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.gcpl.min_dense_links), mr);
    }
}

void h5p_set_attr_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_attr_creation_order");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_attr_creation_order", H5IdKind::PropList);
    const keel::i64 flags = resolveConstOrInt(args[1], "H5P.set_attr_creation_order");
    p.plist.gcpl.track_attr_creation_order = ((flags & 0x01) != 0);
    p.plist.gcpl.index_attr_creation_order = ((flags & 0x02) != 0);
    p.plist.dcpl.track_attr_creation_order = ((flags & 0x01) != 0);
    p.plist.dcpl.index_attr_creation_order = ((flags & 0x02) != 0);
}

void h5p_get_attr_creation_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_attr_creation_order");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_attr_creation_order", H5IdKind::PropList);
    keel::u32 flags = 0u;
    if (p.plist.dcpl.track_attr_creation_order || p.plist.gcpl.track_attr_creation_order) flags |= 0x01u;
    if (p.plist.dcpl.index_attr_creation_order || p.plist.gcpl.index_attr_creation_order) flags |= 0x02u;
    outs[0] = Value::scalar(keel::as<keel::f64>(flags), ctx.engine->allocator());
}

void h5p_set_attr_phase_change(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_attr_phase_change");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_attr_phase_change", H5IdKind::PropList);
    const keel::u16 mc = keel::as<keel::u16>(args[1].toScalar());
    const keel::u16 md = keel::as<keel::u16>(args[2].toScalar());
    p.plist.gcpl.max_compact_attrs = mc;
    p.plist.gcpl.min_dense_attrs = md;
    p.plist.dcpl.max_compact_attrs = mc;
    p.plist.dcpl.min_dense_attrs = md;
}

void h5p_get_attr_phase_change(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                               CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_attr_phase_change");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_attr_phase_change", H5IdKind::PropList);
    const keel::u16 mc = (p.plist.cls == PListKind::GroupCreate) ? p.plist.gcpl.max_compact_attrs
                                                                 : p.plist.dcpl.max_compact_attrs;
    const keel::u16 md = (p.plist.cls == PListKind::GroupCreate) ? p.plist.gcpl.min_dense_attrs
                                                                 : p.plist.dcpl.min_dense_attrs;
    outs[0] = Value::scalar(keel::as<keel::f64>(mc), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(md), mr);
}

void h5p_set_chunk_cache(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.set_chunk_cache");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_chunk_cache", H5IdKind::PropList);
    p.plist.dapl.chunk_cache_slots = keel::as<keel::usize>(args[1].toScalar());
    p.plist.dapl.chunk_cache_bytes = keel::as<keel::usize>(args[2].toScalar());
    p.plist.fapl.chunk_cache_slots = p.plist.dapl.chunk_cache_slots;
    p.plist.fapl.chunk_cache_bytes = p.plist.dapl.chunk_cache_bytes;
    p.plist.cacheW0 = args[3].toScalar();
}

void h5p_get_chunk_cache(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_chunk_cache");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_chunk_cache", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.dapl.chunk_cache_slots), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.dapl.chunk_cache_bytes), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(p.plist.cacheW0, mr);
}

} // namespace

void register_hdf5_low_plist(Engine &engine)
{
    engine.registerFunction("H5P.create",                        &h5p_create);
    engine.registerFunction("H5P.copy",                          &h5p_copy);
    engine.registerFunction("H5P.close",                         &h5p_close);
    engine.registerFunction("H5P.close_class",                   &h5p_close_class);
    engine.registerFunction("H5P.equal",                         &h5p_equal);
    engine.registerFunction("H5P.get_class",                     &h5p_get_class);
    engine.registerFunction("H5P.get_class_name",                &h5p_get_class_name);
    engine.registerFunction("H5P.get_class_parent",              &h5p_get_class_parent);
    engine.registerFunction("H5P.isa_class",                     &h5p_isa_class);
    engine.registerFunction("H5P.set_userblock",                 &h5p_set_userblock);
    engine.registerFunction("H5P.get_userblock",                 &h5p_get_userblock);
    engine.registerFunction("H5P.set_sizes",                     &h5p_set_sizes);
    engine.registerFunction("H5P.get_sizes",                     &h5p_get_sizes);
    engine.registerFunction("H5P.set_sym_k",                     &h5p_set_sym_k);
    engine.registerFunction("H5P.get_sym_k",                     &h5p_get_sym_k);
    engine.registerFunction("H5P.set_istore_k",                  &h5p_set_istore_k);
    engine.registerFunction("H5P.get_istore_k",                  &h5p_get_istore_k);
    engine.registerFunction("H5P.get_version",                   &h5p_get_version);
    engine.registerFunction("H5P.set_libver_bounds",             &h5p_set_libver_bounds);
    engine.registerFunction("H5P.get_libver_bounds",             &h5p_get_libver_bounds);
    engine.registerFunction("H5P.set_alignment",                 &h5p_set_alignment);
    engine.registerFunction("H5P.get_alignment",                 &h5p_get_alignment);
    engine.registerFunction("H5P.set_chunk",                     &h5p_set_chunk);
    engine.registerFunction("H5P.get_chunk",                     &h5p_get_chunk);
    engine.registerFunction("H5P.set_chunk_opts",                &h5p_set_chunk_opts);
    engine.registerFunction("H5P.get_chunk_opts",                &h5p_get_chunk_opts);
    engine.registerFunction("H5P.set_layout",                    &h5p_set_layout);
    engine.registerFunction("H5P.get_layout",                    &h5p_get_layout);
    engine.registerFunction("H5P.set_deflate",                   &h5p_set_deflate);
    engine.registerFunction("H5P.set_shuffle",                   &h5p_set_shuffle);
    engine.registerFunction("H5P.set_fletcher32",                &h5p_set_fletcher32);
    engine.registerFunction("H5P.set_nbit",                      &h5p_set_nbit);
    engine.registerFunction("H5P.set_scaleoffset",               &h5p_set_scaleoffset);
    engine.registerFunction("H5P.set_szip",                      &h5p_set_szip);
    engine.registerFunction("H5P.set_filter",                    &h5p_set_filter);
    engine.registerFunction("H5P.modify_filter",                 &h5p_modify_filter);
    engine.registerFunction("H5P.remove_filter",                 &h5p_remove_filter);
    engine.registerFunction("H5P.all_filters_avail",             &h5p_all_filters_avail);
    engine.registerFunction("H5P.get_nfilters",                  &h5p_get_nfilters);
    engine.registerFunction("H5P.get_filter",                    &h5p_get_filter);
    engine.registerFunction("H5P.get_filter_by_id",              &h5p_get_filter_by_id);
    engine.registerFunction("H5P.set_fill_value",                &h5p_set_fill_value);
    engine.registerFunction("H5P.get_fill_value",                &h5p_get_fill_value);
    engine.registerFunction("H5P.fill_value_defined",            &h5p_fill_value_defined);
    engine.registerFunction("H5P.set_fill_time",                 &h5p_set_fill_time);
    engine.registerFunction("H5P.get_fill_time",                 &h5p_get_fill_time);
    engine.registerFunction("H5P.set_alloc_time",                &h5p_set_alloc_time);
    engine.registerFunction("H5P.get_alloc_time",                &h5p_get_alloc_time);
    engine.registerFunction("H5P.set_external",                  &h5p_set_external);
    engine.registerFunction("H5P.get_external_count",            &h5p_get_external_count);
    engine.registerFunction("H5P.get_external",                  &h5p_get_external);
    engine.registerFunction("H5P.set_virtual",                   &h5p_set_virtual);
    engine.registerFunction("H5P.get_virtual_count",             &h5p_get_virtual_count);
    engine.registerFunction("H5P.get_virtual_filename",          &h5p_get_virtual_filename);
    engine.registerFunction("H5P.get_virtual_dsetname",          &h5p_get_virtual_dsetname);
    engine.registerFunction("H5P.get_virtual_vspace",            &h5p_get_virtual_vspace);
    engine.registerFunction("H5P.get_virtual_srcspace",          &h5p_get_virtual_srcspace);
    engine.registerFunction("H5P.set_virtual_view",              &h5p_set_virtual_view);
    engine.registerFunction("H5P.get_virtual_view",              &h5p_get_virtual_view);
    engine.registerFunction("H5P.set_virtual_printf_gap",        &h5p_set_virtual_printf_gap);
    engine.registerFunction("H5P.get_virtual_printf_gap",        &h5p_get_virtual_printf_gap);
    engine.registerFunction("H5P.set_create_intermediate_group", &h5p_set_create_intermediate_group);
    engine.registerFunction("H5P.get_create_intermediate_group", &h5p_get_create_intermediate_group);
    engine.registerFunction("H5P.set_char_encoding",             &h5p_set_char_encoding);
    engine.registerFunction("H5P.get_char_encoding",             &h5p_get_char_encoding);
    engine.registerFunction("H5P.set_link_creation_order",       &h5p_set_link_creation_order);
    engine.registerFunction("H5P.get_link_creation_order",       &h5p_get_link_creation_order);
    engine.registerFunction("H5P.set_link_phase_change",         &h5p_set_link_phase_change);
    engine.registerFunction("H5P.get_link_phase_change",         &h5p_get_link_phase_change);
    engine.registerFunction("H5P.set_attr_creation_order",       &h5p_set_attr_creation_order);
    engine.registerFunction("H5P.get_attr_creation_order",       &h5p_get_attr_creation_order);
    engine.registerFunction("H5P.set_attr_phase_change",         &h5p_set_attr_phase_change);
    engine.registerFunction("H5P.get_attr_phase_change",         &h5p_get_attr_phase_change);
    engine.registerFunction("H5P.set_chunk_cache",               &h5p_set_chunk_cache);
    engine.registerFunction("H5P.get_chunk_cache",               &h5p_get_chunk_cache);

    register_hdf5_low_plist_ext(engine);
}

} // namespace numkit::builtin::hdf5_low
