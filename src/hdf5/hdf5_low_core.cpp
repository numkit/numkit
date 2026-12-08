// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_core.cpp
//
// Low-level MATLAB HDF5 packages (Core):
// `H5ML.id` handle class, `H5ML`, `H5`, `H5I`, `H5E`, `H5Z`, `H5F`, `H5G`,
// and top-level `register_hdf5_low_level(Engine&)` orchestrator.

#include "hdf5/hdf5_low_handles.hpp"

namespace numkit::builtin::detail {

namespace {

using namespace numkit::builtin::hdf5_low;

// ============================================================================
// H5ML & H5ML.id BuiltinClass
// ============================================================================

void registerH5MlIdClass(Engine &engine)
{
    auto *mr = engine.allocator();
    BuiltinClass cls;
    cls.name = keel::String("H5ML.id", mr);
    cls.isHandle = true;
    cls.propNames.push_back(keel::String("identifier", mr));

    PropMeta pm;
    pm.name = keel::String("identifier", mr);
    pm.setAccess = keel::String("private", mr);
    cls.propMeta.push_back(keel::move(pm));

    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        auto *a = ctx.engine->allocator();
        auto p = keel::make_arc_in<H5IdPayload>(a, a);
        if (!args.empty() && args[0].isNumeric() && args[0].numel() == 1u) {
            p->id = keel::as<keel::i64>(args[0].toScalar());
        }
        return wrapH5Payload(keel::move(p), a);
    };

    cls.propGet = [](const Value &self, keel::StringRef prop, Value &out, CallContext &ctx) -> bool {
        if (prop != "identifier") return false;
        const H5IdPayload *p = tryGetH5Id(self);
        out = Value::scalar(keel::as<keel::f64>(p ? p->id : -1), ctx.engine->allocator());
        return true;
    };

    cls.dispText = [](const Value &self) -> keel::String {
        const H5IdPayload *p = tryGetH5Id(self);
        return keel::String::from(keel::format("  H5ML.id with properties:\n\n    identifier: {}\n", p ? p->id : -1));
    };

    cls.methods.put(keel::String("close", mr),
                    [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext &) {
                        if (H5IdPayload *p = tryGetH5Id(self)) {
                            p->closeNow();
                        }
                    });
    cls.methods.put(keel::String("double", mr),
                    [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
                        const H5IdPayload *p = tryGetH5Id(self);
                        outs[0] = Value::scalar(keel::as<keel::f64>(p ? p->id : -1), ctx.engine->allocator());
                    });

    auto eqOp = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                   CallContext &ctx) {
        const H5IdPayload *a = tryGetH5Id(self);
        const keel::i64 idA = a ? a->id : -1;
        keel::i64 idB = -1;
        if (!args.empty()) {
            if (const H5IdPayload *b = tryGetH5Id(args[0])) idB = b->id;
            else if (args[0].isNumeric() && args[0].numel() == 1u) idB = keel::as<keel::i64>(args[0].toScalar());
        }
        outs[0] = Value::logicalScalar(idA == idB, ctx.engine->allocator());
    };
    auto neOp = [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                   CallContext &ctx) {
        const H5IdPayload *a = tryGetH5Id(self);
        const keel::i64 idA = a ? a->id : -1;
        keel::i64 idB = -1;
        if (!args.empty()) {
            if (const H5IdPayload *b = tryGetH5Id(args[0])) idB = b->id;
            else if (args[0].isNumeric() && args[0].numel() == 1u) idB = keel::as<keel::i64>(args[0].toScalar());
        }
        outs[0] = Value::logicalScalar(idA != idB, ctx.engine->allocator());
    };
    cls.ops.put(keel::String("==", mr), eqOp);
    cls.ops.put(keel::String("~=", mr), neOp);
    cls.methods.put(keel::String("eq", mr), eqOp);
    cls.methods.put(keel::String("ne", mr), neOp);

    engine.registerClassIfAbsent(keel::move(cls));
}

void h5ml_get_constant_names(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 0, "H5ML.get_constant_names");
    auto *mr = ctx.engine->allocator();
    const auto tbl = allH5Constants();
    Value cell = Value::cell(1u, tbl.size(), mr);
    for (keel::usize i = 0; i < tbl.size(); ++i) {
        cell.cellAt(i) = Value::fromString(tbl[i].name, mr);
    }
    outs[0] = keel::move(cell);
}

void h5ml_get_constant_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5ML.get_constant_value");
    const keel::i64 v = resolveConstOrInt(args[0], "H5ML.get_constant_value");
    outs[0] = Value::scalar(keel::as<keel::f64>(v), ctx.engine->allocator());
}

void h5ml_compare_values(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5ML.compare_values");
    const keel::i64 a = resolveConstOrInt(args[0], "H5ML.compare_values");
    const keel::i64 b = resolveConstOrInt(args[1], "H5ML.compare_values");
    outs[0] = Value::logicalScalar(a == b, ctx.engine->allocator());
}

keel::usize computeValueDiskBytes(const Value &v, keel::Allocator *mr, keel::StringRef fnName)
{
    if (const H5IdPayload *p = tryGetH5Id(v)) {
        if (p->isValid() && p->kind == H5IdKind::Datatype) {
            return p->datatype.is_vlen_string() ? 8u : p->datatype.byte_size;
        }
    }
    if (v.isStruct()) {
        if (v.numel() == 0u) return 0u;
        const auto fields = v.fieldNamesInOrder(mr);
        keel::usize perElem = 0u;
        for (keel::usize i = 0; i < fields.size(); ++i) {
            perElem += computeValueDiskBytes(v.field(fields[i].as_ref()), mr, fnName);
        }
        return perElem * v.numel();
    }
    if (v.isChar()) return v.numel();
    if (v.isLogical()) return v.numel();
    if (v.isNumeric()) return v.rawBytes();
    if (v.isString()) return v.numel() * 8u;
    throwH5Error(fnName, "unsupported variable type for sizeof/hoffset", "badSizeofType");
}

void h5ml_sizeof(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5ML.sizeof");
    auto *mr = ctx.engine->allocator();
    const keel::usize sz = computeValueDiskBytes(args[0], mr, "H5ML.sizeof");
    outs[0] = Value::scalar(keel::as<keel::f64>(sz), mr);
}

void h5ml_hoffset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5ML.hoffset");
    auto *mr = ctx.engine->allocator();
    if (!args[0].isStruct()) {
        throwH5Error("H5ML.hoffset", "first argument must be a MATLAB struct", "badStruct");
    }
    const keel::String fieldName = requireScalarText(args[1], "H5ML.hoffset", "fieldname");
    const auto fields = args[0].fieldNamesInOrder(mr);
    keel::usize offset = 0u;
    for (keel::usize i = 0; i < fields.size(); ++i) {
        if (fields[i].as_ref() == fieldName.as_ref()) {
            outs[0] = Value::scalar(keel::as<keel::f64>(offset), mr);
            return;
        }
        offset += computeValueDiskBytes(args[0].field(fields[i].as_ref()), mr, "H5ML.hoffset");
    }
    throwH5Error("H5ML.hoffset", keel::format("field '{}' not found in struct", fieldName.as_ref()), "missingField");
}

void h5ml_get_mem_datatype(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5ML.get_mem_datatype");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &loc = requireValidH5Id(args[0], "H5ML.get_mem_datatype");
    keel::hdf5::Datatype dt(mr);
    if (loc.kind == H5IdKind::Dataset) {
        auto r = loc.dataset.datatype(mr);
        if (!r.is_ok()) throwFromKeelError("H5ML.get_mem_datatype", r.error());
        dt = toNativeDatatype(*r, mr);
    } else if (loc.kind == H5IdKind::Attr) {
        dt = toNativeDatatype(loc.attribute.datatype(), mr);
    } else if (loc.kind == H5IdKind::Datatype) {
        dt = toNativeDatatype(loc.datatype, mr);
    } else {
        throwH5Error("H5ML.get_mem_datatype", "expected a dataset, attribute, or datatype identifier");
    }
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::move(dt);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5ml_get_function_names(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 0, "H5ML.get_function_names");
    auto *mr = ctx.engine->allocator();
    static constexpr keel::StringRef kFns[] = {
        "H5open", "H5close", "H5garbage_collect", "H5get_libversion", "H5set_free_list_limits",
        "H5Acreate", "H5Aopen", "H5Aclose", "H5Aread", "H5Awrite", "H5Adelete", "H5Aexists", "H5Aiterate",
        "H5Dcreate", "H5Dopen", "H5Dclose", "H5Dread", "H5Dwrite", "H5Dset_extent", "H5Dget_space", "H5Dget_type",
        "H5Fcreate", "H5Fopen", "H5Fclose", "H5Fflush", "H5Fis_hdf5", "H5Fget_filesize", "H5Fget_obj_count",
        "H5Gcreate", "H5Gopen", "H5Gclose", "H5Gget_info",
        "H5Iis_valid", "H5Iget_type", "H5Iget_name", "H5Iget_file_id", "H5Iget_ref", "H5Iinc_ref", "H5Idec_ref",
        "H5Lexists", "H5Lcreate_hard", "H5Lcreate_soft", "H5Lcreate_external", "H5Lcopy", "H5Lmove", "H5Ldelete",
        "H5Literate", "H5Lvisit",
        "H5Oopen", "H5Oclose", "H5Ocopy", "H5Oget_info", "H5Ovisit",
        "H5Pcreate", "H5Pcopy", "H5Pclose", "H5Pset_chunk", "H5Pset_deflate", "H5Pset_layout", "H5Pset_virtual",
        "H5Rcreate", "H5Rdereference", "H5Rget_region", "H5Rget_obj_type", "H5Rget_name",
        "H5Screate", "H5Screate_simple", "H5Scopy", "H5Sclose", "H5Sselect_hyperslab", "H5Sselect_elements",
        "H5Tcreate", "H5Tcopy", "H5Tclose", "H5Tcommit", "H5Topen", "H5Tinsert", "H5Tenum_create", "H5Tvlen_create",
        "H5Zfilter_avail", "H5Zget_filter_info",
    };
    constexpr keel::usize kCount = sizeof(kFns) / sizeof(kFns[0]);
    Value cell = Value::cell(1u, kCount, mr);
    for (keel::usize i = 0; i < kCount; ++i) {
        cell.cellAt(i) = Value::fromString(kFns[i], mr);
    }
    outs[0] = keel::move(cell);
}

void h5ml_unwrap_ids(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    auto *mr = ctx.engine->allocator();
    const keel::usize count = (nargout == 0u && !args.empty()) ? 1u : ((nargout < outs.size()) ? nargout : outs.size());
    for (keel::usize i = 0; i < count && i < args.size(); ++i) {
        if (const H5IdPayload *p = tryGetH5Id(args[i])) {
            Value iv = Value::matrix(1u, 1u, ValueType::INT64, mr);
            iv.int64DataMut()[0] = p->id;
            outs[i] = keel::move(iv);
        } else {
            outs[i] = args[i];
        }
    }
}

void h5ml_error_msg(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 0, "H5ML.error_msg");
    outs[0] = Value::fromString("", ctx.engine->allocator());
}

// ============================================================================
// H5, H5I, H5E, H5Z
// ============================================================================

void h5_noop(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext &) {}

void h5_get_libversion(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 0, "H5.get_libversion");
    auto *mr = ctx.engine->allocator();
    outs[0] = Value::scalar(1.0, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(14.0, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(4.0, mr);
}

void h5i_is_valid(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5I.is_valid");
    const H5IdPayload *p = tryGetH5Id(args[0]);
    outs[0] = Value::logicalScalar(p != nullptr && p->isValid(), ctx.engine->allocator());
}

void h5i_get_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5I.get_type");
    const H5IdPayload *p = tryGetH5Id(args[0]);
    keel::i64 t = -1;
    if (p && p->isValid()) {
        switch (p->kind) {
            case H5IdKind::File:      t = 1; break;
            case H5IdKind::Group:     t = 2; break;
            case H5IdKind::Datatype:  t = 3; break;
            case H5IdKind::Dataspace: t = 4; break;
            case H5IdKind::Dataset:   t = 5; break;
            case H5IdKind::Attr:      t = 6; break;
            case H5IdKind::PropList:  t = 10; break;
            case H5IdKind::Invalid:   t = -1; break;
        }
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(t), ctx.engine->allocator());
}

void h5i_get_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 1u, "H5I.get_name");
    argcheck::checkNargin(args.size(), 1, 1, "H5I.get_name");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.get_name");
    if (!p.objPath.empty()) {
        outs[0] = Value::fromString(p.objPath.as_ref(), mr);
        return;
    }
    if (p.fileBox && p.fileBox->file.is_open()) {
        keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
        if (p.kind == H5IdKind::Group) addr = p.group.addr();
        else if (p.kind == H5IdKind::Dataset) addr = p.dataset.addr();
        else if (p.kind == H5IdKind::Datatype && p.isCommittedType) addr = p.committedType.addr();
        else if (p.kind == H5IdKind::Attr) addr = p.attribute.owner_addr();
        if (addr != keel::hdf5::kUndefAddr) {
            auto nres = p.fileBox->file.get_object_name(addr, mr);
            if (nres.is_ok()) {
                outs[0] = Value::fromString(nres->as_ref(), mr);
                return;
            }
        }
    }
    outs[0] = Value::fromString("", mr);
}

void h5i_get_file_id(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5I.get_file_id");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.get_file_id");
    if (!p.fileBox || !p.fileBox->file.is_open()) {
        throwH5Error("H5I.get_file_id", "identifier is not associated with an open HDF5 file", "noFile");
    }
    auto fp = keel::make_arc_in<H5IdPayload>(mr, mr);
    fp->kind = H5IdKind::File;
    fp->fileBox = p.fileBox;
    fp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(fp), mr);
}

void h5i_get_ref(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5I.get_ref");
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.get_ref");
    outs[0] = Value::scalar(keel::as<keel::f64>(p.userRefCount), ctx.engine->allocator());
}

void h5i_inc_ref(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5I.inc_ref");
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.inc_ref");
    ++p.userRefCount;
    outs[0] = Value::scalar(keel::as<keel::f64>(p.userRefCount), ctx.engine->allocator());
}

void h5i_dec_ref(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5I.dec_ref");
    H5IdPayload &p = requireValidH5Id(args[0], "H5I.dec_ref");
    --p.userRefCount;
    const keel::i32 rem = p.userRefCount;
    if (rem <= 0) p.closeNow();
    outs[0] = Value::scalar(keel::as<keel::f64>(rem < 0 ? 0 : rem), ctx.engine->allocator());
}

void h5e_clear(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value>, CallContext &) {}

void h5e_walk(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5E.walk");
}

void h5e_get_major(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5E.get_major");
    const keel::i64 code = resolveConstOrInt(args[0], "H5E.get_major");
    outs[0] = Value::fromString((code == 0) ? "No error" : "HDF5 major error", ctx.engine->allocator());
}

void h5e_get_minor(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5E.get_minor");
    const keel::i64 code = resolveConstOrInt(args[0], "H5E.get_minor");
    outs[0] = Value::fromString((code == 0) ? "No error" : "HDF5 minor error", ctx.engine->allocator());
}

void h5z_filter_avail(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5Z.filter_avail");
    const keel::i64 fid = resolveConstOrInt(args[0], "H5Z.filter_avail");
    const bool avail = (fid >= 0 && fid <= 65535) &&
                       keel::hdf5::is_builtin_filter_available(keel::as<keel::u16>(fid));
    outs[0] = Value::logicalScalar(avail, ctx.engine->allocator());
}

void h5z_get_filter_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5Z.get_filter_info");
    const keel::i64 fid = resolveConstOrInt(args[0], "H5Z.get_filter_info");
    const bool avail = (fid >= 0 && fid <= 65535) &&
                       keel::hdf5::is_builtin_filter_available(keel::as<keel::u16>(fid));
    outs[0] = Value::scalar(avail ? 3.0 : 0.0, ctx.engine->allocator());
}

// ============================================================================
// H5F — File Operations (23/23)
// ============================================================================

void h5f_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "H5F.create");
    auto *mr = ctx.engine->allocator();
    const keel::String path = requireScalarText(args[0], "H5F.create", "filename");

    keel::hdf5::CreateMode mode = keel::hdf5::CreateMode::Truncate;
    if (args.size() >= 2u) {
        const keel::i64 flags = resolveConstOrInt(args[1], "H5F.create");
        if (flags == 4) mode = keel::hdf5::CreateMode::Exclusive;
        else if (flags == 2) mode = keel::hdf5::CreateMode::Truncate;
        else throwH5Error("H5F.create", "invalid creation flags (expected H5F_ACC_TRUNC or H5F_ACC_EXCL)");
    }

    keel::hdf5::FileCreateProps fcpl{};
    keel::hdf5::FileAccessProps fapl{};
    if (args.size() >= 3u) {
        if (const auto *p = resolveOptionalPlist(args[2], PListKind::FileCreate, "H5F.create")) fcpl = p->fcpl;
    }
    if (args.size() >= 4u) {
        if (const auto *p = resolveOptionalPlist(args[3], PListKind::FileAccess, "H5F.create")) fapl = p->fapl;
    }

    auto box = keel::make_arc_in<SharedFileBox>(mr, mr);
    box->file = createNewHdf5(ctx, path.as_ref(), mode, fcpl, fapl, "H5F.create");
    box->path = path.clone(mr);
    box->writable = true;

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::File;
    hp->fileBox = keel::move(box);
    hp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "H5F.open");
    auto *mr = ctx.engine->allocator();
    const keel::String path = requireScalarText(args[0], "H5F.open", "filename");

    bool rdwr = false;
    if (args.size() >= 2u) {
        const keel::i64 flags = resolveConstOrInt(args[1], "H5F.open");
        if ((flags & 1) != 0) rdwr = true;
        else if ((flags & ~64) == 0) rdwr = false;
        else throwH5Error("H5F.open", "invalid open flags (expected H5F_ACC_RDONLY or H5F_ACC_RDWR)");
    }

    keel::hdf5::FileAccessProps fapl{};
    if (args.size() >= 3u) {
        if (const auto *p = resolveOptionalPlist(args[2], PListKind::FileAccess, "H5F.open")) fapl = p->fapl;
    }

    auto box = keel::make_arc_in<SharedFileBox>(mr, mr);
    keel::String resolvedPath(mr);
    if (rdwr) {
        box->file = openHdf5ReadWrite(ctx, path.as_ref(), "H5F.open", fapl);
        box->path = path.clone(mr);
        box->writable = true;
    } else {
        box->file = openHdf5Read(ctx, path.as_ref(), "H5F.open", &resolvedPath, fapl);
        box->path = resolvedPath.empty() ? path.clone(mr) : keel::move(resolvedPath);
        box->writable = false;
    }

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::File;
    hp->fileBox = keel::move(box);
    hp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_reopen(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.reopen");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &orig = requireValidH5Id(args[0], "H5F.reopen", H5IdKind::File);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::File;
    hp->fileBox = orig.fileBox;
    hp->objPath = keel::String::from("/", mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.close");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.close", H5IdKind::File);
    p.closeNow();
}

void h5f_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5F.flush");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.flush");
    (void)resolveConstOrInt(args[1], "H5F.flush");
    if (p.fileBox && p.fileBox->file.is_open()) {
        auto err = p.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5F.flush", err);
    }
}

void h5f_is_hdf5(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.is_hdf5");
    const keel::String path = requireScalarText(args[0], "H5F.is_hdf5", "filename");
    auto resolved = ctx.engine->resolvePath(path.as_ref());
    if (!resolved.fs || !resolved.fs->exists(resolved.path.as_ref())) {
        throwH5Error("H5F.is_hdf5", keel::format("file '{}' does not exist", path.as_ref()), "fileNotFound");
    }
    auto reader = resolved.fs->openRead(resolved.path.as_ref());
    const bool ok = reader && keel::hdf5::File::is_hdf5(*reader);
    outs[0] = Value::scalar(ok ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5f_get_filesize(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_filesize");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_filesize", H5IdKind::File);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.fileBox->file.info().file_byte_size), ctx.engine->allocator());
}

void h5f_get_freespace(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_freespace");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_freespace", H5IdKind::File);
    const auto fi = p.fileBox->file.info();
    const keel::u64 freeBytes = (fi.file_byte_size > fi.eoa) ? (fi.file_byte_size - fi.eoa) : 0u;
    outs[0] = Value::scalar(keel::as<keel::f64>(freeBytes), ctx.engine->allocator());
}

void h5f_get_intent(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_intent");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_intent", H5IdKind::File);
    keel::u32 flags = p.fileBox->writable ? 1u : 0u;
    if (p.fileBox->swmrWrite) flags |= 32u;
    outs[0] = Value::scalar(keel::as<keel::f64>(flags), ctx.engine->allocator());
}

void h5f_get_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_name");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_name");
    if (!p.fileBox) throwH5Error("H5F.get_name", "not associated with a file");
    outs[0] = Value::fromString(p.fileBox->path.as_ref(), ctx.engine->allocator());
}

void h5f_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_create_plist");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_create_plist", H5IdKind::File);
    const auto fi = p.fileBox->file.info();
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::FileCreate;
    hp->plist.fcpl.userblock_size = fi.userblock_size;
    hp->plist.fcpl.sizeof_addr = fi.sizeof_addr;
    hp->plist.fcpl.sizeof_size = fi.sizeof_size;
    hp->plist.fcpl.superblock_version_override = fi.superblock_version;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_get_access_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_access_plist");
    auto *mr = ctx.engine->allocator();
    (void)requireValidH5Id(args[0], "H5F.get_access_plist", H5IdKind::File);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::FileAccess;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5f_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_info");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_info");
    if (!p.fileBox) throwH5Error("H5F.get_info", "not associated with a file");
    const auto fi = p.fileBox->file.info();

    Value superSt = Value::structure(mr);
    superSt.setField(0, "version", Value::scalar(keel::as<keel::f64>(fi.superblock_version), mr));
    superSt.setField(0, "super_size", Value::scalar(48.0, mr));
    superSt.setField(0, "super_ext_size", Value::scalar(0.0, mr));

    Value freeSt = Value::structure(mr);
    freeSt.setField(0, "version", Value::scalar(0.0, mr));
    freeSt.setField(0, "meta_size", Value::scalar(0.0, mr));
    freeSt.setField(0, "tot_space", Value::scalar(0.0, mr));

    Value sohmSt = Value::structure(mr);
    sohmSt.setField(0, "version", Value::scalar(0.0, mr));
    sohmSt.setField(0, "hdr_size", Value::scalar(0.0, mr));

    Value out = Value::structure(mr);
    out.setField(0, "super", keel::move(superSt));
    out.setField(0, "free", keel::move(freeSt));
    out.setField(0, "sohm", keel::move(sohmSt));
    outs[0] = keel::move(out);
}

bool matchesObjTypesMask(const H5IdPayload &h, keel::i64 mask) noexcept
{
    if (!h.isValid()) return false;
    switch (h.kind) {
        case H5IdKind::File:     return (mask & 0x01) != 0;
        case H5IdKind::Dataset:  return (mask & 0x02) != 0;
        case H5IdKind::Group:    return (mask & 0x04) != 0;
        case H5IdKind::Datatype: return h.isCommittedType && ((mask & 0x08) != 0);
        case H5IdKind::Attr:     return (mask & 0x10) != 0;
        default:                 return false;
    }
}

void h5f_get_obj_count(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5F.get_obj_count");
    const keel::i64 typesMask = resolveConstOrInt(args[1], "H5F.get_obj_count");
    if (const H5IdPayload *fp = tryGetH5Id(args[0])) {
        if (!fp->isValid() || fp->kind != H5IdKind::File || !fp->fileBox) {
            throwH5Error("H5F.get_obj_count", "expected a valid file identifier");
        }
        keel::usize cnt = 0u;
        for (keel::usize i = 0; i < fp->fileBox->openHandles.size(); ++i) {
            const H5IdPayload *h = fp->fileBox->openHandles[i];
            if (h && matchesObjTypesMask(*h, typesMask)) ++cnt;
        }
        outs[0] = Value::scalar(keel::as<keel::f64>(cnt), ctx.engine->allocator());
        return;
    }
    (void)resolveConstOrInt(args[0], "H5F.get_obj_count");
    outs[0] = Value::scalar(0.0, ctx.engine->allocator());
}

void h5f_get_obj_ids(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5F.get_obj_ids");
    auto *mr = ctx.engine->allocator();
    const keel::i64 typesMask = resolveConstOrInt(args[1], "H5F.get_obj_ids");
    const keel::i64 maxObjsSigned = resolveConstOrInt(args[2], "H5F.get_obj_ids");
    const keel::usize maxObjs = (maxObjsSigned < 0) ? 65536u : keel::as<keel::usize>(maxObjsSigned);

    keel::Array<const H5IdPayload *> matched(mr);
    if (const H5IdPayload *fp = tryGetH5Id(args[0])) {
        if (!fp->isValid() || fp->kind != H5IdKind::File || !fp->fileBox) {
            throwH5Error("H5F.get_obj_ids", "expected a valid file identifier");
        }
        // Snapshot open handles first since reopenHandleForPayload appends new handles to openHandles
        const keel::usize origLen = fp->fileBox->openHandles.size();
        for (keel::usize i = 0; i < origLen && matched.size() < maxObjs; ++i) {
            const H5IdPayload *h = fp->fileBox->openHandles[i];
            if (h && matchesObjTypesMask(*h, typesMask)) matched.push_back(h);
        }
    }

    outs[0] = Value::scalar(keel::as<keel::f64>(matched.size()), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        if (matched.empty()) {
            outs[1] = Value::Empty;
        } else if (matched.size() == 1u) {
            outs[1] = reopenHandleForPayload(*matched[0], mr);
        } else {
            Value list = Value::cell(1u, matched.size(), mr);
            for (keel::usize i = 0; i < matched.size(); ++i) {
                list.cellAt(i) = reopenHandleForPayload(*matched[i], mr);
            }
            outs[1] = keel::move(list);
        }
    }
}

void h5f_get_mdc_config(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_mdc_config");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.get_mdc_config", H5IdKind::File);
    if (p.fileBox->mdcConfig.isStruct()) {
        outs[0] = p.fileBox->mdcConfig;
    } else {
        outs[0] = buildDefaultMdcConfigStruct(mr);
    }
}

void h5f_set_mdc_config(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5F.set_mdc_config");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.set_mdc_config", H5IdKind::File);
    if (!args[1].isStruct()) throwH5Error("H5F.set_mdc_config", "config must be a struct");
    p.fileBox->mdcConfig = args[1];
}

void h5f_get_mdc_hit_rate(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_mdc_hit_rate");
    (void)requireValidH5Id(args[0], "H5F.get_mdc_hit_rate", H5IdKind::File);
    outs[0] = Value::scalar(1.0, ctx.engine->allocator());
}

void h5f_get_mdc_size(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_mdc_size");
    auto *mr = ctx.engine->allocator();
    (void)requireValidH5Id(args[0], "H5F.get_mdc_size", H5IdKind::File);
    outs[0] = Value::scalar(33554432.0, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(335544.0, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(0.0, mr);
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(0.0, mr);
}

void h5f_get_metadata_read_retry_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                      CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.get_metadata_read_retry_info");
    auto *mr = ctx.engine->allocator();
    (void)requireValidH5Id(args[0], "H5F.get_metadata_read_retry_info", H5IdKind::File);
    Value cell = Value::cell(21u, 1u, mr);
    for (keel::usize i = 0; i < 21u; ++i) cell.cellAt(i) = Value::Empty;
    outs[0] = keel::move(cell);
}

void h5f_start_swmr_write(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5F.start_swmr_write");
    H5IdPayload &p = requireValidH5Id(args[0], "H5F.start_swmr_write", H5IdKind::File);
    if (!p.fileBox->writable) throwH5Error("H5F.start_swmr_write", "file is not open for writing");
    auto err = p.fileBox->file.flush();
    if (err.is_err()) throwFromKeelError("H5F.start_swmr_write", err);
    p.fileBox->swmrWrite = true;
}

void h5f_mount(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "H5F.mount");
    auto *mr = ctx.engine->allocator();
    auto [parentBox, parentGrp] = resolveGroupLocation(args[0], "H5F.mount");
    const keel::String name = requireScalarText(args[1], "H5F.mount", "name");
    H5IdPayload &childFile = requireValidH5Id(args[2], "H5F.mount", H5IdKind::File);
    auto mGrp = parentGrp.open_group(name.as_ref());
    if (!mGrp.is_ok()) throwFromKeelError("H5F.mount", mGrp.error(), name.as_ref());

    MountedFileEntry m(mr);
    m.parentGroupAddr = mGrp->addr();
    m.mountName = name.clone(mr);
    m.childFile = childFile.fileBox;
    parentBox->mounts.push_back(keel::move(m));
}

void h5f_unmount(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5F.unmount");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5F.unmount", "name");
    keel::String parentDir(mr);
    keel::String leafName = name.clone(mr);
    keel::StringRef nmRef = name.as_ref();
    while (nmRef.size() > 1u && nmRef[nmRef.size() - 1u] == '/') nmRef = nmRef.substr(0u, nmRef.size() - 1u);
    keel::usize lastSlash = nmRef.size();
    for (keel::usize i = 0u; i < nmRef.size(); ++i) {
        if (nmRef[i] == '/') lastSlash = i;
    }
    keel::Arc<SharedFileBox> parentBox;
    keel::hdf5::Group parentGrp;
    if (lastSlash < nmRef.size()) {
        parentDir = keel::String::from((lastSlash == 0u) ? keel::StringRef("/") : nmRef.substr(0u, lastSlash), mr);
        leafName = keel::String::from(nmRef.substr(lastSlash + 1u), mr);
        auto t = resolveGroupAndRelPath(args[0], parentDir.as_ref(), "H5F.unmount", /*followLeafMount=*/true, mr);
        parentBox = keel::move(t.fileBox);
        parentGrp = (t.relPath.as_ref() == ".")
                        ? parentBox->file.deref_group(keel::hdf5::ObjectRef{t.baseGroup.addr()}).value()
                        : t.baseGroup.open_group(t.relPath.as_ref()).value();
    } else {
        auto [b, g] = resolveGroupLocation(args[0], "H5F.unmount", nullptr, /*followMount=*/false);
        parentBox = keel::move(b);
        parentGrp = keel::move(g);
    }

    auto mGrp = (leafName.empty() || leafName == ".")
                    ? parentBox->file.deref_group(keel::hdf5::ObjectRef{parentGrp.addr()})
                    : parentGrp.open_group(leafName.as_ref());
    if (!mGrp.is_ok()) throwFromKeelError("H5F.unmount", mGrp.error(), name.as_ref());

    for (keel::usize i = 0; i < parentBox->mounts.size(); ++i) {
        if (parentBox->mounts[i].parentGroupAddr == mGrp->addr()) {
            parentBox->mounts[i] = keel::move(parentBox->mounts.back());
            parentBox->mounts.pop_back();
            return;
        }
    }
    throwH5Error("H5F.unmount", "no file mounted at specified group", "notMounted");
}

// ============================================================================
// H5G — Group Operations (18/18)
// ============================================================================

void h5g_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 2u && args.size() != 3u && args.size() != 5u) {
        throwH5Error("H5G.create", "expected 2, 3, or 5 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5G.create", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5G.create", /*followLeafMount=*/false, mr);

    keel::hdf5::LinkCreateProps lcpl{};
    keel::hdf5::GroupCreateProps gcpl{};
    if (args.size() == 5u) {
        if (const auto *lp = resolveOptionalPlist(args[2], PListKind::LinkCreate, "H5G.create")) lcpl = lp->lcpl;
        if (const auto *gp = resolveOptionalPlist(args[3], PListKind::GroupCreate, "H5G.create")) gcpl = gp->gcpl;
    }

    auto gRes = tgt.baseGroup.create_group(tgt.relPath.as_ref(), lcpl, gcpl);
    if (!gRes.is_ok()) throwFromKeelError("H5G.create", gRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Group;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->group = keel::move(gRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5g_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5G.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5G.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5G.open", /*followLeafMount=*/true, mr);

    auto gRes = (tgt.relPath.as_ref() == ".")
                    ? tgt.fileBox->file.deref_group(keel::hdf5::ObjectRef{tgt.baseGroup.addr()})
                    : tgt.baseGroup.open_group(tgt.relPath.as_ref());
    if (!gRes.is_ok()) throwFromKeelError("H5G.open", gRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Group;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->group = keel::move(gRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5g_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5G.close");
    requireValidH5Id(args[0], "H5G.close", H5IdKind::Group).closeNow();
}

void h5g_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5G.flush");
    H5IdPayload &g = requireValidH5Id(args[0], "H5G.flush", H5IdKind::Group);
    if (g.fileBox && g.fileBox->file.is_open()) {
        auto err = g.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5G.flush", err);
    }
}

void h5g_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5G.refresh");
    (void)requireValidH5Id(args[0], "H5G.refresh", H5IdKind::Group);
}

void h5g_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5G.get_info");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_info", nullptr, /*followMount=*/false);
    auto giRes = grp.info();
    if (!giRes.is_ok()) throwFromKeelError("H5G.get_info", giRes.error());

    bool isMounted = false;
    for (keel::usize i = 0; i < fbox->mounts.size(); ++i) {
        if (fbox->mounts[i].parentGroupAddr == grp.addr()) isMounted = true;
    }

    Value st = Value::structure(mr);
    st.setField(0, "storage_type", Value::scalar(giRes->dense_storage ? 2.0 : 1.0, mr));
    st.setField(0, "nlinks", Value::scalar(keel::as<keel::f64>(giRes->num_links), mr));
    st.setField(0, "max_corder", Value::scalar(keel::as<keel::f64>(giRes->max_creation_order), mr));
    st.setField(0, "mounted", Value::scalar(isMounted ? 1.0 : 0.0, mr));
    outs[0] = keel::move(st);
}

void h5g_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5G.get_create_plist");
    auto *mr = ctx.engine->allocator();
    (void)requireValidH5Id(args[0], "H5G.get_create_plist", H5IdKind::Group);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::GroupCreate;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5g_set_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5G.set_comment");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5G.set_comment");
    const keel::String name = requireScalarText(args[1], "H5G.set_comment", "name");
    const keel::String comment = requireScalarText(args[2], "H5G.set_comment", "comment");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5G.set_comment");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.set_comment");
        (void)fbox;
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5G.set_comment", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto err = loc.fileBox->file.set_object_comment(addr, comment.as_ref());
    if (err.is_err()) throwFromKeelError("H5G.set_comment", err);
}

void h5g_get_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5G.get_comment");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5G.get_comment");
    const keel::String name = requireScalarText(args[1], "H5G.get_comment", "name");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5G.get_comment");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_comment");
        (void)fbox;
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5G.get_comment", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto cRes = loc.fileBox->file.get_object_comment(addr, mr);
    if (!cRes.is_ok()) throwFromKeelError("H5G.get_comment", cRes.error());
    outs[0] = Value::fromString(cRes->as_ref(), mr);
}

void h5g_get_linkval(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5G.get_linkval");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_linkval");
    (void)fbox;
    const keel::String name = requireScalarText(args[1], "H5G.get_linkval", "name");
    auto li = grp.link_info(name.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5G.get_linkval", li.error(), name.as_ref());
    if (li->type != keel::hdf5::LinkType::Soft) {
        throwH5Error("H5G.get_linkval", "specified link is not a symbolic soft link");
    }
    outs[0] = Value::fromString(li->soft_target.as_ref(), mr);
}

void h5g_get_num_objs(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5G.get_num_objs");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_num_objs");
    (void)fbox;
    auto gi = grp.info();
    if (!gi.is_ok()) throwFromKeelError("H5G.get_num_objs", gi.error());
    outs[0] = Value::scalar(keel::as<keel::f64>(gi->num_links), ctx.engine->allocator());
}

void h5g_get_objname_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5G.get_objname_by_idx");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_objname_by_idx");
    (void)fbox;
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    auto links = grp.list_links(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!links.is_ok() || idx >= links->size()) throwH5Error("H5G.get_objname_by_idx", "index out of range");
    outs[0] = Value::fromString((*links)[idx].name.as_ref(), mr);
}

void h5g_get_objtype_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5G.get_objtype_by_idx");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_objtype_by_idx");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    auto links = grp.list_links(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!links.is_ok() || idx >= links->size()) throwH5Error("H5G.get_objtype_by_idx", "index out of range");

    const auto &li = (*links)[idx];
    if (li.type == keel::hdf5::LinkType::Soft) {
        outs[0] = Value::scalar(3.0, mr); // H5G_LINK = 3
        return;
    }
    auto oi = fbox->file.deref_info(keel::hdf5::ObjectRef{li.target_addr});
    keel::f64 code = -1.0;
    if (oi.is_ok()) {
        if (oi->type == keel::hdf5::ObjectType::Group) code = 0.0;
        else if (oi->type == keel::hdf5::ObjectType::Dataset) code = 1.0;
        else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) code = 2.0;
    }
    outs[0] = Value::scalar(code, mr);
}

void h5g_get_objinfo(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5G.get_objinfo");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.get_objinfo");
    (void)fbox;
    const keel::String name = requireScalarText(args[1], "H5G.get_objinfo", "name");
    const bool follow = args[2].isLogical() ? args[2].toBool() : (args[2].toScalar() != 0.0);

    Value st = Value::structure(mr);
    if (!follow && name != "." && !name.empty()) {
        if (auto li = grp.link_info(name.as_ref(), mr); li.is_ok() && li->type == keel::hdf5::LinkType::Soft) {
            st.setField(0, "fileno", Value::matrix(1u, 2u, ValueType::DOUBLE, mr));
            st.setField(0, "objno", Value::matrix(1u, 2u, ValueType::DOUBLE, mr));
            st.setField(0, "nlink", Value::scalar(1.0, mr));
            st.setField(0, "type", Value::scalar(3.0, mr)); // H5G_LINK
            st.setField(0, "mtime", Value::scalar(0.0, mr));
            st.setField(0, "linklen", Value::scalar(keel::as<keel::f64>(li->soft_target.size() + 1u), mr));
            outs[0] = keel::move(st);
            return;
        }
    }

    auto oi = (name.empty() || name == ".") ? grp.object_info() : grp.child_object_info(name.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5G.get_objinfo", oi.error(), name.as_ref());

    keel::f64 h5gType = -1.0;
    if (oi->type == keel::hdf5::ObjectType::Group) h5gType = 0.0;
    else if (oi->type == keel::hdf5::ObjectType::Dataset) h5gType = 1.0;
    else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) h5gType = 2.0;

    Value objno = Value::matrix(1u, 2u, ValueType::DOUBLE, mr);
    objno.doubleDataMut()[0] = keel::as<keel::f64>(oi->addr & 0xFFFFFFFFULL);
    objno.doubleDataMut()[1] = keel::as<keel::f64>(oi->addr >> 32u);

    st.setField(0, "fileno", Value::matrix(1u, 2u, ValueType::DOUBLE, mr));
    st.setField(0, "objno", keel::move(objno));
    st.setField(0, "nlink", Value::scalar(keel::as<keel::f64>(oi->ref_count), mr));
    st.setField(0, "type", Value::scalar(h5gType, mr));
    st.setField(0, "mtime", Value::scalar(keel::as<keel::f64>(oi->mtime), mr));
    st.setField(0, "linklen", Value::scalar(0.0, mr));
    outs[0] = keel::move(st);
}

void h5g_iterate(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5G.iterate");
    auto *mr = ctx.engine->allocator();
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5G.iterate");
    const keel::String grpName = requireScalarText(args[1], "H5G.iterate", "name");
    const keel::usize startIdx = args[2].isEmpty() ? 0u : keel::as<keel::usize>(args[2].toScalar());
    const Value &cbHandle = args[3];

    keel::hdf5::Group targetGrp = (grpName.empty() || grpName == ".") ? keel::move(baseGrp)
                                                                      : baseGrp.open_group(grpName.as_ref()).value();
    auto links = targetGrp.list_links(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!links.is_ok()) throwFromKeelError("H5G.iterate", links.error());

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = keel::move(fbox);
    gWrap->group = keel::move(targetGrp);
    Value grpIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::f64 status = 0.0;
    keel::usize idxOut = startIdx;
    for (keel::usize i = startIdx; i < links->size(); ++i) {
        idxOut = i + 1u;
        Value cbArgs[2] = {grpIdVal, Value::fromString((*links)[i].name.as_ref(), mr)};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 2u), 1u, ctx.env);
        if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        if (status < 0.0) throwH5Error("H5G.iterate", "callback returned negative status");
        if (status > 0.0) break;
    }
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxOut), mr);
}

void h5g_link2(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 5, 5, "H5G.link2");
    const keel::i64 ltype = resolveConstOrInt(args[2], "H5G.link2");
    const keel::String curName = requireScalarText(args[1], "H5G.link2", "current_name");
    const keel::String newName = requireScalarText(args[4], "H5G.link2", "new_name");

    if (ltype == 1) { // H5G_LINK_SOFT / H5L_TYPE_SOFT
        keel::hdf5::Group dstGrp = (tryGetH5Id(args[3]) == nullptr && resolveConstOrInt(args[3], "H5G.link2") == 0)
                                       ? resolveGroupLocation(args[0], "H5G.link2").second
                                       : resolveGroupLocation(args[3], "H5G.link2").second;
        auto err = dstGrp.create_soft_link(newName.as_ref(), curName.as_ref());
        if (err.is_err()) throwFromKeelError("H5G.link2", err);
    } else {
        auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5G.link2");
        keel::hdf5::Group dstGrp = (tryGetH5Id(args[3]) == nullptr && resolveConstOrInt(args[3], "H5G.link2") == 0)
                                       ? srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value()
                                       : resolveGroupLocation(args[3], "H5G.link2").second;
        auto err = dstGrp.create_hard_link(newName.as_ref(), srcGrp, curName.as_ref());
        if (err.is_err()) throwFromKeelError("H5G.link2", err);
    }
}

void h5g_move2(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5G.move2");
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5G.move2");
    const keel::String srcName = requireScalarText(args[1], "H5G.move2", "src_name");
    keel::hdf5::Group dstGrp = (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5G.move2") == 0)
                                   ? srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value()
                                   : resolveGroupLocation(args[2], "H5G.move2").second;
    const keel::String dstName = requireScalarText(args[3], "H5G.move2", "dst_name");
    auto err = srcGrp.move_link(srcName.as_ref(), dstGrp, dstName.as_ref());
    if (err.is_err()) throwFromKeelError("H5G.move2", err);
}

void h5g_unlink(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5G.unlink");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5G.unlink");
    (void)fbox;
    const keel::String nm = requireScalarText(args[1], "H5G.unlink", "name");
    auto err = grp.delete_link(nm.as_ref());
    if (err.is_err()) throwFromKeelError("H5G.unlink", err);
}

} // namespace

void register_hdf5_low_level(Engine &engine)
{
    registerH5MlIdClass(engine);

    // H5ML (9 functions + H5ML.id class = 10/10)
    engine.registerFunction("H5ML.get_constant_names", &h5ml_get_constant_names);
    engine.registerFunction("H5ML.get_constant_value", &h5ml_get_constant_value);
    engine.registerFunction("H5ML.compare_values",     &h5ml_compare_values);
    engine.registerFunction("H5ML.hoffset",            &h5ml_hoffset);
    engine.registerFunction("H5ML.sizeof",             &h5ml_sizeof);
    engine.registerFunction("H5ML.get_mem_datatype",   &h5ml_get_mem_datatype);
    engine.registerFunction("H5ML.get_function_names", &h5ml_get_function_names);
    engine.registerFunction("H5ML.unwrap_ids",         &h5ml_unwrap_ids);
    engine.registerFunction("H5ML.error_msg",          &h5ml_error_msg);

    // H5 (5/5)
    engine.registerFunction("H5.open",                 &h5_noop);
    engine.registerFunction("H5.close",                &h5_noop);
    engine.registerFunction("H5.garbage_collect",      &h5_noop);
    engine.registerFunction("H5.set_free_list_limits", &h5_noop);
    engine.registerFunction("H5.get_libversion",       &h5_get_libversion);

    // H5I (7/7)
    engine.registerFunction("H5I.is_valid",    &h5i_is_valid);
    engine.registerFunction("H5I.get_type",    &h5i_get_type);
    engine.registerFunction("H5I.get_name",    &h5i_get_name);
    engine.registerFunction("H5I.get_file_id", &h5i_get_file_id);
    engine.registerFunction("H5I.get_ref",     &h5i_get_ref);
    engine.registerFunction("H5I.inc_ref",     &h5i_inc_ref);
    engine.registerFunction("H5I.dec_ref",     &h5i_dec_ref);

    // H5E (4/4) & H5Z (2/2)
    engine.registerFunction("H5E.clear",           &h5e_clear);
    engine.registerFunction("H5E.walk",            &h5e_walk);
    engine.registerFunction("H5E.get_major",       &h5e_get_major);
    engine.registerFunction("H5E.get_minor",       &h5e_get_minor);
    engine.registerFunction("H5Z.filter_avail",    &h5z_filter_avail);
    engine.registerFunction("H5Z.get_filter_info", &h5z_get_filter_info);

    // H5F (23/23)
    engine.registerFunction("H5F.create",                       &h5f_create);
    engine.registerFunction("H5F.open",                         &h5f_open);
    engine.registerFunction("H5F.reopen",                       &h5f_reopen);
    engine.registerFunction("H5F.close",                        &h5f_close);
    engine.registerFunction("H5F.flush",                        &h5f_flush);
    engine.registerFunction("H5F.is_hdf5",                      &h5f_is_hdf5);
    engine.registerFunction("H5F.get_filesize",                 &h5f_get_filesize);
    engine.registerFunction("H5F.get_freespace",                &h5f_get_freespace);
    engine.registerFunction("H5F.get_intent",                   &h5f_get_intent);
    engine.registerFunction("H5F.get_name",                     &h5f_get_name);
    engine.registerFunction("H5F.get_create_plist",             &h5f_get_create_plist);
    engine.registerFunction("H5F.get_access_plist",             &h5f_get_access_plist);
    engine.registerFunction("H5F.get_info",                     &h5f_get_info);
    engine.registerFunction("H5F.get_obj_count",                &h5f_get_obj_count);
    engine.registerFunction("H5F.get_obj_ids",                  &h5f_get_obj_ids);
    engine.registerFunction("H5F.get_mdc_config",               &h5f_get_mdc_config);
    engine.registerFunction("H5F.set_mdc_config",               &h5f_set_mdc_config);
    engine.registerFunction("H5F.get_mdc_hit_rate",             &h5f_get_mdc_hit_rate);
    engine.registerFunction("H5F.get_mdc_size",                 &h5f_get_mdc_size);
    engine.registerFunction("H5F.get_metadata_read_retry_info", &h5f_get_metadata_read_retry_info);
    engine.registerFunction("H5F.start_swmr_write",             &h5f_start_swmr_write);
    engine.registerFunction("H5F.mount",                        &h5f_mount);
    engine.registerFunction("H5F.unmount",                      &h5f_unmount);

    // H5G (18/18)
    engine.registerFunction("H5G.create",             &h5g_create);
    engine.registerFunction("H5G.open",               &h5g_open);
    engine.registerFunction("H5G.close",              &h5g_close);
    engine.registerFunction("H5G.flush",              &h5g_flush);
    engine.registerFunction("H5G.refresh",            &h5g_refresh);
    engine.registerFunction("H5G.get_info",           &h5g_get_info);
    engine.registerFunction("H5G.get_create_plist",   &h5g_get_create_plist);
    engine.registerFunction("H5G.set_comment",        &h5g_set_comment);
    engine.registerFunction("H5G.get_comment",        &h5g_get_comment);
    engine.registerFunction("H5G.get_linkval",        &h5g_get_linkval);
    engine.registerFunction("H5G.get_num_objs",       &h5g_get_num_objs);
    engine.registerFunction("H5G.get_objname_by_idx", &h5g_get_objname_by_idx);
    engine.registerFunction("H5G.get_objtype_by_idx", &h5g_get_objtype_by_idx);
    engine.registerFunction("H5G.get_objinfo",        &h5g_get_objinfo);
    engine.registerFunction("H5G.iterate",            &h5g_iterate);
    engine.registerFunction("H5G.link2",              &h5g_link2);
    engine.registerFunction("H5G.move2",              &h5g_move2);
    engine.registerFunction("H5G.unlink",             &h5g_unlink);

    hdf5_low::register_hdf5_low_plist(engine);
    hdf5_low::register_hdf5_low_h5s(engine);
    hdf5_low::register_hdf5_low_h5t(engine);
    hdf5_low::register_hdf5_low_h5d_h5a(engine);
    hdf5_low::register_hdf5_low_links_obj(engine);
    hdf5_low::register_hdf5_low_refs_ds(engine);
}

} // namespace numkit::builtin::detail
