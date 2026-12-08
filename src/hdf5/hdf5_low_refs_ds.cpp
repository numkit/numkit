// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_refs_ds.cpp
//
// Low-level MATLAB HDF5 `H5R` (5/5) & `H5DS` (10/10) packages.

#include "hdf5/hdf5_low_handles.hpp"

namespace numkit::builtin::hdf5_low {

namespace {

// ============================================================================
// H5R — Object & Dataset Region References (5/5)
// ============================================================================

void h5r_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "H5R.create");
    auto *mr = ctx.engine->allocator();
    keel::String basePath(mr);
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5R.create", &basePath);
    (void)baseGrp;
    const keel::String relName = requireScalarText(args[1], "H5R.create", "name");
    const keel::String fullPath = joinH5ObjectPath(basePath.as_ref(), relName.as_ref(), mr);
    const keel::i64 refType = resolveConstOrInt(args[2], "H5R.create");

    if (refType == 0) {
        auto r = fbox->file.create_object_ref(fullPath.as_ref());
        if (!r.is_ok()) throwFromKeelError("H5R.create", r.error(), fullPath.as_ref());
        Value out = Value::matrix(8u, 1u, ValueType::UINT8, mr);
        keel::mem_copy(out.uint8DataMut(), &r.value(), 8u);
        outs[0] = keel::move(out);
        return;
    }
    if (refType == 1) {
        if (args.size() < 4u) throwH5Error("H5R.create", "H5R_DATASET_REGION requires space_id argument");
        const H5IdPayload &sp = requireValidH5Id(args[3], "H5R.create", H5IdKind::Dataspace);
        auto r = fbox->file.create_region_ref(fullPath.as_ref(), sp.dataspace);
        if (!r.is_ok()) throwFromKeelError("H5R.create", r.error(), fullPath.as_ref());
        Value out = Value::matrix(12u, 1u, ValueType::UINT8, mr);
        keel::mem_copy(out.uint8DataMut(), &r.value(), 12u);
        outs[0] = keel::move(out);
        return;
    }
    throwH5Error("H5R.create", "invalid reference type");
}

void h5r_dereference(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "H5R.dereference");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5R.dereference");
    if (!loc.fileBox || !loc.fileBox->file.is_open()) throwH5Error("H5R.dereference", "file is closed");

    const keel::usize rtIdx = (args.size() == 4u) ? 2u : 1u;
    const keel::i64 refType = resolveConstOrInt(args[rtIdx], "H5R.dereference");
    const Value &refVal = args[rtIdx + 1u];
    if (!refVal.isNumeric()) throwH5Error("H5R.dereference", "ref must be a uint8 buffer");

    keel::hdf5::Addr targetAddr = keel::hdf5::kUndefAddr;
    if (refType == 0) {
        if (refVal.rawBytes() < 8u) throwH5Error("H5R.dereference", "object ref must be 8 bytes");
        keel::hdf5::ObjectRef oref{};
        keel::mem_copy(&oref, refVal.rawData(), 8u);
        targetAddr = oref.obj_addr;
    } else if (refType == 1) {
        if (refVal.rawBytes() < 12u) throwH5Error("H5R.dereference", "region ref must be 12 bytes");
        keel::hdf5::RegionRef rref{};
        keel::mem_copy(&rref, refVal.rawData(), 12u);
        auto rr = loc.fileBox->file.deref_region(rref, mr);
        if (!rr.is_ok()) throwFromKeelError("H5R.dereference", rr.error());
        targetAddr = rr->dataset_addr;
    } else {
        throwH5Error("H5R.dereference", "invalid ref_type");
    }

    outs[0] = wrapOpenedObjectAtAddr(loc.fileBox, targetAddr, keel::String::from("", mr), mr, "H5R.dereference");
}

void h5r_get_region(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5R.get_region");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5R.get_region");
    if (!loc.fileBox || !loc.fileBox->file.is_open()) throwH5Error("H5R.get_region", "file is closed");
    if (resolveConstOrInt(args[1], "H5R.get_region") != 1) {
        throwH5Error("H5R.get_region", "ref_type must be H5R_DATASET_REGION");
    }
    const Value &refVal = args[2];
    if (!refVal.isNumeric() || refVal.rawBytes() < 12u) throwH5Error("H5R.get_region", "region ref must be 12 bytes");
    keel::hdf5::RegionRef rref{};
    keel::mem_copy(&rref, refVal.rawData(), 12u);

    auto rr = loc.fileBox->file.deref_region(rref, mr);
    if (!rr.is_ok()) throwFromKeelError("H5R.get_region", rr.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = keel::move(rr->space);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5r_get_obj_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5R.get_obj_type");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5R.get_obj_type");
    const keel::i64 refType = resolveConstOrInt(args[1], "H5R.get_obj_type");
    const Value &refVal = args[2];
    if (!refVal.isNumeric()) throwH5Error("H5R.get_obj_type", "ref must be numeric");

    if (refType == 1) {
        outs[0] = Value::scalar(1.0, mr);
        return;
    }
    if (refVal.rawBytes() < 8u) throwH5Error("H5R.get_obj_type", "object ref must be 8 bytes");
    keel::hdf5::ObjectRef oref{};
    keel::mem_copy(&oref, refVal.rawData(), 8u);
    auto oi = loc.fileBox->file.deref_info(oref);
    if (!oi.is_ok()) throwFromKeelError("H5R.get_obj_type", oi.error());
    keel::i32 code = -1;
    if (oi->type == keel::hdf5::ObjectType::Group) code = 0;
    else if (oi->type == keel::hdf5::ObjectType::Dataset) code = 1;
    else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) code = 2;
    outs[0] = Value::scalar(keel::as<keel::f64>(code), mr);
}

void h5r_get_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 3u, "H5R.get_name");
    argcheck::checkNargin(args.size(), 3, 3, "H5R.get_name");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5R.get_name");
    const keel::i64 refType = resolveConstOrInt(args[1], "H5R.get_name");
    const Value &refVal = args[2];
    if (!refVal.isNumeric()) throwH5Error("H5R.get_name", "ref must be numeric");

    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (refType == 0 && refVal.rawBytes() >= 8u) {
        keel::hdf5::ObjectRef oref{};
        keel::mem_copy(&oref, refVal.rawData(), 8u);
        addr = oref.obj_addr;
    } else if (refType == 1 && refVal.rawBytes() >= 12u) {
        keel::hdf5::RegionRef rref{};
        keel::mem_copy(&rref, refVal.rawData(), 12u);
        if (auto rr = loc.fileBox->file.deref_region(rref, mr); rr.is_ok()) addr = rr->dataset_addr;
    }
    if (addr == keel::hdf5::kUndefAddr) {
        outs[0] = Value::fromString("", mr);
        return;
    }
    auto nm = loc.fileBox->file.get_object_name(addr, mr);
    outs[0] = Value::fromString(nm.is_ok() ? nm->as_ref() : keel::StringRef{}, mr);
}

// ============================================================================
// H5DS — HDF5 Dimension Scales Specification (10/10)
// ============================================================================

void h5ds_set_scale(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "H5DS.set_scale");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5DS.set_scale", H5IdKind::Dataset);

    if (d.dataset.has_attribute("CLASS")) (void)d.dataset.delete_attribute("CLASS");
    const keel::StringRef clsStr = "DIMENSION_SCALE";
    auto clsAttr = d.dataset.create_attribute(
        "CLASS", keel::hdf5::Datatype::fixed_string(16u, keel::hdf5::CharEncoding::Ascii, keel::hdf5::StringPad::NullTerm, mr),
        keel::hdf5::Dataspace::scalar(mr), {}, mr);
    if (!clsAttr.is_ok()) throwFromKeelError("H5DS.set_scale", clsAttr.error());
    (void)clsAttr->write_strings(keel::ArrayRef<const keel::StringRef>(&clsStr, 1u));

    if (args.size() == 2u && !args[1].isEmpty()) {
        const keel::String scaleName = requireScalarText(args[1], "H5DS.set_scale", "dimname");
        if (d.dataset.has_attribute("NAME")) (void)d.dataset.delete_attribute("NAME");
        auto nmAttr = d.dataset.create_attribute(
            "NAME",
            keel::hdf5::Datatype::fixed_string(keel::as<keel::u32>(scaleName.size() + 1u),
                                               keel::hdf5::CharEncoding::Utf8, keel::hdf5::StringPad::NullTerm, mr),
            keel::hdf5::Dataspace::scalar(mr), {}, mr);
        if (nmAttr.is_ok()) {
            const keel::StringRef sr = scaleName.as_ref();
            (void)nmAttr->write_strings(keel::ArrayRef<const keel::StringRef>(&sr, 1u));
        }
    }
}

void h5ds_is_scale(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5DS.is_scale");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5DS.is_scale", H5IdKind::Dataset);
    bool isScale = false;
    if (d.dataset.has_attribute("CLASS")) {
        if (auto a = d.dataset.open_attribute("CLASS", mr); a.is_ok()) {
            if (auto s = a->read_string_scalar(mr); s.is_ok() && s->as_ref() == "DIMENSION_SCALE") {
                isScale = true;
            }
        }
    }
    outs[0] = Value::scalar(isScale ? 1.0 : 0.0, mr);
}

void h5ds_get_scale_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5DS.get_scale_name");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5DS.get_scale_name", H5IdKind::Dataset);
    if (d.dataset.has_attribute("NAME")) {
        if (auto a = d.dataset.open_attribute("NAME", mr); a.is_ok()) {
            if (auto s = a->read_string_scalar(mr); s.is_ok()) {
                outs[0] = Value::fromString(s->as_ref(), mr);
                return;
            }
        }
    }
    outs[0] = Value::fromString("", mr);
}

void h5ds_set_label(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5DS.set_label");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5DS.set_label", H5IdKind::Dataset);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    const keel::String label = requireScalarText(args[2], "H5DS.set_label", "label");

    auto sp = d.dataset.dataspace(mr);
    if (!sp.is_ok() || idx >= sp->rank()) throwH5Error("H5DS.set_label", "dimension index out of range");
    const keel::usize rank = sp->rank();

    keel::Array<keel::String> labels(mr);
    labels.resize(rank);
    if (d.dataset.has_attribute("DIMENSION_LABELS")) {
        if (auto a = d.dataset.open_attribute("DIMENSION_LABELS", mr); a.is_ok()) {
            if (auto prev = a->read_strings(mr); prev.is_ok()) {
                for (keel::usize i = 0; i < rank && i < prev->size(); ++i) labels[i] = (*prev)[i].clone(mr);
            }
        }
        (void)d.dataset.delete_attribute("DIMENSION_LABELS");
    }
    labels[idx] = label.clone(mr);

    const keel::u64 r64 = keel::as<keel::u64>(rank);
    auto lsp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&r64, 1u), {}, mr);
    auto la = d.dataset.create_attribute(
        "DIMENSION_LABELS", keel::hdf5::Datatype::vlen_string(keel::hdf5::CharEncoding::Utf8, keel::hdf5::StringPad::NullTerm, mr),
        *lsp, {}, mr);
    if (!la.is_ok()) throwFromKeelError("H5DS.set_label", la.error());

    keel::Array<keel::StringRef> refs(mr);
    for (keel::usize i = 0; i < rank; ++i) refs.push_back(labels[i].as_ref());
    auto werr = la->write_strings(refs.as_ref());
    if (werr.is_err()) throwFromKeelError("H5DS.set_label", werr);
}

void h5ds_get_label(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5DS.get_label");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5DS.get_label", H5IdKind::Dataset);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (d.dataset.has_attribute("DIMENSION_LABELS")) {
        if (auto a = d.dataset.open_attribute("DIMENSION_LABELS", mr); a.is_ok()) {
            if (auto strs = a->read_strings(mr); strs.is_ok() && idx < strs->size()) {
                outs[0] = Value::fromString((*strs)[idx].as_ref(), mr);
                return;
            }
        }
    }
    outs[0] = Value::fromString("", mr);
}

void h5ds_attach_scale(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5DS.attach_scale");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5DS.attach_scale", H5IdKind::Dataset);
    H5IdPayload &dsScale = requireValidH5Id(args[1], "H5DS.attach_scale", H5IdKind::Dataset);
    const keel::usize idx = keel::as<keel::usize>(args[2].toScalar());

    auto sp = d.dataset.dataspace(mr);
    if (!sp.is_ok() || idx >= sp->rank()) throwH5Error("H5DS.attach_scale", "dimension index out of range");
    const keel::usize rank = sp->rank();
    const keel::u64 scaleAddr = dsScale.dataset.addr();

    keel::Array<keel::Array<keel::u8>> dimSeqs(mr);
    dimSeqs.reserve(rank);
    for (keel::usize r = 0u; r < rank; ++r) dimSeqs.push_back(keel::Array<keel::u8>(mr));
    if (d.dataset.has_attribute("DIMENSION_LIST")) {
        if (auto a = d.dataset.open_attribute("DIMENSION_LIST", mr); a.is_ok()) {
            if (auto prev = a->read_vlen_sequences(mr); prev.is_ok()) {
                for (keel::usize r = 0u; r < rank && r < prev->size(); ++r) {
                    dimSeqs[r] = keel::move((*prev)[r]);
                }
            }
        }
        const keel::usize existingCnt = dimSeqs[idx].size() / 8u;
        const auto *existingRefs = reinterpret_cast<const keel::u64 *>(dimSeqs[idx].data());
        for (keel::usize k = 0u; k < existingCnt; ++k) {
            if (existingRefs[k] == scaleAddr) return;
        }
        (void)d.dataset.delete_attribute("DIMENSION_LIST");
    }

    const keel::usize oldSz = dimSeqs[idx].size();
    dimSeqs[idx].resize(oldSz + 8u);
    keel::mem_copy(dimSeqs[idx].data() + oldSz, &scaleAddr, 8u);

    const keel::u64 r64 = keel::as<keel::u64>(rank);
    auto dlSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&r64, 1u), {}, mr);
    auto dlType = keel::hdf5::Datatype::vlen_sequence(keel::hdf5::Datatype::object_ref(mr), mr);
    auto dlAttr = d.dataset.create_attribute("DIMENSION_LIST", dlType, *dlSp, {}, mr);
    if (!dlAttr.is_ok()) throwFromKeelError("H5DS.attach_scale", dlAttr.error());

    keel::Array<keel::ByteRef> seqRefs(mr);
    seqRefs.resize(rank);
    for (keel::usize r = 0u; r < rank; ++r) seqRefs[r] = dimSeqs[r].as_ref();
    auto werr = dlAttr->write_vlen_sequences(seqRefs.as_ref());
    if (werr.is_err()) throwFromKeelError("H5DS.attach_scale", werr);

    keel::Array<keel::u8> refRaw(mr);
    if (dsScale.dataset.has_attribute("REFERENCE_LIST")) {
        if (auto ra = dsScale.dataset.open_attribute("REFERENCE_LIST", mr); ra.is_ok()) {
            if (auto rbytes = ra->read_raw(mr); rbytes.is_ok()) refRaw = keel::move(*rbytes);
        }
        (void)dsScale.dataset.delete_attribute("REFERENCE_LIST");
    }
    const keel::usize oldRefSz = refRaw.size();
    refRaw.resize(oldRefSz + 16u, 0u);
    const keel::u64 dsetAddr = d.dataset.addr();
    const keel::i32 dimI32 = keel::as<keel::i32>(idx);
    keel::mem_copy(refRaw.data() + oldRefSz, &dsetAddr, 8u);
    keel::mem_copy(refRaw.data() + oldRefSz + 8u, &dimI32, 4u);

    auto rlType = keel::hdf5::Datatype::compound_empty(16u, mr);
    (void)rlType.compound_insert("dataset", 0u, keel::hdf5::Datatype::object_ref(mr));
    (void)rlType.compound_insert("dimension", 8u, keel::hdf5::Datatype::int32(keel::hdf5::Endian::Little, mr));
    const keel::u64 k64 = keel::as<keel::u64>(refRaw.size() / 16u);
    auto rlSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&k64, 1u), {}, mr);
    if (auto rlAttr = dsScale.dataset.create_attribute("REFERENCE_LIST", rlType, *rlSp, {}, mr); rlAttr.is_ok()) {
        (void)rlAttr->write_raw(refRaw.as_ref());
    }
}

void h5ds_is_attached(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5DS.is_attached");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5DS.is_attached", H5IdKind::Dataset);
    const H5IdPayload &dsScale = requireValidH5Id(args[1], "H5DS.is_attached", H5IdKind::Dataset);
    const keel::usize idx = keel::as<keel::usize>(args[2].toScalar());

    bool found = false;
    if (d.dataset.has_attribute("DIMENSION_LIST")) {
        if (auto a = d.dataset.open_attribute("DIMENSION_LIST", mr); a.is_ok()) {
            if (auto seqs = a->read_vlen_sequences(mr); seqs.is_ok() && idx < seqs->size()) {
                const keel::usize cnt = (*seqs)[idx].size() / 8u;
                const auto *refs = reinterpret_cast<const keel::u64 *>((*seqs)[idx].data());
                for (keel::usize k = 0u; k < cnt; ++k) {
                    if (refs[k] == dsScale.dataset.addr()) {
                        found = true;
                        break;
                    }
                }
            }
        }
    }
    outs[0] = Value::scalar(found ? 1.0 : 0.0, mr);
}

void h5ds_get_num_scales(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5DS.get_num_scales");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5DS.get_num_scales", H5IdKind::Dataset);
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());

    keel::usize num = 0u;
    if (d.dataset.has_attribute("DIMENSION_LIST")) {
        if (auto a = d.dataset.open_attribute("DIMENSION_LIST", mr); a.is_ok()) {
            if (auto seqs = a->read_vlen_sequences(mr); seqs.is_ok() && idx < seqs->size()) {
                num = (*seqs)[idx].size() / 8u;
            }
        }
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(num), mr);
}

void h5ds_detach_scale(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5DS.detach_scale");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5DS.detach_scale", H5IdKind::Dataset);
    H5IdPayload &dsScale = requireValidH5Id(args[1], "H5DS.detach_scale", H5IdKind::Dataset);
    const keel::usize idx = keel::as<keel::usize>(args[2].toScalar());

    if (d.dataset.has_attribute("DIMENSION_LIST")) {
        keel::Array<keel::Array<keel::u8>> seqs(mr);
        if (auto a = d.dataset.open_attribute("DIMENSION_LIST", mr); a.is_ok()) {
            if (auto prev = a->read_vlen_sequences(mr); prev.is_ok()) seqs = keel::move(*prev);
        }
        if (idx < seqs.size()) {
            keel::Array<keel::u8> filtered(mr);
            const keel::usize cnt = seqs[idx].size() / 8u;
            const auto *refs = reinterpret_cast<const keel::u64 *>(seqs[idx].data());
            for (keel::usize k = 0u; k < cnt; ++k) {
                if (refs[k] == dsScale.dataset.addr()) continue;
                const keel::usize pos = filtered.size();
                filtered.resize(pos + 8u);
                keel::mem_copy(filtered.data() + pos, &refs[k], 8u);
            }
            seqs[idx] = keel::move(filtered);
        }
        bool anyLeft = false;
        for (keel::usize r = 0u; r < seqs.size(); ++r) {
            if (!seqs[r].empty()) anyLeft = true;
        }
        (void)d.dataset.delete_attribute("DIMENSION_LIST");
        if (anyLeft) {
            const keel::u64 r64 = keel::as<keel::u64>(seqs.size());
            auto dlSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&r64, 1u), {}, mr);
            auto dlType = keel::hdf5::Datatype::vlen_sequence(keel::hdf5::Datatype::object_ref(mr), mr);
            if (auto dlAttr = d.dataset.create_attribute("DIMENSION_LIST", dlType, *dlSp, {}, mr); dlAttr.is_ok()) {
                keel::Array<keel::ByteRef> seqRefs(mr);
                seqRefs.resize(seqs.size());
                for (keel::usize r = 0u; r < seqs.size(); ++r) seqRefs[r] = seqs[r].as_ref();
                (void)dlAttr->write_vlen_sequences(seqRefs.as_ref());
            }
        }
    }

    if (dsScale.dataset.has_attribute("REFERENCE_LIST")) {
        keel::Array<keel::u8> kept(mr);
        if (auto ra = dsScale.dataset.open_attribute("REFERENCE_LIST", mr); ra.is_ok()) {
            if (auto raw = ra->read_raw(mr); raw.is_ok()) {
                const keel::usize cnt = raw->size() / 16u;
                for (keel::usize k = 0u; k < cnt; ++k) {
                    keel::u64 dAddr = 0u;
                    keel::i32 dIdx = 0;
                    keel::mem_copy(&dAddr, raw->data() + k * 16u, 8u);
                    keel::mem_copy(&dIdx, raw->data() + k * 16u + 8u, 4u);
                    if (dAddr == d.dataset.addr() && dIdx == keel::as<keel::i32>(idx)) continue;
                    const keel::usize pos = kept.size();
                    kept.resize(pos + 16u, 0u);
                    keel::mem_copy(kept.data() + pos, raw->data() + k * 16u, 16u);
                }
            }
        }
        (void)dsScale.dataset.delete_attribute("REFERENCE_LIST");
        if (!kept.empty()) {
            auto rlType = keel::hdf5::Datatype::compound_empty(16u, mr);
            (void)rlType.compound_insert("dataset", 0u, keel::hdf5::Datatype::object_ref(mr));
            (void)rlType.compound_insert("dimension", 8u, keel::hdf5::Datatype::int32(keel::hdf5::Endian::Little, mr));
            const keel::u64 k64 = keel::as<keel::u64>(kept.size() / 16u);
            auto rlSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&k64, 1u), {}, mr);
            if (auto rlAttr = dsScale.dataset.create_attribute("REFERENCE_LIST", rlType, *rlSp, {}, mr); rlAttr.is_ok()) {
                (void)rlAttr->write_raw(kept.as_ref());
            }
        }
    }
}

void h5ds_iterate_scales(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 5, "H5DS.iterate_scales");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5DS.iterate_scales", H5IdKind::Dataset);
    const keel::usize dimIdx = keel::as<keel::usize>(args[1].toScalar());
    const keel::usize startIdx = args[2].isEmpty() ? 0u : keel::as<keel::usize>(args[2].toScalar());
    const Value &cbHandle = args[3];
    Value opData = (args.size() >= 5u) ? args[4] : Value::Empty;

    keel::Array<keel::u8> scaleRefs(mr);
    if (d.dataset.has_attribute("DIMENSION_LIST")) {
        if (auto a = d.dataset.open_attribute("DIMENSION_LIST", mr); a.is_ok()) {
            if (auto seqs = a->read_vlen_sequences(mr); seqs.is_ok() && dimIdx < seqs->size()) {
                scaleRefs = keel::move((*seqs)[dimIdx]);
            }
        }
    }

    const keel::usize cnt = scaleRefs.size() / 8u;
    const auto *addrs = reinterpret_cast<const keel::u64 *>(scaleRefs.data());
    keel::f64 status = 0.0;
    keel::usize idxOut = startIdx;
    for (keel::usize k = startIdx; k < cnt; ++k) {
        idxOut = k + 1u;
        auto dsRes = d.fileBox->file.deref_dataset(keel::hdf5::ObjectRef{addrs[k]});
        if (!dsRes.is_ok()) continue;
        auto sWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
        sWrap->kind = H5IdKind::Dataset;
        sWrap->fileBox = d.fileBox;
        sWrap->dataset = keel::move(*dsRes);
        Value scaleIdVal = wrapH5Payload(keel::move(sWrap), mr);
        Value cbArgs[4] = {args[0], Value::scalar(keel::as<keel::f64>(dimIdx), mr), scaleIdVal, opData};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 4u), 2u, ctx.env);
        if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        if (cbOuts.size() >= 2u) opData = cbOuts[1];
        if (status < 0.0) throwH5Error("H5DS.iterate_scales", "iteration callback returned negative failure status");
        if (status > 0.0) break;
    }

    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxOut), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = keel::move(opData);
}

} // namespace

void register_hdf5_low_refs_ds(Engine &engine)
{
    // H5R (5/5)
    engine.registerFunction("H5R.create",       &h5r_create);
    engine.registerFunction("H5R.dereference",  &h5r_dereference);
    engine.registerFunction("H5R.get_region",   &h5r_get_region);
    engine.registerFunction("H5R.get_obj_type", &h5r_get_obj_type);
    engine.registerFunction("H5R.get_name",     &h5r_get_name);

    // H5DS (10/10)
    engine.registerFunction("H5DS.set_scale",      &h5ds_set_scale);
    engine.registerFunction("H5DS.is_scale",       &h5ds_is_scale);
    engine.registerFunction("H5DS.get_scale_name", &h5ds_get_scale_name);
    engine.registerFunction("H5DS.set_label",      &h5ds_set_label);
    engine.registerFunction("H5DS.get_label",      &h5ds_get_label);
    engine.registerFunction("H5DS.attach_scale",   &h5ds_attach_scale);
    engine.registerFunction("H5DS.detach_scale",   &h5ds_detach_scale);
    engine.registerFunction("H5DS.is_attached",    &h5ds_is_attached);
    engine.registerFunction("H5DS.get_num_scales", &h5ds_get_num_scales);
    engine.registerFunction("H5DS.iterate_scales", &h5ds_iterate_scales);
}

} // namespace numkit::builtin::hdf5_low
