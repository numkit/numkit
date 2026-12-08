// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_h5d_h5a.cpp
//
// Low-level MATLAB HDF5 packages (Datasets 18/18 & Attributes 16/16 + `exists`):
// `H5D` and `H5A`, plus shared `encodeMatlabValueForWrite`.

#include "hdf5/hdf5_low_handles.hpp"

namespace numkit::builtin::hdf5_low {

namespace {

// ============================================================================
// Shared Write Encoder & H5D — Dataset Operations (18/18)
// ============================================================================

void encodeMatlabValueForWrite(const Value &data, const keel::hdf5::Datatype &targetDt, keel::usize numel,
                               keel::Array<keel::u8> &outRaw, keel::Allocator *mr, keel::StringRef fnName)
{
    using namespace keel::hdf5;
    if (targetDt.kind == TypeClass::Compound) {
        if (!data.isStruct() || data.numel() != 1u) {
            throwH5Error(fnName, "compound dataset write requires a scalar MATLAB struct of field arrays",
                         "badCompoundData");
        }
        const keel::usize stride = targetDt.byte_size;
        outRaw.resize(numel * stride, 0u);
        for (keel::usize m = 0; m < targetDt.members.size(); ++m) {
            const CompoundMember &cm = targetDt.members[m];
            if (!cm.type || !data.hasField(cm.name.as_ref())) continue;
            keel::Array<keel::u8> fRaw(mr);
            encodeMatlabValueForWrite(data.field(cm.name.as_ref()), *cm.type, numel, fRaw, mr, fnName);
            const keel::usize fSz = cm.type->byte_size;
            for (keel::usize i = 0; i < numel && (i + 1u) * fSz <= fRaw.size(); ++i) {
                keel::mem_copy(outRaw.data() + i * stride + cm.byte_offset, fRaw.data() + i * fSz, fSz);
            }
        }
        return;
    }

    if (targetDt.is_fixed_string()) {
        const keel::usize stride = targetDt.byte_size;
        const keel::u8 padB = (targetDt.str.pad == StringPad::SpacePad) ? keel::as<keel::u8>(' ') : 0u;
        outRaw.resize(numel * stride, padB);
        if (data.isChar() && numel == 1u) {
            const keel::String s = data.toString(mr);
            const keel::usize n = (s.size() < stride) ? s.size() : stride;
            if (n > 0u) keel::mem_copy(outRaw.data(), s.data(), n);
            if (targetDt.str.pad == StringPad::NullTerm && stride > 0u && s.size() >= stride) outRaw[stride - 1u] = 0u;
            return;
        }
        for (keel::usize i = 0; i < numel && i < data.numel(); ++i) {
            keel::String s(mr);
            if (data.isString()) s = data.stringElem(i, mr);
            else if (data.isCell()) s = requireScalarText(data.cellAt(i), fnName, "cell string");
            else break;
            const keel::usize n = (s.size() < stride) ? s.size() : stride;
            if (n > 0u) keel::mem_copy(outRaw.data() + i * stride, s.data(), n);
            if (targetDt.str.pad == StringPad::NullTerm && stride > 0u && s.size() >= stride) {
                outRaw[i * stride + stride - 1u] = 0u;
            }
        }
        return;
    }

    if (targetDt.kind == TypeClass::Reference) {
        if (!data.isNumeric() || data.rawBytes() < numel * targetDt.byte_size) {
            throwH5Error(fnName, "reference data must be a uint8 buffer of raw reference bytes", "badRefData");
        }
        outRaw.resize(numel * targetDt.byte_size);
        keel::mem_copy(outRaw.data(), data.rawData(), outRaw.size());
        return;
    }

    if (data.isNumeric() || data.isLogical()) {
        outRaw.resize(numel * targetDt.byte_size, 0u);
        if (numel == 0u) return;
        if (data.isDoubleScalar()) {
            const keel::f64 sv = data.scalarVal();
            auto err = convert_elements(Datatype::float64(),
                                        keel::ByteRef(reinterpret_cast<const keel::u8 *>(&sv), 8u), targetDt,
                                        outRaw.as_mut_ref(), 1u);
            if (err.is_err()) throwFromKeelError(fnName, err);
            return;
        }
        if (data.isLogicalScalar()) {
            const keel::u8 bv = data.toBool() ? 1u : 0u;
            auto err = convert_elements(Datatype::uint8(), keel::ByteRef(&bv, 1u), targetDt, outRaw.as_mut_ref(), 1u);
            if (err.is_err()) throwFromKeelError(fnName, err);
            return;
        }
        const Datatype srcDt = valueTypeToHdf5Datatype(data);
        auto err = convert_elements(srcDt, keel::ByteRef(static_cast<const keel::u8 *>(data.rawData()), data.rawBytes()),
                                    targetDt, outRaw.as_mut_ref(), numel);
        if (err.is_err()) throwFromKeelError(fnName, err);
        return;
    }

    throwH5Error(fnName, "unsupported MATLAB value for HDF5 write");
}

void h5d_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 5u && args.size() != 7u) {
        throwH5Error("H5D.create", "expected 5 or 7 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5D.create", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5D.create", /*followLeafMount=*/false, mr);
    const auto dtype = resolveDatatypeArg(args[2], mr, "H5D.create");
    const H5IdPayload &spPayload = requireValidH5Id(args[3], "H5D.create", H5IdKind::Dataspace);

    keel::hdf5::LinkCreateProps lcpl{};
    keel::hdf5::DatasetCreateProps dcpl(mr);
    keel::hdf5::DatasetAccessProps dapl(mr);

    if (args.size() == 5u) {
        if (const auto *dp = resolveOptionalPlist(args[4], PListKind::DatasetCreate, "H5D.create")) {
            dcpl = dp->dcpl.clone(mr);
        }
    } else {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5D.create")) lcpl = lp->lcpl;
        if (const auto *dp = resolveOptionalPlist(args[5], PListKind::DatasetCreate, "H5D.create")) {
            dcpl = dp->dcpl.clone(mr);
        }
        if (const auto *ap = resolveOptionalPlist(args[6], PListKind::DatasetAccess, "H5D.create")) {
            dapl = ap->dapl.clone(mr);
        }
    }

    auto dRes = tgt.baseGroup.create_dataset(tgt.relPath.as_ref(), dtype, spPayload.dataspace, lcpl, dcpl, dapl);
    if (!dRes.is_ok()) throwFromKeelError("H5D.create", dRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataset;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->dataset = keel::move(dRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5D.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5D.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5D.open", /*followLeafMount=*/false, mr);

    keel::hdf5::DatasetAccessProps dapl(mr);
    if (args.size() >= 3u) {
        if (const auto *ap = resolveOptionalPlist(args[2], PListKind::DatasetAccess, "H5D.open")) {
            dapl = ap->dapl.clone(mr);
        }
    }

    auto dRes = tgt.baseGroup.open_dataset(tgt.relPath.as_ref(), dapl);
    if (!dRes.is_ok()) throwFromKeelError("H5D.open", dRes.error(), name.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataset;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->dataset = keel::move(dRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.close");
    requireValidH5Id(args[0], "H5D.close", H5IdKind::Dataset).closeNow();
}

void h5d_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.flush");
    H5IdPayload &d = requireValidH5Id(args[0], "H5D.flush", H5IdKind::Dataset);
    if (d.fileBox && d.fileBox->file.is_open()) {
        auto err = d.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5D.flush", err);
    }
}

void h5d_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.refresh");
    (void)requireValidH5Id(args[0], "H5D.refresh", H5IdKind::Dataset);
}

void h5d_get_space(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.get_space");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_space", H5IdKind::Dataset);
    auto sp = d.dataset.dataspace(mr);
    if (!sp.is_ok()) throwFromKeelError("H5D.get_space", sp.error());
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = keel::move(sp.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.get_type");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_type", H5IdKind::Dataset);
    auto dt = d.dataset.datatype(mr);
    if (!dt.is_ok()) throwFromKeelError("H5D.get_type", dt.error());
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::move(dt.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.get_create_plist");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_create_plist", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_create_plist", di.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::DatasetCreate;
    hp->plist.dcpl.layout = di->layout;
    hp->plist.dcpl.chunk_dims = di->chunk_dims.clone(mr);
    hp->plist.dcpl.filters = di->filters.clone(mr);
    hp->plist.dcpl.fill_value = di->fill_value.clone(mr);
    hp->plist.dcpl.has_explicit_fill_value = di->has_fill_value;
    hp->plist.dcpl.fill_time = di->fill_time;
    hp->plist.dcpl.alloc_time = di->alloc_time;
    for (keel::usize i = 0; i < di->external_segments.size(); ++i) {
        hp->plist.dcpl.external_segments.push_back(di->external_segments[i].clone(mr));
    }
    for (keel::usize i = 0; i < di->virtual_mappings.size(); ++i) {
        hp->plist.dcpl.virtual_mappings.push_back(di->virtual_mappings[i].clone(mr));
    }
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_access_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.get_access_plist");
    auto *mr = ctx.engine->allocator();
    (void)requireValidH5Id(args[0], "H5D.get_access_plist", H5IdKind::Dataset);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::DatasetAccess;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5d_get_storage_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.get_storage_size");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_storage_size", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_storage_size", di.error());
    outs[0] = Value::scalar(keel::as<keel::f64>(di->allocated_bytes), mr);
}

void h5d_get_space_status(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.get_space_status");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_space_status", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_space_status", di.error());

    keel::f64 status = 0.0; // H5D_SPACE_STATUS_NOT_ALLOCATED
    if (di->layout == keel::hdf5::LayoutClass::Compact) {
        status = 2.0; // ALLOCATED
    } else if (di->layout == keel::hdf5::LayoutClass::Contiguous) {
        status = (di->data_addr != keel::hdf5::kUndefAddr) ? 2.0 : 0.0;
    } else if (di->layout == keel::hdf5::LayoutClass::Chunked) {
        if (di->allocated_bytes > 0u) {
            auto sp = d.dataset.dataspace(mr);
            auto dt = d.dataset.datatype(mr);
            const keel::u64 fullBytes =
                (sp.is_ok() && dt.is_ok()) ? (sp->extent_numel().value_or(0u) * dt->byte_size) : 0u;
            status = (di->filters.empty() && di->allocated_bytes < fullBytes) ? 1.0 : 2.0;
        }
    }
    outs[0] = Value::scalar(status, mr);
}

void h5d_vlen_get_buf_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5D.vlen_get_buf_size");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.vlen_get_buf_size", H5IdKind::Dataset);
    const auto dt = resolveDatatypeArg(args[1], mr, "H5D.vlen_get_buf_size");
    const H5IdPayload &sp = requireValidH5Id(args[2], "H5D.vlen_get_buf_size", H5IdKind::Dataspace);

    keel::usize totalBytes = 0u;
    if (dt.is_vlen_string()) {
        auto strs = d.dataset.read_strings(sp.dataspace, mr);
        if (!strs.is_ok()) throwFromKeelError("H5D.vlen_get_buf_size", strs.error());
        for (keel::usize i = 0; i < strs->size(); ++i) totalBytes += (*strs)[i].size() + 1u;
    } else if (dt.kind == keel::hdf5::TypeClass::VarLen) {
        auto seqs = d.dataset.read_vlen_sequences(sp.dataspace, mr);
        if (!seqs.is_ok()) throwFromKeelError("H5D.vlen_get_buf_size", seqs.error());
        for (keel::usize i = 0; i < seqs->size(); ++i) totalBytes += (*seqs)[i].size();
    } else {
        totalBytes = keel::as<keel::usize>(sp.dataspace.selected_numel().value_or(0u)) * dt.byte_size;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(totalBytes), mr);
}

void h5d_fill(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, 5, "H5D.fill");
    auto *mr = ctx.engine->allocator();
    bool isFillDef = false;
    keel::hdf5::Datatype fillDt = resolveDatatypeArg(args[1], mr, "H5D.fill", &isFillDef);
    if (isFillDef) fillDt = valueTypeToHdf5Datatype(args[0]);
    bool isBufDef = false;
    keel::hdf5::Datatype bufDt = resolveDatatypeArg(args[3], mr, "H5D.fill", &isBufDef);
    if (isBufDef) bufDt = valueTypeToHdf5Datatype(args[2]);
    const H5IdPayload &sp = requireValidH5Id(args[4], "H5D.fill", H5IdKind::Dataspace);

    const keel::usize numel = keel::as<keel::usize>(sp.dataspace.extent_numel().value_or(0u));
    keel::Array<keel::u8> bufBytes(mr);
    encodeMatlabValueForWrite(args[2], bufDt, numel, bufBytes, mr, "H5D.fill");

    keel::Array<keel::u8> fillBytes(mr);
    if (!args[0].isEmpty()) {
        keel::Array<keel::u8> srcFill(mr);
        encodeMatlabValueForWrite(args[0], fillDt, 1u, srcFill, mr, "H5D.fill");
        fillBytes.resize(bufDt.byte_size, 0u);
        auto cerr = keel::hdf5::convert_elements(fillDt, srcFill.as_ref(), bufDt, fillBytes.as_mut_ref(), 1u);
        if (cerr.is_err()) throwFromKeelError("H5D.fill", cerr);
    } else {
        fillBytes.resize(bufDt.byte_size, 0u);
    }

    // Scatter single-element `fillBytes` into `bufBytes` over `sp.dataspace` selection via in-memory RMW
    const keel::u64 selN = sp.dataspace.selected_numel().value_or(0u);
    if (selN > 0u && numel > 0u) {
        keel::Array<keel::u8> repeatedFill(mr);
        repeatedFill.resize(keel::as<keel::usize>(selN) * bufDt.byte_size);
        for (keel::usize i = 0; i < keel::as<keel::usize>(selN); ++i) {
            keel::mem_copy(repeatedFill.data() + i * bufDt.byte_size, fillBytes.data(), bufDt.byte_size);
        }
        auto tmpStore = keel::make_unique_in<keel::hdf5::MemoryStore>(mr, mr);
        auto tmpFile = keel::hdf5::File::create_in_store(keel::move(tmpStore), {}, {}, mr);
        if (tmpFile.is_ok()) {
            keel::hdf5::Dataspace baseSp =
                (sp.dataspace.space_class() == keel::hdf5::SpaceClass::Simple)
                    ? keel::hdf5::Dataspace::simple(sp.dataspace.dims(), {}, mr).value()
                    : keel::hdf5::Dataspace::scalar(mr);
            if (auto ds = tmpFile->create_dataset("tmp", bufDt, baseSp); ds.is_ok()) {
                (void)ds->write_all_raw(bufBytes.as_ref());
                auto memSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&selN, 1u), {}, mr);
                if (memSp.is_ok()) {
                    (void)ds->write(bufDt, *memSp, sp.dataspace, repeatedFill.as_ref());
                    if (auto updated = ds->read_all_raw(mr); updated.is_ok()) {
                        bufBytes = keel::move(*updated);
                    }
                }
            }
        }
    }

    const auto outDims = cDimsToMatlabDims(sp.dataspace.dims(), mr);
    outs[0] = decodeMemoryElementsToValue(bufDt, bufBytes.as_ref(), outDims.as_ref(), nullptr, nullptr, nullptr, false,
                                          mr, "H5D.fill");
}

void h5d_get_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5D.get_offset");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.get_offset", H5IdKind::Dataset);
    auto di = d.dataset.info(mr);
    if (!di.is_ok()) throwFromKeelError("H5D.get_offset", di.error());
    if (di->data_addr == keel::hdf5::kUndefAddr) {
        outs[0] = Value::scalar(-1.0, mr);
    } else {
        outs[0] = Value::scalar(keel::as<keel::f64>(di->data_addr), mr);
    }
}

void h5d_set_extent(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5D.set_extent");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5D.set_extent", H5IdKind::Dataset);
    const auto newDims = extractH5DimsVec(args[1], "H5D.set_extent", false, mr);
    auto err = d.dataset.set_extent(newDims.as_ref());
    if (err.is_err()) throwFromKeelError("H5D.set_extent", err);
}

void h5d_read(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 1u && args.size() != 5u) {
        throwH5Error("H5D.read", "expected 1 or 5 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &d = requireValidH5Id(args[0], "H5D.read", H5IdKind::Dataset);
    auto fileDtRes = d.dataset.datatype(mr);
    auto fileSpRes = d.dataset.dataspace(mr);
    if (!fileDtRes.is_ok()) throwFromKeelError("H5D.read", fileDtRes.error());
    if (!fileSpRes.is_ok()) throwFromKeelError("H5D.read", fileSpRes.error());

    keel::hdf5::Datatype readDt = fileDtRes->clone(mr);
    keel::hdf5::Dataspace fileSp = keel::move(fileSpRes.value());
    keel::SmallArray<keel::usize, 8> outMatlabDims = cDimsToMatlabDims(fileSp.dims(), mr);

    if (args.size() == 5u) {
        bool isMlDef = false;
        keel::hdf5::Datatype reqDt = resolveDatatypeArg(args[1], mr, "H5D.read", &isMlDef);
        if (!isMlDef) readDt = keel::move(reqDt);

        if (const H5IdPayload *fsp = tryGetH5Id(args[3])) {
            if (!fsp->isValid() || fsp->kind != H5IdKind::Dataspace) throwH5Error("H5D.read", "bad file_space_id");
            fileSp = fsp->dataspace.clone(mr);
        }

        if (const H5IdPayload *msp = tryGetH5Id(args[2])) {
            if (!msp->isValid() || msp->kind != H5IdKind::Dataspace) throwH5Error("H5D.read", "bad mem_space_id");
            outMatlabDims = cDimsToMatlabDims(msp->dataspace.dims(), mr);
            if (msp->dataspace.selection().kind() != keel::hdf5::SelectionKind::All) {
                ValueType vt = ValueType::DOUBLE;
                keel::hdf5::Datatype memDt;
                if (classifyNumericHdf5Type(readDt, vt, memDt)) {
                    Value out = Value::matrixND(outMatlabDims.data(), keel::as<keel::i32>(outMatlabDims.size()), vt, mr);
                    keel::MutByteRef dst(static_cast<keel::u8 *>(out.rawDataMut()), out.rawBytes());
                    auto err = d.dataset.read(memDt, msp->dataspace, fileSp, dst);
                    if (err.is_err()) throwFromKeelError("H5D.read", err);
                    outs[0] = keel::move(out);
                    return;
                }
            }
        } else if (fileSp.selection().kind() != keel::hdf5::SelectionKind::All) {
            const keel::u64 selN = fileSp.selected_numel().value_or(0u);
            outMatlabDims.clear();
            outMatlabDims.push_back(keel::as<keel::usize>(selN));
            outMatlabDims.push_back(1u);
        }
    }

    outs[0] = decodeMemoryElementsToValue(readDt, {}, outMatlabDims.as_ref(), &d.dataset, &fileSp, nullptr,
                                          /*scalarFixedStrAsChar=*/false, mr, "H5D.read");
}

void h5d_write(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 6, 6, "H5D.write");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &d = requireValidH5Id(args[0], "H5D.write", H5IdKind::Dataset);
    const Value &data = args[5];

    auto fileDtRes = d.dataset.datatype(mr);
    auto fileSpRes = d.dataset.dataspace(mr);
    if (!fileDtRes.is_ok()) throwFromKeelError("H5D.write", fileDtRes.error());
    if (!fileSpRes.is_ok()) throwFromKeelError("H5D.write", fileSpRes.error());

    bool isMlDef = false;
    keel::hdf5::Datatype memDt = resolveDatatypeArg(args[1], mr, "H5D.write", &isMlDef);
    if (isMlDef) memDt = fileDtRes->clone(mr);

    keel::hdf5::Dataspace fileSp = keel::move(fileSpRes.value());
    if (const H5IdPayload *fsp = tryGetH5Id(args[3])) {
        if (!fsp->isValid() || fsp->kind != H5IdKind::Dataspace) throwH5Error("H5D.write", "bad file_space_id");
        fileSp = fsp->dataspace.clone(mr);
    }

    const keel::u64 selElems = fileSp.selected_numel().value_or(0u);
    keel::hdf5::Dataspace memSp(mr);
    if (const H5IdPayload *msp = tryGetH5Id(args[2])) {
        if (!msp->isValid() || msp->kind != H5IdKind::Dataspace) throwH5Error("H5D.write", "bad mem_space_id");
        memSp = msp->dataspace.clone(mr);
    } else {
        memSp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&selElems, 1u), {}, mr).value();
    }

    if (fileDtRes->is_vlen_string()) {
        keel::Array<keel::String> owned(mr);
        keel::Array<keel::StringRef> refs(mr);
        if (data.isString()) {
            owned.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                owned.push_back(data.stringElem(i, mr));
                refs.push_back(owned.back().as_ref());
            }
        } else if (data.isCell()) {
            owned.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                owned.push_back(requireScalarText(data.cellAt(i), "H5D.write", "string"));
                refs.push_back(owned.back().as_ref());
            }
        } else if (data.isChar()) {
            owned.push_back(data.toString(mr));
            refs.push_back(owned.back().as_ref());
        }
        auto err = d.dataset.write_strings(fileSp, refs.as_ref());
        if (err.is_err()) throwFromKeelError("H5D.write", err);
        return;
    }

    if (fileDtRes->kind == keel::hdf5::TypeClass::VarLen && fileDtRes->base_type && data.isCell()) {
        keel::Array<keel::Array<keel::u8>> bufs(mr);
        keel::Array<keel::ByteRef> seqs(mr);
        for (keel::usize i = 0; i < data.numel(); ++i) {
            const Value &el = data.cellAt(i);
            keel::Array<keel::u8> b(mr);
            encodeMatlabValueForWrite(el, *fileDtRes->base_type, el.numel(), b, mr, "H5D.write");
            bufs.push_back(keel::move(b));
        }
        for (keel::usize i = 0; i < bufs.size(); ++i) seqs.push_back(bufs[i].as_ref());
        auto err = d.dataset.write_vlen_sequences(fileSp, seqs.as_ref());
        if (err.is_err()) throwFromKeelError("H5D.write", err);
        return;
    }

    const keel::usize memExtent = keel::as<keel::usize>(memSp.extent_numel().value_or(0u));
    keel::Array<keel::u8> rawBuf(mr);
    encodeMatlabValueForWrite(data, memDt, memExtent, rawBuf, mr, "H5D.write");
    auto err = d.dataset.write(memDt, memSp, fileSp, rawBuf.as_ref());
    if (err.is_err()) throwFromKeelError("H5D.write", err);
}

// ============================================================================
// H5A — Attribute Operations (16/16 + `exists`)
// ============================================================================

Value buildAttrInfoStruct(const keel::hdf5::Attribute &attr, keel::Allocator *mr, keel::StringRef fnName)
{
    auto ai = attr.info(mr);
    if (!ai.is_ok()) throwFromKeelError(fnName, ai.error());
    Value st = Value::structure(mr);
    st.setField(0, "corder_valid", Value::logicalScalar(ai->creation_order_valid, mr));
    st.setField(0, "corder", Value::scalar(keel::as<keel::f64>(ai->creation_order), mr));
    st.setField(0, "cset", Value::scalar((ai->name_encoding == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, mr));
    st.setField(0, "data_size", Value::scalar(keel::as<keel::f64>(ai->data_size_bytes), mr));
    return st;
}

keel::Array<keel::String> listAttrsOnPayload(H5IdPayload &loc, keel::hdf5::IndexField idxField,
                                             keel::hdf5::IterOrder order, keel::Allocator *mr, keel::StringRef fnName)
{
    keel::Result<keel::Array<keel::String>> res = keel::Error{keel::ErrorCode::InvalidArgument, 0};
    if (loc.kind == H5IdKind::Dataset) res = loc.dataset.list_attributes(idxField, order, mr);
    else if (loc.kind == H5IdKind::Group) res = loc.group.list_attributes(idxField, order, mr);
    else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType)
        res = loc.committedType.list_attributes(idxField, order, mr);
    else if (loc.kind == H5IdKind::File) res = loc.fileBox->file.root().list_attributes(idxField, order, mr);
    if (!res.is_ok()) throwFromKeelError(fnName, res.error());
    return keel::move(*res);
}

keel::Result<keel::hdf5::Attribute> openAttrOnPayload(H5IdPayload &loc, keel::StringRef attrName, keel::Allocator *mr)
{
    if (loc.kind == H5IdKind::Dataset) return loc.dataset.open_attribute(attrName, mr);
    if (loc.kind == H5IdKind::Group) return loc.group.open_attribute(attrName, mr);
    if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) return loc.committedType.open_attribute(attrName, mr);
    if (loc.kind == H5IdKind::File) return loc.fileBox->file.root().open_attribute(attrName, mr);
    return keel::Error{keel::ErrorCode::InvalidArgument, 0};
}

void h5a_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() < 4u || args.size() > 6u) throwH5Error("H5A.create", "expected 4..6 arguments");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.create");
    const keel::String attrName = requireScalarText(args[1], "H5A.create", "attr_name");
    const auto dt = resolveDatatypeArg(args[2], mr, "H5A.create");
    const H5IdPayload &sp = requireValidH5Id(args[3], "H5A.create", H5IdKind::Dataspace);

    keel::hdf5::AttributeCreateProps acpl{};
    if (args.size() >= 5u) {
        if (const auto *ap = resolveOptionalPlist(args[4], PListKind::AttributeCreate, "H5A.create")) acpl = ap->acpl;
    }

    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::InvalidArgument, 0};
    if (loc.kind == H5IdKind::Dataset) {
        aRes = loc.dataset.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else if (loc.kind == H5IdKind::Group) {
        aRes = loc.group.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) {
        aRes = loc.committedType.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else if (loc.kind == H5IdKind::File) {
        auto root = loc.fileBox->file.root();
        aRes = root.create_attribute(attrName.as_ref(), dt, sp.dataspace, acpl, mr);
    } else {
        throwH5Error("H5A.create", "invalid parent object for attribute");
    }
    if (!aRes.is_ok()) throwFromKeelError("H5A.create", aRes.error(), attrName.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = loc.fileBox;
    hp->objPath = loc.objPath.clone(mr);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5A.open");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.open");
    const keel::String attrName = requireScalarText(args[1], "H5A.open", "attr_name");

    auto aRes = openAttrOnPayload(loc, attrName.as_ref(), mr);
    if (!aRes.is_ok()) throwFromKeelError("H5A.open", aRes.error(), attrName.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = loc.fileBox;
    hp->objPath = loc.objPath.clone(mr);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5A.open_idx");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.open_idx");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    const auto names = listAttrsOnPayload(loc, keel::hdf5::IndexField::CreationOrder, keel::hdf5::IterOrder::Increasing,
                                          mr, "H5A.open_idx");
    if (idx >= names.size()) throwH5Error("H5A.open_idx", "attribute index out of range");

    auto aRes = openAttrOnPayload(loc, names[idx].as_ref(), mr);
    if (!aRes.is_ok()) throwFromKeelError("H5A.open_idx", aRes.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = loc.fileBox;
    hp->objPath = loc.objPath.clone(mr);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open_by_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 5, "H5A.open_by_name");
    auto *mr = ctx.engine->allocator();
    const keel::String objName = requireScalarText(args[1], "H5A.open_by_name", "obj_name");
    const keel::String attrName = requireScalarText(args[2], "H5A.open_by_name", "attr_name");
    auto tgt = resolveGroupAndRelPath(args[0], objName.as_ref(), "H5A.open_by_name", /*followLeafMount=*/true, mr);
    auto &fbox = tgt.fileBox;
    auto &baseGrp = tgt.baseGroup;

    auto oi = (tgt.relPath.empty() || tgt.relPath == ".") ? baseGrp.object_info()
                                                          : baseGrp.child_object_info(tgt.relPath.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5A.open_by_name", oi.error());
    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::NotFound, 0};
    if (oi->type == keel::hdf5::ObjectType::Group) {
        auto g = fbox->file.deref_group(keel::hdf5::ObjectRef{oi->addr});
        if (g.is_ok()) aRes = g->open_attribute(attrName.as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
        auto d = fbox->file.deref_dataset(keel::hdf5::ObjectRef{oi->addr});
        if (d.is_ok()) aRes = d->open_attribute(attrName.as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto t = fbox->file.deref_datatype(keel::hdf5::ObjectRef{oi->addr});
        if (t.is_ok()) aRes = t->open_attribute(attrName.as_ref(), mr);
    }
    if (!aRes.is_ok()) throwFromKeelError("H5A.open_by_name", aRes.error(), attrName.as_ref());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = keel::move(fbox);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_open_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, 7, "H5A.open_by_idx");
    auto *mr = ctx.engine->allocator();
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5A.open_by_idx");
    const keel::String objName = requireScalarText(args[1], "H5A.open_by_idx", "obj_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5A.open_by_idx"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5A.open_by_idx"));
    const keel::usize idx = keel::as<keel::usize>(args[4].toScalar());

    auto oi = (objName.empty() || objName == ".") ? baseGrp.object_info() : baseGrp.child_object_info(objName.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5A.open_by_idx", oi.error());

    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::NotFound, 0};
    if (oi->type == keel::hdf5::ObjectType::Group) {
        auto g = fbox->file.deref_group(keel::hdf5::ObjectRef{oi->addr});
        auto names = g->list_attributes(idxField, order, mr);
        if (!names.is_ok() || idx >= names->size()) throwH5Error("H5A.open_by_idx", "index out of range");
        aRes = g->open_attribute((*names)[idx].as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
        auto d = fbox->file.deref_dataset(keel::hdf5::ObjectRef{oi->addr});
        auto names = d->list_attributes(idxField, order, mr);
        if (!names.is_ok() || idx >= names->size()) throwH5Error("H5A.open_by_idx", "index out of range");
        aRes = d->open_attribute((*names)[idx].as_ref(), mr);
    } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto t = fbox->file.deref_datatype(keel::hdf5::ObjectRef{oi->addr});
        auto names = t->list_attributes(idxField, order, mr);
        if (!names.is_ok() || idx >= names->size()) throwH5Error("H5A.open_by_idx", "index out of range");
        aRes = t->open_attribute((*names)[idx].as_ref(), mr);
    }
    if (!aRes.is_ok()) throwFromKeelError("H5A.open_by_idx", aRes.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Attr;
    hp->fileBox = keel::move(fbox);
    hp->attribute = keel::move(aRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_iterate(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 3u && args.size() != 5u && args.size() != 6u) {
        throwH5Error("H5A.iterate", "expected 3, 5, or 6 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.iterate");

    if (args.size() == 3u) {
        const keel::usize startIdx = args[1].isEmpty() ? 0u : keel::as<keel::usize>(args[1].toScalar());
        const Value &cbHandle = args[2];
        const auto names = listAttrsOnPayload(loc, keel::hdf5::IndexField::CreationOrder,
                                              keel::hdf5::IterOrder::Increasing, mr, "H5A.iterate");
        keel::f64 status = 0.0;
        keel::usize idxStop = startIdx;
        for (keel::usize i = startIdx; i < names.size(); ++i) {
            idxStop = i + 1u;
            Value cbArgs[2] = {args[0], Value::fromString(names[i].as_ref(), mr)};
            auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 2u), 1u, ctx.env);
            if (!cbOuts.empty()) status = cbOuts[0].toScalar();
            if (status < 0.0) throwH5Error("H5A.iterate", "callback returned negative status");
            if (status > 0.0) break;
        }
        outs[0] = Value::scalar(status, mr);
        if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxStop), mr);
        return;
    }

    const auto idxField = toIndexField(resolveConstOrInt(args[1], "H5A.iterate"));
    const auto order = toIterOrder(resolveConstOrInt(args[2], "H5A.iterate"));
    const keel::usize startIdx = args[3].isEmpty() ? 0u : keel::as<keel::usize>(args[3].toScalar());
    const Value &cbHandle = args[4];
    Value cdata = (args.size() >= 6u) ? args[5] : Value::Empty;

    const auto names = listAttrsOnPayload(loc, idxField, order, mr, "H5A.iterate");
    keel::f64 status = 0.0;
    keel::usize idxStop = startIdx;
    for (keel::usize i = startIdx; i < names.size(); ++i) {
        idxStop = i + 1u;
        auto aRes = openAttrOnPayload(loc, names[i].as_ref(), mr);
        if (!aRes.is_ok()) continue;
        Value infoSt = buildAttrInfoStruct(*aRes, mr, "H5A.iterate");
        Value cbArgs[4] = {args[0], Value::fromString(names[i].as_ref(), mr), keel::move(infoSt), cdata};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 4u), 2u, ctx.env);
        if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        if (cbOuts.size() >= 2u) cdata = cbOuts[1];
        if (status < 0.0) throwH5Error("H5A.iterate", "callback returned negative status");
        if (status > 0.0) break;
    }
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxStop), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = keel::move(cdata);
}

void h5a_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5A.close");
    requireValidH5Id(args[0], "H5A.close", H5IdKind::Attr).closeNow();
}

void h5a_read(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "H5A.read");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.read", H5IdKind::Attr);
    keel::hdf5::Datatype dt = a.attribute.datatype().clone(mr);
    if (args.size() == 2u) {
        bool isDef = false;
        auto req = resolveDatatypeArg(args[1], mr, "H5A.read", &isDef);
        if (!isDef) dt = keel::move(req);
    }
    const auto mDims = cDimsToMatlabDims(a.attribute.dataspace().dims(), mr);
    outs[0] = decodeMemoryElementsToValue(dt, {}, mDims.as_ref(), nullptr, nullptr, &a.attribute,
                                          /*scalarFixedStrAsChar=*/true, mr, "H5A.read");
}

void h5a_write(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5A.write");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &a = requireValidH5Id(args[0], "H5A.write", H5IdKind::Attr);
    bool isDef = false;
    keel::hdf5::Datatype memDt = resolveDatatypeArg(args[1], mr, "H5A.write", &isDef);
    if (isDef) memDt = a.attribute.datatype().clone(mr);
    const Value &data = args[2];

    if (a.attribute.datatype().is_vlen_string()) {
        keel::Array<keel::String> owned(mr);
        keel::Array<keel::StringRef> refs(mr);
        if (data.isString()) {
            owned.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                owned.push_back(data.stringElem(i, mr));
                refs.push_back(owned.back().as_ref());
            }
        } else if (data.isCell()) {
            owned.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                owned.push_back(requireScalarText(data.cellAt(i), "H5A.write", "string"));
                refs.push_back(owned.back().as_ref());
            }
        } else if (data.isChar()) {
            owned.push_back(data.toString(mr));
            refs.push_back(owned.back().as_ref());
        }
        auto err = a.attribute.write_strings(refs.as_ref());
        if (err.is_err()) throwFromKeelError("H5A.write", err);
        return;
    }

    const keel::usize numel = keel::as<keel::usize>(a.attribute.dataspace().extent_numel().value_or(0u));
    keel::Array<keel::u8> raw(mr);
    encodeMatlabValueForWrite(data, memDt, numel, raw, mr, "H5A.write");
    auto err = a.attribute.write_from(memDt, raw.as_ref());
    if (err.is_err()) throwFromKeelError("H5A.write", err);
}

void h5a_delete(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5A.delete");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.delete");
    const keel::String nm = requireScalarText(args[1], "H5A.delete", "name");
    keel::Error err = keel::Error::ok();
    if (loc.kind == H5IdKind::Dataset) err = loc.dataset.delete_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Group) err = loc.group.delete_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) err = loc.committedType.delete_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::File) err = loc.fileBox->file.root().delete_attribute(nm.as_ref());
    if (err.is_err()) throwFromKeelError("H5A.delete", err);
}

void h5a_exists(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5A.exists");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.exists");
    const keel::String nm = requireScalarText(args[1], "H5A.exists", "name");
    bool ex = false;
    if (loc.kind == H5IdKind::Dataset) ex = loc.dataset.has_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Group) ex = loc.group.has_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::Datatype && loc.isCommittedType) ex = loc.committedType.has_attribute(nm.as_ref());
    else if (loc.kind == H5IdKind::File) ex = loc.fileBox->file.root().has_attribute(nm.as_ref());
    outs[0] = Value::scalar(ex ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5a_get_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 1u, "H5A.get_name");
    argcheck::checkNargin(args.size(), 1, 1, "H5A.get_name");
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_name", H5IdKind::Attr);
    outs[0] = Value::fromString(a.attribute.name(), ctx.engine->allocator());
}

void h5a_get_space(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5A.get_space");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_space", H5IdKind::Attr);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = a.attribute.dataspace().clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_get_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5A.get_type");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_type", H5IdKind::Attr);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = a.attribute.datatype().clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5a_get_num_attrs(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5A.get_num_attrs");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5A.get_num_attrs");
    const auto names = listAttrsOnPayload(loc, keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr,
                                          "H5A.get_num_attrs");
    outs[0] = Value::scalar(keel::as<keel::f64>(names.size()), mr);
}

void h5a_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5A.get_info");
    const H5IdPayload &a = requireValidH5Id(args[0], "H5A.get_info", H5IdKind::Attr);
    outs[0] = buildAttrInfoStruct(a.attribute, ctx.engine->allocator(), "H5A.get_info");
}

} // namespace

void register_hdf5_low_h5d_h5a(Engine &engine)
{
    // H5D (18/18)
    engine.registerFunction("H5D.create",            &h5d_create);
    engine.registerFunction("H5D.open",              &h5d_open);
    engine.registerFunction("H5D.close",             &h5d_close);
    engine.registerFunction("H5D.flush",             &h5d_flush);
    engine.registerFunction("H5D.refresh",           &h5d_refresh);
    engine.registerFunction("H5D.read",              &h5d_read);
    engine.registerFunction("H5D.write",             &h5d_write);
    engine.registerFunction("H5D.set_extent",        &h5d_set_extent);
    engine.registerFunction("H5D.extend",            &h5d_set_extent);
    engine.registerFunction("H5D.fill",              &h5d_fill);
    engine.registerFunction("H5D.get_space",         &h5d_get_space);
    engine.registerFunction("H5D.get_space_status",  &h5d_get_space_status);
    engine.registerFunction("H5D.get_type",          &h5d_get_type);
    engine.registerFunction("H5D.get_create_plist",  &h5d_get_create_plist);
    engine.registerFunction("H5D.get_access_plist",  &h5d_get_access_plist);
    engine.registerFunction("H5D.get_storage_size",  &h5d_get_storage_size);
    engine.registerFunction("H5D.get_offset",        &h5d_get_offset);
    engine.registerFunction("H5D.vlen_get_buf_size", &h5d_vlen_get_buf_size);

    // H5A (16/16 + exists)
    engine.registerFunction("H5A.create",        &h5a_create);
    engine.registerFunction("H5A.open",          &h5a_open);
    engine.registerFunction("H5A.open_name",     &h5a_open);
    engine.registerFunction("H5A.open_idx",      &h5a_open_idx);
    engine.registerFunction("H5A.open_by_name",  &h5a_open_by_name);
    engine.registerFunction("H5A.open_by_idx",   &h5a_open_by_idx);
    engine.registerFunction("H5A.iterate",       &h5a_iterate);
    engine.registerFunction("H5A.close",         &h5a_close);
    engine.registerFunction("H5A.read",          &h5a_read);
    engine.registerFunction("H5A.write",         &h5a_write);
    engine.registerFunction("H5A.delete",        &h5a_delete);
    engine.registerFunction("H5A.exists",        &h5a_exists);
    engine.registerFunction("H5A.get_name",      &h5a_get_name);
    engine.registerFunction("H5A.get_space",     &h5a_get_space);
    engine.registerFunction("H5A.get_type",      &h5a_get_type);
    engine.registerFunction("H5A.get_num_attrs", &h5a_get_num_attrs);
    engine.registerFunction("H5A.get_info",      &h5a_get_info);
}

} // namespace numkit::builtin::hdf5_low
