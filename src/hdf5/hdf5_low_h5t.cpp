// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_h5t.cpp
//
// Low-level MATLAB HDF5 packages (Datatypes — 59/59 methods):
// `H5T` construction, atomic/float-field/compound/enum/array/vlen introspection,
// native conversion, class detection, and commitment.

#include "hdf5/hdf5_low_handles.hpp"

namespace numkit::builtin::hdf5_low {

namespace {

void h5t_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.create");
    auto *mr = ctx.engine->allocator();
    const keel::i64 cls = resolveConstOrInt(args[0], "H5T.create");
    const keel::i64 sz = resolveConstOrInt(args[1], "H5T.create");

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    if (cls == 6) {
        if (sz <= 0) throwH5Error("H5T.create", "compound byte size must be positive");
        hp->datatype = keel::hdf5::Datatype::compound_empty(keel::as<keel::u32>(sz), mr);
    } else if (cls == 5) {
        if (sz <= 0) throwH5Error("H5T.create", "opaque byte size must be positive");
        hp->datatype = keel::hdf5::Datatype::opaque(keel::as<keel::u32>(sz), {}, mr);
    } else if (cls == 8) {
        const keel::u32 bsz = (sz <= 1) ? 1u : ((sz <= 2) ? 2u : ((sz <= 4) ? 4u : 8u));
        keel::hdf5::Datatype base = (bsz == 1u) ? keel::hdf5::Datatype::int8(mr)
                                                : ((bsz == 2u) ? keel::hdf5::Datatype::int16(keel::hdf5::native_endian(), mr)
                                                               : ((bsz == 4u) ? keel::hdf5::Datatype::int32(keel::hdf5::native_endian(), mr)
                                                                              : keel::hdf5::Datatype::int64(keel::hdf5::native_endian(), mr)));
        hp->datatype = keel::hdf5::Datatype::enum_empty(keel::move(base), mr);
    } else if (cls == 3) {
        if (sz == kH5T_VARIABLE) {
            hp->datatype = keel::hdf5::Datatype::vlen_string(keel::hdf5::CharEncoding::Ascii,
                                                             keel::hdf5::StringPad::NullTerm, mr);
        } else {
            if (sz <= 0) throwH5Error("H5T.create", "string byte size must be positive or H5T_VARIABLE");
            hp->datatype = keel::hdf5::Datatype::fixed_string(keel::as<keel::u32>(sz), keel::hdf5::CharEncoding::Ascii,
                                                              keel::hdf5::StringPad::NullTerm, mr);
        }
    } else {
        throwH5Error("H5T.create", "H5T.create supports H5T_COMPOUND, H5T_OPAQUE, H5T_ENUM, or H5T_STRING");
    }
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.copy");
    auto *mr = ctx.engine->allocator();
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    if (const H5IdPayload *dsetP = tryGetH5Id(args[0]); dsetP && dsetP->isValid() && dsetP->kind == H5IdKind::Dataset) {
        auto dt = dsetP->dataset.datatype(mr);
        if (!dt.is_ok()) throwFromKeelError("H5T.copy", dt.error());
        hp->datatype = keel::move(dt.value());
    } else {
        if (const H5IdPayload *srcTp = tryGetH5Id(args[0]); srcTp && srcTp->isValid() && srcTp->kind == H5IdKind::Datatype) {
            hp->lsbPad = srcTp->lsbPad;
            hp->msbPad = srcTp->msbPad;
            hp->inPad = srcTp->inPad;
            hp->mantNorm = srcTp->mantNorm;
        }
        hp->datatype = resolveDatatypeArg(args[0], mr, "H5T.copy");
    }
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.close");
    requireValidH5Id(args[0], "H5T.close", H5IdKind::Datatype).closeNow();
}

void h5t_equal(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.equal");
    auto *mr = ctx.engine->allocator();
    const auto a = resolveDatatypeArg(args[0], mr, "H5T.equal");
    const auto b = resolveDatatypeArg(args[1], mr, "H5T.equal");
    outs[0] = Value::scalar(a.equals(b) ? 1.0 : 0.0, mr);
}

void h5t_lock(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.lock");
    requireValidH5Id(args[0], "H5T.lock", H5IdKind::Datatype).typeLocked = true;
}

void h5t_commit(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    if (args.size() != 3u && args.size() != 6u) {
        throwH5Error("H5T.commit", "expected 3 or 6 arguments");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5T.commit", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5T.commit", /*followLeafMount=*/false, mr);
    H5IdPayload &tp = requireValidH5Id(args[2], "H5T.commit", H5IdKind::Datatype);

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() == 6u) {
        if (const auto *lp = resolveOptionalPlist(args[3], PListKind::LinkCreate, "H5T.commit")) lcpl = lp->lcpl;
    }
    auto cRes = tgt.baseGroup.commit_datatype(tgt.relPath.as_ref(), tp.datatype, lcpl);
    if (!cRes.is_ok()) throwFromKeelError("H5T.commit", cRes.error(), name.as_ref());
    if (tp.fileBox) tp.fileBox->unregisterHandle(&tp);
    tp.fileBox = keel::move(tgt.fileBox);
    if (tp.fileBox) tp.fileBox->registerHandle(&tp);
    tp.objPath = keel::move(tgt.fullLogicalPath);
    tp.committedType = keel::move(cRes.value());
    tp.isCommittedType = true;
    tp.typeLocked = true;
}

void h5t_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5T.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5T.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5T.open", /*followLeafMount=*/false, mr);

    auto cRes = tgt.baseGroup.open_datatype(tgt.relPath.as_ref());
    if (!cRes.is_ok()) throwFromKeelError("H5T.open", cRes.error(), name.as_ref());
    auto dtRes = cRes->datatype(mr);
    if (!dtRes.is_ok()) throwFromKeelError("H5T.open", dtRes.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->isCommittedType = true;
    hp->typeLocked = true;
    hp->fileBox = keel::move(tgt.fileBox);
    hp->objPath = keel::move(tgt.fullLogicalPath);
    hp->committedType = keel::move(cRes.value());
    hp->datatype = keel::move(dtRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_committed(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.committed");
    const H5IdPayload *p = tryGetH5Id(args[0]);
    outs[0] = Value::scalar((p && p->isValid() && p->kind == H5IdKind::Datatype && p->isCommittedType) ? 1.0 : 0.0,
                            ctx.engine->allocator());
}

void h5t_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.flush");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.flush", H5IdKind::Datatype);
    if (p.fileBox && p.fileBox->file.is_open()) {
        auto err = p.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5T.flush", err);
    }
}

void h5t_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.refresh");
    (void)requireValidH5Id(args[0], "H5T.refresh", H5IdKind::Datatype);
}

void h5t_get_create_plist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_create_plist");
    auto *mr = ctx.engine->allocator();
    (void)requireValidH5Id(args[0], "H5T.get_create_plist", H5IdKind::Datatype);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::PropList;
    hp->plist.cls = PListKind::DatatypeCreate;
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

bool datatypeContainsClass(const keel::hdf5::Datatype &dt, keel::i64 targetCls) noexcept
{
    const keel::i64 myCls = dt.is_vlen_string() ? 3 : keel::as<keel::i64>(keel::to_underlying(dt.kind));
    if (myCls == targetCls) return true;
    if (dt.base_type && !dt.is_vlen_string() && datatypeContainsClass(*dt.base_type, targetCls)) return true;
    for (keel::usize i = 0; i < dt.members.size(); ++i) {
        if (dt.members[i].type && datatypeContainsClass(*dt.members[i].type, targetCls)) return true;
    }
    return false;
}

void h5t_detect_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.detect_class");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.detect_class");
    const keel::i64 cls = resolveConstOrInt(args[1], "H5T.detect_class");
    outs[0] = Value::logicalScalar(datatypeContainsClass(dt, cls), mr);
}

void h5t_get_native_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "H5T.get_native_type");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_native_type");
    if (args.size() == 2u) (void)resolveConstOrInt(args[1], "H5T.get_native_type");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = toNativeDatatype(dt, mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_get_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_class");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_class");
    if (dt.is_vlen_string()) {
        outs[0] = Value::scalar(3.0, mr);
        return;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(dt.kind)), mr);
}

void h5t_get_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_size");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_size");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.is_vlen_string() ? 8u : dt.byte_size), mr);
}

void h5t_set_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_size");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_size", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_size", "datatype is locked/immutable");
    const keel::i64 sz = resolveConstOrInt(args[1], "H5T.set_size");
    if (p.datatype.kind == keel::hdf5::TypeClass::String || p.datatype.is_vlen_string()) {
        const auto enc = p.datatype.str.encoding;
        const auto pad = p.datatype.str.pad;
        if (sz == kH5T_VARIABLE) {
            p.datatype = keel::hdf5::Datatype::vlen_string(enc, pad, mr);
        } else {
            if (sz <= 0) throwH5Error("H5T.set_size", "size must be positive or H5T_VARIABLE");
            p.datatype = keel::hdf5::Datatype::fixed_string(keel::as<keel::u32>(sz), enc, pad, mr);
        }
        return;
    }
    if (sz <= 0) throwH5Error("H5T.set_size", "size must be positive");
    p.datatype.byte_size = keel::as<keel::u32>(sz);
    if (p.datatype.kind == keel::hdf5::TypeClass::FixedPoint) {
        const keel::u16 maxBits = keel::as<keel::u16>(p.datatype.byte_size * 8u);
        if (p.datatype.fixed.bit_precision > maxBits) p.datatype.fixed.bit_precision = maxBits;
    }
}

void h5t_set_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_order");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_order", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_order", "datatype is locked");
    const auto ord = keel::from_underlying<keel::hdf5::Endian>(
        keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_order")));
    p.datatype.fixed.endian = ord;
    p.datatype.flt.endian = ord;
}

void h5t_get_order(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_order");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_order");
    const auto ord = (dt.kind == keel::hdf5::TypeClass::FloatingPoint) ? dt.flt.endian : dt.fixed.endian;
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(ord)), mr);
}

void h5t_set_sign(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_sign");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_sign", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_sign", "datatype is locked");
    p.datatype.fixed.is_signed = (resolveConstOrInt(args[1], "H5T.set_sign") != 0);
}

void h5t_get_sign(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_sign");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_sign");
    outs[0] = Value::scalar(dt.fixed.is_signed ? 1.0 : 0.0, mr);
}

void h5t_set_precision(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_precision");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_precision", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_precision", "datatype is locked");
    const keel::u16 prec = keel::as<keel::u16>(args[1].toScalar());
    p.datatype.fixed.bit_precision = prec;
    p.datatype.flt.bit_precision = prec;
}

void h5t_get_precision(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_precision");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_precision");
    const keel::u16 prec = (dt.kind == keel::hdf5::TypeClass::FloatingPoint) ? dt.flt.bit_precision : dt.fixed.bit_precision;
    outs[0] = Value::scalar(keel::as<keel::f64>(prec), mr);
}

void h5t_set_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_offset");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_offset", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_offset", "datatype is locked");
    const keel::u16 off = keel::as<keel::u16>(args[1].toScalar());
    p.datatype.fixed.bit_offset = off;
    p.datatype.flt.bit_offset = off;
}

void h5t_get_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_offset");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_offset");
    const keel::u16 off = (dt.kind == keel::hdf5::TypeClass::FloatingPoint) ? dt.flt.bit_offset : dt.fixed.bit_offset;
    outs[0] = Value::scalar(keel::as<keel::f64>(off), mr);
}

void h5t_set_pad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5T.set_pad");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_pad", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_pad", "datatype is locked");
    p.lsbPad = keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_pad"));
    p.msbPad = keel::as<keel::u8>(resolveConstOrInt(args[2], "H5T.set_pad"));
    p.datatype.fixed.lo_pad = (p.lsbPad != 0u);
    p.datatype.fixed.hi_pad = (p.msbPad != 0u);
}

void h5t_get_pad(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_pad");
    auto *mr = ctx.engine->allocator();
    if (const H5IdPayload *p = tryGetH5Id(args[0]); p && p->isValid() && p->kind == H5IdKind::Datatype) {
        outs[0] = Value::scalar(keel::as<keel::f64>(p->lsbPad), mr);
        if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(p->msbPad), mr);
        return;
    }
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_pad");
    outs[0] = Value::scalar(dt.fixed.lo_pad ? 1.0 : 0.0, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(dt.fixed.hi_pad ? 1.0 : 0.0, mr);
}

void h5t_set_fields(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 6, 6, "H5T.set_fields");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_fields", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_fields", "datatype is locked");
    p.datatype.flt.sign_location = keel::as<keel::u8>(args[1].toScalar());
    p.datatype.flt.exp_location  = keel::as<keel::u8>(args[2].toScalar());
    p.datatype.flt.exp_size      = keel::as<keel::u8>(args[3].toScalar());
    p.datatype.flt.mant_location = keel::as<keel::u8>(args[4].toScalar());
    p.datatype.flt.mant_size     = keel::as<keel::u8>(args[5].toScalar());
}

void h5t_get_fields(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_fields");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_fields");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_fields", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.flt.sign_location), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(dt.flt.exp_location), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(dt.flt.exp_size), mr);
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(keel::as<keel::f64>(dt.flt.mant_location), mr);
    if (nargout >= 5u && outs.size() >= 5u) outs[4] = Value::scalar(keel::as<keel::f64>(dt.flt.mant_size), mr);
}

void h5t_set_ebias(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_ebias");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_ebias", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_ebias", "datatype is locked");
    p.datatype.flt.exp_bias = keel::as<keel::u32>(args[1].toScalar());
}

void h5t_get_ebias(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_ebias");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_ebias");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_ebias", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.flt.exp_bias), mr);
}

void h5t_set_norm(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_norm");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_norm", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_norm", "datatype is locked");
    p.mantNorm = keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_norm"));
}

void h5t_get_norm(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_norm");
    auto *mr = ctx.engine->allocator();
    if (const H5IdPayload *p = tryGetH5Id(args[0]); p && p->isValid() && p->kind == H5IdKind::Datatype) {
        outs[0] = Value::scalar(keel::as<keel::f64>(p->mantNorm), mr);
        return;
    }
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_norm");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_norm", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(0.0, mr); // H5T_NORM_IMPLIED = 0
}

void h5t_set_inpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_inpad");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_inpad", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_inpad", "datatype is locked");
    p.inPad = keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_inpad"));
}

void h5t_get_inpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_inpad");
    auto *mr = ctx.engine->allocator();
    if (const H5IdPayload *p = tryGetH5Id(args[0]); p && p->isValid() && p->kind == H5IdKind::Datatype) {
        outs[0] = Value::scalar(keel::as<keel::f64>(p->inPad), mr);
        return;
    }
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_inpad");
    if (dt.kind != keel::hdf5::TypeClass::FloatingPoint) {
        throwH5Error("H5T.get_inpad", "datatype is not floating-point");
    }
    outs[0] = Value::scalar(0.0, mr); // H5T_PAD_ZERO = 0
}

void h5t_set_strpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_strpad");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_strpad", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_strpad", "datatype is locked");
    p.datatype.str.pad = keel::from_underlying<keel::hdf5::StringPad>(
        keel::as<keel::u8>(resolveConstOrInt(args[1], "H5T.set_strpad")));
}

void h5t_get_strpad(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_strpad");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_strpad");
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(dt.str.pad)), mr);
}

void h5t_set_cset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_cset");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_cset", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.set_cset", "datatype is locked");
    p.datatype.str.encoding = (resolveConstOrInt(args[1], "H5T.set_cset") == 1)
                                  ? keel::hdf5::CharEncoding::Utf8
                                  : keel::hdf5::CharEncoding::Ascii;
}

void h5t_get_cset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_cset");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_cset");
    outs[0] = Value::scalar((dt.str.encoding == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, mr);
}

void h5t_is_variable_str(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.is_variable_str");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.is_variable_str");
    outs[0] = Value::scalar(dt.is_vlen_string() ? 1.0 : 0.0, mr);
}

void h5t_set_tag(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.set_tag");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.set_tag", H5IdKind::Datatype);
    p.datatype.opaque_tag = requireScalarText(args[1], "H5T.set_tag", "tag").clone(ctx.engine->allocator());
}

void h5t_get_tag(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_tag");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_tag");
    outs[0] = Value::fromString(dt.opaque_tag.as_ref(), mr);
}

void h5t_get_super(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_super");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_super");
    if (!dt.base_type) throwH5Error("H5T.get_super", "datatype has no base super-type");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = dt.base_type->clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_vlen_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.vlen_create");
    auto *mr = ctx.engine->allocator();
    auto base = resolveDatatypeArg(args[0], mr, "H5T.vlen_create");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::hdf5::Datatype::vlen_sequence(keel::move(base), mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_array_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 4, "H5T.array_create");
    auto *mr = ctx.engine->allocator();
    auto base = resolveDatatypeArg(args[0], mr, "H5T.array_create");
    const Value &dimsArg = (args.size() >= 3u) ? args[2] : args[1];
    const auto dims = extractH5DimsVec(dimsArg, "H5T.array_create", false, mr);
    if (args.size() >= 3u) {
        const keel::usize rank = keel::as<keel::usize>(args[1].toScalar());
        if (dims.size() != rank) {
            throwH5Error("H5T.array_create", "h5_dims length must equal rank", "rankMismatch");
        }
    }
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::hdf5::Datatype::array_type(keel::move(base), dims.as_ref(), mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_get_array_ndims(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_array_ndims");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_array_ndims");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.array_dims.size()), mr);
}

void h5t_get_array_dims(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_array_dims");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_array_dims");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.array_dims.size()), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        Value v = Value::matrix(1u, dt.array_dims.size(), ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < dt.array_dims.size(); ++i) {
            v.doubleDataMut()[i] = keel::as<keel::f64>(dt.array_dims[i]);
        }
        outs[1] = keel::move(v);
    }
}

void h5t_insert(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5T.insert");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.insert", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.insert", "datatype is locked");
    const keel::String fname = requireScalarText(args[1], "H5T.insert", "name");
    const keel::u32 off = keel::as<keel::u32>(args[2].toScalar());
    auto fdt = resolveDatatypeArg(args[3], mr, "H5T.insert");
    auto err = p.datatype.compound_insert(fname.as_ref(), off, keel::move(fdt));
    if (err.is_err()) throwFromKeelError("H5T.insert", err);
}

void h5t_pack(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.pack");
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.pack", H5IdKind::Datatype);
    if (p.typeLocked) throwH5Error("H5T.pack", "datatype is locked");
    p.datatype.compound_pack();
}

void h5t_get_nmembers(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.get_nmembers");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_nmembers");
    const keel::usize n = (dt.kind == keel::hdf5::TypeClass::Enum) ? dt.enum_members.size() : dt.members.size();
    outs[0] = Value::scalar(keel::as<keel::f64>(n), mr);
}

void h5t_get_member_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.get_member_name");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_name");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (dt.kind == keel::hdf5::TypeClass::Enum) {
        if (idx >= dt.enum_members.size()) throwH5Error("H5T.get_member_name", "member index out of range");
        outs[0] = Value::fromString(dt.enum_members[idx].name.as_ref(), mr);
        return;
    }
    if (idx >= dt.members.size()) throwH5Error("H5T.get_member_name", "member index out of range");
    outs[0] = Value::fromString(dt.members[idx].name.as_ref(), mr);
}

void h5t_get_member_index(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.get_member_index");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_index");
    const keel::String nm = requireScalarText(args[1], "H5T.get_member_index", "member_name");
    if (dt.kind == keel::hdf5::TypeClass::Enum) {
        for (keel::usize i = 0; i < dt.enum_members.size(); ++i) {
            if (dt.enum_members[i].name.as_ref() == nm.as_ref()) {
                outs[0] = Value::scalar(keel::as<keel::f64>(i), mr);
                return;
            }
        }
        throwH5Error("H5T.get_member_index", "enum member not found");
    }
    const auto idx = dt.find_member(nm.as_ref());
    if (!idx.has_value()) throwH5Error("H5T.get_member_index", "compound member not found");
    outs[0] = Value::scalar(keel::as<keel::f64>(*idx), mr);
}

void h5t_get_member_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.get_member_offset");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_offset");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= dt.members.size()) throwH5Error("H5T.get_member_offset", "member index out of range");
    outs[0] = Value::scalar(keel::as<keel::f64>(dt.members[idx].byte_offset), mr);
}

void h5t_get_member_class(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.get_member_class");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_class");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= dt.members.size() || !dt.members[idx].type) throwH5Error("H5T.get_member_class", "member out of range");
    const auto &mt = *dt.members[idx].type;
    outs[0] = Value::scalar(mt.is_vlen_string() ? 3.0 : keel::as<keel::f64>(keel::to_underlying(mt.kind)), mr);
}

void h5t_get_member_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.get_member_type");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_type");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (idx >= dt.members.size() || !dt.members[idx].type) throwH5Error("H5T.get_member_type", "member out of range");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = dt.members[idx].type->clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_enum_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5T.enum_create");
    auto *mr = ctx.engine->allocator();
    auto base = resolveDatatypeArg(args[0], mr, "H5T.enum_create");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Datatype;
    hp->datatype = keel::hdf5::Datatype::enum_empty(keel::move(base), mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5t_enum_insert(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5T.enum_insert");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5T.enum_insert", H5IdKind::Datatype);
    if (!p.datatype.base_type) throwH5Error("H5T.enum_insert", "not an enum datatype");
    const keel::String nm = requireScalarText(args[1], "H5T.enum_insert", "name");
    const keel::f64 val = args[2].toScalar();
    keel::Array<keel::u8> raw(mr);
    raw.resize(p.datatype.base_type->byte_size, 0u);
    auto cerr = keel::hdf5::convert_elements(
        keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&val), 8u),
        *p.datatype.base_type, raw.as_mut_ref(), 1u);
    if (cerr.is_err()) throwFromKeelError("H5T.enum_insert", cerr);
    auto err = p.datatype.enum_insert(nm.as_ref(), raw.as_ref());
    if (err.is_err()) throwFromKeelError("H5T.enum_insert", err);
}

void h5t_enum_nameof(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5T.enum_nameof");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.enum_nameof");
    if (!dt.base_type) throwH5Error("H5T.enum_nameof", "not an enum datatype");
    const keel::f64 val = args[1].toScalar();
    keel::Array<keel::u8> raw(mr);
    raw.resize(dt.base_type->byte_size, 0u);
    (void)keel::hdf5::convert_elements(
        keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&val), 8u), *dt.base_type,
        raw.as_mut_ref(), 1u);
    for (keel::usize i = 0; i < dt.enum_members.size(); ++i) {
        if (dt.enum_members[i].raw_value.size() == raw.size() &&
            keel::mem_eq(dt.enum_members[i].raw_value.data(), raw.data(), raw.size())) {
            outs[0] = Value::fromString(dt.enum_members[i].name.as_ref(), mr);
            return;
        }
    }
    throwH5Error("H5T.enum_nameof", "enum value not found");
}

void h5t_enum_valueof(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.enum_valueof");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.enum_valueof");
    if (!dt.base_type) throwH5Error("H5T.enum_valueof", "not an enum datatype");
    const keel::String nm = requireScalarText(args[1], "H5T.enum_valueof", "name");
    for (keel::usize i = 0; i < dt.enum_members.size(); ++i) {
        if (dt.enum_members[i].name.as_ref() == nm.as_ref()) {
            const keel::usize oneDims[2] = {1u, 1u};
            outs[0] = decodeMemoryElementsToValue(*dt.base_type, dt.enum_members[i].raw_value.as_ref(),
                                                  keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr, nullptr,
                                                  nullptr, false, mr, "H5T.enum_valueof");
            return;
        }
    }
    throwH5Error("H5T.enum_valueof", "enum member not found");
}

void h5t_get_member_value(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5T.get_member_value");
    auto *mr = ctx.engine->allocator();
    const auto dt = resolveDatatypeArg(args[0], mr, "H5T.get_member_value");
    const keel::usize idx = keel::as<keel::usize>(args[1].toScalar());
    if (!dt.base_type || idx >= dt.enum_members.size()) throwH5Error("H5T.get_member_value", "index out of range");
    const keel::usize oneDims[2] = {1u, 1u};
    outs[0] = decodeMemoryElementsToValue(*dt.base_type, dt.enum_members[idx].raw_value.as_ref(),
                                          keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr, nullptr, nullptr,
                                          false, mr, "H5T.get_member_value");
}

} // namespace

void register_hdf5_low_h5t(Engine &engine)
{
    // H5T (59/59)
    engine.registerFunction("H5T.create",           &h5t_create);
    engine.registerFunction("H5T.copy",             &h5t_copy);
    engine.registerFunction("H5T.close",            &h5t_close);
    engine.registerFunction("H5T.equal",            &h5t_equal);
    engine.registerFunction("H5T.lock",             &h5t_lock);
    engine.registerFunction("H5T.commit",           &h5t_commit);
    engine.registerFunction("H5T.open",             &h5t_open);
    engine.registerFunction("H5T.committed",        &h5t_committed);
    engine.registerFunction("H5T.flush",            &h5t_flush);
    engine.registerFunction("H5T.refresh",          &h5t_refresh);
    engine.registerFunction("H5T.get_create_plist", &h5t_get_create_plist);
    engine.registerFunction("H5T.detect_class",     &h5t_detect_class);
    engine.registerFunction("H5T.get_native_type",  &h5t_get_native_type);
    engine.registerFunction("H5T.get_class",        &h5t_get_class);
    engine.registerFunction("H5T.get_size",         &h5t_get_size);
    engine.registerFunction("H5T.set_size",         &h5t_set_size);
    engine.registerFunction("H5T.set_order",        &h5t_set_order);
    engine.registerFunction("H5T.get_order",        &h5t_get_order);
    engine.registerFunction("H5T.set_sign",         &h5t_set_sign);
    engine.registerFunction("H5T.get_sign",         &h5t_get_sign);
    engine.registerFunction("H5T.set_precision",    &h5t_set_precision);
    engine.registerFunction("H5T.get_precision",    &h5t_get_precision);
    engine.registerFunction("H5T.set_offset",       &h5t_set_offset);
    engine.registerFunction("H5T.get_offset",       &h5t_get_offset);
    engine.registerFunction("H5T.set_pad",          &h5t_set_pad);
    engine.registerFunction("H5T.get_pad",          &h5t_get_pad);
    engine.registerFunction("H5T.set_fields",       &h5t_set_fields);
    engine.registerFunction("H5T.get_fields",       &h5t_get_fields);
    engine.registerFunction("H5T.set_ebias",        &h5t_set_ebias);
    engine.registerFunction("H5T.get_ebias",        &h5t_get_ebias);
    engine.registerFunction("H5T.set_norm",         &h5t_set_norm);
    engine.registerFunction("H5T.get_norm",         &h5t_get_norm);
    engine.registerFunction("H5T.set_inpad",        &h5t_set_inpad);
    engine.registerFunction("H5T.get_inpad",        &h5t_get_inpad);
    engine.registerFunction("H5T.set_strpad",       &h5t_set_strpad);
    engine.registerFunction("H5T.get_strpad",       &h5t_get_strpad);
    engine.registerFunction("H5T.set_cset",         &h5t_set_cset);
    engine.registerFunction("H5T.get_cset",         &h5t_get_cset);
    engine.registerFunction("H5T.is_variable_str",  &h5t_is_variable_str);
    engine.registerFunction("H5T.set_tag",          &h5t_set_tag);
    engine.registerFunction("H5T.get_tag",          &h5t_get_tag);
    engine.registerFunction("H5T.get_super",        &h5t_get_super);
    engine.registerFunction("H5T.vlen_create",      &h5t_vlen_create);
    engine.registerFunction("H5T.array_create",     &h5t_array_create);
    engine.registerFunction("H5T.get_array_ndims",  &h5t_get_array_ndims);
    engine.registerFunction("H5T.get_array_dims",   &h5t_get_array_dims);
    engine.registerFunction("H5T.insert",           &h5t_insert);
    engine.registerFunction("H5T.pack",             &h5t_pack);
    engine.registerFunction("H5T.get_nmembers",     &h5t_get_nmembers);
    engine.registerFunction("H5T.get_member_name",  &h5t_get_member_name);
    engine.registerFunction("H5T.get_member_index", &h5t_get_member_index);
    engine.registerFunction("H5T.get_member_offset",&h5t_get_member_offset);
    engine.registerFunction("H5T.get_member_class", &h5t_get_member_class);
    engine.registerFunction("H5T.get_member_type",  &h5t_get_member_type);
    engine.registerFunction("H5T.enum_create",      &h5t_enum_create);
    engine.registerFunction("H5T.enum_insert",      &h5t_enum_insert);
    engine.registerFunction("H5T.enum_nameof",      &h5t_enum_nameof);
    engine.registerFunction("H5T.enum_valueof",     &h5t_enum_valueof);
    engine.registerFunction("H5T.get_member_value", &h5t_get_member_value);
}

} // namespace numkit::builtin::hdf5_low
