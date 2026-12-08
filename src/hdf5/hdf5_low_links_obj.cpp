// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_links_obj.cpp
//
// Low-level MATLAB HDF5 `H5L` (14/14) & `H5O` (20/20) packages + deep object copy engine.

#include "hdf5/hdf5_low_handles.hpp"

namespace numkit::builtin::hdf5_low {

namespace {

// ============================================================================
// Deep Object & Attribute Copy Engine (`H5O.copy` & cross-file `H5L.copy`)
// ============================================================================

template <class SrcOwner, class DstOwner>
void copyObjectAttributes(const SrcOwner &src, DstOwner &dst, keel::Allocator *mr, keel::StringRef fnName)
{
    auto names = src.list_attributes(keel::hdf5::IndexField::CreationOrder, keel::hdf5::IterOrder::Increasing, mr);
    if (!names.is_ok()) return;
    for (keel::usize i = 0; i < names->size(); ++i) {
        auto sa = src.open_attribute((*names)[i].as_ref(), mr);
        if (!sa.is_ok()) continue;
        auto da = dst.create_attribute((*names)[i].as_ref(), sa->datatype(), sa->dataspace(), {}, mr);
        if (!da.is_ok()) throwFromKeelError(fnName, da.error());

        if (sa->datatype().is_vlen_string()) {
            if (auto strs = sa->read_strings(mr); strs.is_ok()) {
                keel::Array<keel::StringRef> refs(mr);
                refs.reserve(strs->size());
                for (keel::usize k = 0; k < strs->size(); ++k) refs.push_back((*strs)[k].as_ref());
                (void)da->write_strings(refs.as_ref());
            }
        } else if (sa->datatype().kind == keel::hdf5::TypeClass::VarLen) {
            if (auto seqs = sa->read_vlen_sequences(mr); seqs.is_ok()) {
                keel::Array<keel::ByteRef> refs(mr);
                refs.reserve(seqs->size());
                for (keel::usize k = 0; k < seqs->size(); ++k) refs.push_back((*seqs)[k].as_ref());
                (void)da->write_vlen_sequences(refs.as_ref());
            }
        } else {
            if (auto raw = sa->read_raw(mr); raw.is_ok()) {
                (void)da->write_raw(raw->as_ref());
            }
        }
    }
}

void copyCommentIfAny(keel::hdf5::File &srcFile, keel::hdf5::Addr srcAddr, keel::hdf5::File &dstFile,
                      keel::hdf5::Addr dstAddr, keel::Allocator *mr)
{
    if (auto c = srcFile.get_object_comment(srcAddr, mr); c.is_ok() && !c->empty()) {
        (void)dstFile.set_object_comment(dstAddr, c->as_ref());
    }
}

struct CopiedAddrEntry {
    keel::hdf5::Addr srcAddr = keel::hdf5::kUndefAddr;
    keel::hdf5::Group dstParent;
    keel::String dstName;

    explicit CopiedAddrEntry(keel::Allocator *alloc = nullptr) noexcept : dstName(alloc) {}
};

void copyObjectAtAddr(keel::hdf5::File &srcFile, keel::hdf5::Addr srcAddr, keel::hdf5::File &dstFile,
                      keel::hdf5::Group &dstParent, keel::StringRef dstName, const keel::hdf5::LinkCreateProps &lcpl,
                      keel::u32 copyFlags, keel::Array<CopiedAddrEntry> &copied, keel::Allocator *mr,
                      keel::StringRef fnName)
{
    for (keel::usize i = 0; i < copied.size(); ++i) {
        if (copied[i].srcAddr == srcAddr) {
            auto err = dstParent.create_hard_link(dstName, copied[i].dstParent, copied[i].dstName.as_ref(), lcpl);
            if (err.is_err()) throwFromKeelError(fnName, err);
            return;
        }
    }

    auto oi = srcFile.deref_info(keel::hdf5::ObjectRef{srcAddr});
    if (!oi.is_ok()) throwFromKeelError(fnName, oi.error());

    const bool copyAttrs = ((copyFlags & 0x0010u) == 0u);   // H5O_COPY_WITHOUT_ATTR_FLAG
    const bool shallow = ((copyFlags & 0x0001u) != 0u);     // H5O_COPY_SHALLOW_HIERARCHY_FLAG
    const bool expandSoft = ((copyFlags & 0x0002u) != 0u);  // H5O_COPY_EXPAND_SOFT_LINK_FLAG

    if (oi->type == keel::hdf5::ObjectType::Dataset) {
        auto srcDs = srcFile.deref_dataset(keel::hdf5::ObjectRef{srcAddr});
        if (!srcDs.is_ok()) throwFromKeelError(fnName, srcDs.error());
        auto dt = srcDs->datatype(mr);
        auto sp = srcDs->dataspace(mr);
        auto di = srcDs->info(mr);
        if (!dt.is_ok() || !sp.is_ok() || !di.is_ok()) throwH5Error(fnName, "failed to inspect source dataset");

        keel::hdf5::DatasetCreateProps dcpl(mr);
        dcpl.layout = di->layout;
        dcpl.chunk_dims = di->chunk_dims.clone(mr);
        dcpl.filters = di->filters.clone(mr);
        if (di->has_string_fill_value) {
            dcpl.set_fill_value_string(di->string_fill_value.as_ref());
        } else {
            dcpl.fill_value = di->fill_value.clone(mr);
            dcpl.has_explicit_fill_value = di->has_fill_value;
        }
        dcpl.fill_time = di->fill_time;
        dcpl.alloc_time = di->alloc_time;
        for (keel::usize i = 0; i < di->external_segments.size(); ++i) {
            dcpl.external_segments.push_back(di->external_segments[i].clone(mr));
        }
        for (keel::usize i = 0; i < di->virtual_mappings.size(); ++i) {
            dcpl.virtual_mappings.push_back(di->virtual_mappings[i].clone(mr));
        }

        auto dstDs = dstParent.create_dataset(dstName, *dt, *sp, lcpl, dcpl);
        if (!dstDs.is_ok()) throwFromKeelError(fnName, dstDs.error(), dstName);

        CopiedAddrEntry ce(mr);
        ce.srcAddr = srcAddr;
        ce.dstParent = dstFile.deref_group(keel::hdf5::ObjectRef{dstParent.addr()}).value();
        ce.dstName = keel::String::from(dstName, mr);
        copied.push_back(keel::move(ce));

        if (dt->is_vlen_string()) {
            if (auto strs = srcDs->read_all_strings(mr); strs.is_ok()) {
                keel::Array<keel::StringRef> refs(mr);
                refs.reserve(strs->size());
                for (keel::usize k = 0; k < strs->size(); ++k) refs.push_back((*strs)[k].as_ref());
                auto werr = dstDs->write_strings(*sp, refs.as_ref());
                if (werr.is_err()) throwFromKeelError(fnName, werr);
            }
        } else if (dt->kind == keel::hdf5::TypeClass::VarLen) {
            if (auto seqs = srcDs->read_vlen_sequences(*sp, mr); seqs.is_ok()) {
                keel::Array<keel::ByteRef> refs(mr);
                refs.reserve(seqs->size());
                for (keel::usize k = 0; k < seqs->size(); ++k) refs.push_back((*seqs)[k].as_ref());
                auto werr = dstDs->write_vlen_sequences(*sp, refs.as_ref());
                if (werr.is_err()) throwFromKeelError(fnName, werr);
            }
        } else if (di->layout != keel::hdf5::LayoutClass::Virtual &&
                   (di->allocated_bytes > 0u || di->layout == keel::hdf5::LayoutClass::Compact)) {
            if (auto raw = srcDs->read_all_raw(mr); raw.is_ok() && !raw->empty()) {
                auto werr = dstDs->write_all_raw(raw->as_ref());
                if (werr.is_err()) throwFromKeelError(fnName, werr);
            }
        }

        if (copyAttrs) copyObjectAttributes(*srcDs, *dstDs, mr, fnName);
        copyCommentIfAny(srcFile, srcAddr, dstFile, dstDs->addr(), mr);
        return;
    }

    if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto srcDtObj = srcFile.deref_datatype(keel::hdf5::ObjectRef{srcAddr});
        if (!srcDtObj.is_ok()) throwFromKeelError(fnName, srcDtObj.error());
        auto dt = srcDtObj->datatype(mr);
        if (!dt.is_ok()) throwFromKeelError(fnName, dt.error());
        auto dstDtObj = dstParent.commit_datatype(dstName, *dt, lcpl);
        if (!dstDtObj.is_ok()) throwFromKeelError(fnName, dstDtObj.error(), dstName);

        CopiedAddrEntry ce(mr);
        ce.srcAddr = srcAddr;
        ce.dstParent = dstFile.deref_group(keel::hdf5::ObjectRef{dstParent.addr()}).value();
        ce.dstName = keel::String::from(dstName, mr);
        copied.push_back(keel::move(ce));

        if (copyAttrs) copyObjectAttributes(*srcDtObj, *dstDtObj, mr, fnName);
        copyCommentIfAny(srcFile, srcAddr, dstFile, dstDtObj->addr(), mr);
        return;
    }

    if (oi->type == keel::hdf5::ObjectType::Group) {
        auto srcGrp = srcFile.deref_group(keel::hdf5::ObjectRef{srcAddr});
        if (!srcGrp.is_ok()) throwFromKeelError(fnName, srcGrp.error());
        auto dstGrp = dstParent.create_group(dstName, lcpl);
        if (!dstGrp.is_ok()) throwFromKeelError(fnName, dstGrp.error(), dstName);

        CopiedAddrEntry ce(mr);
        ce.srcAddr = srcAddr;
        ce.dstParent = dstFile.deref_group(keel::hdf5::ObjectRef{dstParent.addr()}).value();
        ce.dstName = keel::String::from(dstName, mr);
        copied.push_back(keel::move(ce));

        if (copyAttrs) copyObjectAttributes(*srcGrp, *dstGrp, mr, fnName);
        copyCommentIfAny(srcFile, srcAddr, dstFile, dstGrp->addr(), mr);

        if (!shallow) {
            auto links = srcGrp->list_links(keel::hdf5::IndexField::CreationOrder, keel::hdf5::IterOrder::Increasing, mr);
            if (links.is_ok()) {
                const keel::hdf5::LinkCreateProps childLcpl{};
                for (keel::usize i = 0; i < links->size(); ++i) {
                    const auto &li = (*links)[i];
                    if (li.type == keel::hdf5::LinkType::Soft) {
                        if (expandSoft) {
                            if (auto coi = srcGrp->child_object_info(li.name.as_ref()); coi.is_ok()) {
                                copyObjectAtAddr(srcFile, coi->addr, dstFile, *dstGrp, li.name.as_ref(), childLcpl,
                                                 copyFlags, copied, mr, fnName);
                                continue;
                            }
                        }
                        (void)dstGrp->create_soft_link(li.name.as_ref(), li.soft_target.as_ref(), childLcpl);
                    } else if (li.type == keel::hdf5::LinkType::External) {
                        (void)dstGrp->create_external_link(li.name.as_ref(), li.ext_file.as_ref(),
                                                           li.ext_object_path.as_ref(), childLcpl);
                    } else if (li.type == keel::hdf5::LinkType::Hard) {
                        copyObjectAtAddr(srcFile, li.target_addr, dstFile, *dstGrp, li.name.as_ref(), childLcpl,
                                         copyFlags, copied, mr, fnName);
                    }
                }
            }
        }
        return;
    }

    throwH5Error(fnName, "unsupported source HDF5 object type for copy");
}

bool containsAddr(keel::ArrayRef<const keel::hdf5::Addr> list, keel::hdf5::Addr a) noexcept
{
    for (keel::usize i = 0; i < list.size(); ++i) {
        if (list[i] == a) return true;
    }
    return false;
}

// ============================================================================
// H5L — Link Operations (14/14)
// ============================================================================

void h5l_exists(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5L.exists");
    auto *mr = ctx.engine->allocator();
    const keel::String nm = requireScalarText(args[1], "H5L.exists", "name");
    auto tgt = resolveGroupAndRelPath(args[0], nm.as_ref(), "H5L.exists", /*followLeafMount=*/false, mr);
    outs[0] = Value::scalar(tgt.baseGroup.exists(tgt.relPath.as_ref()) ? 1.0 : 0.0, mr);
}

void h5l_create_hard(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 6, "H5L.create_hard");
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5L.create_hard");
    const keel::String srcName = requireScalarText(args[1], "H5L.create_hard", "cur_name");

    keel::hdf5::Group dstGrp;
    if (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5L.create_hard") == 0) {
        dstGrp = srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value();
    } else {
        dstGrp = resolveGroupLocation(args[2], "H5L.create_hard").second;
    }
    const keel::String dstName = requireScalarText(args[3], "H5L.create_hard", "new_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.create_hard")) lcpl = lp->lcpl;
    }
    auto err = dstGrp.create_hard_link(dstName.as_ref(), srcGrp, srcName.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.create_hard", err);
}

void h5l_create_soft(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 5, "H5L.create_soft");
    const keel::String targetPath = requireScalarText(args[0], "H5L.create_soft", "target_path");
    auto [fbox, dstGrp] = resolveGroupLocation(args[1], "H5L.create_soft");
    (void)fbox;
    const keel::String linkName = requireScalarText(args[2], "H5L.create_soft", "link_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 4u) {
        if (const auto *lp = resolveOptionalPlist(args[3], PListKind::LinkCreate, "H5L.create_soft")) lcpl = lp->lcpl;
    }
    auto err = dstGrp.create_soft_link(linkName.as_ref(), targetPath.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.create_soft", err);
}

void h5l_create_external(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 6, "H5L.create_external");
    const keel::String extFile = requireScalarText(args[0], "H5L.create_external", "file_name");
    const keel::String extObj = requireScalarText(args[1], "H5L.create_external", "obj_name");
    auto [fbox, dstGrp] = resolveGroupLocation(args[2], "H5L.create_external");
    (void)fbox;
    const keel::String linkName = requireScalarText(args[3], "H5L.create_external", "link_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.create_external")) lcpl = lp->lcpl;
    }
    auto err = dstGrp.create_external_link(linkName.as_ref(), extFile.as_ref(), extObj.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.create_external", err);
}

void h5l_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 6, "H5L.copy");
    auto *mr = ctx.engine->allocator();
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5L.copy");
    const keel::String srcName = requireScalarText(args[1], "H5L.copy", "src_name");

    keel::Arc<SharedFileBox> dstBox;
    keel::hdf5::Group dstGrp;
    if (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5L.copy") == 0) {
        dstBox = srcBox;
        dstGrp = srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value();
    } else {
        auto [b, g] = resolveGroupLocation(args[2], "H5L.copy");
        dstBox = keel::move(b);
        dstGrp = keel::move(g);
    }
    const keel::String dstName = requireScalarText(args[3], "H5L.copy", "dest_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.copy")) lcpl = lp->lcpl;
    }

    auto li = srcGrp.link_info(srcName.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5L.copy", li.error(), srcName.as_ref());

    if (li->type == keel::hdf5::LinkType::Soft) {
        auto err = dstGrp.create_soft_link(dstName.as_ref(), li->soft_target.as_ref(), lcpl);
        if (err.is_err()) throwFromKeelError("H5L.copy", err);
    } else if (li->type == keel::hdf5::LinkType::External) {
        auto err = dstGrp.create_external_link(dstName.as_ref(), li->ext_file.as_ref(), li->ext_object_path.as_ref(), lcpl);
        if (err.is_err()) throwFromKeelError("H5L.copy", err);
    } else {
        if (srcBox.get() == dstBox.get()) {
            auto err = dstGrp.create_hard_link(dstName.as_ref(), srcGrp, srcName.as_ref(), lcpl);
            if (err.is_err()) throwFromKeelError("H5L.copy", err);
        } else {
            keel::Array<CopiedAddrEntry> copied(mr);
            copyObjectAtAddr(srcBox->file, li->target_addr, dstBox->file, dstGrp, dstName.as_ref(), lcpl, 0u, copied,
                             mr, "H5L.copy");
        }
    }
}

void h5l_move(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 6, "H5L.move");
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5L.move");
    const keel::String srcName = requireScalarText(args[1], "H5L.move", "src_name");
    keel::hdf5::Group dstGrp = (tryGetH5Id(args[2]) == nullptr && resolveConstOrInt(args[2], "H5L.move") == 0)
                                   ? srcBox->file.deref_group(keel::hdf5::ObjectRef{srcGrp.addr()}).value()
                                   : resolveGroupLocation(args[2], "H5L.move").second;
    const keel::String dstName = requireScalarText(args[3], "H5L.move", "dest_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 5u) {
        if (const auto *lp = resolveOptionalPlist(args[4], PListKind::LinkCreate, "H5L.move")) lcpl = lp->lcpl;
    }
    auto err = srcGrp.move_link(srcName.as_ref(), dstGrp, dstName.as_ref(), lcpl);
    if (err.is_err()) throwFromKeelError("H5L.move", err);
}

void h5l_delete(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5L.delete");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5L.delete");
    (void)fbox;
    const keel::String nm = requireScalarText(args[1], "H5L.delete", "name");
    auto err = grp.delete_link(nm.as_ref());
    if (err.is_err()) throwFromKeelError("H5L.delete", err);
}

void h5l_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5L.get_info");
    auto *mr = ctx.engine->allocator();
    const keel::String nm = requireScalarText(args[1], "H5L.get_info", "name");
    auto tgt = resolveGroupAndRelPath(args[0], nm.as_ref(), "H5L.get_info", /*followLeafMount=*/false, mr);
    auto li = tgt.baseGroup.link_info(tgt.relPath.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5L.get_info", li.error());

    Value st = Value::structure(mr);
    st.setField(0, "type", Value::scalar(keel::as<keel::f64>(keel::to_underlying(li->type)), mr));
    st.setField(0, "corder_valid", Value::logicalScalar(li->creation_order_valid, mr));
    st.setField(0, "corder", Value::scalar(keel::as<keel::f64>(li->creation_order), mr));
    st.setField(0, "cset", Value::scalar((li->name_encoding == keel::hdf5::CharEncoding::Utf8) ? 1.0 : 0.0, mr));
    st.setField(0, "address",
                (li->type == keel::hdf5::LinkType::Hard) ? Value::scalar(keel::as<keel::f64>(li->target_addr), mr)
                                                         : Value::Empty);
    outs[0] = keel::move(st);
}

void h5l_get_val(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 2u, "H5L.get_val");
    argcheck::checkNargin(args.size(), 2, 3, "H5L.get_val");
    auto *mr = ctx.engine->allocator();
    const keel::String nm = requireScalarText(args[1], "H5L.get_val", "name");
    auto tgt = resolveGroupAndRelPath(args[0], nm.as_ref(), "H5L.get_val", /*followLeafMount=*/false, mr);
    auto li = tgt.baseGroup.link_info(tgt.relPath.as_ref(), mr);
    if (!li.is_ok()) throwFromKeelError("H5L.get_val", li.error());

    if (li->type == keel::hdf5::LinkType::Soft) {
        Value c = Value::cell(1u, 1u, mr);
        c.cellAt(0) = Value::fromString(li->soft_target.as_ref(), mr);
        outs[0] = keel::move(c);
    } else if (li->type == keel::hdf5::LinkType::External) {
        Value c = Value::cell(1u, 2u, mr);
        c.cellAt(0) = Value::fromString(li->ext_file.as_ref(), mr);
        c.cellAt(1) = Value::fromString(li->ext_object_path.as_ref(), mr);
        outs[0] = keel::move(c);
    } else {
        throwH5Error("H5L.get_val", "link is neither soft nor external");
    }
}

void h5l_get_name_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    stripTrailingTextEncoding(args, 5u, "H5L.get_name_by_idx");
    argcheck::checkNargin(args.size(), 5, 6, "H5L.get_name_by_idx");
    auto *mr = ctx.engine->allocator();
    const keel::String grpName = requireScalarText(args[1], "H5L.get_name_by_idx", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5L.get_name_by_idx"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5L.get_name_by_idx"));
    const keel::usize n = keel::as<keel::usize>(args[4].toScalar());
    auto tgt = resolveGroupAndRelPath(args[0], grpName.as_ref(), "H5L.get_name_by_idx", /*followLeafMount=*/true, mr);

    keel::hdf5::Group sub(keel::move(tgt.baseGroup));
    if (!tgt.relPath.empty() && tgt.relPath != "." && tgt.relPath != "/") {
        auto gRes = sub.open_group(tgt.relPath.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5L.get_name_by_idx", gRes.error(), grpName.as_ref());
        sub = keel::move(*gRes);
    } else if (tgt.relPath == "/") {
        sub = tgt.fileBox->file.root();
    }
    auto links = sub.list_links(idxField, order, mr);
    if (!links.is_ok() || n >= links->size()) throwH5Error("H5L.get_name_by_idx", "link index out of range");
    outs[0] = Value::fromString((*links)[n].name.as_ref(), mr);
}

void runLinkIterate(keel::Arc<SharedFileBox> fbox, keel::hdf5::Group grp, keel::hdf5::IndexField idxField,
                    keel::hdf5::IterOrder order, keel::usize startIdx, const Value &cbHandle, Value opData,
                    keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    auto links = grp.list_links(idxField, order, mr);
    if (!links.is_ok()) throwFromKeelError(fnName, links.error());

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = keel::move(fbox);
    gWrap->group = keel::move(grp);
    Value grpIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::f64 status = 0.0;
    keel::usize idxOut = startIdx;
    for (keel::usize i = startIdx; i < links->size(); ++i) {
        idxOut = i + 1u;
        Value cbArgs[3] = {grpIdVal, Value::fromString((*links)[i].name.as_ref(), mr), opData};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 3u), 2u, ctx.env);
        if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        if (cbOuts.size() >= 2u) opData = cbOuts[1];
        if (status < 0.0) throwH5Error(fnName, "callback returned negative status");
        if (status > 0.0) break;
    }
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxOut), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = keel::move(opData);
}

void h5l_iterate(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 6, "H5L.iterate");
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5L.iterate");
    const auto idxField = toIndexField(resolveConstOrInt(args[1], "H5L.iterate"));
    const auto order = toIterOrder(resolveConstOrInt(args[2], "H5L.iterate"));
    const keel::usize startIdx = (args.size() >= 5u && !args[3].isEmpty()) ? keel::as<keel::usize>(args[3].toScalar()) : 0u;
    const Value &cbHandle = (args.size() >= 5u) ? args[4] : args[3];
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;

    runLinkIterate(keel::move(fbox), keel::move(grp), idxField, order, startIdx, cbHandle, keel::move(opData), nargout,
                   outs, ctx, "H5L.iterate");
}

void h5l_iterate_by_name(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                         CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 6, 8, "H5L.iterate_by_name");
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5L.iterate_by_name");
    const keel::String grpName = requireScalarText(args[1], "H5L.iterate_by_name", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5L.iterate_by_name"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5L.iterate_by_name"));
    const keel::usize startIdx = args[4].isEmpty() ? 0u : keel::as<keel::usize>(args[4].toScalar());
    const Value &cbHandle = args[5];
    Value opData = (args.size() >= 7u) ? args[6] : Value::Empty;

    keel::hdf5::Group sub(keel::move(baseGrp));
    if (!grpName.empty() && grpName != ".") {
        auto gRes = sub.open_group(grpName.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5L.iterate_by_name", gRes.error(), grpName.as_ref());
        sub = keel::move(*gRes);
    }
    runLinkIterate(keel::move(fbox), keel::move(sub), idxField, order, startIdx, cbHandle, keel::move(opData), nargout,
                   outs, ctx, "H5L.iterate_by_name");
}

keel::f64 visitLinksDfs(keel::hdf5::File &file, const keel::hdf5::Group &curGrp, keel::StringRef prefix,
                        keel::hdf5::IndexField idxField, keel::hdf5::IterOrder order, const Value &rootGrpIdVal,
                        const Value &cbHandle, Value &opData, keel::Array<keel::hdf5::Addr> &visitedGroups,
                        CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    visitedGroups.push_back(curGrp.addr());

    auto links = curGrp.list_links(idxField, order, mr);
    if (!links.is_ok()) return 0.0;

    for (keel::usize i = 0; i < links->size(); ++i) {
        const auto &li = (*links)[i];
        keel::String relPath(mr);
        if (!prefix.empty()) {
            relPath.append(prefix);
            relPath.push_back('/');
        }
        relPath.append(li.name.as_ref());

        Value cbArgs[3] = {rootGrpIdVal, Value::fromString(relPath.as_ref(), mr), opData};
        auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 3u), 2u, ctx.env);
        keel::f64 status = (!cbOuts.empty()) ? cbOuts[0].toScalar() : 0.0;
        if (cbOuts.size() >= 2u) opData = cbOuts[1];
        if (status < 0.0) throwH5Error(fnName, "callback returned negative status");
        if (status > 0.0) return status;

        if (li.type == keel::hdf5::LinkType::Hard && !containsAddr(visitedGroups.as_ref(), li.target_addr)) {
            if (auto oi = file.deref_info(keel::hdf5::ObjectRef{li.target_addr});
                oi.is_ok() && oi->type == keel::hdf5::ObjectType::Group) {
                if (auto subGrp = file.deref_group(keel::hdf5::ObjectRef{li.target_addr}); subGrp.is_ok()) {
                    status = visitLinksDfs(file, *subGrp, relPath.as_ref(), idxField, order, rootGrpIdVal, cbHandle,
                                           opData, visitedGroups, ctx, fnName);
                    if (status != 0.0) return status;
                }
            }
        }
    }
    return 0.0;
}

void h5l_visit(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 5, "H5L.visit");
    auto *mr = ctx.engine->allocator();
    auto [fbox, grp] = resolveGroupLocation(args[0], "H5L.visit");
    const auto idxField = toIndexField(resolveConstOrInt(args[1], "H5L.visit"));
    const auto order = toIterOrder(resolveConstOrInt(args[2], "H5L.visit"));
    const Value &cbHandle = args[3];
    Value opData = (args.size() >= 5u) ? args[4] : Value::Empty;

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = fbox;
    gWrap->group = fbox->file.deref_group(keel::hdf5::ObjectRef{grp.addr()}).value();
    Value rootIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::Array<keel::hdf5::Addr> visited(mr);
    const keel::f64 status =
        visitLinksDfs(fbox->file, grp, "", idxField, order, rootIdVal, cbHandle, opData, visited, ctx, "H5L.visit");
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = keel::move(opData);
}

void h5l_visit_by_name(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, 7, "H5L.visit_by_name");
    auto *mr = ctx.engine->allocator();
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5L.visit_by_name");
    const keel::String grpName = requireScalarText(args[1], "H5L.visit_by_name", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5L.visit_by_name"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5L.visit_by_name"));
    const Value &cbHandle = args[4];
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;

    keel::hdf5::Group targetGrp(keel::move(baseGrp));
    if (!grpName.empty() && grpName != ".") {
        auto gRes = targetGrp.open_group(grpName.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5L.visit_by_name", gRes.error(), grpName.as_ref());
        targetGrp = keel::move(*gRes);
    }

    auto gWrap = keel::make_arc_in<H5IdPayload>(mr, mr);
    gWrap->kind = H5IdKind::Group;
    gWrap->fileBox = fbox;
    gWrap->group = fbox->file.deref_group(keel::hdf5::ObjectRef{targetGrp.addr()}).value();
    Value rootIdVal = wrapH5Payload(keel::move(gWrap), mr);

    keel::Array<keel::hdf5::Addr> visited(mr);
    const keel::f64 status = visitLinksDfs(fbox->file, targetGrp, "", idxField, order, rootIdVal, cbHandle, opData,
                                           visited, ctx, "H5L.visit_by_name");
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = keel::move(opData);
}

// ============================================================================
// H5O — Object Operations (20/20)
// ============================================================================

void h5o_open(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5O.open");
    auto *mr = ctx.engine->allocator();
    const keel::String name = requireScalarText(args[1], "H5O.open", "name");
    auto tgt = resolveGroupAndRelPath(args[0], name.as_ref(), "H5O.open", /*followLeafMount=*/true, mr);

    auto oi = (tgt.relPath.empty() || tgt.relPath == ".") ? tgt.baseGroup.object_info()
                                                          : tgt.baseGroup.child_object_info(tgt.relPath.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5O.open", oi.error(), name.as_ref());
    outs[0] = wrapOpenedObjectAtAddr(keel::move(tgt.fileBox), oi->addr, keel::move(tgt.fullLogicalPath), mr,
                                     "H5O.open");
}

void h5o_open_by_idx(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, 6, "H5O.open_by_idx");
    auto *mr = ctx.engine->allocator();
    keel::String basePath(mr);
    auto [fbox, baseGrp] = resolveGroupLocation(args[0], "H5O.open_by_idx", &basePath);
    const keel::String grpName = requireScalarText(args[1], "H5O.open_by_idx", "group_name");
    const auto idxField = toIndexField(resolveConstOrInt(args[2], "H5O.open_by_idx"));
    const auto order = toIterOrder(resolveConstOrInt(args[3], "H5O.open_by_idx"));
    const keel::usize n = keel::as<keel::usize>(args[4].toScalar());

    keel::hdf5::Group sub(keel::move(baseGrp));
    keel::String grpFullPath = joinH5ObjectPath(basePath.as_ref(), grpName.as_ref(), mr);
    if (!grpName.empty() && grpName != ".") {
        auto gRes = sub.open_group(grpName.as_ref());
        if (!gRes.is_ok()) throwFromKeelError("H5O.open_by_idx", gRes.error(), grpName.as_ref());
        sub = keel::move(*gRes);
    }

    auto links = sub.list_links(idxField, order, mr);
    if (!links.is_ok() || n >= links->size()) throwH5Error("H5O.open_by_idx", "object index out of range");
    const keel::String &linkName = (*links)[n].name;
    auto oi = sub.child_object_info(linkName.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5O.open_by_idx", oi.error(), linkName.as_ref());

    outs[0] = wrapOpenedObjectAtAddr(keel::move(fbox), oi->addr,
                                     joinH5ObjectPath(grpFullPath.as_ref(), linkName.as_ref(), mr), mr,
                                     "H5O.open_by_idx");
}

void h5o_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5O.close");
    requireValidH5Id(args[0], "H5O.close").closeNow();
}

void h5o_link(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 5, "H5O.link");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &obj = requireValidH5Id(args[0], "H5O.link");
    const keel::hdf5::Addr objAddr = extractPayloadObjectAddr(obj, "H5O.link");
    auto [dstBox, dstGrp] = resolveGroupLocation(args[1], "H5O.link");
    if (dstBox.get() != obj.fileBox.get()) {
        throwH5Error("H5O.link", "hard links cannot cross HDF5 files", "crossFileLink");
    }
    const keel::String newName = requireScalarText(args[2], "H5O.link", "new_link_name");

    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 4u) {
        if (const auto *lp = resolveOptionalPlist(args[3], PListKind::LinkCreate, "H5O.link")) lcpl = lp->lcpl;
    }

    keel::String existingPath = obj.objPath.clone(mr);
    if (existingPath.empty()) {
        if (auto nm = obj.fileBox->file.get_object_name(objAddr, mr); nm.is_ok()) {
            existingPath = keel::move(*nm);
        }
    }
    if (existingPath.empty()) throwH5Error("H5O.link", "unable to resolve path for target object");

    auto rootGrp = obj.fileBox->file.root();
    keel::StringRef relFromRoot = existingPath.as_ref();
    if (!relFromRoot.empty() && relFromRoot[0] == '/') relFromRoot = relFromRoot.substr(1u);
    auto err = dstGrp.create_hard_link(newName.as_ref(), rootGrp, relFromRoot.empty() ? "." : relFromRoot, lcpl);
    if (err.is_err()) throwFromKeelError("H5O.link", err);
}

void h5o_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 6, "H5O.copy");
    auto *mr = ctx.engine->allocator();
    auto [srcBox, srcGrp] = resolveGroupLocation(args[0], "H5O.copy");
    const keel::String srcName = requireScalarText(args[1], "H5O.copy", "src_name");
    auto [dstBox, dstGrp] = resolveGroupLocation(args[2], "H5O.copy");
    const keel::String dstName = requireScalarText(args[3], "H5O.copy", "dst_name");

    keel::u32 copyFlags = 0u;
    if (args.size() >= 5u) {
        if (const auto *cp = resolveOptionalPlist(args[4], PListKind::ObjectCopy, "H5O.copy")) {
            copyFlags = cp->copyObjectFlags;
        }
    }
    keel::hdf5::LinkCreateProps lcpl{};
    if (args.size() >= 6u) {
        if (const auto *lp = resolveOptionalPlist(args[5], PListKind::LinkCreate, "H5O.copy")) lcpl = lp->lcpl;
    }

    auto oi = (srcName.empty() || srcName == ".") ? srcGrp.object_info() : srcGrp.child_object_info(srcName.as_ref());
    if (!oi.is_ok()) throwFromKeelError("H5O.copy", oi.error(), srcName.as_ref());

    keel::Array<CopiedAddrEntry> copied(mr);
    copyObjectAtAddr(srcBox->file, oi->addr, dstBox->file, dstGrp, dstName.as_ref(), lcpl, copyFlags, copied, mr,
                     "H5O.copy");
}

void buildH5OInfoValue(H5IdPayload &p, keel::MutArrayRef<Value> outs, CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    keel::Result<keel::hdf5::ObjectInfo> oi = keel::Error{keel::ErrorCode::InvalidArgument, 0};
    if (p.kind == H5IdKind::Group) oi = p.group.object_info();
    else if (p.kind == H5IdKind::Dataset) oi = p.dataset.object_info();
    else if (p.kind == H5IdKind::Datatype && p.isCommittedType) oi = p.committedType.object_info();
    else if (p.kind == H5IdKind::File) oi = p.fileBox->file.root().object_info();
    if (!oi.is_ok()) throwFromKeelError(fnName, oi.error());

    keel::i32 h5oType = -1;
    if (oi->type == keel::hdf5::ObjectType::Group) h5oType = 0;
    else if (oi->type == keel::hdf5::ObjectType::Dataset) h5oType = 1;
    else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) h5oType = 2;

    Value hdrSt = Value::structure(mr);
    hdrSt.setField(0, "version", Value::scalar(keel::as<keel::f64>(oi->ohdr_version), mr));
    hdrSt.setField(0, "nmesgs", Value::scalar(4.0, mr));
    hdrSt.setField(0, "nchunks", Value::scalar(1.0, mr));
    hdrSt.setField(0, "flags", Value::scalar(0.0, mr));

    Value st = Value::structure(mr);
    st.setField(0, "fileno", Value::scalar(0.0, mr));
    st.setField(0, "addr", Value::scalar(keel::as<keel::f64>(oi->addr), mr));
    st.setField(0, "type", Value::scalar(keel::as<keel::f64>(h5oType), mr));
    st.setField(0, "rc", Value::scalar(keel::as<keel::f64>(oi->ref_count), mr));
    st.setField(0, "num_attrs", Value::scalar(keel::as<keel::f64>(oi->num_attrs), mr));
    st.setField(0, "atime", Value::scalar(keel::as<keel::f64>(oi->atime), mr));
    st.setField(0, "mtime", Value::scalar(keel::as<keel::f64>(oi->mtime), mr));
    st.setField(0, "ctime", Value::scalar(keel::as<keel::f64>(oi->ctime), mr));
    st.setField(0, "btime", Value::scalar(keel::as<keel::f64>(oi->btime), mr));
    st.setField(0, "hdr", keel::move(hdrSt));
    outs[0] = keel::move(st);
}

void h5o_get_info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "H5O.get_info");
    if (args.size() == 2u) (void)resolveConstOrInt(args[1], "H5O.get_info");
    buildH5OInfoValue(requireValidH5Id(args[0], "H5O.get_info"), outs, ctx, "H5O.get_info");
}

void h5o_get_info2(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "H5O.get_info2");
    if (args.size() == 2u) (void)resolveConstOrInt(args[1], "H5O.get_info2");
    buildH5OInfoValue(requireValidH5Id(args[0], "H5O.get_info2"), outs, ctx, "H5O.get_info2");
}

void h5o_set_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5O.set_comment");
    H5IdPayload &p = requireValidH5Id(args[0], "H5O.set_comment");
    const keel::hdf5::Addr addr = extractPayloadObjectAddr(p, "H5O.set_comment");
    const keel::String comment = args[1].isEmpty() ? keel::String{} : requireScalarText(args[1], "H5O.set_comment", "comment");
    auto err = p.fileBox->file.set_object_comment(addr, comment.as_ref());
    if (err.is_err()) throwFromKeelError("H5O.set_comment", err);
}

void h5o_get_comment(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5O.get_comment");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5O.get_comment");
    const keel::hdf5::Addr addr = extractPayloadObjectAddr(p, "H5O.get_comment");
    auto cRes = p.fileBox->file.get_object_comment(addr, mr);
    if (!cRes.is_ok()) throwFromKeelError("H5O.get_comment", cRes.error());
    outs[0] = Value::fromString(cRes->as_ref(), mr);
}

void h5o_set_comment_by_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 4, "H5O.set_comment_by_name");
    H5IdPayload &loc = requireValidH5Id(args[0], "H5O.set_comment_by_name");
    const keel::String name = requireScalarText(args[1], "H5O.set_comment_by_name", "name");
    const keel::String comment =
        args[2].isEmpty() ? keel::String{} : requireScalarText(args[2], "H5O.set_comment_by_name", "comment");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5O.set_comment_by_name");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5O.set_comment_by_name");
        (void)fbox;
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5O.set_comment_by_name", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto err = loc.fileBox->file.set_object_comment(addr, comment.as_ref());
    if (err.is_err()) throwFromKeelError("H5O.set_comment_by_name", err);
}

void h5o_get_comment_by_name(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 3, "H5O.get_comment_by_name");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &loc = requireValidH5Id(args[0], "H5O.get_comment_by_name");
    const keel::String name = requireScalarText(args[1], "H5O.get_comment_by_name", "name");
    keel::hdf5::Addr addr = keel::hdf5::kUndefAddr;
    if (name.empty() || name == ".") {
        addr = extractPayloadObjectAddr(loc, "H5O.get_comment_by_name");
    } else {
        auto [fbox, grp] = resolveGroupLocation(args[0], "H5O.get_comment_by_name");
        (void)fbox;
        auto oi = grp.child_object_info(name.as_ref());
        if (!oi.is_ok()) throwFromKeelError("H5O.get_comment_by_name", oi.error(), name.as_ref());
        addr = oi->addr;
    }
    auto cRes = loc.fileBox->file.get_object_comment(addr, mr);
    if (!cRes.is_ok()) throwFromKeelError("H5O.get_comment_by_name", cRes.error());
    outs[0] = Value::fromString(cRes->as_ref(), mr);
}

void h5o_flush(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5O.flush");
    H5IdPayload &p = requireValidH5Id(args[0], "H5O.flush");
    if (p.fileBox && p.fileBox->file.is_open()) {
        auto err = p.fileBox->file.flush();
        if (err.is_err()) throwFromKeelError("H5O.flush", err);
    }
}

void h5o_refresh(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5O.refresh");
    (void)requireValidH5Id(args[0], "H5O.refresh");
}

void h5o_disable_mdc_flushes(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5O.disable_mdc_flushes");
    requireValidH5Id(args[0], "H5O.disable_mdc_flushes").mdcFlushesDisabled = true;
}

void h5o_enable_mdc_flushes(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5O.enable_mdc_flushes");
    requireValidH5Id(args[0], "H5O.enable_mdc_flushes").mdcFlushesDisabled = false;
}

void h5o_are_mdc_flushes_disabled(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                  CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5O.are_mdc_flushes_disabled");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5O.are_mdc_flushes_disabled");
    outs[0] = Value::logicalScalar(p.mdcFlushesDisabled, ctx.engine->allocator());
}

keel::f64 visitObjectsDfs(keel::hdf5::File &file, keel::hdf5::Addr objAddr, keel::StringRef relPath,
                          keel::hdf5::IndexField idxField, keel::hdf5::IterOrder order, const Value &rootObjIdVal,
                          const Value &cbHandle, Value &opData, keel::Array<keel::hdf5::Addr> &visitedObjects,
                          CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    if (containsAddr(visitedObjects.as_ref(), objAddr)) return 0.0;
    visitedObjects.push_back(objAddr);

    Value cbArgs[3] = {rootObjIdVal, Value::fromString(relPath, mr), opData};
    auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 3u), 2u, ctx.env);
    keel::f64 status = (!cbOuts.empty()) ? cbOuts[0].toScalar() : 0.0;
    if (cbOuts.size() >= 2u) opData = cbOuts[1];
    if (status < 0.0) throwH5Error(fnName, "callback returned negative status");
    if (status > 0.0) return status;

    auto oi = file.deref_info(keel::hdf5::ObjectRef{objAddr});
    if (!oi.is_ok() || oi->type != keel::hdf5::ObjectType::Group) return 0.0;

    auto grp = file.deref_group(keel::hdf5::ObjectRef{objAddr});
    if (!grp.is_ok()) return 0.0;
    auto links = grp->list_links(idxField, order, mr);
    if (!links.is_ok()) return 0.0;

    for (keel::usize i = 0; i < links->size(); ++i) {
        const auto &li = (*links)[i];
        if (li.type != keel::hdf5::LinkType::Hard) continue;
        keel::String childRel(mr);
        if (relPath != "." && !relPath.empty()) {
            childRel.append(relPath);
            childRel.push_back('/');
        }
        childRel.append(li.name.as_ref());
        status = visitObjectsDfs(file, li.target_addr, childRel.as_ref(), idxField, order, rootObjIdVal, cbHandle,
                                 opData, visitedObjects, ctx, fnName);
        if (status != 0.0) return status;
    }
    return 0.0;
}

void runObjectVisitImpl(const Value &objVal, keel::StringRef optChildName, const Value &idxVal, const Value &ordVal,
                        const Value &cbHandle, Value opData, keel::usize nargout, keel::MutArrayRef<Value> outs,
                        CallContext &ctx, keel::StringRef fnName)
{
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(objVal, fnName);
    if (!p.fileBox || !p.fileBox->file.is_open()) throwH5Error(fnName, "file is closed");

    const auto idxField = toIndexField(resolveConstOrInt(idxVal, fnName));
    const auto order = toIterOrder(resolveConstOrInt(ordVal, fnName));

    keel::hdf5::Addr startAddr = keel::hdf5::kUndefAddr;
    if (optChildName.empty() || optChildName == ".") {
        startAddr = extractPayloadObjectAddr(p, fnName);
    } else {
        auto [fbox, baseGrp] = resolveGroupLocation(objVal, fnName);
        (void)fbox;
        auto oi = baseGrp.child_object_info(optChildName);
        if (!oi.is_ok()) throwFromKeelError(fnName, oi.error(), optChildName);
        startAddr = oi->addr;
    }

    Value startHandleVal = wrapOpenedObjectAtAddr(p.fileBox, startAddr, keel::String::from("", mr), mr, fnName);
    keel::Array<keel::hdf5::Addr> visited(mr);
    const keel::f64 status =
        visitObjectsDfs(p.fileBox->file, startAddr, ".", idxField, order, startHandleVal, cbHandle, opData, visited,
                        ctx, fnName);
    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = keel::move(opData);
}

void h5o_visit(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 5, "H5O.visit");
    Value opData = (args.size() >= 5u) ? args[4] : Value::Empty;
    runObjectVisitImpl(args[0], ".", args[1], args[2], args[3], keel::move(opData), nargout, outs, ctx, "H5O.visit");
}

void h5o_visit2(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 6, "H5O.visit2");
    Value opData = (args.size() >= 5u) ? args[4] : Value::Empty;
    if (args.size() >= 6u) (void)resolveConstOrInt(args[5], "H5O.visit2");
    runObjectVisitImpl(args[0], ".", args[1], args[2], args[3], keel::move(opData), nargout, outs, ctx, "H5O.visit2");
}

void h5o_visit_by_name(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, 7, "H5O.visit_by_name");
    const keel::String nm = requireScalarText(args[1], "H5O.visit_by_name", "obj_name");
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;
    runObjectVisitImpl(args[0], nm.as_ref(), args[2], args[3], args[4], keel::move(opData), nargout, outs, ctx,
                       "H5O.visit_by_name");
}

void h5o_visit_by_name2(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                        CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 5, 8, "H5O.visit_by_name2");
    const keel::String nm = requireScalarText(args[1], "H5O.visit_by_name2", "obj_name");
    Value opData = (args.size() >= 6u) ? args[5] : Value::Empty;
    if (args.size() >= 7u) (void)resolveConstOrInt(args[6], "H5O.visit_by_name2");
    runObjectVisitImpl(args[0], nm.as_ref(), args[2], args[3], args[4], keel::move(opData), nargout, outs, ctx,
                       "H5O.visit_by_name2");
}

} // namespace

void register_hdf5_low_links_obj(Engine &engine)
{
    // H5L (14/14)
    engine.registerFunction("H5L.exists",          &h5l_exists);
    engine.registerFunction("H5L.create_hard",     &h5l_create_hard);
    engine.registerFunction("H5L.create_soft",     &h5l_create_soft);
    engine.registerFunction("H5L.create_external", &h5l_create_external);
    engine.registerFunction("H5L.copy",            &h5l_copy);
    engine.registerFunction("H5L.move",            &h5l_move);
    engine.registerFunction("H5L.delete",          &h5l_delete);
    engine.registerFunction("H5L.get_info",        &h5l_get_info);
    engine.registerFunction("H5L.get_val",         &h5l_get_val);
    engine.registerFunction("H5L.get_name_by_idx", &h5l_get_name_by_idx);
    engine.registerFunction("H5L.iterate",         &h5l_iterate);
    engine.registerFunction("H5L.iterate_by_name", &h5l_iterate_by_name);
    engine.registerFunction("H5L.visit",           &h5l_visit);
    engine.registerFunction("H5L.visit_by_name",   &h5l_visit_by_name);

    // H5O (20/20)
    engine.registerFunction("H5O.open",                     &h5o_open);
    engine.registerFunction("H5O.open_by_idx",              &h5o_open_by_idx);
    engine.registerFunction("H5O.close",                    &h5o_close);
    engine.registerFunction("H5O.link",                     &h5o_link);
    engine.registerFunction("H5O.copy",                     &h5o_copy);
    engine.registerFunction("H5O.get_info",                 &h5o_get_info);
    engine.registerFunction("H5O.get_info2",                &h5o_get_info2);
    engine.registerFunction("H5O.set_comment",              &h5o_set_comment);
    engine.registerFunction("H5O.get_comment",              &h5o_get_comment);
    engine.registerFunction("H5O.set_comment_by_name",      &h5o_set_comment_by_name);
    engine.registerFunction("H5O.get_comment_by_name",      &h5o_get_comment_by_name);
    engine.registerFunction("H5O.flush",                    &h5o_flush);
    engine.registerFunction("H5O.refresh",                  &h5o_refresh);
    engine.registerFunction("H5O.disable_mdc_flushes",      &h5o_disable_mdc_flushes);
    engine.registerFunction("H5O.enable_mdc_flushes",       &h5o_enable_mdc_flushes);
    engine.registerFunction("H5O.are_mdc_flushes_disabled", &h5o_are_mdc_flushes_disabled);
    engine.registerFunction("H5O.visit",                    &h5o_visit);
    engine.registerFunction("H5O.visit2",                   &h5o_visit2);
    engine.registerFunction("H5O.visit_by_name",            &h5o_visit_by_name);
    engine.registerFunction("H5O.visit_by_name2",           &h5o_visit_by_name2);
}

} // namespace numkit::builtin::hdf5_low
