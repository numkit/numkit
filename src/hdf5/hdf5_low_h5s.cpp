// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_h5s.cpp
//
// Low-level MATLAB HDF5 `H5S` Dataspace & Selection package (27/27).

#include "hdf5/hdf5_low_handles.hpp"

#include <keel/arena.h>

namespace numkit::builtin::hdf5_low {

namespace {

void h5s_create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.create");
    auto *mr = ctx.engine->allocator();
    const keel::i64 sc = resolveConstOrInt(args[0], "H5S.create");
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    if (sc == 0) {
        hp->dataspace = keel::hdf5::Dataspace::scalar(mr);
    } else if (sc == 2) {
        hp->dataspace = keel::hdf5::Dataspace::null_space(mr);
    } else if (sc == 1) {
        const keel::u64 z = 0u;
        hp->dataspace = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&z, 1u), {}, mr).value();
    } else {
        throwH5Error("H5S.create", "invalid dataspace class");
    }
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5s_create_simple(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5S.create_simple");
    auto *mr = ctx.engine->allocator();
    const keel::usize rank = keel::as<keel::usize>(args[0].toScalar());
    const auto dims = extractH5DimsVec(args[1], "H5S.create_simple", false, mr);
    if (dims.size() != rank) {
        throwH5Error("H5S.create_simple", "dims vector length must equal rank", "rankMismatch");
    }

    keel::SmallArray<keel::u64, 8> maxDims(mr);
    if (!args[2].isEmpty()) {
        maxDims = extractH5DimsVec(args[2], "H5S.create_simple", true, mr);
        if (maxDims.size() != rank) {
            throwH5Error("H5S.create_simple", "maxdims vector length must equal rank", "rankMismatch");
        }
    }

    auto spRes = keel::hdf5::Dataspace::simple(dims.as_ref(), maxDims.as_ref(), mr);
    if (!spRes.is_ok()) throwFromKeelError("H5S.create_simple", spRes.error());

    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = keel::move(spRes.value());
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5s_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.copy");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &src = requireValidH5Id(args[0], "H5S.copy", H5IdKind::Dataspace);
    auto hp = keel::make_arc_in<H5IdPayload>(mr, mr);
    hp->kind = H5IdKind::Dataspace;
    hp->dataspace = src.dataspace.clone(mr);
    outs[0] = wrapH5Payload(keel::move(hp), mr);
}

void h5s_extent_copy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5S.extent_copy");
    H5IdPayload &dst = requireValidH5Id(args[0], "H5S.extent_copy", H5IdKind::Dataspace);
    const H5IdPayload &src = requireValidH5Id(args[1], "H5S.extent_copy", H5IdKind::Dataspace);
    if (src.dataspace.space_class() == keel::hdf5::SpaceClass::Null) {
        dst.dataspace.set_extent_null();
    } else if (src.dataspace.space_class() == keel::hdf5::SpaceClass::Scalar) {
        dst.dataspace.set_extent_scalar();
    } else {
        auto err = dst.dataspace.set_extent_simple(src.dataspace.dims(), src.dataspace.max_dims());
        if (err.is_err()) throwFromKeelError("H5S.extent_copy", err);
    }
}

void h5s_close(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.close");
    if (tryGetH5Id(args[0]) == nullptr && resolveConstOrInt(args[0], "H5S.close") == kH5S_ALL) return;
    requireValidH5Id(args[0], "H5S.close", H5IdKind::Dataspace).closeNow();
}

void h5s_is_simple(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.is_simple");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.is_simple", H5IdKind::Dataspace);
    const bool ok = (s.dataspace.space_class() != keel::hdf5::SpaceClass::Null);
    outs[0] = Value::scalar(ok ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5s_get_simple_extent_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_simple_extent_type");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_simple_extent_type", H5IdKind::Dataspace);
    outs[0] = Value::scalar(keel::as<keel::f64>(keel::to_underlying(s.dataspace.space_class())),
                            ctx.engine->allocator());
}

void h5s_get_simple_extent_ndims(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_simple_extent_ndims");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_simple_extent_ndims", H5IdKind::Dataspace);
    outs[0] = Value::scalar(keel::as<keel::f64>(s.dataspace.rank()), ctx.engine->allocator());
}

void h5s_get_simple_extent_dims(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                                CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_simple_extent_dims");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_simple_extent_dims", H5IdKind::Dataspace);
    const auto d = s.dataspace.dims();
    const auto md = s.dataspace.max_dims();

    outs[0] = Value::scalar(keel::as<keel::f64>(d.size()), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        if (d.empty()) {
            outs[1] = Value::Empty;
        } else {
            Value dv = Value::matrix(1u, d.size(), ValueType::DOUBLE, mr);
            keel::f64 *p = dv.doubleDataMut();
            for (keel::usize i = 0; i < d.size(); ++i) p[i] = keel::as<keel::f64>(d[i]);
            outs[1] = keel::move(dv);
        }
    }
    if (nargout >= 3u && outs.size() >= 3u) {
        if (md.empty()) {
            outs[2] = Value::Empty;
        } else {
            Value mv = Value::matrix(1u, md.size(), ValueType::DOUBLE, mr);
            keel::f64 *p = mv.doubleDataMut();
            for (keel::usize i = 0; i < md.size(); ++i) {
                p[i] = (md[i] == keel::hdf5::kUnlimitedDim) ? -1.0 : keel::as<keel::f64>(md[i]);
            }
            outs[2] = keel::move(mv);
        }
    }
}

void h5s_get_simple_extent_npoints(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                   CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_simple_extent_npoints");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_simple_extent_npoints", H5IdKind::Dataspace);
    outs[0] = Value::scalar(keel::as<keel::f64>(s.dataspace.extent_numel().value_or(0u)), ctx.engine->allocator());
}

void h5s_set_extent_simple(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5S.set_extent_simple");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &s = requireValidH5Id(args[0], "H5S.set_extent_simple", H5IdKind::Dataspace);
    const keel::usize rank = keel::as<keel::usize>(args[1].toScalar());
    const auto d = extractH5DimsVec(args[2], "H5S.set_extent_simple", false, mr);
    keel::SmallArray<keel::u64, 8> md(mr);
    if (!args[3].isEmpty()) md = extractH5DimsVec(args[3], "H5S.set_extent_simple", true, mr);
    if (d.size() != rank) throwH5Error("H5S.set_extent_simple", "dims length mismatch");
    auto err = s.dataspace.set_extent_simple(d.as_ref(), md.as_ref());
    if (err.is_err()) throwFromKeelError("H5S.set_extent_simple", err);
}

void h5s_set_extent_none(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.set_extent_none");
    requireValidH5Id(args[0], "H5S.set_extent_none", H5IdKind::Dataspace).dataspace.set_extent_null();
}

void h5s_select_all(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.select_all");
    requireValidH5Id(args[0], "H5S.select_all", H5IdKind::Dataspace).dataspace.select_all();
}

void h5s_select_none(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.select_none");
    requireValidH5Id(args[0], "H5S.select_none", H5IdKind::Dataspace).dataspace.select_none();
}

void h5s_select_hyperslab(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 6, 6, "H5S.select_hyperslab");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &s = requireValidH5Id(args[0], "H5S.select_hyperslab", H5IdKind::Dataspace);
    const keel::i64 opCode = resolveConstOrInt(args[1], "H5S.select_hyperslab");
    if (opCode < 0 || opCode > 7) throwH5Error("H5S.select_hyperslab", "invalid selection operator");
    const auto op = keel::from_underlying<keel::hdf5::SelectOp>(keel::as<keel::u8>(opCode));

    const auto start = extractH5DimsVec(args[2], "H5S.select_hyperslab", false, mr);
    keel::SmallArray<keel::u64, 8> stride(mr);
    if (!args[3].isEmpty()) stride = extractH5DimsVec(args[3], "H5S.select_hyperslab", false, mr);
    const auto count = extractH5DimsVec(args[4], "H5S.select_hyperslab", false, mr);
    keel::SmallArray<keel::u64, 8> block(mr);
    if (!args[5].isEmpty()) block = extractH5DimsVec(args[5], "H5S.select_hyperslab", false, mr);

    auto err = s.dataspace.select_hyperslab(op, start.as_ref(), stride.as_ref(), count.as_ref(), block.as_ref());
    if (err.is_err()) throwFromKeelError("H5S.select_hyperslab", err);
}

void h5s_is_regular_hyperslab(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.is_regular_hyperslab");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.is_regular_hyperslab", H5IdKind::Dataspace);
    const auto k = s.dataspace.selection().kind();
    const bool reg = (k == keel::hdf5::SelectionKind::RegularHyperslab);
    outs[0] = Value::scalar(reg ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5s_get_regular_hyperslab(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                               CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_regular_hyperslab");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_regular_hyperslab", H5IdKind::Dataspace);
    if (s.dataspace.selection().kind() != keel::hdf5::SelectionKind::RegularHyperslab) {
        throwH5Error("H5S.get_regular_hyperslab", "dataspace selection is not a regular hyperslab", "notRegular");
    }
    const auto &hs = s.dataspace.selection().regular_hyperslab();
    const keel::usize r = hs.start.size();

    auto makeRow = [&](keel::ArrayRef<const keel::u64> arr) -> Value {
        Value v = Value::matrix(1u, arr.size(), ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < arr.size(); ++i) v.doubleDataMut()[i] = keel::as<keel::f64>(arr[i]);
        return v;
    };
    outs[0] = makeRow(hs.start.as_ref());
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = makeRow(hs.stride.as_ref());
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = makeRow(hs.count.as_ref());
    if (nargout >= 4u && outs.size() >= 4u) {
        if (hs.block.size() == r) {
            outs[3] = makeRow(hs.block.as_ref());
        } else {
            Value b = Value::matrix(1u, r, ValueType::DOUBLE, mr);
            for (keel::usize i = 0; i < r; ++i) b.doubleDataMut()[i] = 1.0;
            outs[3] = keel::move(b);
        }
    }
}

void h5s_get_select_hyper_nblocks(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                  CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_select_hyper_nblocks");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_select_hyper_nblocks", H5IdKind::Dataspace);
    const auto &sel = s.dataspace.selection();
    keel::u64 nblocks = 0u;
    if (sel.kind() == keel::hdf5::SelectionKind::RegularHyperslab) {
        const auto &hs = sel.regular_hyperslab();
        nblocks = hs.count.empty() ? 0u : 1u;
        for (keel::usize d = 0; d < hs.count.size(); ++d) nblocks *= hs.count[d];
    } else if (sel.kind() == keel::hdf5::SelectionKind::IrregularHyperslab) {
        nblocks = keel::as<keel::u64>(sel.irregular_boxes().size());
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(nblocks), ctx.engine->allocator());
}

void h5s_get_select_hyper_blocklist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                    CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5S.get_select_hyper_blocklist");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_select_hyper_blocklist", H5IdKind::Dataspace);
    const keel::u64 startBlk = keel::as<keel::u64>(args[1].toScalar());
    const keel::u64 reqBlks = keel::as<keel::u64>(args[2].toScalar());
    const keel::usize rank = s.dataspace.rank();
    const auto &sel = s.dataspace.selection();

    if (sel.kind() == keel::hdf5::SelectionKind::IrregularHyperslab) {
        const auto boxes = sel.irregular_boxes();
        if (startBlk + reqBlks > boxes.size()) throwH5Error("H5S.get_select_hyper_blocklist", "block range out of bounds");
        Value mat = Value::matrix(rank, keel::as<keel::usize>(2u * reqBlks), ValueType::DOUBLE, mr);
        keel::f64 *dst = mat.doubleDataMut();
        for (keel::usize b = 0; b < keel::as<keel::usize>(reqBlks); ++b) {
            const auto &bx = boxes[keel::as<keel::usize>(startBlk) + b];
            for (keel::usize d = 0; d < rank; ++d) {
                dst[(2u * b) * rank + d] = keel::as<keel::f64>(bx.lo[d]);
                dst[(2u * b + 1u) * rank + d] = keel::as<keel::f64>(bx.hi[d] - 1u);
            }
        }
        outs[0] = keel::move(mat);
        return;
    }

    if (sel.kind() == keel::hdf5::SelectionKind::RegularHyperslab) {
        const auto &hs = sel.regular_hyperslab();
        keel::u64 total = hs.count.empty() ? 0u : 1u;
        for (keel::usize d = 0; d < rank; ++d) total *= hs.count[d];
        if (startBlk + reqBlks > total) throwH5Error("H5S.get_select_hyper_blocklist", "block range out of bounds");

        Value mat = Value::matrix(rank, keel::as<keel::usize>(2u * reqBlks), ValueType::DOUBLE, mr);
        keel::f64 *dst = mat.doubleDataMut();
        for (keel::u64 b = 0; b < reqBlks; ++b) {
            keel::u64 rem = startBlk + b;
            for (keel::usize rev = rank; rev > 0u; --rev) {
                const keel::usize d = rev - 1u;
                const keel::u64 cIdx = rem % hs.count[d];
                rem /= hs.count[d];
                const keel::u64 strideD = (d < hs.stride.size()) ? hs.stride[d] : 1u;
                const keel::u64 blockD = (d < hs.block.size()) ? hs.block[d] : 1u;
                const keel::u64 lo = hs.start[d] + cIdx * strideD;
                const keel::u64 hiIncl = lo + blockD - 1u;
                dst[keel::as<keel::usize>(2u * b) * rank + d] = keel::as<keel::f64>(lo);
                dst[keel::as<keel::usize>(2u * b + 1u) * rank + d] = keel::as<keel::f64>(hiIncl);
            }
        }
        outs[0] = keel::move(mat);
        return;
    }

    throwH5Error("H5S.get_select_hyper_blocklist", "current selection is not a hyperslab");
}

void h5s_select_elements(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5S.select_elements");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &s = requireValidH5Id(args[0], "H5S.select_elements", H5IdKind::Dataspace);
    const keel::i64 opCode = resolveConstOrInt(args[1], "H5S.select_elements");
    const auto op = keel::from_underlying<keel::hdf5::SelectOp>(keel::as<keel::u8>(opCode));

    const Value &cm = args[2];
    if (!cm.isNumeric()) throwH5Error("H5S.select_elements", "coords must be numeric");
    keel::Array<keel::u64> flat(mr);
    flat.resize(cm.numel());
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto cmD = cm.viewDouble(scratch);
    for (keel::usize i = 0; i < cm.numel(); ++i) {
        flat[i] = keel::as<keel::u64>(cmD[i]);
    }
    auto err = s.dataspace.select_elements(op, flat.as_ref());
    if (err.is_err()) throwFromKeelError("H5S.select_elements", err);
}

void h5s_get_select_elem_npoints(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_select_elem_npoints");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_select_elem_npoints", H5IdKind::Dataspace);
    const keel::usize r = s.dataspace.rank();
    keel::usize np = 0u;
    if (s.dataspace.selection().kind() == keel::hdf5::SelectionKind::Points && r > 0u) {
        np = s.dataspace.selection().point_coords_flat().size() / r;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(np), ctx.engine->allocator());
}

void h5s_get_select_elem_pointlist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                   CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5S.get_select_elem_pointlist");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_select_elem_pointlist", H5IdKind::Dataspace);
    if (s.dataspace.selection().kind() != keel::hdf5::SelectionKind::Points) {
        throwH5Error("H5S.get_select_elem_pointlist", "current selection is not an element point selection");
    }
    const keel::usize rank = s.dataspace.rank();
    const auto pts = s.dataspace.selection().point_coords_flat();
    const keel::usize totalPts = (rank > 0u) ? (pts.size() / rank) : 0u;
    const keel::usize startPt = keel::as<keel::usize>(args[1].toScalar());
    const keel::usize numPts = keel::as<keel::usize>(args[2].toScalar());
    if (startPt + numPts > totalPts) throwH5Error("H5S.get_select_elem_pointlist", "point range out of bounds");

    Value mat = Value::matrix(rank, numPts, ValueType::DOUBLE, mr);
    keel::f64 *dst = mat.doubleDataMut();
    for (keel::usize i = 0; i < numPts * rank; ++i) {
        dst[i] = keel::as<keel::f64>(pts[startPt * rank + i]);
    }
    outs[0] = keel::move(mat);
}

void h5s_select_valid(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.select_valid");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.select_valid", H5IdKind::Dataspace);
    outs[0] = Value::scalar(s.dataspace.selection_valid() ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5s_get_select_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_select_type");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_select_type", H5IdKind::Dataspace);
    keel::i32 code = 3;
    switch (s.dataspace.selection().kind()) {
        case keel::hdf5::SelectionKind::None:               code = 0; break;
        case keel::hdf5::SelectionKind::Points:             code = 1; break;
        case keel::hdf5::SelectionKind::RegularHyperslab:
        case keel::hdf5::SelectionKind::IrregularHyperslab: code = 2; break;
        case keel::hdf5::SelectionKind::All:                code = 3; break;
    }
    outs[0] = Value::scalar(keel::as<keel::f64>(code), ctx.engine->allocator());
}

void h5s_get_select_npoints(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_select_npoints");
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_select_npoints", H5IdKind::Dataspace);
    outs[0] = Value::scalar(keel::as<keel::f64>(s.dataspace.selected_numel().value_or(0u)), ctx.engine->allocator());
}

void h5s_get_select_bounds(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                           CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5S.get_select_bounds");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &s = requireValidH5Id(args[0], "H5S.get_select_bounds", H5IdKind::Dataspace);
    auto bRes = s.dataspace.selection_bounds();
    if (!bRes.is_ok()) throwFromKeelError("H5S.get_select_bounds", bRes.error());

    Value lo = Value::matrix(1u, bRes->first.size(), ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < bRes->first.size(); ++i) lo.doubleDataMut()[i] = keel::as<keel::f64>(bRes->first[i]);
    outs[0] = keel::move(lo);

    if (nargout >= 2u && outs.size() >= 2u) {
        Value hi = Value::matrix(1u, bRes->second.size(), ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < bRes->second.size(); ++i) hi.doubleDataMut()[i] = keel::as<keel::f64>(bRes->second[i]);
        outs[1] = keel::move(hi);
    }
}

void h5s_offset_simple(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5S.offset_simple");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &s = requireValidH5Id(args[0], "H5S.offset_simple", H5IdKind::Dataspace);
    keel::SmallArray<keel::i64, 8> off(mr);
    if (!args[1].isEmpty()) {
        off.resize(args[1].numel());
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto offD = args[1].viewDouble(scratch);
        for (keel::usize i = 0; i < args[1].numel(); ++i) {
            off[i] = keel::as<keel::i64>(offD[i]);
        }
    }
    auto err = s.dataspace.offset_simple(off.as_ref());
    if (err.is_err()) throwFromKeelError("H5S.offset_simple", err);
}

} // namespace

void register_hdf5_low_h5s(Engine &engine)
{
    engine.registerFunction("H5S.create",                      &h5s_create);
    engine.registerFunction("H5S.create_simple",               &h5s_create_simple);
    engine.registerFunction("H5S.copy",                        &h5s_copy);
    engine.registerFunction("H5S.extent_copy",                 &h5s_extent_copy);
    engine.registerFunction("H5S.close",                       &h5s_close);
    engine.registerFunction("H5S.is_simple",                   &h5s_is_simple);
    engine.registerFunction("H5S.get_simple_extent_type",      &h5s_get_simple_extent_type);
    engine.registerFunction("H5S.get_simple_extent_ndims",     &h5s_get_simple_extent_ndims);
    engine.registerFunction("H5S.get_simple_extent_dims",      &h5s_get_simple_extent_dims);
    engine.registerFunction("H5S.get_simple_extent_npoints",   &h5s_get_simple_extent_npoints);
    engine.registerFunction("H5S.set_extent_simple",           &h5s_set_extent_simple);
    engine.registerFunction("H5S.set_extent_none",             &h5s_set_extent_none);
    engine.registerFunction("H5S.select_all",                  &h5s_select_all);
    engine.registerFunction("H5S.select_none",                 &h5s_select_none);
    engine.registerFunction("H5S.select_hyperslab",            &h5s_select_hyperslab);
    engine.registerFunction("H5S.is_regular_hyperslab",        &h5s_is_regular_hyperslab);
    engine.registerFunction("H5S.get_regular_hyperslab",       &h5s_get_regular_hyperslab);
    engine.registerFunction("H5S.get_select_hyper_nblocks",    &h5s_get_select_hyper_nblocks);
    engine.registerFunction("H5S.get_select_hyper_blocklist",  &h5s_get_select_hyper_blocklist);
    engine.registerFunction("H5S.select_elements",             &h5s_select_elements);
    engine.registerFunction("H5S.get_select_elem_npoints",     &h5s_get_select_elem_npoints);
    engine.registerFunction("H5S.get_select_elem_pointlist",   &h5s_get_select_elem_pointlist);
    engine.registerFunction("H5S.select_valid",                &h5s_select_valid);
    engine.registerFunction("H5S.get_select_type",             &h5s_get_select_type);
    engine.registerFunction("H5S.get_select_npoints",          &h5s_get_select_npoints);
    engine.registerFunction("H5S.get_select_bounds",           &h5s_get_select_bounds);
    engine.registerFunction("H5S.offset_simple",               &h5s_offset_simple);
}

} // namespace numkit::builtin::hdf5_low
