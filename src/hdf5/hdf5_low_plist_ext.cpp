// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_low_plist_ext.cpp
//
// Low-level MATLAB HDF5 packages (Extended `H5P` Property Getters/Setters):
// Generic property lists (`set`/`get`/`exist`/`get_nprops`/`get_size`/`copy_prop`/`iterate`),
// File Drivers (`sec2`/`stdio`/`core`/`family`/`multi`/`split`/`log`), File Space Strategy,
// Cache/MDC, Sieve/Meta/SmallData blocks, DXPL (`edc_check`/`btree_ratios`/`hyper_vector_size`/`preserve`),
// and Object Copy (`copy_object`).

#include "hdf5/hdf5_low_handles.hpp"

#include <keel/arena.h>

namespace numkit::builtin::hdf5_low {

namespace {

// ============================================================================
// Generic User Property Dictionary (`set`, `get`, `exist`, `get_nprops`, `get_size`, `copy_prop`, `iterate`)
// ============================================================================

void h5p_set(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set", H5IdKind::PropList);
    const keel::String nm = requireScalarText(args[1], "H5P.set", "name");
    for (keel::usize i = 0; i < p.plist.customProps.size(); ++i) {
        if (p.plist.customProps[i].name.as_ref() == nm.as_ref()) {
            p.plist.customProps[i].value = args[2];
            return;
        }
    }
    CustomPropEntry ent(mr);
    ent.name = nm.clone(mr);
    ent.value = args[2];
    p.plist.customProps.push_back(keel::move(ent));
}

void h5p_get(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get", H5IdKind::PropList);
    const keel::String nm = requireScalarText(args[1], "H5P.get", "name");
    for (keel::usize i = 0; i < p.plist.customProps.size(); ++i) {
        if (p.plist.customProps[i].name.as_ref() == nm.as_ref()) {
            outs[0] = p.plist.customProps[i].value;
            return;
        }
    }
    throwH5Error("H5P.get", keel::format("property '{}' does not exist", nm.as_ref()), "propNotFound");
}

void h5p_exist(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.exist");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.exist", H5IdKind::PropList);
    const keel::String nm = requireScalarText(args[1], "H5P.exist", "name");
    bool found = false;
    for (keel::usize i = 0; i < p.plist.customProps.size(); ++i) {
        if (p.plist.customProps[i].name.as_ref() == nm.as_ref()) {
            found = true;
            break;
        }
    }
    outs[0] = Value::scalar(found ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_get_nprops(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_nprops");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_nprops", H5IdKind::PropList);
    // Built-in standard properties (~8) + custom properties
    outs[0] = Value::scalar(keel::as<keel::f64>(8u + p.plist.customProps.size()), ctx.engine->allocator());
}

void h5p_get_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.get_size");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_size", H5IdKind::PropList);
    const keel::String nm = requireScalarText(args[1], "H5P.get_size", "name");
    for (keel::usize i = 0; i < p.plist.customProps.size(); ++i) {
        if (p.plist.customProps[i].name.as_ref() == nm.as_ref()) {
            outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.customProps[i].value.rawBytes()),
                                    ctx.engine->allocator());
            return;
        }
    }
    outs[0] = Value::scalar(8.0, ctx.engine->allocator());
}

void h5p_copy_prop(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.copy_prop");
    auto *mr = ctx.engine->allocator();
    H5IdPayload &dst = requireValidH5Id(args[0], "H5P.copy_prop", H5IdKind::PropList);
    const H5IdPayload &src = requireValidH5Id(args[1], "H5P.copy_prop", H5IdKind::PropList);
    const keel::String nm = requireScalarText(args[2], "H5P.copy_prop", "name");
    for (keel::usize i = 0; i < src.plist.customProps.size(); ++i) {
        if (src.plist.customProps[i].name.as_ref() == nm.as_ref()) {
            for (keel::usize j = 0; j < dst.plist.customProps.size(); ++j) {
                if (dst.plist.customProps[j].name.as_ref() == nm.as_ref()) {
                    dst.plist.customProps[j].value = src.plist.customProps[i].value;
                    return;
                }
            }
            dst.plist.customProps.push_back(src.plist.customProps[i].clone(mr));
            return;
        }
    }
    if (nm == "chunk_size") dst.plist.dcpl.chunk_dims = src.plist.dcpl.chunk_dims.clone(mr);
    else if (nm == "layout") dst.plist.dcpl.layout = src.plist.dcpl.layout;
    else if (nm == "userblock") dst.plist.fcpl.userblock_size = src.plist.fcpl.userblock_size;
}

void h5p_iterate(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, 4, "H5P.iterate");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.iterate", H5IdKind::PropList);
    const keel::usize startIdx = args[1].isEmpty() ? 0u : keel::as<keel::usize>(args[1].toScalar());
    const Value &cbHandle = args[2];
    Value opData = (args.size() >= 4u) ? args[3] : Value::Empty;

    keel::Array<keel::String> names(mr);
    names.push_back(keel::String::from("class_default", mr));
    for (keel::usize i = 0; i < p.plist.customProps.size(); ++i) {
        names.push_back(p.plist.customProps[i].name.clone(mr));
    }

    keel::f64 status = 0.0;
    keel::usize idxOut = startIdx;
    for (keel::usize i = startIdx; i < names.size(); ++i) {
        idxOut = i + 1u;
        if (args.size() >= 4u) {
            Value cbArgs[3] = {args[0], Value::fromString(names[i].as_ref(), mr), opData};
            auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 3u), 2u, ctx.env);
            if (!cbOuts.empty()) status = cbOuts[0].toScalar();
            if (cbOuts.size() >= 2u) opData = cbOuts[1];
        } else {
            Value cbArgs[2] = {args[0], Value::fromString(names[i].as_ref(), mr)};
            auto cbOuts = ctx.engine->callFunctionHandleMulti(cbHandle, keel::ArrayRef<Value>(cbArgs, 2u), 1u, ctx.env);
            if (!cbOuts.empty()) status = cbOuts[0].toScalar();
        }
        if (status < 0.0) throwH5Error("H5P.iterate", "callback returned negative status");
        if (status > 0.0) break;
    }

    outs[0] = Value::scalar(status, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(idxOut), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = keel::move(opData);
}

// ============================================================================
// File Drivers (`get_driver`, `set_fapl_*`, `get_fapl_*`, `family_offset`, `multi_type`)
// ============================================================================

void h5p_get_driver(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_driver");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_driver", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.driverId), ctx.engine->allocator());
}

void h5p_set_fapl_sec2(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.set_fapl_sec2");
    requireValidH5Id(args[0], "H5P.set_fapl_sec2", H5IdKind::PropList).plist.driverId = 0;
}

void h5p_set_fapl_stdio(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.set_fapl_stdio");
    requireValidH5Id(args[0], "H5P.set_fapl_stdio", H5IdKind::PropList).plist.driverId = 1;
}

void h5p_set_fapl_core(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_fapl_core");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fapl_core", H5IdKind::PropList);
    p.plist.driverId = 2;
    p.plist.coreIncrement = keel::as<keel::usize>(args[1].toScalar());
    p.plist.coreBackingStore = args[2].isLogical() ? args[2].toBool() : (args[2].toScalar() != 0.0);
}

void h5p_get_fapl_core(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_fapl_core");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fapl_core", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.coreIncrement), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        outs[1] = Value::scalar(p.plist.coreBackingStore ? 1.0 : 0.0, mr);
    }
}

void h5p_set_fapl_family(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 3, "H5P.set_fapl_family");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fapl_family", H5IdKind::PropList);
    p.plist.driverId = 3;
    const keel::i64 ms = resolveConstOrInt(args[1], "H5P.set_fapl_family");
    p.plist.familyMembSize = (ms < 0) ? 0u : keel::as<keel::u64>(ms);
}

void h5p_get_fapl_family(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                         CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_fapl_family");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fapl_family", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.familyMembSize), mr);
    if (nargout >= 2u && outs.size() >= 2u) {
        auto fp = keel::make_arc_in<H5IdPayload>(mr, mr);
        fp->kind = H5IdKind::PropList;
        fp->plist.cls = PListKind::FileAccess;
        outs[1] = wrapH5Payload(keel::move(fp), mr);
    }
}

void h5p_set_family_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_family_offset");
    requireValidH5Id(args[0], "H5P.set_family_offset", H5IdKind::PropList).plist.familyOffset =
        keel::as<keel::u64>(args[1].toScalar());
}

void h5p_get_family_offset(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_family_offset");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_family_offset", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.familyOffset), ctx.engine->allocator());
}

void h5p_set_fapl_multi(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 6, "H5P.set_fapl_multi");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_fapl_multi", H5IdKind::PropList);
    p.plist.driverId = 4;
    if (args.size() == 2u) {
        p.plist.multiRelax = args[1].isLogical() ? args[1].toBool() : (args[1].toScalar() != 0.0);
    } else if (args.size() == 6u) {
        keel::ArenaTemp scratch = keel::get_scratch();
        const auto mMapD = args[1].viewDouble(scratch);
        const auto mAddrD = args[4].viewDouble(scratch);
        for (keel::usize i = 0; i < 6u && i < args[1].numel(); ++i) {
            p.plist.multiMembMap[i] = keel::as<keel::i64>(mMapD[i]);
        }
        for (keel::usize i = 0; i < 6u && i < args[4].numel(); ++i) {
            p.plist.multiMembAddr[i] = keel::as<keel::u64>(mAddrD[i]);
        }
        p.plist.multiRelax = args[5].isLogical() ? args[5].toBool() : (args[5].toScalar() != 0.0);
    }
}

void h5p_get_fapl_multi(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_fapl_multi");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fapl_multi", H5IdKind::PropList);
    Value mm = Value::matrix(1u, 6u, ValueType::DOUBLE, mr);
    for (keel::usize i = 0; i < 6u; ++i) mm.doubleDataMut()[i] = keel::as<keel::f64>(p.plist.multiMembMap[i]);
    outs[0] = keel::move(mm);
    if (nargout >= 2u && outs.size() >= 2u) {
        Value mf = Value::matrix(1u, 6u, ValueType::DOUBLE, mr);
        outs[1] = keel::move(mf);
    }
    if (nargout >= 3u && outs.size() >= 3u) {
        Value mn = Value::cell(1u, 6u, mr);
        for (keel::usize i = 0; i < 6u; ++i) mn.cellAt(i) = Value::fromString("%s-m.h5", mr);
        outs[2] = keel::move(mn);
    }
    if (nargout >= 4u && outs.size() >= 4u) {
        Value ma = Value::matrix(1u, 6u, ValueType::DOUBLE, mr);
        for (keel::usize i = 0; i < 6u; ++i) ma.doubleDataMut()[i] = keel::as<keel::f64>(p.plist.multiMembAddr[i]);
        outs[3] = keel::move(ma);
    }
    if (nargout >= 5u && outs.size() >= 5u) {
        outs[4] = Value::logicalScalar(p.plist.multiRelax, mr);
    }
}

void h5p_set_multi_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_multi_type");
    requireValidH5Id(args[0], "H5P.set_multi_type", H5IdKind::PropList).plist.multiType =
        resolveConstOrInt(args[1], "H5P.set_multi_type");
}

void h5p_get_multi_type(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_multi_type");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_multi_type", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.multiType), ctx.engine->allocator());
}

void h5p_set_fapl_split(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 3, 5, "H5P.set_fapl_split");
    requireValidH5Id(args[0], "H5P.set_fapl_split", H5IdKind::PropList).plist.driverId = 5;
}

void h5p_set_fapl_log(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.set_fapl_log");
    requireValidH5Id(args[0], "H5P.set_fapl_log", H5IdKind::PropList).plist.driverId = 6;
}

// ============================================================================
// FAPL / FCPL / DXPL / OCPL Tuning Getters & Setters
// ============================================================================

void h5p_set_fclose_degree(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_fclose_degree");
    requireValidH5Id(args[0], "H5P.set_fclose_degree", H5IdKind::PropList).plist.fcloseDegree =
        resolveConstOrInt(args[1], "H5P.set_fclose_degree");
}

void h5p_get_fclose_degree(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_fclose_degree");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_fclose_degree", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fcloseDegree), ctx.engine->allocator());
}

void h5p_set_sieve_buf_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_sieve_buf_size");
    requireValidH5Id(args[0], "H5P.set_sieve_buf_size", H5IdKind::PropList).plist.sieveBufSize =
        keel::as<keel::usize>(args[1].toScalar());
}

void h5p_get_sieve_buf_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_sieve_buf_size");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_sieve_buf_size", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.sieveBufSize), ctx.engine->allocator());
}

void h5p_set_meta_block_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_meta_block_size");
    requireValidH5Id(args[0], "H5P.set_meta_block_size", H5IdKind::PropList).plist.fapl.meta_block_size =
        keel::as<keel::usize>(args[1].toScalar());
}

void h5p_get_meta_block_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_meta_block_size");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_meta_block_size", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fapl.meta_block_size), ctx.engine->allocator());
}

void h5p_set_small_data_block_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_small_data_block_size");
    requireValidH5Id(args[0], "H5P.set_small_data_block_size", H5IdKind::PropList).plist.smallDataBlockSize =
        keel::as<keel::u64>(args[1].toScalar());
}

void h5p_get_small_data_block_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                   CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_small_data_block_size");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_small_data_block_size", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.smallDataBlockSize), ctx.engine->allocator());
}

void h5p_set_gc_references(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_gc_references");
    requireValidH5Id(args[0], "H5P.set_gc_references", H5IdKind::PropList).plist.gcReferences =
        args[1].isLogical() ? args[1].toBool() : (args[1].toScalar() != 0.0);
}

void h5p_get_gc_references(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_gc_references");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_gc_references", H5IdKind::PropList);
    outs[0] = Value::scalar(p.plist.gcReferences ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_cache(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 5, 5, "H5P.set_cache");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_cache", H5IdKind::PropList);
    p.plist.cacheMdcNelmts = keel::as<keel::i32>(args[1].toScalar());
    p.plist.fapl.chunk_cache_slots = keel::as<keel::usize>(args[2].toScalar());
    p.plist.fapl.chunk_cache_bytes = keel::as<keel::usize>(args[3].toScalar());
    p.plist.dapl.chunk_cache_slots = p.plist.fapl.chunk_cache_slots;
    p.plist.dapl.chunk_cache_bytes = p.plist.fapl.chunk_cache_bytes;
    p.plist.cacheW0 = args[4].toScalar();
}

void h5p_get_cache(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_cache");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_cache", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.cacheMdcNelmts), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.fapl.chunk_cache_slots), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(p.plist.fapl.chunk_cache_bytes), mr);
    if (nargout >= 4u && outs.size() >= 4u) outs[3] = Value::scalar(p.plist.cacheW0, mr);
}

void h5p_set_mdc_config(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_mdc_config");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_mdc_config", H5IdKind::PropList);
    if (!args[1].isStruct()) throwH5Error("H5P.set_mdc_config", "config must be a struct");
    p.plist.mdcConfig = args[1];
}

void h5p_get_mdc_config(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_mdc_config");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_mdc_config", H5IdKind::PropList);
    outs[0] = p.plist.mdcConfig.isStruct() ? p.plist.mdcConfig : buildDefaultMdcConfigStruct(mr);
}

void h5p_set_metadata_read_attempts(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_metadata_read_attempts");
    const keel::f64 v = args[1].toScalar();
    if (v < 1.0) throwH5Error("H5P.set_metadata_read_attempts", "attempts must be >= 1");
    requireValidH5Id(args[0], "H5P.set_metadata_read_attempts", H5IdKind::PropList).plist.metadataReadAttempts =
        keel::as<keel::u32>(v);
}

void h5p_get_metadata_read_attempts(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                    CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_metadata_read_attempts");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_metadata_read_attempts", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.metadataReadAttempts), ctx.engine->allocator());
}

void h5p_set_relax_file_integrity_checks(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>,
                                         CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_relax_file_integrity_checks");
    requireValidH5Id(args[0], "H5P.set_relax_file_integrity_checks", H5IdKind::PropList).plist.relaxIntegrityFlags =
        keel::as<keel::u64>(resolveConstOrInt(args[1], "H5P.set_relax_file_integrity_checks"));
}

void h5p_get_relax_file_integrity_checks(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                         CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_relax_file_integrity_checks");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_relax_file_integrity_checks", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.relaxIntegrityFlags), ctx.engine->allocator());
}

void h5p_set_file_space_strategy(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.set_file_space_strategy");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_file_space_strategy", H5IdKind::PropList);
    p.plist.fileSpaceStrategy = resolveConstOrInt(args[1], "H5P.set_file_space_strategy");
    p.plist.fileSpacePersist = args[2].isLogical() ? args[2].toBool() : (args[2].toScalar() != 0.0);
    p.plist.fileSpaceThreshold = keel::as<keel::u64>(args[3].toScalar());
}

void h5p_get_file_space_strategy(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                                 CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_file_space_strategy");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_file_space_strategy", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fileSpaceStrategy), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::logicalScalar(p.plist.fileSpacePersist, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(p.plist.fileSpaceThreshold), mr);
}

void h5p_set_file_space_page_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_file_space_page_size");
    requireValidH5Id(args[0], "H5P.set_file_space_page_size", H5IdKind::PropList).plist.fileSpacePageSize =
        keel::as<keel::u64>(args[1].toScalar());
}

void h5p_get_file_space_page_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                  CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_file_space_page_size");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_file_space_page_size", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.fileSpacePageSize), ctx.engine->allocator());
}

void h5p_set_page_buffer_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.set_page_buffer_size");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_page_buffer_size", H5IdKind::PropList);
    p.plist.pageBufSize = keel::as<keel::usize>(args[1].toScalar());
    p.plist.pageMinMetaPerc = keel::as<keel::u32>(args[2].toScalar());
    p.plist.pageMinRawPerc = keel::as<keel::u32>(args[3].toScalar());
}

void h5p_get_page_buffer_size(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                              CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_page_buffer_size");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_page_buffer_size", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.pageBufSize), mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(p.plist.pageMinMetaPerc), mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(keel::as<keel::f64>(p.plist.pageMinRawPerc), mr);
}

void h5p_set_edc_check(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_edc_check");
    requireValidH5Id(args[0], "H5P.set_edc_check", H5IdKind::PropList).plist.edcCheck =
        resolveConstOrInt(args[1], "H5P.set_edc_check");
}

void h5p_get_edc_check(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_edc_check");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_edc_check", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.edcCheck), ctx.engine->allocator());
}

void h5p_set_btree_ratios(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 4, 4, "H5P.set_btree_ratios");
    H5IdPayload &p = requireValidH5Id(args[0], "H5P.set_btree_ratios", H5IdKind::PropList);
    p.plist.btreeRatioLeft = args[1].toScalar();
    p.plist.btreeRatioMiddle = args[2].toScalar();
    p.plist.btreeRatioRight = args[3].toScalar();
}

void h5p_get_btree_ratios(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs,
                          CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_btree_ratios");
    auto *mr = ctx.engine->allocator();
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_btree_ratios", H5IdKind::PropList);
    outs[0] = Value::scalar(p.plist.btreeRatioLeft, mr);
    if (nargout >= 2u && outs.size() >= 2u) outs[1] = Value::scalar(p.plist.btreeRatioMiddle, mr);
    if (nargout >= 3u && outs.size() >= 3u) outs[2] = Value::scalar(p.plist.btreeRatioRight, mr);
}

void h5p_set_hyper_vector_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_hyper_vector_size");
    requireValidH5Id(args[0], "H5P.set_hyper_vector_size", H5IdKind::PropList).plist.hyperVectorSize =
        keel::as<keel::usize>(args[1].toScalar());
}

void h5p_get_hyper_vector_size(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_hyper_vector_size");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_hyper_vector_size", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.hyperVectorSize), ctx.engine->allocator());
}

void h5p_set_preserve(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_preserve");
    requireValidH5Id(args[0], "H5P.set_preserve", H5IdKind::PropList).plist.preserve =
        args[1].isLogical() ? args[1].toBool() : (args[1].toScalar() != 0.0);
}

void h5p_get_preserve(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_preserve");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_preserve", H5IdKind::PropList);
    outs[0] = Value::scalar(p.plist.preserve ? 1.0 : 0.0, ctx.engine->allocator());
}

void h5p_set_copy_object(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &)
{
    argcheck::checkNargin(args.size(), 2, 2, "H5P.set_copy_object");
    requireValidH5Id(args[0], "H5P.set_copy_object", H5IdKind::PropList).plist.copyObjectFlags =
        keel::as<keel::u32>(resolveConstOrInt(args[1], "H5P.set_copy_object"));
}

void h5p_get_copy_object(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "H5P.get_copy_object");
    const H5IdPayload &p = requireValidH5Id(args[0], "H5P.get_copy_object", H5IdKind::PropList);
    outs[0] = Value::scalar(keel::as<keel::f64>(p.plist.copyObjectFlags), ctx.engine->allocator());
}

} // namespace

void register_hdf5_low_plist_ext(Engine &engine)
{
    // Generic property list operations
    engine.registerFunction("H5P.set",        &h5p_set);
    engine.registerFunction("H5P.get",        &h5p_get);
    engine.registerFunction("H5P.exist",      &h5p_exist);
    engine.registerFunction("H5P.get_nprops", &h5p_get_nprops);
    engine.registerFunction("H5P.get_size",   &h5p_get_size);
    engine.registerFunction("H5P.copy_prop",  &h5p_copy_prop);
    engine.registerFunction("H5P.iterate",    &h5p_iterate);

    // File drivers
    engine.registerFunction("H5P.get_driver",        &h5p_get_driver);
    engine.registerFunction("H5P.set_fapl_sec2",     &h5p_set_fapl_sec2);
    engine.registerFunction("H5P.set_fapl_stdio",    &h5p_set_fapl_stdio);
    engine.registerFunction("H5P.set_fapl_core",     &h5p_set_fapl_core);
    engine.registerFunction("H5P.get_fapl_core",     &h5p_get_fapl_core);
    engine.registerFunction("H5P.set_fapl_family",   &h5p_set_fapl_family);
    engine.registerFunction("H5P.get_fapl_family",   &h5p_get_fapl_family);
    engine.registerFunction("H5P.set_family_offset", &h5p_set_family_offset);
    engine.registerFunction("H5P.get_family_offset", &h5p_get_family_offset);
    engine.registerFunction("H5P.set_fapl_multi",    &h5p_set_fapl_multi);
    engine.registerFunction("H5P.get_fapl_multi",    &h5p_get_fapl_multi);
    engine.registerFunction("H5P.set_multi_type",    &h5p_set_multi_type);
    engine.registerFunction("H5P.get_multi_type",    &h5p_get_multi_type);
    engine.registerFunction("H5P.set_fapl_split",    &h5p_set_fapl_split);
    engine.registerFunction("H5P.set_fapl_log",      &h5p_set_fapl_log);

    // FAPL / FCPL / DXPL / OCPL tuning
    engine.registerFunction("H5P.set_fclose_degree",               &h5p_set_fclose_degree);
    engine.registerFunction("H5P.get_fclose_degree",               &h5p_get_fclose_degree);
    engine.registerFunction("H5P.set_sieve_buf_size",              &h5p_set_sieve_buf_size);
    engine.registerFunction("H5P.get_sieve_buf_size",              &h5p_get_sieve_buf_size);
    engine.registerFunction("H5P.set_meta_block_size",             &h5p_set_meta_block_size);
    engine.registerFunction("H5P.get_meta_block_size",             &h5p_get_meta_block_size);
    engine.registerFunction("H5P.set_small_data_block_size",       &h5p_set_small_data_block_size);
    engine.registerFunction("H5P.get_small_data_block_size",       &h5p_get_small_data_block_size);
    engine.registerFunction("H5P.set_gc_references",               &h5p_set_gc_references);
    engine.registerFunction("H5P.get_gc_references",               &h5p_get_gc_references);
    engine.registerFunction("H5P.set_cache",                       &h5p_set_cache);
    engine.registerFunction("H5P.get_cache",                       &h5p_get_cache);
    engine.registerFunction("H5P.set_mdc_config",                  &h5p_set_mdc_config);
    engine.registerFunction("H5P.get_mdc_config",                  &h5p_get_mdc_config);
    engine.registerFunction("H5P.set_metadata_read_attempts",      &h5p_set_metadata_read_attempts);
    engine.registerFunction("H5P.get_metadata_read_attempts",      &h5p_get_metadata_read_attempts);
    engine.registerFunction("H5P.set_relax_file_integrity_checks", &h5p_set_relax_file_integrity_checks);
    engine.registerFunction("H5P.get_relax_file_integrity_checks", &h5p_get_relax_file_integrity_checks);
    engine.registerFunction("H5P.set_file_space_strategy",         &h5p_set_file_space_strategy);
    engine.registerFunction("H5P.get_file_space_strategy",         &h5p_get_file_space_strategy);
    engine.registerFunction("H5P.set_file_space_page_size",        &h5p_set_file_space_page_size);
    engine.registerFunction("H5P.get_file_space_page_size",        &h5p_get_file_space_page_size);
    engine.registerFunction("H5P.set_page_buffer_size",            &h5p_set_page_buffer_size);
    engine.registerFunction("H5P.get_page_buffer_size",            &h5p_get_page_buffer_size);
    engine.registerFunction("H5P.set_edc_check",                   &h5p_set_edc_check);
    engine.registerFunction("H5P.get_edc_check",                   &h5p_get_edc_check);
    engine.registerFunction("H5P.set_btree_ratios",                &h5p_set_btree_ratios);
    engine.registerFunction("H5P.get_btree_ratios",                &h5p_get_btree_ratios);
    engine.registerFunction("H5P.set_hyper_vector_size",           &h5p_set_hyper_vector_size);
    engine.registerFunction("H5P.get_hyper_vector_size",           &h5p_get_hyper_vector_size);
    engine.registerFunction("H5P.set_preserve",                    &h5p_set_preserve);
    engine.registerFunction("H5P.get_preserve",                    &h5p_get_preserve);
    engine.registerFunction("H5P.set_copy_object",                 &h5p_set_copy_object);
    engine.registerFunction("H5P.get_copy_object",                 &h5p_get_copy_object);
}

} // namespace numkit::builtin::hdf5_low
