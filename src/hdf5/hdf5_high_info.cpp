// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_high_info.cpp
//
// High-level MATLAB HDF5 inspection API (`h5info`, `h5disp`) backed by `keel::hdf5`.

#include "hdf5/hdf5_vfs.hpp"

#include <keel/arena.h>
#include <keel/hash_map.h>
#include <numkit/builtin/iofun.hpp>

namespace numkit::builtin::detail {

namespace {

using namespace numkit::builtin::hdf5_detail;

Value buildDatatypeInfoStruct(const keel::hdf5::Datatype &dt, keel::StringRef committedPath,
                              const keel::hdf5::CommittedDatatype *optCdt, keel::Allocator *mr);

Value buildDataspaceInfoStruct(const keel::hdf5::Dataspace &ds, keel::Allocator *mr)
{
    using keel::hdf5::SpaceClass;
    Value st = Value::structure(mr);
    if (ds.space_class() == SpaceClass::Scalar) {
        st.setField(0, "Size", Value::Empty);
        st.setField(0, "MaxSize", Value::Empty);
        st.setField(0, "Type", Value::fromString("scalar", mr));
    } else if (ds.space_class() == SpaceClass::Null) {
        st.setField(0, "Size", Value::Empty);
        st.setField(0, "MaxSize", Value::Empty);
        st.setField(0, "Type", Value::fromString("null", mr));
    } else {
        st.setField(0, "Size", cDimsToInfoRowVector(ds.dims(), mr));
        st.setField(0, "MaxSize", cDimsToInfoRowVector(ds.max_dims(), mr));
        st.setField(0, "Type", Value::fromString("simple", mr));
    }
    return st;
}

template <class OwnerHandle>
Value buildAttributesStructArray(const OwnerHandle &owner, keel::Allocator *mr)
{
    auto namesRes = owner.list_attributes(keel::hdf5::IndexField::Name, keel::hdf5::IterOrder::Increasing, mr);
    if (!namesRes.is_ok() || namesRes->empty()) {
        return Value::Empty;
    }
    const auto &names = namesRes.value();
    Value arr = Value::structArray(names.size(), 1u, mr);
    for (keel::usize i = 0; i < names.size(); ++i) {
        auto aRes = owner.open_attribute(names[i].as_ref(), mr);
        if (!aRes.is_ok()) continue;
        const auto &attr = aRes.value();
        arr.setField(i, "Name", Value::fromString(names[i].as_ref(), mr));
        arr.setField(i, "Datatype", buildDatatypeInfoStruct(attr.datatype(), "", nullptr, mr));
        arr.setField(i, "Dataspace", buildDataspaceInfoStruct(attr.dataspace(), mr));

        const auto mDims = cDimsToMatlabDims(attr.dataspace().dims(), mr);
        Value val = decodeMemoryElementsToValue(attr.datatype(), {}, mDims.as_ref(), nullptr, nullptr, &attr,
                                                /*scalarFixedStrAsChar=*/true, mr, "h5info");
        arr.setField(i, "Value", keel::move(val));
    }
    return arr;
}

Value buildDatatypeInfoStruct(const keel::hdf5::Datatype &dt, keel::StringRef committedPath,
                              const keel::hdf5::CommittedDatatype *optCdt, keel::Allocator *mr)
{
    using namespace keel::hdf5;
    Value st = Value::structure(mr);
    st.setField(0, "Name", Value::fromString(committedPath, mr));
    st.setField(0, "Class", Value::fromString(hdf5TypeClassString(dt), mr));

    keel::u32 reportedSize = dt.byte_size;
    Value typeField;

    if (dt.is_fixed_string() || dt.is_vlen_string()) {
        Value strSt = Value::structure(mr);
        if (dt.is_vlen_string()) {
            strSt.setField(0, "Length", Value::fromString("H5T_VARIABLE", mr));
            reportedSize = 8u;
        } else {
            strSt.setField(0, "Length", Value::scalar(keel::as<keel::f64>(dt.byte_size), mr));
        }
        keel::StringRef padStr = "H5T_STR_NULLTERM";
        if (dt.str.pad == StringPad::NullPad) padStr = "H5T_STR_NULLPAD";
        else if (dt.str.pad == StringPad::SpacePad) padStr = "H5T_STR_SPACEPAD";
        strSt.setField(0, "Padding", Value::fromString(padStr, mr));
        strSt.setField(0, "CharacterSet",
                       Value::fromString((dt.str.encoding == CharEncoding::Utf8) ? "H5T_CSET_UTF8" : "H5T_CSET_ASCII", mr));
        strSt.setField(0, "CharacterType", Value::fromString("H5T_C_S1", mr));
        typeField = keel::move(strSt);
    } else if (dt.kind == TypeClass::Compound) {
        Value cmpSt = Value::structure(mr);
        if (dt.members.empty()) {
            cmpSt.setField(0, "Member", Value::Empty);
        } else {
            Value memArr = Value::structArray(dt.members.size(), 1u, mr);
            for (keel::usize m = 0; m < dt.members.size(); ++m) {
                memArr.setField(m, "Name", Value::fromString(dt.members[m].name.as_ref(), mr));
                memArr.setField(m, "Datatype",
                                dt.members[m].type ? buildDatatypeInfoStruct(*dt.members[m].type, "", nullptr, mr)
                                                   : Value::Empty);
            }
            cmpSt.setField(0, "Member", keel::move(memArr));
        }
        typeField = keel::move(cmpSt);
    } else if (dt.kind == TypeClass::Enum) {
        Value enSt = Value::structure(mr);
        enSt.setField(0, "Type",
                      dt.base_type ? Value::fromString(hdf5StandardTypeName(*dt.base_type, mr).as_ref(), mr)
                                   : Value::fromString("", mr));
        if (dt.enum_members.empty()) {
            enSt.setField(0, "Member", Value::Empty);
        } else {
            Value memArr = Value::structArray(dt.enum_members.size(), 1u, mr);
            for (keel::usize m = 0; m < dt.enum_members.size(); ++m) {
                memArr.setField(m, "Name", Value::fromString(dt.enum_members[m].name.as_ref(), mr));
                keel::f64 numVal = 0.0;
                if (dt.base_type && dt.enum_members[m].raw_value.size() == dt.base_type->byte_size) {
                    (void)convert_elements(*dt.base_type, dt.enum_members[m].raw_value.as_ref(), Datatype::float64(),
                                           keel::MutByteRef(reinterpret_cast<keel::u8 *>(&numVal), 8u), 1u);
                }
                memArr.setField(m, "Value", Value::scalar(numVal, mr));
            }
            enSt.setField(0, "Member", keel::move(memArr));
        }
        typeField = keel::move(enSt);
    } else if (dt.kind == TypeClass::VarLen && dt.base_type) {
        typeField = buildDatatypeInfoStruct(*dt.base_type, "", nullptr, mr);
        reportedSize = 16u;
    } else if (dt.kind == TypeClass::Array && dt.base_type) {
        Value arSt = Value::structure(mr);
        arSt.setField(0, "Dims", cDimsToInfoRowVector(dt.array_dims.as_ref(), mr));
        arSt.setField(0, "Datatype", buildDatatypeInfoStruct(*dt.base_type, "", nullptr, mr));
        typeField = keel::move(arSt);
    } else if (dt.kind == TypeClass::Opaque) {
        Value opSt = Value::structure(mr);
        opSt.setField(0, "Length", Value::scalar(keel::as<keel::f64>(dt.byte_size), mr));
        opSt.setField(0, "Tag", Value::fromString(dt.opaque_tag.as_ref(), mr));
        typeField = keel::move(opSt);
    } else {
        typeField = Value::fromString(hdf5StandardTypeName(dt, mr).as_ref(), mr);
    }

    st.setField(0, "Type", keel::move(typeField));
    st.setField(0, "Size", Value::scalar(keel::as<keel::f64>(reportedSize), mr));
    st.setField(0, "Attributes", optCdt ? buildAttributesStructArray(*optCdt, mr) : Value::Empty);
    return st;
}

Value buildDatasetInfoStruct(const keel::hdf5::Dataset &ds, keel::StringRef leafName, bool includeFilename,
                             keel::StringRef filenameStr, keel::Allocator *mr)
{
    auto dtRes = ds.datatype(mr);
    auto spRes = ds.dataspace(mr);
    auto infRes = ds.info(mr);
    if (!dtRes.is_ok()) throwFromKeelError("h5info", dtRes.error(), leafName);
    if (!spRes.is_ok()) throwFromKeelError("h5info", spRes.error(), leafName);
    if (!infRes.is_ok()) throwFromKeelError("h5info", infRes.error(), leafName);

    const auto &dt = dtRes.value();
    const auto &sp = spRes.value();
    const auto &di = infRes.value();

    Value st = Value::structure(mr);
    if (includeFilename) {
        st.setField(0, "Filename", Value::fromString(filenameStr, mr));
    }
    st.setField(0, "Name", Value::fromString(leafName, mr));
    st.setField(0, "Datatype", buildDatatypeInfoStruct(dt, "", nullptr, mr));
    st.setField(0, "Dataspace", buildDataspaceInfoStruct(sp, mr));

    if (di.layout == keel::hdf5::LayoutClass::Chunked && !di.chunk_dims.empty()) {
        st.setField(0, "ChunkSize", cDimsToInfoRowVector(di.chunk_dims.as_ref(), mr));
    } else {
        st.setField(0, "ChunkSize", Value::Empty);
    }

    if (di.has_fill_value && dt.is_vlen_string() && di.has_string_fill_value) {
        st.setField(0, "FillValue", Value::stringScalar(di.string_fill_value.as_ref(), mr));
    } else if (di.has_fill_value && !di.fill_value.empty()) {
        const keel::usize oneDims[2] = {1u, 1u};
        st.setField(0, "FillValue",
                    decodeMemoryElementsToValue(dt, di.fill_value.as_ref(),
                                                keel::ArrayRef<const keel::usize>(oneDims, 2u), nullptr, nullptr,
                                                nullptr, /*scalarFixedStrAsChar=*/true, mr, "h5info"));
    } else {
        st.setField(0, "FillValue", Value::Empty);
    }

    if (di.filters.empty()) {
        st.setField(0, "Filters", Value::Empty);
    } else {
        Value fArr = Value::structArray(di.filters.size(), 1u, mr);
        for (keel::usize i = 0; i < di.filters.size(); ++i) {
            const auto &fs = di.filters.filters[i];
            fArr.setField(i, "Name", Value::fromString(fs.name.as_ref(), mr));
            if (fs.cd_values.empty()) {
                fArr.setField(i, "Data", Value::Empty);
            } else {
                Value cdCol = Value::matrix(fs.cd_values.size(), 1u, ValueType::DOUBLE, mr);
                keel::f64 *dst = cdCol.doubleDataMut();
                for (keel::usize k = 0; k < fs.cd_values.size(); ++k) {
                    dst[k] = keel::as<keel::f64>(fs.cd_values[k]);
                }
                fArr.setField(i, "Data", keel::move(cdCol));
            }
        }
        st.setField(0, "Filters", keel::move(fArr));
    }

    st.setField(0, "Attributes", buildAttributesStructArray(ds, mr));
    return st;
}

Value buildGroupInfoRecursive(const keel::hdf5::Group &grp, keel::StringRef fullGroupPath, bool includeFilename,
                              keel::StringRef filenameStr, keel::HashMap<keel::hdf5::Addr, keel::String> &visitedAddrs,
                              keel::Allocator *mr)
{
    using namespace keel::hdf5;
    visitedAddrs.put(grp.addr(), keel::String::from(fullGroupPath, mr));

    auto linksRes = grp.list_links(IndexField::Name, IterOrder::Increasing, mr);
    if (!linksRes.is_ok()) throwFromKeelError("h5info", linksRes.error(), fullGroupPath);
    const auto &links = linksRes.value();

    keel::Array<Value> childGroups(mr);
    keel::Array<Value> childDatasets(mr);
    keel::Array<Value> childDatatypes(mr);
    keel::Array<Value> childLinks(mr);

    struct PendingGroup {
        Group handle;
        keel::String path;
    };
    keel::Array<PendingGroup> subGroups(mr);

    for (keel::usize i = 0; i < links.size(); ++i) {
        const LinkInfo &li = links[i];
        if (li.type == LinkType::Soft) {
            Value lst = Value::structure(mr);
            lst.setField(0, "Name", Value::fromString(li.name.as_ref(), mr));
            lst.setField(0, "Type", Value::fromString("soft link", mr));
            Value c = Value::cell(1u, 1u, mr);
            c.cellAt(0) = Value::fromString(li.soft_target.as_ref(), mr);
            lst.setField(0, "Value", keel::move(c));
            childLinks.push_back(keel::move(lst));
            continue;
        }
        if (li.type == LinkType::External) {
            Value lst = Value::structure(mr);
            lst.setField(0, "Name", Value::fromString(li.name.as_ref(), mr));
            lst.setField(0, "Type", Value::fromString("external link", mr));
            Value c = Value::cell(1u, 2u, mr);
            c.cellAt(0) = Value::fromString(li.ext_file.as_ref(), mr);
            c.cellAt(1) = Value::fromString(li.ext_object_path.as_ref(), mr);
            lst.setField(0, "Value", keel::move(c));
            childLinks.push_back(keel::move(lst));
            continue;
        }

        keel::String childPath(mr);
        if (fullGroupPath == "/") {
            childPath.push_back('/');
            childPath.append(li.name.as_ref());
        } else {
            childPath.append(fullGroupPath);
            childPath.push_back('/');
            childPath.append(li.name.as_ref());
        }

        if (const keel::String *firstPath = visitedAddrs.get(li.target_addr)) {
            Value lst = Value::structure(mr);
            lst.setField(0, "Name", Value::fromString(li.name.as_ref(), mr));
            lst.setField(0, "Type", Value::fromString("hard link", mr));
            Value c = Value::cell(1u, 1u, mr);
            c.cellAt(0) = Value::fromString(firstPath->as_ref(), mr);
            lst.setField(0, "Value", keel::move(c));
            childLinks.push_back(keel::move(lst));
            continue;
        }

        auto oiRes = grp.child_object_info(li.name.as_ref());
        if (!oiRes.is_ok()) continue;

        if (oiRes->type == ObjectType::Dataset) {
            visitedAddrs.put(li.target_addr, childPath.clone(mr));
            auto dsRes = grp.open_dataset(li.name.as_ref());
            if (dsRes.is_ok()) {
                childDatasets.push_back(buildDatasetInfoStruct(*dsRes, li.name.as_ref(), false, filenameStr, mr));
            }
        } else if (oiRes->type == ObjectType::CommittedDatatype) {
            visitedAddrs.put(li.target_addr, childPath.clone(mr));
            auto dtObjRes = grp.open_datatype(li.name.as_ref());
            if (dtObjRes.is_ok()) {
                auto dtValRes = dtObjRes->datatype(mr);
                if (dtValRes.is_ok()) {
                    childDatatypes.push_back(
                        buildDatatypeInfoStruct(*dtValRes, childPath.as_ref(), &dtObjRes.value(), mr));
                }
            }
        } else if (oiRes->type == ObjectType::Group) {
            visitedAddrs.put(li.target_addr, childPath.clone(mr));
            auto subRes = grp.open_group(li.name.as_ref());
            if (subRes.is_ok()) {
                subGroups.push_back(PendingGroup{keel::move(subRes.value()), keel::move(childPath)});
            }
        }
    }

    for (keel::usize g = 0; g < subGroups.size(); ++g) {
        childGroups.push_back(buildGroupInfoRecursive(subGroups[g].handle, subGroups[g].path.as_ref(), false,
                                                      filenameStr, visitedAddrs, mr));
    }

    auto packStructColumn = [&](keel::Array<Value> &items) -> Value {
        if (items.empty()) return Value::Empty;
        Value sa = Value::structArray(items.size(), 1u, mr);
        const auto fields = items[0].fieldNamesInOrder(mr);
        for (keel::usize r = 0; r < items.size(); ++r) {
            for (keel::usize f = 0; f < fields.size(); ++f) {
                sa.setField(r, fields[f].as_ref(), items[r].field(fields[f].as_ref()));
            }
        }
        return sa;
    };

    Value st = Value::structure(mr);
    if (includeFilename) {
        st.setField(0, "Filename", Value::fromString(filenameStr, mr));
    }
    st.setField(0, "Name", Value::fromString(fullGroupPath, mr));
    st.setField(0, "Groups", packStructColumn(childGroups));
    st.setField(0, "Datasets", packStructColumn(childDatasets));
    st.setField(0, "Datatypes", packStructColumn(childDatatypes));
    st.setField(0, "Links", packStructColumn(childLinks));
    st.setField(0, "Attributes", buildAttributesStructArray(grp, mr));
    return st;
}

void builtin_h5info(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "h5info");
    auto *mr = ctx.engine->allocator();
    const keel::String userFilename = requireScalarText(args[0], "h5info", "filename");

    keel::String loc = keel::String::from("/", mr);
    if (args.size() == 2u || args.size() == 4u) {
        loc = requireScalarText(args[1], "h5info", "location");
    } else if (args.size() == 3u) {
        const keel::String optKey = requireScalarText(args[1], "h5info", "option");
        if (!eqIgnoreCase(optKey.as_ref(), "TextEncoding")) {
            throwH5Error("h5info", keel::format("unknown parameter '{}'", optKey.as_ref()), "unknownOption");
        }
        (void)requireScalarText(args[2], "h5info", "TextEncoding");
    }
    if (args.size() == 4u) {
        const keel::String optKey = requireScalarText(args[2], "h5info", "option");
        if (!eqIgnoreCase(optKey.as_ref(), "TextEncoding")) {
            throwH5Error("h5info", keel::format("unknown parameter '{}'", optKey.as_ref()), "unknownOption");
        }
        (void)requireScalarText(args[3], "h5info", "TextEncoding");
    }
    if (loc.empty() || loc[0] != '/') {
        throwH5Error("h5info", "location must start with '/'", "badLocation");
    }

    keel::String resolvedFilename(mr);
    keel::hdf5::File f = openHdf5Read(ctx, userFilename.as_ref(), "h5info", &resolvedFilename);
    keel::HashMap<keel::hdf5::Addr, keel::String> visited(mr);

    if (loc.as_ref() == "/") {
        outs[0] = buildGroupInfoRecursive(f.root(), "/", true, resolvedFilename.as_ref(), visited, mr);
        return;
    }

    auto oiRes = f.root().child_object_info(loc.as_ref());
    if (!oiRes.is_ok()) throwFromKeelError("h5info", oiRes.error(), loc.as_ref());

    keel::StringRef trimmed = loc.as_ref();
    while (trimmed.size() > 1u && trimmed[trimmed.size() - 1u] == '/') {
        trimmed = trimmed.substr(0u, trimmed.size() - 1u);
    }
    keel::usize slashPos = trimmed.size();
    while (slashPos > 0u && trimmed[slashPos - 1u] != '/') --slashPos;
    const keel::StringRef leaf = trimmed.substr(slashPos);

    if (oiRes->type == keel::hdf5::ObjectType::Group) {
        auto gRes = f.open_group(trimmed);
        if (!gRes.is_ok()) throwFromKeelError("h5info", gRes.error(), trimmed);
        outs[0] = buildGroupInfoRecursive(*gRes, trimmed, true, resolvedFilename.as_ref(), visited, mr);
    } else if (oiRes->type == keel::hdf5::ObjectType::Dataset) {
        auto dRes = f.open_dataset(trimmed);
        if (!dRes.is_ok()) throwFromKeelError("h5info", dRes.error(), trimmed);
        outs[0] = buildDatasetInfoStruct(*dRes, leaf, true, resolvedFilename.as_ref(), mr);
    } else if (oiRes->type == keel::hdf5::ObjectType::CommittedDatatype) {
        auto dtRes = f.open_datatype(trimmed);
        if (!dtRes.is_ok()) throwFromKeelError("h5info", dtRes.error(), trimmed);
        auto innerDt = dtRes->datatype(mr);
        if (!innerDt.is_ok()) throwFromKeelError("h5info", innerDt.error(), trimmed);
        Value st = buildDatatypeInfoStruct(*innerDt, trimmed, &dtRes.value(), mr);
        st.setField(0, "Filename", Value::fromString(resolvedFilename.as_ref(), mr));
        outs[0] = keel::move(st);
    } else {
        throwH5Error("h5info", "unsupported HDF5 object type");
    }
}

void appendIndent(keel::String &out, keel::usize depth)
{
    for (keel::usize i = 0; i < depth * 4u; ++i) out.push_back(' ');
}

void appendSizeVec(keel::String &out, const Value &szVal)
{
    if (szVal.isEmpty()) {
        out.append("1x1");
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto szD = szVal.viewDouble(scratch);
    for (keel::usize i = 0; i < szVal.numel(); ++i) {
        if (i > 0u) out.push_back('x');
        const keel::f64 d = szD[i];
        if (!keel::is_finite(d)) {
            out.append("Inf");
        } else {
            out.append(keel::format("{}", keel::as<keel::u64>(d)));
        }
    }
}

keel::StringRef matlabClassHintForHdf5(keel::StringRef h5StdName) noexcept
{
    if (h5StdName == "H5T_IEEE_F64LE" || h5StdName == "H5T_IEEE_F64BE") return "double";
    if (h5StdName == "H5T_IEEE_F32LE" || h5StdName == "H5T_IEEE_F32BE") return "single";
    if (h5StdName == "H5T_IEEE_F16LE" || h5StdName == "H5T_IEEE_F16BE") return "half";
    if (h5StdName == "H5T_STD_I8LE"   || h5StdName == "H5T_STD_I8BE")   return "int8";
    if (h5StdName == "H5T_STD_U8LE"   || h5StdName == "H5T_STD_U8BE")   return "uint8";
    if (h5StdName == "H5T_STD_I16LE"  || h5StdName == "H5T_STD_I16BE")  return "int16";
    if (h5StdName == "H5T_STD_U16LE"  || h5StdName == "H5T_STD_U16BE")  return "uint16";
    if (h5StdName == "H5T_STD_I32LE"  || h5StdName == "H5T_STD_I32BE")  return "int32";
    if (h5StdName == "H5T_STD_U32LE"  || h5StdName == "H5T_STD_U32BE")  return "uint32";
    if (h5StdName == "H5T_STD_I64LE"  || h5StdName == "H5T_STD_I64BE")  return "int64";
    if (h5StdName == "H5T_STD_U64LE"  || h5StdName == "H5T_STD_U64BE")  return "uint64";
    return {};
}

void formatAttributesDisp(keel::String &out, const Value &attrs, keel::usize depth)
{
    if (attrs.isEmpty() || !attrs.isStruct()) return;
    appendIndent(out, depth);
    out.append("Attributes:\n");
    for (keel::usize i = 0; i < attrs.numel(); ++i) {
        const auto &elem = attrs.structArrayElem(i);
        const Value *nm = elem.get(keel::String("Name"));
        const Value *vl = elem.get(keel::String("Value"));
        appendIndent(out, depth + 1u);
        out.append(keel::format("'{}':  ", nm ? nm->asStringRef() : keel::StringRef{}));
        if (vl) {
            if (vl->isChar()) {
                out.append(keel::format("'{}'", vl->asStringRef()));
            } else if (vl->isString() && vl->numel() == 1u) {
                out.append(keel::format("\"{}\"", vl->stringElemRef(0)));
            } else if (vl->isNumeric() && vl->numel() == 1u) {
                char nbuf[64];
                out.append(keel::format_f64_general_to(vl->toComplexScalar().real(), 6, nbuf));
            } else {
                out.append(vl->debugString().as_ref());
            }
        }
        out.push_back('\n');
    }
}

void formatDatasetDisp(keel::String &out, const Value &dsInfo, bool minMode, keel::usize depth)
{
    const keel::StringRef nm = dsInfo.field("Name").asStringRef();
    appendIndent(out, depth);
    out.append(keel::format("Dataset '{}' \n", nm));
    if (minMode) return;

    const Value &sp = dsInfo.field("Dataspace");
    const keel::StringRef spType = sp.field("Type").asStringRef();
    appendIndent(out, depth + 1u);
    out.append("Size:  ");
    if (spType == "scalar") {
        out.append("scalar\n");
    } else if (spType == "null") {
        out.append("null\n");
    } else {
        appendSizeVec(out, sp.field("Size"));
        out.push_back('\n');
        appendIndent(out, depth + 1u);
        out.append("MaxSize:  ");
        appendSizeVec(out, sp.field("MaxSize"));
        out.push_back('\n');
    }

    const Value &dt = dsInfo.field("Datatype");
    const keel::StringRef dtCls = dt.field("Class").asStringRef();
    appendIndent(out, depth + 1u);
    out.append("Datatype:   ");
    if (dt.field("Type").isChar()) {
        const keel::StringRef tstr = dt.field("Type").asStringRef();
        out.append(tstr);
        const keel::StringRef hint = matlabClassHintForHdf5(tstr);
        if (!hint.empty()) {
            out.append(keel::format(" ({})", hint));
        }
    } else {
        out.append(dtCls);
    }
    out.push_back('\n');

    const Value &cs = dsInfo.field("ChunkSize");
    if (!cs.isEmpty()) {
        appendIndent(out, depth + 1u);
        out.append("ChunkSize:  ");
        appendSizeVec(out, cs);
        out.push_back('\n');
    }

    const Value &filts = dsInfo.field("Filters");
    if (!filts.isEmpty() && filts.isStruct()) {
        appendIndent(out, depth + 1u);
        out.append("Filters:  ");
        for (keel::usize i = 0; i < filts.numel(); ++i) {
            if (i > 0u) out.append(", ");
            const auto &fe = filts.structArrayElem(i);
            const Value *fnm = fe.get(keel::String("Name"));
            const Value *fdt = fe.get(keel::String("Data"));
            const keel::StringRef fname = fnm ? fnm->asStringRef() : keel::StringRef{};
            out.append(fname);
            if (fname == "deflate" && fdt && !fdt->isEmpty()) {
                keel::ArenaTemp scratch = keel::get_scratch();
                out.append(keel::format("({})", keel::as<keel::u32>(fdt->viewDouble(scratch)[0])));
            }
        }
        out.push_back('\n');
    }

    const Value &fv = dsInfo.field("FillValue");
    if (!fv.isEmpty()) {
        if (fv.isNumeric() && fv.numel() == 1u) {
            appendIndent(out, depth + 1u);
            char nbuf[64];
            out.append(keel::format("FillValue:  {}\n", keel::format_f64_general_to(fv.toComplexScalar().real(), 6, nbuf)));
        } else if (fv.isString() && fv.numel() == 1u) {
            appendIndent(out, depth + 1u);
            out.append(keel::format("FillValue:  \"{}\"\n", fv.stringElemRef(0)));
        } else if (fv.isChar()) {
            appendIndent(out, depth + 1u);
            out.append(keel::format("FillValue:  '{}'\n", fv.asStringRef()));
        }
    }

    formatAttributesDisp(out, dsInfo.field("Attributes"), depth + 1u);
}

void formatGroupDisp(keel::String &out, const Value &grpInfo, bool minMode, keel::usize depth)
{
    appendIndent(out, depth);
    out.append(keel::format("Group '{}' \n", grpInfo.field("Name").asStringRef()));
    if (!minMode) {
        formatAttributesDisp(out, grpInfo.field("Attributes"), depth + 1u);
    }

    const Value &links = grpInfo.field("Links");
    if (!links.isEmpty() && links.isStruct()) {
        for (keel::usize i = 0; i < links.numel(); ++i) {
            const auto &le = links.structArrayElem(i);
            const Value *lnm = le.get(keel::String("Name"));
            appendIndent(out, depth + 1u);
            out.append(keel::format("Link '{}'\n", lnm ? lnm->asStringRef() : keel::StringRef{}));
            if (!minMode) {
                const Value *ltp = le.get(keel::String("Type"));
                const Value *lvl = le.get(keel::String("Value"));
                appendIndent(out, depth + 2u);
                out.append(keel::format("Type:   {}\n", ltp ? ltp->asStringRef() : keel::StringRef{}));
                if (lvl && lvl->isCell() && lvl->numel() >= 1u) {
                    appendIndent(out, depth + 2u);
                    out.append(keel::format("Target: '{}'\n", lvl->cellAt(0).asStringRef()));
                }
            }
        }
    }

    const Value &dtypes = grpInfo.field("Datatypes");
    if (!dtypes.isEmpty() && dtypes.isStruct()) {
        for (keel::usize i = 0; i < dtypes.numel(); ++i) {
            const auto &de = dtypes.structArrayElem(i);
            const Value *dnm = de.get(keel::String("Name"));
            appendIndent(out, depth + 1u);
            out.append(keel::format("Datatype '{}'\n", dnm ? dnm->asStringRef() : keel::StringRef{}));
        }
    }

    const Value &dsets = grpInfo.field("Datasets");
    if (!dsets.isEmpty() && dsets.isStruct()) {
        for (keel::usize i = 0; i < dsets.numel(); ++i) {
            Value sub = Value::structure();
            const auto &de = dsets.structArrayElem(i);
            for (const auto &kv : de) {
                sub.setField(0, kv.key.as_ref(), kv.value);
            }
            formatDatasetDisp(out, sub, minMode, depth + 1u);
        }
    }

    const Value &grps = grpInfo.field("Groups");
    if (!grps.isEmpty() && grps.isStruct()) {
        for (keel::usize i = 0; i < grps.numel(); ++i) {
            Value sub = Value::structure();
            const auto &ge = grps.structArrayElem(i);
            for (const auto &kv : ge) {
                sub.setField(0, kv.key.as_ref(), kv.value);
            }
            formatGroupDisp(out, sub, minMode, depth + 1u);
        }
    }
}

void builtin_h5disp(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "h5disp");
    auto *mr = ctx.engine->allocator();
    const keel::String userFilename = requireScalarText(args[0], "h5disp", "filename");

    keel::String loc = keel::String::from("/", mr);
    bool minMode = false;

    keel::usize idx = 1u;
    if (idx < args.size()) {
        keel::String s1 = requireScalarText(args[idx], "h5disp", "argument");
        if (!eqIgnoreCase(s1.as_ref(), "TextEncoding")) {
            if (eqIgnoreCase(s1.as_ref(), "min") || eqIgnoreCase(s1.as_ref(), "simple")) {
                minMode = eqIgnoreCase(s1.as_ref(), "min");
                ++idx;
            } else {
                loc = keel::move(s1);
                ++idx;
                if (idx < args.size()) {
                    const keel::String s2 = requireScalarText(args[idx], "h5disp", "mode");
                    if (!eqIgnoreCase(s2.as_ref(), "TextEncoding")) {
                        if (!eqIgnoreCase(s2.as_ref(), "min") && !eqIgnoreCase(s2.as_ref(), "simple")) {
                            throwH5Error("h5disp", "mode must be 'simple' or 'min'", "badMode");
                        }
                        minMode = eqIgnoreCase(s2.as_ref(), "min");
                        ++idx;
                    }
                }
            }
        }
    }
    while (idx < args.size()) {
        if (idx + 1u >= args.size()) throwH5Error("h5disp", "missing parameter value", "badOption");
        const keel::String opt = requireScalarText(args[idx], "h5disp", "option");
        if (!eqIgnoreCase(opt.as_ref(), "TextEncoding")) {
            throwH5Error("h5disp", keel::format("unknown parameter '{}'", opt.as_ref()), "unknownOption");
        }
        (void)requireScalarText(args[idx + 1u], "h5disp", "TextEncoding");
        idx += 2u;
    }

    Value infoArgs[2] = {args[0], Value::fromString(loc.as_ref(), mr)};
    Value infoOut[1];
    builtin_h5info(keel::ArrayRef<Value>(infoArgs, 2u), 1u, keel::MutArrayRef<Value>(infoOut, 1u), ctx);

    const keel::StringRef baseName = keel::path_basename(userFilename.as_ref());
    keel::String text(mr);
    text.append(keel::format("HDF5 {} \n", baseName.empty() ? userFilename.as_ref() : baseName));

    if (infoOut[0].hasField("Groups")) {
        formatGroupDisp(text, infoOut[0], minMode, 0u);
    } else if (infoOut[0].hasField("Dataspace")) {
        formatDatasetDisp(text, infoOut[0], minMode, 0u);
    } else {
        text.append(keel::format("Datatype '{}'\n", infoOut[0].field("Name").asStringRef()));
    }

    coreEngine(ctx).outputText(text.as_ref());
}

} // namespace

void register_hdf5_high_rw(Engine &engine);
void register_hdf5_low_level(Engine &engine);

void register_hdf5_io(Engine &engine)
{
    engine.registerFunction("h5info", &builtin_h5info);
    engine.registerFunction("h5disp", &builtin_h5disp);
    register_hdf5_high_rw(engine);
    register_hdf5_low_level(engine);
}

} // namespace numkit::builtin::detail
