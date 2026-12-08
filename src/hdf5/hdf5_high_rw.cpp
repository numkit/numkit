// modules/numkit/src/builtin/register/hdf5/builtin_hdf5_high_rw.cpp
//
// High-level MATLAB HDF5 dataset & attribute read/write API
// (`h5create`, `h5read`, `h5write`, `h5readatt`, `h5writeatt`) backed by `keel::hdf5`.

#include "hdf5/hdf5_vfs.hpp"

#include <keel/arena.h>
#include <numkit/builtin/iofun.hpp>

namespace numkit::builtin::detail {

namespace {

using namespace numkit::builtin::hdf5_detail;

keel::hdf5::Datatype parseMatlabDatatypeName(keel::StringRef name, keel::StringRef fnName)
{
    using keel::hdf5::CharEncoding;
    using keel::hdf5::Datatype;
    if (name.equals_ignore_ascii_case("double")) return Datatype::float64();
    if (name.equals_ignore_ascii_case("single")) return Datatype::float32();
    if (name.equals_ignore_ascii_case("half"))   return Datatype::float16();
    if (name.equals_ignore_ascii_case("int8"))   return Datatype::int8();
    if (name.equals_ignore_ascii_case("uint8"))  return Datatype::uint8();
    if (name.equals_ignore_ascii_case("int16"))  return Datatype::int16();
    if (name.equals_ignore_ascii_case("uint16")) return Datatype::uint16();
    if (name.equals_ignore_ascii_case("int32"))  return Datatype::int32();
    if (name.equals_ignore_ascii_case("uint32")) return Datatype::uint32();
    if (name.equals_ignore_ascii_case("int64"))  return Datatype::int64();
    if (name.equals_ignore_ascii_case("uint64")) return Datatype::uint64();
    if (name.equals_ignore_ascii_case("string")) return Datatype::vlen_string(CharEncoding::Utf8);
    throwH5Error(fnName, keel::format("unsupported Datatype '{}'", name), "badDatatype");
}

void builtin_h5create(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 3, "h5create");
    if (((args.size() - 3u) & 1u) != 0u) {
        throwH5Error("h5create", "Name-Value arguments must occur in pairs", "oddNameValue");
    }
    auto *mr = ctx.engine->allocator();

    const keel::String filename = requireScalarText(args[0], "h5create", "filename");
    const keel::String dsetName = requireScalarText(args[1], "h5create", "datasetname");
    if (dsetName.empty() || dsetName[0] != '/') {
        throwH5Error("h5create", "datasetname must start with '/'", "badDatasetName");
    }

    const Value &szArg = args[2];
    if (!szArg.isNumeric() || szArg.isEmpty()) {
        throwH5Error("h5create", "size must be a non-empty numeric vector", "badSize");
    }

    const keel::usize rank = szArg.numel();
    keel::SmallArray<keel::u64, 8> cDims(mr);
    keel::SmallArray<keel::u64, 8> cMaxDims(mr);
    cDims.resize(rank);
    cMaxDims.resize(rank);
    bool hasInf = false;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto szD = szArg.viewDouble(scratch);
    for (keel::usize i = 0; i < rank; ++i) {
        const keel::f64 d = szD[rank - 1u - i];
        if (keel::is_nan(d) || d <= 0.0) {
            throwH5Error("h5create", "size elements must be positive integers or Inf", "badSizeValue");
        }
        if (!keel::is_finite(d)) {
            cDims[i] = 0u;
            cMaxDims[i] = keel::hdf5::kUnlimitedDim;
            hasInf = true;
        } else {
            const keel::u64 iv = keel::as<keel::u64>(d);
            if (keel::as<keel::f64>(iv) != d) {
                throwH5Error("h5create", "size elements must be integer-valued", "badSizeValue");
            }
            cDims[i] = iv;
            cMaxDims[i] = iv;
        }
    }

    keel::hdf5::Datatype dtype = keel::hdf5::Datatype::float64();
    keel::SmallArray<keel::u64, 8> cChunkDims(mr);
    bool hasChunk = false;
    bool hasDeflate = false;
    keel::u32 deflateLevel = 0u;
    bool useShuffle = false;
    bool useFletcher32 = false;
    bool hasCustomFilterId = false;
    keel::u16 customFilterId = 0u;
    bool hasCustomFilterParams = false;
    keel::Array<keel::u32> customFilterCd(mr);
    bool hasSzipMethod = false;
    keel::u32 szipOptionMask = 0u;
    bool hasSzipPpb = false;
    keel::u32 szipPixelsPerBlock = 16u;
    bool hasFill = false;
    const Value *fillValPtr = nullptr;
    keel::hdf5::CharEncoding textEnc = keel::hdf5::CharEncoding::Utf8;

    for (keel::usize p = 3u; p < args.size(); p += 2u) {
        const keel::String key = requireScalarText(args[p], "h5create", "parameter name");
        const Value &val = args[p + 1u];

        if (key.equals_ignore_ascii_case("Datatype")) {
            const keel::String dtName = requireScalarText(val, "h5create", "Datatype");
            dtype = parseMatlabDatatypeName(dtName.as_ref(), "h5create");
        } else if (key.equals_ignore_ascii_case("ChunkSize")) {
            if (!val.isNumeric() || val.numel() != rank) {
                throwH5Error("h5create", "ChunkSize must be a numeric vector matching dataset rank", "badChunkSize");
            }
            cChunkDims.resize(rank);
            keel::ArenaTemp chunkScratch = keel::get_scratch(mr);
            const auto valD = val.viewDouble(chunkScratch);
            for (keel::usize i = 0; i < rank; ++i) {
                const keel::f64 cd = valD[rank - 1u - i];
                if (!keel::is_finite(cd) || cd <= 0.0 || keel::as<keel::f64>(keel::as<keel::u64>(cd)) != cd) {
                    throwH5Error("h5create", "ChunkSize elements must be finite positive integers", "badChunkSize");
                }
                cChunkDims[i] = keel::as<keel::u64>(cd);
                if (cMaxDims[i] != keel::hdf5::kUnlimitedDim && cChunkDims[i] > cMaxDims[i]) {
                    throwH5Error("h5create", "ChunkSize cannot exceed fixed dataset size", "chunkExceedsSize");
                }
            }
            hasChunk = true;
        } else if (key.equals_ignore_ascii_case("Deflate")) {
            if (!val.isNumeric() || val.numel() != 1u) {
                throwH5Error("h5create", "Deflate must be a scalar integer in 0..9", "badDeflate");
            }
            const keel::f64 lv = val.toScalar();
            if (!keel::is_finite(lv) || lv < 0.0 || lv > 9.0 || keel::as<keel::f64>(keel::as<keel::u32>(lv)) != lv) {
                throwH5Error("h5create", "Deflate level must be an integer between 0 and 9", "badDeflate");
            }
            hasDeflate = true;
            deflateLevel = keel::as<keel::u32>(lv);
        } else if (key.equals_ignore_ascii_case("Shuffle")) {
            if ((!val.isLogical() && !val.isNumeric()) || val.numel() != 1u) {
                throwH5Error("h5create", "Shuffle must be a logical or numeric scalar", "badShuffle");
            }
            useShuffle = val.isLogical() ? val.toBool() : (val.toScalar() != 0.0);
        } else if (key.equals_ignore_ascii_case("Fletcher32")) {
            if ((!val.isLogical() && !val.isNumeric()) || val.numel() != 1u) {
                throwH5Error("h5create", "Fletcher32 must be a logical or numeric scalar", "badFletcher32");
            }
            useFletcher32 = val.isLogical() ? val.toBool() : (val.toScalar() != 0.0);
        } else if (key.equals_ignore_ascii_case("CustomFilterID")) {
            if (!val.isNumeric() || val.numel() != 1u) {
                throwH5Error("h5create", "CustomFilterID must be a positive integer scalar", "badCustomFilterID");
            }
            const keel::f64 fid = val.toScalar();
            if (!keel::is_finite(fid) || fid < 1.0 || fid > 65535.0 ||
                keel::as<keel::f64>(keel::as<keel::u16>(fid)) != fid) {
                throwH5Error("h5create", "CustomFilterID must be an integer in 1..65535", "badCustomFilterID");
            }
            hasCustomFilterId = true;
            customFilterId = keel::as<keel::u16>(fid);
        } else if (key.equals_ignore_ascii_case("CustomFilterParameters")) {
            if (!val.isNumeric()) {
                throwH5Error("h5create", "CustomFilterParameters must be numeric", "badCustomFilterParameters");
            }
            hasCustomFilterParams = true;
            customFilterCd.clear();
            customFilterCd.reserve(val.numel());
            keel::ArenaTemp cfScratch = keel::get_scratch(mr);
            const auto valD = val.viewDouble(cfScratch);
            for (keel::usize i = 0; i < val.numel(); ++i) {
                const keel::f64 pv = valD[i];
                if (!keel::is_finite(pv) || pv < 0.0 || pv > 4294967295.0) {
                    throwH5Error("h5create", "CustomFilterParameters values must be uint32-compatible non-negative integers",
                                 "badCustomFilterParameters");
                }
                customFilterCd.push_back(keel::as<keel::u32>(pv));
            }
        } else if (key.equals_ignore_ascii_case("SZIPEncodingMethod")) {
            const keel::String sm = requireScalarText(val, "h5create", "SZIPEncodingMethod");
            if (sm.equals_ignore_ascii_case("entropy")) {
                szipOptionMask = 4u; // H5_SZIP_EC_OPTION_MASK
            } else if (sm.equals_ignore_ascii_case("nearestneighbor")) {
                szipOptionMask = 32u; // H5_SZIP_NN_OPTION_MASK
            } else {
                throwH5Error("h5create", "SZIPEncodingMethod must be 'entropy' or 'nearestneighbor'",
                             "badSZIPEncodingMethod");
            }
            hasSzipMethod = true;
        } else if (key.equals_ignore_ascii_case("SZIPPixelsPerBlock")) {
            if (!val.isNumeric() || val.numel() != 1u) {
                throwH5Error("h5create", "SZIPPixelsPerBlock must be an even integer in 2..32", "badSZIPPixelsPerBlock");
            }
            const keel::f64 ppb = val.toScalar();
            const keel::u32 ip = keel::as<keel::u32>(ppb);
            if (!keel::is_finite(ppb) || ppb < 2.0 || ppb > 32.0 || keel::as<keel::f64>(ip) != ppb || (ip & 1u) != 0u) {
                throwH5Error("h5create", "SZIPPixelsPerBlock must be an even integer in 2..32", "badSZIPPixelsPerBlock");
            }
            hasSzipPpb = true;
            szipPixelsPerBlock = ip;
        } else if (key.equals_ignore_ascii_case("FillValue")) {
            hasFill = true;
            fillValPtr = &val;
        } else if (key.equals_ignore_ascii_case("TextEncoding")) {
            const keel::String enc = requireScalarText(val, "h5create", "TextEncoding");
            textEnc = enc.equals_ignore_ascii_case("system") ? keel::hdf5::CharEncoding::Ascii
                                                             : keel::hdf5::CharEncoding::Utf8;
        } else {
            throwH5Error("h5create", keel::format("unknown parameter '{}'", key.as_ref()), "unknownOption");
        }
    }

    if (hasCustomFilterParams && !hasCustomFilterId) {
        throwH5Error("h5create", "CustomFilterParameters requires CustomFilterID", "missingCustomFilterID");
    }
    if (hasSzipPpb && !hasSzipMethod) {
        throwH5Error("h5create", "SZIPPixelsPerBlock requires SZIPEncodingMethod", "missingSZIPEncodingMethod");
    }
    if (hasInf && !hasChunk) {
        throwH5Error("h5create", "ChunkSize must be specified when dataset size contains Inf", "missingChunkSize");
    }
    if ((hasDeflate || useShuffle || useFletcher32 || hasCustomFilterId || hasSzipMethod) && !hasChunk) {
        throwH5Error("h5create", "ChunkSize must be specified when filters are enabled", "filterRequiresChunking");
    }

    auto spRes = keel::hdf5::Dataspace::simple(cDims.as_ref(), cMaxDims.as_ref(), mr);
    if (!spRes.is_ok()) throwFromKeelError("h5create", spRes.error());

    keel::hdf5::DatasetCreateProps dcpl(mr);
    if (hasChunk) {
        dcpl.set_chunk(cChunkDims.as_ref());
        if (useShuffle) dcpl.filters.add_shuffle();
        if (hasDeflate) dcpl.filters.add_deflate(deflateLevel);
        if (hasSzipMethod) {
            keel::hdf5::FilterSpec sfs(mr);
            sfs.id = keel::hdf5::FilterId::kSzip;
            sfs.flags = keel::hdf5::FilterFlags::kOptional;
            sfs.name = keel::String::from("szip", mr);
            sfs.cd_values.push_back(szipOptionMask);
            sfs.cd_values.push_back(szipPixelsPerBlock);
            dcpl.filters.filters.push_back(keel::move(sfs));
        }
        if (hasCustomFilterId) {
            if (customFilterId == keel::hdf5::FilterId::kNBit && customFilterCd.empty()) {
                dcpl.filters.add_nbit();
            } else if (customFilterId == keel::hdf5::FilterId::kScaleOffset && customFilterCd.size() >= 2u) {
                dcpl.filters.add_scaleoffset(
                    keel::from_underlying<keel::hdf5::ScaleOffsetType>(customFilterCd[0]),
                    keel::bit_cast<keel::i32>(customFilterCd[1]));
            } else if (customFilterId == keel::hdf5::FilterId::kLz4 && customFilterCd.empty()) {
                dcpl.filters.add_lz4();
            } else {
                const keel::StringRef fnm =
                    (customFilterId == keel::hdf5::FilterId::kNBit)          ? keel::StringRef("nbit")
                    : (customFilterId == keel::hdf5::FilterId::kScaleOffset) ? keel::StringRef("scaleoffset")
                    : (customFilterId == keel::hdf5::FilterId::kLz4)         ? keel::StringRef("lz4")
                                                                             : keel::StringRef("custom");
                dcpl.filters.add_custom(customFilterId, keel::hdf5::FilterFlags::kOptional, fnm, customFilterCd.as_ref());
            }
        }
        if (useFletcher32) dcpl.filters.add_fletcher32();
    } else {
        dcpl.layout = keel::hdf5::LayoutClass::Contiguous;
    }

    if (hasFill && fillValPtr) {
        if (dtype.is_vlen_string()) {
            const keel::String fvStr = requireScalarText(*fillValPtr, "h5create", "FillValue");
            dcpl.set_fill_value_string(fvStr.as_ref());
        } else {
            if (!fillValPtr->isNumeric() || fillValPtr->numel() != 1u) {
                throwH5Error("h5create", "FillValue must be a numeric scalar matching Datatype", "badFillValue");
            }
            const keel::f64 fvScalar = fillValPtr->toScalar();
            keel::u8 rawFill[8] = {};
            auto cerr = keel::hdf5::convert_elements(
                keel::hdf5::Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8 *>(&fvScalar), 8u),
                dtype, keel::MutByteRef(rawFill, dtype.byte_size), 1u);
            if (cerr.is_err()) throwFromKeelError("h5create", cerr);
            dcpl.set_fill_value_bytes(keel::ByteRef(rawFill, dtype.byte_size));
        }
    }

    keel::hdf5::LinkCreateProps lcpl{};
    lcpl.create_intermediate_groups = true;
    lcpl.char_encoding = textEnc;

    keel::hdf5::File f = openOrCreateHdf5ForWrite(ctx, filename.as_ref(), "h5create");
    auto dsRes = f.create_dataset(dsetName.as_ref(), dtype, *spRes, lcpl, dcpl);
    if (!dsRes.is_ok()) throwFromKeelError("h5create", dsRes.error(), dsetName.as_ref());
    auto ferr = f.close();
    if (ferr.is_err()) throwFromKeelError("h5create", ferr);
}

void parseHyperslabArgs(keel::ArrayRef<Value> args, keel::usize baseIdx, keel::usize rank,
                        keel::ArrayRef<keel::u64> currentCDims, bool allowInfCount,
                        keel::SmallArray<keel::u64, 8> &outCStart,
                        keel::SmallArray<keel::u64, 8> &outCCount,
                        keel::SmallArray<keel::u64, 8> &outCStride,
                        keel::StringRef fnName)
{
    const Value &startV = args[baseIdx];
    const Value &countV = args[baseIdx + 1u];
    if (!startV.isNumeric() || startV.numel() != rank) {
        throwH5Error(fnName, "start must be a numeric vector matching dataset rank", "badStart");
    }
    if (!countV.isNumeric() || countV.numel() != rank) {
        throwH5Error(fnName, "count must be a numeric vector matching dataset rank", "badCount");
    }

    outCStart.resize(rank);
    outCCount.resize(rank);
    outCStride.resize(rank, 1u);

    keel::ArenaTemp scratch = keel::get_scratch();
    if (args.size() > baseIdx + 2u) {
        const Value &strideV = args[baseIdx + 2u];
        if (!strideV.isNumeric() || strideV.numel() != rank) {
            throwH5Error(fnName, "stride must be a numeric vector matching dataset rank", "badStride");
        }
        const auto strideD = strideV.viewDouble(scratch);
        for (keel::usize i = 0; i < rank; ++i) {
            const keel::f64 sv = strideD[rank - 1u - i];
            if (!keel::is_finite(sv) || sv < 1.0 || keel::as<keel::f64>(keel::as<keel::u64>(sv)) != sv) {
                throwH5Error(fnName, "stride elements must be positive integers >= 1", "badStride");
            }
            outCStride[i] = keel::as<keel::u64>(sv);
        }
    }

    const auto startD = startV.viewDouble(scratch);
    const auto countD = countV.viewDouble(scratch);
    for (keel::usize i = 0; i < rank; ++i) {
        const keel::f64 st1 = startD[rank - 1u - i];
        if (!keel::is_finite(st1) || st1 < 1.0 || keel::as<keel::f64>(keel::as<keel::u64>(st1)) != st1) {
            throwH5Error(fnName, "start indices must be 1-based positive integers", "badStart");
        }
        outCStart[i] = keel::as<keel::u64>(st1) - 1u;

        const keel::f64 cn = countD[rank - 1u - i];
        if (keel::is_nan(cn) || cn < 0.0) {
            throwH5Error(fnName, "count elements must be non-negative integers or Inf", "badCount");
        }
        if (!keel::is_finite(cn)) {
            if (!allowInfCount) {
                throwH5Error(fnName, "count cannot be Inf when writing", "infCountNotAllowed");
            }
            if (outCStart[i] >= currentCDims[i]) {
                outCCount[i] = 0u;
            } else {
                outCCount[i] = (currentCDims[i] - 1u - outCStart[i]) / outCStride[i] + 1u;
            }
        } else {
            if (keel::as<keel::f64>(keel::as<keel::u64>(cn)) != cn) {
                throwH5Error(fnName, "count elements must be integer-valued", "badCount");
            }
            outCCount[i] = keel::as<keel::u64>(cn);
        }
    }
}

void builtin_h5read(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 2u && args.size() != 4u && args.size() != 5u) {
        throwH5Error("h5read", "expected 2, 4, or 5 arguments: h5read(filename, dataset, [start, count, [stride]])",
                     "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String filename = requireScalarText(args[0], "h5read", "filename");
    const keel::String dsetName = requireScalarText(args[1], "h5read", "datasetname");
    if (dsetName.empty() || dsetName[0] != '/') {
        throwH5Error("h5read", "datasetname must start with '/'", "badDatasetName");
    }

    keel::hdf5::File f = openHdf5Read(ctx, filename.as_ref(), "h5read");
    auto dsRes = f.open_dataset(dsetName.as_ref());
    if (!dsRes.is_ok()) throwFromKeelError("h5read", dsRes.error(), dsetName.as_ref());
    auto dtRes = dsRes->datatype(mr);
    auto spRes = dsRes->dataspace(mr);
    if (!dtRes.is_ok()) throwFromKeelError("h5read", dtRes.error());
    if (!spRes.is_ok()) throwFromKeelError("h5read", spRes.error());

    keel::hdf5::Dataspace fileSpace = keel::move(spRes.value());
    keel::SmallArray<keel::usize, 8> outMatlabDims(mr);

    if (args.size() >= 4u) {
        const keel::usize rank = fileSpace.rank();
        if (rank == 0u) {
            throwH5Error("h5read", "start/count hyperslab indexing is not supported on scalar datasets", "scalarSlice");
        }
        keel::SmallArray<keel::u64, 8> cStart(mr);
        keel::SmallArray<keel::u64, 8> cCount(mr);
        keel::SmallArray<keel::u64, 8> cStride(mr);
        parseHyperslabArgs(args, 2u, rank, fileSpace.dims(), /*allowInfCount=*/true, cStart, cCount, cStride, "h5read");
        auto herr = fileSpace.select_hyperslab(keel::hdf5::SelectOp::Set, cStart.as_ref(), cStride.as_ref(),
                                               cCount.as_ref(), {});
        if (herr.is_err() || !fileSpace.selection_valid()) {
            throwH5Error("h5read", "hyperslab selection exceeds dataset bounds", "selectionOutOfBounds");
        }
        outMatlabDims = cDimsToMatlabDims(cCount.as_ref(), mr);
    } else {
        outMatlabDims = cDimsToMatlabDims(fileSpace.dims(), mr);
    }

    outs[0] = decodeMemoryElementsToValue(*dtRes, {}, outMatlabDims.as_ref(), &dsRes.value(), &fileSpace, nullptr,
                                          /*scalarFixedStrAsChar=*/false, mr, "h5read");
}

void builtin_h5write(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    if (args.size() != 3u && args.size() != 5u && args.size() != 6u) {
        throwH5Error("h5write",
                     "expected 3, 5, or 6 arguments: h5write(filename, dataset, data, [start, count, [stride]])",
                     "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String filename = requireScalarText(args[0], "h5write", "filename");
    const keel::String dsetName = requireScalarText(args[1], "h5write", "datasetname");
    const Value &data = args[2];
    if (dsetName.empty() || dsetName[0] != '/') {
        throwH5Error("h5write", "datasetname must start with '/'", "badDatasetName");
    }

    keel::hdf5::File f = openHdf5ReadWrite(ctx, filename.as_ref(), "h5write");
    auto dsRes = f.open_dataset(dsetName.as_ref());
    if (!dsRes.is_ok()) throwFromKeelError("h5write", dsRes.error(), dsetName.as_ref());
    keel::hdf5::Dataset &ds = dsRes.value();

    auto dtRes = ds.datatype(mr);
    auto spRes = ds.dataspace(mr);
    if (!dtRes.is_ok()) throwFromKeelError("h5write", dtRes.error());
    if (!spRes.is_ok()) throwFromKeelError("h5write", spRes.error());
    const keel::hdf5::Datatype &fileDt = dtRes.value();
    keel::hdf5::Dataspace fileSpace = keel::move(spRes.value());

    const keel::usize rank = fileSpace.rank();
    keel::usize expectedElems = 0u;

    if (args.size() >= 5u) {
        if (rank == 0u) {
            throwH5Error("h5write", "start/count hyperslab indexing is not supported on scalar datasets",
                         "scalarSlice");
        }
        keel::SmallArray<keel::u64, 8> cStart(mr);
        keel::SmallArray<keel::u64, 8> cCount(mr);
        keel::SmallArray<keel::u64, 8> cStride(mr);
        parseHyperslabArgs(args, 3u, rank, fileSpace.dims(), /*allowInfCount=*/false, cStart, cCount, cStride,
                           "h5write");

        keel::SmallArray<keel::u64, 8> neededDims(mr);
        neededDims.resize(rank);
        bool needExtend = false;
        expectedElems = 1u;
        for (keel::usize d = 0; d < rank; ++d) {
            expectedElems *= keel::as<keel::usize>(cCount[d]);
            neededDims[d] = fileSpace.dims()[d];
            if (cCount[d] > 0u) {
                const keel::u64 maxCoord = cStart[d] + (cCount[d] - 1u) * cStride[d] + 1u;
                if (maxCoord > neededDims[d]) {
                    neededDims[d] = maxCoord;
                    needExtend = true;
                }
            }
        }
        if (needExtend) {
            auto exErr = ds.set_extent(neededDims.as_ref());
            if (exErr.is_err()) throwFromKeelError("h5write", exErr, "dataset extent exceeded");
            auto newSp = ds.dataspace(mr);
            if (!newSp.is_ok()) throwFromKeelError("h5write", newSp.error());
            fileSpace = keel::move(newSp.value());
        }
        auto herr = fileSpace.select_hyperslab(keel::hdf5::SelectOp::Set, cStart.as_ref(), cStride.as_ref(),
                                               cCount.as_ref(), {});
        if (herr.is_err() || !fileSpace.selection_valid()) {
            throwH5Error("h5write", "hyperslab selection exceeds dataset bounds", "selectionOutOfBounds");
        }
    } else {
        const auto mExpected = cDimsToMatlabDims(fileSpace.dims(), mr);
        const Dims &actualD = data.dims();
        bool shapeOk = (data.numel() == keel::as<keel::usize>(fileSpace.extent_numel().value_or(0u)));
        if (shapeOk && rank >= 2u) {
            for (keel::usize d = 0; d < rank; ++d) {
                const keel::usize gotDim = (keel::as<keel::i32>(d) < actualD.ndim())
                                               ? actualD.dim(keel::as<keel::i32>(d))
                                               : 1u;
                if (gotDim != mExpected[d]) {
                    shapeOk = false;
                    break;
                }
            }
        }
        if (!shapeOk) {
            throwH5Error("h5write", "data size does not match HDF5 dataset dimensions", "sizeMismatch");
        }
        expectedElems = data.numel();
    }

    if (data.numel() != expectedElems && !(data.isChar() && expectedElems == 1u)) {
        throwH5Error("h5write", "number of input elements does not match target selection", "countMismatch");
    }

    if (fileDt.is_vlen_string() || fileDt.is_fixed_string()) {
        keel::Array<keel::String> ownedStrs(mr);
        keel::Array<keel::StringRef> refs(mr);
        if (data.isString()) {
            ownedStrs.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                ownedStrs.push_back(data.stringElem(i, mr));
                refs.push_back(ownedStrs.back().as_ref());
            }
        } else if (data.isCell()) {
            ownedStrs.reserve(data.numel());
            refs.reserve(data.numel());
            for (keel::usize i = 0; i < data.numel(); ++i) {
                ownedStrs.push_back(requireScalarText(data.cellAt(i), "h5write", "string cell element"));
                refs.push_back(ownedStrs.back().as_ref());
            }
        } else if (data.isChar() && expectedElems == 1u) {
            ownedStrs.push_back(data.toString(mr));
            refs.push_back(ownedStrs.back().as_ref());
        } else {
            throwH5Error("h5write", "string dataset requires string array, cellstr, or char vector", "badStringData");
        }
        auto werr = ds.write_strings(fileSpace, refs.as_ref());
        if (werr.is_err()) throwFromKeelError("h5write", werr);
    } else if (data.isNumeric() || data.isLogical()) {
        if (data.isComplex()) {
            throwH5Error("h5write", "complex values require a compound HDF5 dataset", "complexNotSupported");
        }
        const keel::u64 flatN = keel::as<keel::u64>(expectedElems);
        auto msp = keel::hdf5::Dataspace::simple(keel::ArrayRef<const keel::u64>(&flatN, 1u), {}, mr);
        if (!msp.is_ok()) throwFromKeelError("h5write", msp.error());

        if (data.isDoubleScalar()) {
            const keel::f64 sv = data.scalarVal();
            auto werr = ds.write(keel::hdf5::Datatype::float64(), *msp, fileSpace,
                                 keel::ByteRef(reinterpret_cast<const keel::u8 *>(&sv), 8u));
            if (werr.is_err()) throwFromKeelError("h5write", werr);
        } else if (data.isLogicalScalar()) {
            const keel::u8 bv = data.toBool() ? 1u : 0u;
            auto werr = ds.write(keel::hdf5::Datatype::uint8(), *msp, fileSpace, keel::ByteRef(&bv, 1u));
            if (werr.is_err()) throwFromKeelError("h5write", werr);
        } else {
            const keel::hdf5::Datatype memDt = valueTypeToHdf5Datatype(data);
            auto werr = ds.write(memDt, *msp, fileSpace,
                                 keel::ByteRef(static_cast<const keel::u8 *>(data.rawData()), data.rawBytes()));
            if (werr.is_err()) throwFromKeelError("h5write", werr);
        }
    } else {
        throwH5Error("h5write", "unsupported MATLAB data type for h5write", "unsupportedDataType");
    }

    auto ferr = f.close();
    if (ferr.is_err()) throwFromKeelError("h5write", ferr);
}

void builtin_h5readatt(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.size() != 3u && args.size() != 5u) {
        throwH5Error("h5readatt", "expected 3 or 5 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String filename = requireScalarText(args[0], "h5readatt", "filename");
    const keel::String loc = requireScalarText(args[1], "h5readatt", "location");
    const keel::String attrName = requireScalarText(args[2], "h5readatt", "attr");
    if (loc.empty() || loc[0] != '/') {
        throwH5Error("h5readatt", "location must start with '/'", "badLocation");
    }
    if (args.size() == 5u) {
        const keel::String key = requireScalarText(args[3], "h5readatt", "option");
        if (!key.equals_ignore_ascii_case("TextEncoding")) {
            throwH5Error("h5readatt", keel::format("unknown parameter '{}'", key.as_ref()), "unknownOption");
        }
        (void)requireScalarText(args[4], "h5readatt", "TextEncoding");
    }

    keel::hdf5::File f = openHdf5Read(ctx, filename.as_ref(), "h5readatt");
    keel::Result<keel::hdf5::Attribute> aRes = keel::Error{keel::ErrorCode::NotFound, 0};

    if (loc.as_ref() == "/") {
        aRes = f.root().open_attribute(attrName.as_ref(), mr);
    } else {
        auto oi = f.root().child_object_info(loc.as_ref());
        if (!oi.is_ok()) throwFromKeelError("h5readatt", oi.error(), loc.as_ref());
        if (oi->type == keel::hdf5::ObjectType::Group) {
            auto g = f.open_group(loc.as_ref());
            if (!g.is_ok()) throwFromKeelError("h5readatt", g.error());
            aRes = g->open_attribute(attrName.as_ref(), mr);
        } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
            auto d = f.open_dataset(loc.as_ref());
            if (!d.is_ok()) throwFromKeelError("h5readatt", d.error());
            aRes = d->open_attribute(attrName.as_ref(), mr);
        } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
            auto t = f.open_datatype(loc.as_ref());
            if (!t.is_ok()) throwFromKeelError("h5readatt", t.error());
            aRes = t->open_attribute(attrName.as_ref(), mr);
        }
    }
    if (!aRes.is_ok()) throwFromKeelError("h5readatt", aRes.error(), attrName.as_ref());

    const auto &attr = aRes.value();
    const auto mDims = cDimsToMatlabDims(attr.dataspace().dims(), mr);
    outs[0] = decodeMemoryElementsToValue(attr.datatype(), {}, mDims.as_ref(), nullptr, nullptr, &attr,
                                          /*scalarFixedStrAsChar=*/true, mr, "h5readatt");
}

template <class OwnerHandle>
void writeOrReplaceAttributeOn(OwnerHandle &owner, keel::StringRef attrName, const Value &val,
                               keel::hdf5::CharEncoding textEnc, keel::Allocator *mr)
{
    using namespace keel::hdf5;
    if (owner.has_attribute(attrName)) {
        auto derr = owner.delete_attribute(attrName);
        if (derr.is_err()) throwFromKeelError("h5writeatt", derr, attrName);
    }

    AttributeCreateProps acpl{};
    acpl.char_encoding = textEnc;

    if (val.isChar()) {
        const keel::String s = val.toString(mr);
        const keel::u32 byteLen = s.empty() ? 1u : keel::as<keel::u32>(s.size());
        const Datatype dt = Datatype::fixed_string(byteLen, textEnc, StringPad::NullPad, mr);
        const Dataspace sp = Dataspace::scalar(mr);
        auto aRes = owner.create_attribute(attrName, dt, sp, acpl, mr);
        if (!aRes.is_ok()) throwFromKeelError("h5writeatt", aRes.error(), attrName);
        if (!s.empty()) {
            const keel::StringRef sr = s.as_ref();
            auto werr = aRes->write_strings(keel::ArrayRef<const keel::StringRef>(&sr, 1u));
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr, attrName);
        }
        return;
    }

    if (val.isString()) {
        const Datatype dt = Datatype::vlen_string(textEnc, StringPad::NullTerm, mr);
        Dataspace sp(mr);
        if (val.numel() == 1u) {
            sp = Dataspace::scalar(mr);
        } else {
            const Dims &d = val.dims();
            keel::SmallArray<keel::u64, 8> cDims(mr);
            cDims.resize(keel::as<keel::usize>(d.ndim()));
            for (keel::i32 k = 0; k < d.ndim(); ++k) {
                cDims[keel::as<keel::usize>(d.ndim() - 1 - k)] = keel::as<keel::u64>(d.dim(k));
            }
            auto sres = Dataspace::simple(cDims.as_ref(), {}, mr);
            if (!sres.is_ok()) throwFromKeelError("h5writeatt", sres.error());
            sp = keel::move(sres.value());
        }
        auto aRes = owner.create_attribute(attrName, dt, sp, acpl, mr);
        if (!aRes.is_ok()) throwFromKeelError("h5writeatt", aRes.error(), attrName);
        keel::Array<keel::String> owned(mr);
        keel::Array<keel::StringRef> refs(mr);
        owned.reserve(val.numel());
        refs.reserve(val.numel());
        for (keel::usize i = 0; i < val.numel(); ++i) {
            owned.push_back(val.stringElem(i, mr));
            refs.push_back(owned.back().as_ref());
        }
        auto werr = aRes->write_strings(refs.as_ref());
        if (werr.is_err()) throwFromKeelError("h5writeatt", werr, attrName);
        return;
    }

    if (val.isNumeric() || val.isLogical()) {
        if (val.isComplex()) {
            throwH5Error("h5writeatt", "complex attributes require low-level compound H5A API", "complexAttr");
        }
        const Datatype dt = valueTypeToHdf5Datatype(val);
        Dataspace sp(mr);
        if (val.isEmpty()) {
            sp = Dataspace::null_space(mr);
        } else if (val.numel() == 1u) {
            sp = Dataspace::scalar(mr);
        } else {
            const Dims &d = val.dims();
            if (d.ndim() == 2 && (d.rows() == 1u || d.cols() == 1u)) {
                const keel::u64 len1 = keel::as<keel::u64>(val.numel());
                auto sres = Dataspace::simple(keel::ArrayRef<const keel::u64>(&len1, 1u), {}, mr);
                if (!sres.is_ok()) throwFromKeelError("h5writeatt", sres.error());
                sp = keel::move(sres.value());
            } else {
                keel::SmallArray<keel::u64, 8> cDims(mr);
                cDims.resize(keel::as<keel::usize>(d.ndim()));
                for (keel::i32 k = 0; k < d.ndim(); ++k) {
                    cDims[keel::as<keel::usize>(d.ndim() - 1 - k)] = keel::as<keel::u64>(d.dim(k));
                }
                auto sres = Dataspace::simple(cDims.as_ref(), {}, mr);
                if (!sres.is_ok()) throwFromKeelError("h5writeatt", sres.error());
                sp = keel::move(sres.value());
            }
        }

        auto aRes = owner.create_attribute(attrName, dt, sp, acpl, mr);
        if (!aRes.is_ok()) throwFromKeelError("h5writeatt", aRes.error(), attrName);
        if (val.isEmpty()) return;

        if (val.isDoubleScalar()) {
            const keel::f64 sv = val.scalarVal();
            auto werr = aRes->write_from(Datatype::float64(),
                                         keel::ByteRef(reinterpret_cast<const keel::u8 *>(&sv), 8u));
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr);
        } else if (val.isLogicalScalar()) {
            const keel::u8 bv = val.toBool() ? 1u : 0u;
            auto werr = aRes->write_from(Datatype::uint8(), keel::ByteRef(&bv, 1u));
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr);
        } else {
            auto werr = aRes->write_from(
                dt, keel::ByteRef(static_cast<const keel::u8 *>(val.rawData()), val.rawBytes()));
            if (werr.is_err()) throwFromKeelError("h5writeatt", werr);
        }
        return;
    }

    throwH5Error("h5writeatt", "unsupported MATLAB value type for attribute", "badAttributeType");
}

void builtin_h5writeatt(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>, CallContext &ctx)
{
    if (args.size() != 4u && args.size() != 6u) {
        throwH5Error("h5writeatt", "expected 4 or 6 arguments", "wrongNumArgs");
    }
    auto *mr = ctx.engine->allocator();
    const keel::String filename = requireScalarText(args[0], "h5writeatt", "filename");
    const keel::String loc = requireScalarText(args[1], "h5writeatt", "location");
    const keel::String attrName = requireScalarText(args[2], "h5writeatt", "attr");
    const Value &val = args[3];
    if (loc.empty() || loc[0] != '/') {
        throwH5Error("h5writeatt", "location must start with '/'", "badLocation");
    }

    keel::hdf5::CharEncoding textEnc = keel::hdf5::CharEncoding::Utf8;
    if (args.size() == 6u) {
        const keel::String key = requireScalarText(args[4], "h5writeatt", "option");
        if (!key.equals_ignore_ascii_case("TextEncoding")) {
            throwH5Error("h5writeatt", keel::format("unknown parameter '{}'", key.as_ref()), "unknownOption");
        }
        const keel::String enc = requireScalarText(args[5], "h5writeatt", "TextEncoding");
        textEnc = enc.equals_ignore_ascii_case("system") ? keel::hdf5::CharEncoding::Ascii
                                                         : keel::hdf5::CharEncoding::Utf8;
    }

    keel::hdf5::File f = openHdf5ReadWrite(ctx, filename.as_ref(), "h5writeatt");
    if (loc.as_ref() == "/") {
        keel::hdf5::Group rootGrp = f.root();
        writeOrReplaceAttributeOn(rootGrp, attrName.as_ref(), val, textEnc, mr);
    } else {
        auto oi = f.root().child_object_info(loc.as_ref());
        if (!oi.is_ok()) throwFromKeelError("h5writeatt", oi.error(), loc.as_ref());
        if (oi->type == keel::hdf5::ObjectType::Group) {
            auto g = f.open_group(loc.as_ref());
            if (!g.is_ok()) throwFromKeelError("h5writeatt", g.error());
            writeOrReplaceAttributeOn(*g, attrName.as_ref(), val, textEnc, mr);
        } else if (oi->type == keel::hdf5::ObjectType::Dataset) {
            auto d = f.open_dataset(loc.as_ref());
            if (!d.is_ok()) throwFromKeelError("h5writeatt", d.error());
            writeOrReplaceAttributeOn(*d, attrName.as_ref(), val, textEnc, mr);
        } else if (oi->type == keel::hdf5::ObjectType::CommittedDatatype) {
            auto t = f.open_datatype(loc.as_ref());
            if (!t.is_ok()) throwFromKeelError("h5writeatt", t.error());
            writeOrReplaceAttributeOn(*t, attrName.as_ref(), val, textEnc, mr);
        } else {
            throwH5Error("h5writeatt", "invalid target object for attribute");
        }
    }

    auto ferr = f.close();
    if (ferr.is_err()) throwFromKeelError("h5writeatt", ferr);
}

} // namespace

void register_hdf5_high_rw(Engine &engine)
{
    engine.registerFunction("h5create",   &builtin_h5create);
    engine.registerFunction("h5read",     &builtin_h5read);
    engine.registerFunction("h5write",    &builtin_h5write);
    engine.registerFunction("h5readatt",  &builtin_h5readatt);
    engine.registerFunction("h5writeatt", &builtin_h5writeatt);
}

} // namespace numkit::builtin::detail
