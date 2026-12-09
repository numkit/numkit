// modules/numkit/tests/gtest/hdf5_test.cpp
//
// End-to-end GoogleTest suite for high-level `h5*` and low-level `H5*` APIs
// across both TreeWalker and Bytecode VM backends.

#include "dual_engine_fixture.hpp"

#include <keel/fs.h>
#include <numkit/sys/vfs.hpp>

using namespace m_test;

namespace {

std::string tempH5Path(const char *fileName)
{
    auto tmpRes = keel::fs_temp_dir();
    std::string dir = tmpRes.is_ok() ? std::string(tmpRes->as_ref()) : ".";
    for (char &ch : dir) {
        if (ch == '\\') ch = '/';
    }
    if (!dir.empty() && dir.back() != '/') dir.push_back('/');
    dir.append(fileName);
    return dir;
}

struct TempPathGuard {
    std::string path;
    explicit TempPathGuard(std::string p) : path(std::move(p)) { (void)keel::fs_remove(path.c_str()); }
    ~TempPathGuard() { (void)keel::fs_remove(path.c_str()); }
};

} // namespace

class Hdf5Test : public DualEngineTest {};

TEST_P(Hdf5Test, HighLevelCreateWriteReadInfoDispAndAttributes)
{
    TempPathGuard fGuard(tempH5Path("numkit_m4_test.h5"));
    engine.setVariable("f", Value::fromString(fGuard.path.c_str()));

    eval(R"(
        h5create(f, '/grp/sub/mat', [4, 6], 'Datatype', 'double', 'ChunkSize', [2, 3], ...
                 'Shuffle', true, 'Deflate', 6, 'Fletcher32', true, 'FillValue', -42.0);
        A = reshape(1:24, [4, 6]) * 0.5;
        h5write(f, '/grp/sub/mat', A);
        B = h5read(f, '/grp/sub/mat');
        S = h5read(f, '/grp/sub/mat', [2, 3], [2, 3], [1, 1]);

        % Unlimited dataset auto-extension via h5write
        h5create(f, '/unl', [Inf, 3], 'Datatype', 'int32', 'ChunkSize', [4, 3], 'FillValue', -1);
        h5write(f, '/unl', int32([10 20 30; 40 50 60]), [1, 1], [2, 3]);
        h5write(f, '/unl', int32([70 80 90; 100 110 120]), [4, 1], [2, 3]);
        U = h5read(f, '/unl');
        U_tail = h5read(f, '/unl', [3, 1], [Inf, 2]);

        % String dataset
        h5create(f, '/strs', [2, 2], 'Datatype', 'string');
        h5write(f, '/strs', ["alpha", "beta"; "", "привет"]);
        ST = h5read(f, '/strs');

        % Attributes (char, string, numeric, overwrite)
        h5writeatt(f, '/', 'author', 'NumKit');
        h5writeatt(f, '/grp/sub/mat', 'scale', [1.5, 2.5, 3.5]);
        h5writeatt(f, '/grp/sub/mat', 'scale', 9.75);
        att_author = h5readatt(f, '/', 'author');
        att_scale  = h5readatt(f, '/grp/sub/mat', 'scale');

        info_root = h5info(f);
        info_ds   = h5info(f, '/grp/sub/mat');
        h5disp(f, '/grp/sub/mat', 'simple');
    )");

    EXPECT_TRUE(evalBool("isequal(B, A);"));
    EXPECT_TRUE(evalBool("isequal(S, A(2:3, 3:5));"));
    EXPECT_TRUE(evalBool("isequal(size(U), [5, 3]);"));
    EXPECT_TRUE(evalBool("U(3, 2) == int32(-1) && U(5, 3) == int32(120);"));
    EXPECT_TRUE(evalBool("isequal(size(U_tail), [3, 2]);"));
    EXPECT_TRUE(evalBool("ST(1, 1) == \"alpha\" && ST(2, 1) == \"\" && ST(2, 2) == \"привет\";"));
    EXPECT_EQ(evalString("att_author;"), "NumKit");
    EXPECT_DOUBLE_EQ(evalScalar("att_scale;"), 9.75);
    EXPECT_TRUE(evalBool("isequal(info_ds.Dataspace.Size, [4, 6]);"));
    EXPECT_TRUE(evalBool("isequal(info_ds.ChunkSize, [2, 3]);"));
    EXPECT_DOUBLE_EQ(evalScalar("info_ds.FillValue;"), -42.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(info_ds.Filters);"), 3.0);
    EXPECT_NE(capturedOutput.find("Dataset 'mat'"), std::string::npos);
}

TEST_P(Hdf5Test, VirtualFilesystemCallbackStoreRoundtrip)
{
    keel::HashMap<keel::String, keel::String> memFiles;
    auto cbfs = keel::make_unique<numkit::sys::CallbackFS>(
        "memh5",
        [&](keel::StringRef p) {
            if (const auto *v = memFiles.get(keel::String::from(p))) return v->clone();
            return keel::String{};
        },
        [&](keel::StringRef p, keel::StringRef content) {
            memFiles.put(keel::String::from(p), keel::String::from(content));
        },
        [&](keel::StringRef p) { return memFiles.get(keel::String::from(p)) != nullptr; });
    engine.registerVirtualFS(keel::move(cbfs));

    eval(R"(
        vf = 'memh5:/virtual_data.h5';
        h5create(vf, '/vec', [5], 'Datatype', 'single');
        h5write(vf, '/vec', single([1; 2; 3; 4; 5]));
        h5writeatt(vf, '/vec', 'units', 'm/s');
        got_v = h5read(vf, '/vec');
        got_u = h5readatt(vf, '/vec', 'units');
    )");

    EXPECT_TRUE(evalBool("isequal(got_v, single([1; 2; 3; 4; 5]));"));
    EXPECT_EQ(evalString("got_u;"), "m/s");
}

TEST_P(Hdf5Test, LowLevelFileGroupDatasetHyperslabAndPointSelection)
{
    TempPathGuard fGuard(tempH5Path("numkit_m5_low1.h5"));
    engine.setVariable("f", Value::fromString(fGuard.path.c_str()));

    eval(R"(
        [maj, minv, rel] = H5.get_libversion();
        has_deflate = H5Z.filter_avail('H5Z_FILTER_DEFLATE');
        unl = H5ML.get_constant_value('H5S_UNLIMITED');

        fcpl = H5P.create('H5P_FILE_CREATE');
        H5P.set_userblock(fcpl, 512);
        ub = H5P.get_userblock(fcpl);

        fid = H5F.create(f, 'H5F_ACC_TRUNC', fcpl, 'H5P_DEFAULT');
        fid_valid_before = H5I.is_valid(fid);
        fid_num = fid.identifier;

        gid = H5G.create(fid, 'grp', 'H5P_DEFAULT');
        sp  = H5S.create_simple(2, [4 6], [unl 6]);

        dcpl = H5P.create('H5P_DATASET_CREATE');
        H5P.set_chunk(dcpl, [2 3]);
        H5P.set_shuffle(dcpl);
        H5P.set_deflate(dcpl, 6);
        H5P.set_fletcher32(dcpl);
        H5P.set_fill_value(dcpl, 'H5T_NATIVE_DOUBLE', -99.0);

        did = H5D.create(gid, 'mat', 'H5T_IEEE_F64LE', sp, dcpl);
        % HDF5 dims [4 6] <-> MATLAB Fortran dims [6 4]
        M = reshape(1:24, [6, 4]) * 1.0;
        H5D.write(did, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', M);

        % Extend HDF5 dims from [4 6] to [5 6] -> new column in MATLAB [6 5] filled with -99
        H5D.set_extent(did, [5 6]);
        M_ext = H5D.read(did);

        % Hyperslab read: HDF5 start=[1 2], count=[2 3] -> MATLAB M_ext(3:5, 2:3)
        fsp = H5D.get_space(did);
        H5S.select_hyperslab(fsp, 'H5S_SELECT_SET', [1 2], [], [2 3], []);
        msp = H5S.create_simple(2, [2 3], []);
        sub = H5D.read(did, 'H5ML_DEFAULT', msp, fsp, 'H5P_DEFAULT');

        % Point selection read: 3 points in HDF5 C-coords (2 x 3 matrix: [r0 r1 r2; c0 c1 c2])
        pts_h5 = [0 2 4; 0 3 5];
        H5S.select_elements(fsp, 'H5S_SELECT_SET', pts_h5);
        npts = H5S.get_select_npoints(fsp);
        msp_pt = H5S.create_simple(1, [3], []);
        pts_val = H5D.read(did, 'H5ML_DEFAULT', msp_pt, fsp, 'H5P_DEFAULT');

        H5S.close(msp_pt);
        H5S.close(msp);
        H5S.close(fsp);
        H5D.close(did);
        H5P.close(dcpl);
        H5S.close(sp);
        H5G.close(gid);
        H5P.close(fcpl);
        H5F.close(fid);
        fid_valid_after = H5I.is_valid(fid);
        is_h5 = H5F.is_hdf5(f);
    )");

    EXPECT_DOUBLE_EQ(evalScalar("maj;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("has_deflate;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("ub;"), 512.0);
    EXPECT_DOUBLE_EQ(evalScalar("fid_valid_before;"), 1.0);
    EXPECT_GT(evalScalar("fid_num;"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("fid_valid_after;"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("is_h5;"), 1.0);
    EXPECT_TRUE(evalBool("isequal(size(M_ext), [6, 5]);"));
    EXPECT_TRUE(evalBool("isequal(M_ext(:, 1:4), M) && all(M_ext(:, 5) == -99);"));
    EXPECT_TRUE(evalBool("isequal(sub, M_ext(3:5, 2:3));"));
    EXPECT_DOUBLE_EQ(evalScalar("npts;"), 3.0);
    EXPECT_TRUE(evalBool("isequal(pts_val(:), [M_ext(1, 1); M_ext(4, 3); -99]);"));
}

TEST_P(Hdf5Test, LowLevelCompoundEnumVlenArrayAndCommittedTypes)
{
    TempPathGuard fGuard(tempH5Path("numkit_m5_low2.h5"));
    engine.setVariable("f", Value::fromString(fGuard.path.c_str()));

    eval(R"(
        fid = H5F.create(f, 'H5F_ACC_TRUNC', 'H5P_DEFAULT', 'H5P_DEFAULT');

        % 1. Compound datatype + commit + dataset roundtrip
        ct = H5T.create('H5T_COMPOUND', 16);
        H5T.insert(ct, 'id', 0, 'H5T_STD_I32LE');
        H5T.insert(ct, 'score', 8, 'H5T_IEEE_F64LE');
        H5T.pack(ct);
        ct_sz = H5T.get_size(ct);
        H5T.commit(fid, 'RecordType', ct);
        is_comm = H5T.committed(ct);

        sp1 = H5S.create_simple(1, [3], []);
        dc = H5D.create(fid, 'records', ct, sp1, 'H5P_DEFAULT');
        rec_in = struct('id', int32([10; 20; 30]), 'score', [1.25; 2.5; 3.75]);
        H5D.write(dc, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', rec_in);
        rec_out = H5D.read(dc);
        H5D.close(dc);

        ct2 = H5T.open(fid, 'RecordType');
        eq_ct = H5T.equal(ct, ct2);
        H5T.close(ct2);
        H5T.close(ct);

        % 2. Enum datatype
        et = H5T.enum_create('H5T_STD_I32LE');
        H5T.enum_insert(et, 'RED', 1);
        H5T.enum_insert(et, 'GREEN', 2);
        H5T.enum_insert(et, 'BLUE', 3);
        nm_g = H5T.enum_nameof(et, 2);
        val_b = H5T.enum_valueof(et, 'BLUE');
        de = H5D.create(fid, 'colors', et, sp1, 'H5P_DEFAULT');
        H5D.write(de, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', int32([3; 1; 2]));
        col_out = H5D.read(de);
        H5D.close(de);
        H5T.close(et);

        % 3. VLen UTF-8 string dataset
        st = H5T.copy('H5T_C_S1');
        H5T.set_size(st, 'H5T_VARIABLE');
        H5T.set_cset(st, 'H5T_CSET_UTF8');
        is_vstr = H5T.is_variable_str(st);
        ds_str = H5D.create(fid, 'labels', st, sp1, 'H5P_DEFAULT');
        H5D.write(ds_str, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', {'one'; ''; 'три'});
        lbl_out = H5D.read(ds_str);
        H5D.close(ds_str);
        H5T.close(st);

        % 4. VLen numeric sequence dataset
        vt = H5T.vlen_create('H5T_STD_I32LE');
        ds_vl = H5D.create(fid, 'ragged', vt, sp1, 'H5P_DEFAULT');
        H5D.write(ds_vl, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', ...
                  {int32([1; 2]), int32([]), int32([10; 20; 30])});
        rag_out = H5D.read(ds_vl);
        H5D.close(ds_vl);
        H5T.close(vt);

        % 5. Array datatype
        at = H5T.array_create('H5T_IEEE_F64LE', [2]);
        at_nd = H5T.get_array_ndims(at);
        H5T.close(at);

        H5S.close(sp1);
        H5F.close(fid);
    )");

    EXPECT_DOUBLE_EQ(evalScalar("ct_sz;"), 12.0);
    EXPECT_DOUBLE_EQ(evalScalar("is_comm;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("eq_ct;"), 1.0);
    EXPECT_TRUE(evalBool("isequal(rec_out.id(:), int32([10; 20; 30])) && isequal(rec_out.score(:), [1.25; 2.5; 3.75]);"));
    EXPECT_EQ(evalString("nm_g;"), "GREEN");
    EXPECT_DOUBLE_EQ(evalScalar("val_b;"), 3.0);
    EXPECT_TRUE(evalBool("isequal(col_out, {'BLUE'; 'RED'; 'GREEN'}) || isequal(col_out(:), int32([3; 1; 2]));"));
    EXPECT_DOUBLE_EQ(evalScalar("is_vstr;"), 1.0);
    EXPECT_TRUE(evalBool("numel(lbl_out) == 3 && lbl_out(1) == \"one\" && lbl_out(2) == \"\" && lbl_out(3) == \"три\";"));
    EXPECT_TRUE(evalBool("numel(rag_out) == 3 && isequal(rag_out{1}(:), int32([1; 2])) && isempty(rag_out{2}) && isequal(rag_out{3}(:), int32([10; 20; 30]));"));
    EXPECT_DOUBLE_EQ(evalScalar("at_nd;"), 1.0);
}

TEST_P(Hdf5Test, LowLevelAttributesLinksReferencesAndDimensionScales)
{
    TempPathGuard fGuard(tempH5Path("numkit_m5_low3.h5"));
    engine.setVariable("f", Value::fromString(fGuard.path.c_str()));

    eval(R"(
        fid = H5F.create(f, 'H5F_ACC_TRUNC', 'H5P_DEFAULT', 'H5P_DEFAULT');

        sp = H5S.create_simple(2, [3 4], []);
        did = H5D.create(fid, 'field', 'H5T_IEEE_F64LE', sp, 'H5P_DEFAULT');
        H5D.write(did, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', reshape(1:12, [4, 3]) * 1.0);

        % Low-level attributes
        asp = H5S.create('H5S_SCALAR');
        aid = H5A.create(did, 'gain', 'H5T_IEEE_F64LE', asp, 'H5P_DEFAULT');
        H5A.write(aid, 'H5ML_DEFAULT', 4.5);
        gain_v = H5A.read(aid);
        H5A.close(aid);
        has_gain1 = H5A.exists(did, 'gain');

        aid2 = H5A.open_by_name(fid, 'field', 'gain');
        gain_v2 = H5A.read(aid2);
        H5A.close(aid2);

        % Links + H5O
        H5L.create_hard(fid, 'field', fid, 'field_hard');
        H5L.create_soft('field', fid, 'field_soft');
        ex_hard = H5L.exists(fid, 'field_hard');
        soft_val = H5L.get_val(fid, 'field_soft');
        H5L.move(fid, 'field_hard', fid, 'field_moved');
        ex_moved = H5L.exists(fid, 'field_moved');
        H5L.delete(fid, 'field_moved');
        ex_after_del = H5L.exists(fid, 'field_moved');

        [st_iter, idx_end, names_acc] = H5L.iterate(fid, 'H5_INDEX_NAME', 'H5_ITER_INC', 0, ...
            @(g, nm, acc) deal(0, [acc, {nm}]), {});

        oid = H5O.open(fid, 'field', 'H5P_DEFAULT');
        oinfo = H5O.get_info(oid);
        H5O.close(oid);

        % Object & Dataset Region References
        oref = H5R.create(fid, 'field', 'H5R_OBJECT', -1);
        rname = H5R.get_name(fid, 'H5R_OBJECT', oref);
        rdid = H5R.dereference(fid, 'H5R_OBJECT', oref);
        rval = H5D.read(rdid);
        H5D.close(rdid);

        fsp_r = H5D.get_space(did);
        H5S.select_hyperslab(fsp_r, 'H5S_SELECT_SET', [0 1], [], [2 2], []);
        regref = H5R.create(fid, 'field', 'H5R_DATASET_REGION', fsp_r);
        reg_sp = H5R.get_region(fid, 'H5R_DATASET_REGION', regref);
        reg_npts = H5S.get_select_npoints(reg_sp);
        H5S.close(reg_sp);
        H5S.close(fsp_r);

        % Dimension Scales (H5DS)
        sp_x = H5S.create_simple(1, [3], []);
        ds_x = H5D.create(fid, 'x_axis', 'H5T_IEEE_F64LE', sp_x, 'H5P_DEFAULT');
        H5D.write(ds_x, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', [0.0; 0.5; 1.0]);
        H5DS.set_scale(ds_x, 'X');
        is_sc = H5DS.is_scale(ds_x);
        sc_nm = H5DS.get_scale_name(ds_x);

        H5DS.attach_scale(did, ds_x, 0);
        att_before = H5DS.is_attached(did, ds_x, 0);
        n_sc = H5DS.get_num_scales(did, 0);
        [st_sc, idx_sc, sc_acc] = H5DS.iterate_scales(did, 0, [], ...
            @(d_id, dim_i, s_id, op) deal(0, [op, {H5DS.get_scale_name(s_id)}]), {});
        H5DS.set_label(did, 0, 'time_s');
        lbl0 = H5DS.get_label(did, 0);

        H5D.close(ds_x);
        H5S.close(sp_x);
        H5S.close(asp);
        H5D.close(did);
        H5S.close(sp);
        H5F.close(fid);
    )");

    EXPECT_DOUBLE_EQ(evalScalar("gain_v;"), 4.5);
    EXPECT_DOUBLE_EQ(evalScalar("gain_v2;"), 4.5);
    EXPECT_DOUBLE_EQ(evalScalar("has_gain1;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("ex_hard;"), 1.0);
    EXPECT_EQ(evalString("soft_val{1};"), "field");
    EXPECT_DOUBLE_EQ(evalScalar("ex_moved;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("ex_after_del;"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(names_acc);"), 2.0);
    EXPECT_EQ(evalString("rname;"), "/field");
    EXPECT_TRUE(evalBool("isequal(size(rval), [4, 3]);"));
    EXPECT_DOUBLE_EQ(evalScalar("reg_npts;"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("is_sc;"), 1.0);
    EXPECT_EQ(evalString("sc_nm;"), "X");
    EXPECT_DOUBLE_EQ(evalScalar("att_before;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("n_sc;"), 1.0);
    EXPECT_EQ(evalString("sc_acc{1};"), "X");
    EXPECT_EQ(evalString("lbl0;"), "time_s");
}

TEST_P(Hdf5Test, MatV73SaveLoadRoundtripAppendAndVirtualFS)
{
    TempPathGuard mfGuard(tempH5Path("numkit_m6_v73.mat"));
    engine.setVariable("mf", Value::fromString(mfGuard.path.c_str()));

    keel::HashMap<keel::String, keel::String> memFiles;
    auto cbfs = keel::make_unique<numkit::sys::CallbackFS>(
        "memmat73",
        [&](keel::StringRef p) {
            if (const auto *v = memFiles.get(keel::String::from(p))) return v->clone();
            return keel::String{};
        },
        [&](keel::StringRef p, keel::StringRef content) {
            memFiles.put(keel::String::from(p), keel::String::from(content));
        },
        [&](keel::StringRef p) { return memFiles.get(keel::String::from(p)) != nullptr; });
    engine.registerVirtualFS(keel::move(cbfs));

    eval(R"(
        A  = reshape(1:60, [4, 5, 3]) * 0.25;
        Z  = [1+2i, -3+0.5i; 0-4i, 7+8i];
        L  = logical([1 0 1; 0 1 0]);
        E  = zeros(0, 5);
        TX = 'Привет MAT v7.3';
        C  = {int64(-9007199254740992) - int64(3), E, struct('k', 42, 'v', 'ok')};
        SA = struct('id', {10, 20}, 'name', {'first', 'second'});

        save(mf, '-v7.3', 'A', 'Z', 'L', 'E', 'TX', 'C', 'SA');
        is_h5_mat = H5F.is_hdf5(mf);

        % Append an extra variable via -append and -struct
        extra = struct('appended_val', single([1.5, 2.5, 3.5]));
        save(mf, '-append', '-struct', 'extra');

        % Selective load into struct + full load
        Sub = load(mf, 'Z', 'appended_val');
        All = load(mf);

        % VirtualFS CallbackFS roundtrip for save -v7.3 / load
        vf = 'memmat73:/wasm_ws.mat';
        save(vf, '-v7.3', 'A', 'SA');
        VLoaded = load(vf);
    )");

    EXPECT_DOUBLE_EQ(evalScalar("is_h5_mat;"), 1.0);
    EXPECT_TRUE(evalBool("isfield(Sub, 'Z') && isfield(Sub, 'appended_val') && ~isfield(Sub, 'A');"));
    EXPECT_TRUE(evalBool("isequal(All.A, A) && isequal(All.Z, Z) && isequal(All.L, L);"));
    EXPECT_TRUE(evalBool("isempty(All.E) && isequal(size(All.E), [0, 5]);"));
    EXPECT_EQ(evalString("All.TX;"), "Привет MAT v7.3");
    EXPECT_TRUE(evalBool("All.C{1} == (int64(-9007199254740992) - int64(3)) && isequal(size(All.C{2}), [0, 5]) && All.C{3}.k == 42;"));
    EXPECT_TRUE(evalBool("All.SA(1).id == 10 && All.SA(2).id == 20 && strcmp(All.SA(2).name, 'second');"));
    EXPECT_TRUE(evalBool("isequal(All.appended_val, single([1.5, 2.5, 3.5]));"));
    EXPECT_TRUE(evalBool("isequal(VLoaded.A, A) && VLoaded.SA(2).id == 20;"));
}

TEST_P(Hdf5Test, LowLevelExtendedParityCopyVisitHyperslabAndPlists)
{
    TempPathGuard srcGuard(tempH5Path("numkit_parity_src.h5"));
    TempPathGuard dstGuard(tempH5Path("numkit_parity_dst.h5"));
    engine.setVariable("p_src", Value::fromString(srcGuard.path.c_str()));
    engine.setVariable("p_dst", Value::fromString(dstGuard.path.c_str()));

    eval(R"(
        f1 = H5F.create(p_src, 'H5F_ACC_TRUNC');
        intent_rw = H5F.get_intent(f1);
        fspace0 = H5F.get_freespace(f1);
        mdc = H5F.get_mdc_config(f1);
        H5F.set_mdc_config(f1, mdc);

        % Create nested hierarchy + chunked deflate dataset + attributes + comment
        g1 = H5G.create(f1, 'exp');
        H5O.set_comment(g1, 'Experiment root group');
        cmt_g1 = H5O.get_comment(g1);

        sp = H5S.create_simple(2, [3 4], [-1 4]);
        dcpl = H5P.create('H5P_DATASET_CREATE');
        H5P.set_chunk(dcpl, [2 2]);
        H5P.set_deflate(dcpl, 6);
        H5P.set_fletcher32(dcpl);
        [f_flags, f_cd, ~, ~] = H5P.get_filter_by_id(dcpl, 'H5Z_FILTER_DEFLATE');
        H5P.modify_filter(dcpl, 'H5Z_FILTER_DEFLATE', 0, [4]);
        H5P.remove_filter(dcpl, 'H5Z_FILTER_FLETCHER32');
        nfilt_after = H5P.get_nfilters(dcpl);
        filt_avail = H5P.all_filters_avail(dcpl);

        % Generic custom properties on H5P
        H5P.set(dcpl, 'user_tag', 777);
        has_utag = H5P.exist(dcpl, 'user_tag');
        utag_val = H5P.get(dcpl, 'user_tag');

        d1 = H5D.create(g1, 'signal', 'H5T_IEEE_F64LE', sp, dcpl);
        sp_stat_before = H5D.get_space_status(d1);
        M = reshape(1:12, [4, 3]);
        H5D.write(d1, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', M);
        sp_stat_after = H5D.get_space_status(d1);
        H5D.extend(d1, [5 4]);

        % H5F open object tracking
        open_dsets = H5F.get_obj_count(f1, 'H5F_OBJ_DATASET');
        [n_ids, reopened_d] = H5F.get_obj_ids(f1, 'H5F_OBJ_DATASET', 10);
        H5D.close(reopened_d);

        % Attributes + H5A.open_idx + H5A.iterate
        asp = H5S.create('H5S_SCALAR');
        a1 = H5A.create(d1, 'alpha', 'H5T_IEEE_F64LE', asp, 'H5P_DEFAULT');
        H5A.write(a1, 'H5ML_DEFAULT', 1.25);
        H5A.close(a1);
        a2 = H5A.create(d1, 'beta', 'H5T_IEEE_F64LE', asp, 'H5P_DEFAULT');
        H5A.write(a2, 'H5ML_DEFAULT', 2.75);
        H5A.close(a2);
        H5S.close(asp);

        a_idx0 = H5A.open_idx(d1, 0);
        a0_nm = H5A.get_name(a_idx0);
        H5A.close(a_idx0);
        [ast, astop, asum] = H5A.iterate(d1, 'H5_INDEX_NAME', 'H5_ITER_INC', 0, ...
            @(obj, nm, inf, acc) deal(0, acc + inf.data_size), 0);

        % H5S regular hyperslab, blocklist, pointlist & extent_copy + H5D.fill
        sp2 = H5S.create('H5S_SCALAR');
        H5S.extent_copy(sp2, sp);
        H5S.select_hyperslab(sp2, 'H5S_SELECT_SET', [1 1], [1 1], [1 1], [2 3]);
        is_reg = H5S.is_regular_hyperslab(sp2);
        [hs_st, hs_str, hs_cnt, hs_blk] = H5S.get_regular_hyperslab(sp2);
        nblks = H5S.get_select_hyper_nblocks(sp2);
        blist = H5S.get_select_hyper_blocklist(sp2, 0, nblks);
        filled = H5D.fill(99, 'H5T_NATIVE_DOUBLE', zeros(4, 3), 'H5T_NATIVE_DOUBLE', sp2);

        H5S.select_elements(sp2, 'H5S_SELECT_SET', [0 2; 1 3]);
        nelem_pts = H5S.get_select_elem_npoints(sp2);
        plist = H5S.get_select_elem_pointlist(sp2, 0, 2);
        H5S.close(sp2);

        % H5T float fields, ebias, detect_class, get_native_type + H5ML.sizeof
        tf = H5T.copy('H5T_IEEE_F64BE');
        [spos, epos, esize, mpos, msize] = H5T.get_fields(tf);
        ebias = H5T.get_ebias(tf);
        tnat = H5T.get_native_type(tf);
        nat_ord = H5T.get_order(tnat);
        has_flt = H5T.detect_class(tf, 'H5T_FLOAT');
        sz_st = H5ML.sizeof(struct('x', double(1), 'y', int32(2)));
        H5T.close(tnat);
        H5T.close(tf);

        % Cross-file H5O.copy + H5L.visit + H5O.visit2
        f2 = H5F.create(p_dst, 'H5F_ACC_TRUNC');
        H5O.copy(f1, 'exp', f2, 'exp_copy', 'H5P_DEFAULT', 'H5P_DEFAULT');
        [~, lvisit_names] = H5L.visit(f2, 'H5_INDEX_NAME', 'H5_ITER_INC', ...
            @(g, nm, acc) deal(0, [acc, {nm}]), {});
        [~, ovisit_cnt] = H5O.visit2(f2, 'H5_INDEX_NAME', 'H5_ITER_INC', ...
            @(g, nm, acc) deal(0, acc + 1), 0, 'H5O_INFO_ALL');
        copied_cmt = H5O.get_comment_by_name(f2, 'exp_copy');
        d_copied = H5O.open_by_idx(f2, 'exp_copy', 'H5_INDEX_NAME', 'H5_ITER_INC', 0);
        copied_alpha = h5readatt(p_dst, '/exp_copy/signal', 'alpha');
        copied_data = H5D.read(d_copied);
        H5D.close(d_copied);

        % VDS + EFL property introspection roundtrip
        dcpl_efl = H5P.create('H5P_DATASET_CREATE');
        H5P.set_external(dcpl_efl, 'ext_raw.bin', 64, 1024);
        efl_cnt = H5P.get_external_count(dcpl_efl);
        [efl_nm, efl_off, efl_sz] = H5P.get_external(dcpl_efl, 0);
        H5P.close(dcpl_efl);

        H5F.close(f2);
        H5P.close(dcpl);
        H5D.close(d1);
        H5S.close(sp);
        H5G.close(g1);
        H5F.close(f1);
    )");

    EXPECT_DOUBLE_EQ(evalScalar("intent_rw;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("fspace0;"), 0.0);
    EXPECT_EQ(evalString("cmt_g1;"), "Experiment root group");
    EXPECT_DOUBLE_EQ(evalScalar("f_cd(1);"), 6.0);
    EXPECT_DOUBLE_EQ(evalScalar("nfilt_after;"), 1.0);
    EXPECT_TRUE(evalBool("filt_avail;"));
    EXPECT_DOUBLE_EQ(evalScalar("has_utag;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("utag_val;"), 777.0);
    EXPECT_DOUBLE_EQ(evalScalar("sp_stat_before;"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("sp_stat_after;"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("open_dsets;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("n_ids;"), 1.0);
    EXPECT_EQ(evalString("a0_nm;"), "alpha");
    EXPECT_DOUBLE_EQ(evalScalar("asum;"), 16.0);
    EXPECT_DOUBLE_EQ(evalScalar("is_reg;"), 1.0);
    EXPECT_TRUE(evalBool("isequal(hs_st, [1 1]) && isequal(hs_blk, [2 3]);"));
    EXPECT_TRUE(evalBool("isequal(blist, [1 2; 1 3]);"));
    EXPECT_DOUBLE_EQ(evalScalar("sum(filled(:));"), 6.0 * 99.0);
    EXPECT_DOUBLE_EQ(evalScalar("nelem_pts;"), 2.0);
    EXPECT_TRUE(evalBool("isequal(plist, [0 2; 1 3]);"));
    EXPECT_DOUBLE_EQ(evalScalar("spos;"), 63.0);
    EXPECT_DOUBLE_EQ(evalScalar("esize;"), 11.0);
    EXPECT_DOUBLE_EQ(evalScalar("msize;"), 52.0);
    EXPECT_DOUBLE_EQ(evalScalar("ebias;"), 1023.0);
    EXPECT_DOUBLE_EQ(evalScalar("nat_ord;"), 0.0);
    EXPECT_TRUE(evalBool("has_flt;"));
    EXPECT_DOUBLE_EQ(evalScalar("sz_st;"), 12.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(lvisit_names);"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("ovisit_cnt;"), 3.0);
    EXPECT_EQ(evalString("copied_cmt;"), "Experiment root group");
    EXPECT_DOUBLE_EQ(evalScalar("copied_alpha;"), 1.25);
    EXPECT_TRUE(evalBool("isequal(size(copied_data), [4, 5]) && isequal(copied_data(1:4, 1:3), M);"));
    EXPECT_DOUBLE_EQ(evalScalar("efl_cnt;"), 1.0);
    EXPECT_EQ(evalString("efl_nm;"), "ext_raw.bin");
    EXPECT_DOUBLE_EQ(evalScalar("efl_off;"), 64.0);
    EXPECT_DOUBLE_EQ(evalScalar("efl_sz;"), 1024.0);
}

TEST_P(Hdf5Test, HighAndLowLevelOverloadsMountCustomFilterAndTextEncoding)
{
    TempPathGuard highGuard(tempH5Path("numkit_overloads_high.h5"));
    TempPathGuard parentGuard(tempH5Path("numkit_mount_parent.h5"));
    TempPathGuard childGuard(tempH5Path("numkit_mount_child.h5"));
    engine.setVariable("f_high", Value::fromString(highGuard.path.c_str()));
    engine.setVariable("f_parent", Value::fromString(parentGuard.path.c_str()));
    engine.setVariable("f_child", Value::fromString(childGuard.path.c_str()));

    eval(R"(
        % 1. h5create with CustomFilterID (5 = N-bit), CustomFilterParameters (6 = ScaleOffset),
        %    SZIPEncodingMethod + SZIPPixelsPerBlock, and VLen string FillValue!
        h5create(f_high, '/nbit_dset', [4 4], 'Datatype', 'int32', 'ChunkSize', [2 2], 'CustomFilterID', 5);
        M_nb = int32(reshape(1:16, 4, 4));
        h5write(f_high, '/nbit_dset', M_nb);
        M_nb_rt = h5read(f_high, '/nbit_dset');

        h5create(f_high, '/so_dset', [4 4], 'Datatype', 'int32', 'ChunkSize', [2 2], ...
                 'CustomFilterID', 6, 'CustomFilterParameters', [2 0]);
        h5write(f_high, '/so_dset', M_nb);
        M_so_rt = h5read(f_high, '/so_dset');

        h5create(f_high, '/szip_dset', [4 4], 'ChunkSize', [2 2], ...
                 'SZIPEncodingMethod', 'nearestneighbor', 'SZIPPixelsPerBlock', 8);
        h5write(f_high, '/szip_dset', magic(4));
        M_sz_rt = h5read(f_high, '/szip_dset');
        inf_sz = h5info(f_high, '/szip_dset');

        h5create(f_high, '/str_fv', [1 4], 'Datatype', 'string', 'ChunkSize', [1 2], 'FillValue', "missing");
        h5write(f_high, '/str_fv', ["alpha", "beta"], [1 1], [1 2]);
        str_rt = h5read(f_high, '/str_fv');
        inf_str = h5info(f_high, '/str_fv');
        fv_meta = inf_str.FillValue;

        % 2. TextEncoding overloads on H5A.get_name, H5I.get_name, H5R.get_name,
        %    H5L.get_val, H5L.get_name_by_idx, plus 4-arg H5T.array_create
        fid = H5F.create(f_parent, 'H5F_ACC_TRUNC', 'H5P_DEFAULT', 'H5P_DEFAULT');
        g_mnt = H5G.create(fid, '/mnt');
        sp1 = H5S.create('H5S_SCALAR');
        a1 = H5A.create(g_mnt, 'label_utf8', 'H5T_NATIVE_DOUBLE', sp1, 'H5P_DEFAULT');
        H5A.write(a1, 'H5ML_DEFAULT', 42);
        a_nm = H5A.get_name(a1, 'TextEncoding', 'UTF-8');
        i_nm = H5I.get_name(g_mnt, 'TextEncoding', 'UTF-8');

        H5L.create_soft('/mnt', fid, '/soft_to_mnt', 'H5P_DEFAULT', 'H5P_DEFAULT');
        soft_cell = H5L.get_val(fid, '/soft_to_mnt', 'H5P_DEFAULT', 'TextEncoding', 'UTF-8');
        idx_nm = H5L.get_name_by_idx(fid, '/', 'H5_INDEX_NAME', 'H5_ITER_INC', 0, 'H5P_DEFAULT', 'TextEncoding', 'UTF-8');

        oref = H5R.create(fid, '/mnt', 'H5R_OBJECT', -1);
        ref_nm = H5R.get_name(fid, 'H5R_OBJECT', oref, 'TextEncoding', 'UTF-8');

        arr_t4 = H5T.array_create('H5T_NATIVE_INT', 2, [3 4], [0 1]);
        [arr_rk, arr_dims] = H5T.get_array_dims(arr_t4);
        H5T.close(arr_t4);
        H5A.close(a1);
        H5S.close(sp1);

        % 3. Transparent H5F.mount / H5F.unmount path traversal
        fc = H5F.create(f_child, 'H5F_ACC_TRUNC', 'H5P_DEFAULT', 'H5P_DEFAULT');
        spc = H5S.create_simple(1, 3, 3);
        dc = H5D.create(fc, '/child_vec', 'H5T_IEEE_F64LE', spc, 'H5P_DEFAULT');
        H5D.write(dc, 'H5ML_DEFAULT', 'H5S_ALL', 'H5S_ALL', 'H5P_DEFAULT', [10; 20; 30]);
        H5D.close(dc);
        H5S.close(spc);

        H5F.mount(fid, 'mnt', fc, 'H5P_DEFAULT');
        ginfo_mnt = H5G.get_info(g_mnt);
        mnt_exists = H5L.exists(fid, '/mnt/child_vec', 'H5P_DEFAULT');

        dm = H5D.open(fid, '/mnt/child_vec');
        mnt_vals = H5D.read(dm);
        H5D.close(dm);

        om = H5O.open(fid, '/mnt/child_vec', 'H5P_DEFAULT');
        mnt_vals2 = H5D.read(om);
        H5O.close(om);

        H5F.unmount(fid, 'mnt');
        mnt_exists_after = H5L.exists(fid, '/mnt/child_vec', 'H5P_DEFAULT');

        H5F.close(fc);
        H5G.close(g_mnt);
        H5F.close(fid);
    )");

    EXPECT_TRUE(evalBool("isequal(M_nb_rt, M_nb);"));
    EXPECT_TRUE(evalBool("isequal(M_so_rt, M_nb);"));
    EXPECT_TRUE(evalBool("isequal(M_sz_rt, magic(4));"));
    EXPECT_EQ(evalString("inf_sz.Filters(1).Name;"), "szip");
    EXPECT_EQ(evalString("fv_meta;"), "missing");
    EXPECT_TRUE(evalBool("str_rt(1) == \"alpha\" && str_rt(2) == \"beta\" && str_rt(3) == \"missing\" && str_rt(4) == \"missing\";"));

    EXPECT_EQ(evalString("a_nm;"), "label_utf8");
    EXPECT_EQ(evalString("i_nm;"), "/mnt");
    EXPECT_EQ(evalString("soft_cell{1};"), "/mnt");
    EXPECT_EQ(evalString("idx_nm;"), "mnt");
    EXPECT_EQ(evalString("ref_nm;"), "/mnt");
    EXPECT_DOUBLE_EQ(evalScalar("arr_rk;"), 2.0);
    EXPECT_TRUE(evalBool("isequal(arr_dims, [3 4]);"));

    EXPECT_TRUE(evalBool("ginfo_mnt.mounted;"));
    EXPECT_DOUBLE_EQ(evalScalar("mnt_exists;"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("sum(mnt_vals(:));"), 60.0);
    EXPECT_DOUBLE_EQ(evalScalar("sum(mnt_vals2(:));"), 60.0);
    EXPECT_DOUBLE_EQ(evalScalar("mnt_exists_after;"), 0.0);
}

INSTANTIATE_DUAL(Hdf5Test);
