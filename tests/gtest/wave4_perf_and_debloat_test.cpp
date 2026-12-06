#include <keel/core.h>
#include <keel/math.h>
#include <keel/smart_ptr.h>
#include "dual_engine_fixture.hpp"
#include <numkit/sys/vfs.hpp>

#include <chrono>
#include <cmath>
#include <unordered_map>

namespace {

using namespace numkit;

class CountingMemoryFS : public VirtualFS
{
public:
    struct Entry {
        std::string content;
        keel::i64 mtime = 1000;
        keel::i64 mtimeNs = 1000000000000LL;
    };

    explicit CountingMemoryFS(std::string fsName) : name_(std::move(fsName)) {}

    keel::String name() const override { return keel::String::from(name_); }

    void put(const std::string &path, std::string content, keel::i64 mtime, keel::i64 mtimeNs)
    {
        files_[norm(path)] = Entry{std::move(content), mtime, mtimeNs};
    }

    keel::String readFile(keel::StringRef path) override
    {
        const std::string p(path);
        auto it = files_.find(norm(p));
        if (it == files_.end())
            throw std::runtime_error("file not found: " + p);
        ++readCount;
        return keel::String::from(it->second.content);
    }

    void writeFile(keel::StringRef path, keel::StringRef content) override
    {
        auto &e = files_[norm(std::string(path))];
        e.content.assign(content.data(), content.size());
        ++e.mtimeNs;
    }

    bool exists(keel::StringRef path) override
    {
        const std::string p = norm(std::string(path));
        if (files_.count(p))
            return true;
        const std::string prefix = p + "/";
        for (const auto &kv : files_) {
            if (kv.first.rfind(prefix, 0) == 0)
                return true;
        }
        return false;
    }

    keel::Array<DirEntry> listDir(keel::StringRef path) override
    {
        const std::string dir = norm(std::string(path));
        const std::string prefix = dir.empty() ? "" : (dir + "/");
        keel::Array<DirEntry> out;
        for (const auto &kv : files_) {
            if (kv.first.rfind(prefix, 0) == 0) {
                std::string rest = kv.first.substr(prefix.size());
                if (rest.find('/') == std::string::npos && !rest.empty())
                    out.push_back(DirEntry{keel::String::from(rest), false});
            }
        }
        return out;
    }

    keel::Optional<FileStat> stat(keel::StringRef path) override
    {
        ++statCount;
        const std::string p = norm(std::string(path));
        auto it = files_.find(p);
        if (it != files_.end()) {
            FileStat st;
            st.size = static_cast<keel::i64>(it->second.content.size());
            st.mtime = it->second.mtime;
            st.mtimeNs = it->second.mtimeNs;
            st.kind = FileStat::Kind::File;
            return st;
        }
        if (exists(p)) {
            FileStat st;
            st.kind = FileStat::Kind::Directory;
            return st;
        }
        return keel::kNullOpt;
    }

    int readCount = 0;
    int statCount = 0;

private:
    static std::string norm(const std::string &p)
    {
        std::string s = p;
        while (s.size() > 1 && s.back() == '/')
            s.pop_back();
        return s;
    }

    std::string name_;
    std::unordered_map<std::string, Entry> files_;
};

class Wave4PerfTest : public m_test::DualEngineTest {};

TEST_P(Wave4PerfTest, NestedStructAndCellInPlaceMutationLinearTimeAndCowSafe)
{
    // 1. O(N) in-place nested mutation on unshared struct field and cell element
    eval(R"(
        function [s1, s2, s3] = run_nested()
            st = struct('arr', zeros(1, 3000));
            for i = 1:3000
                st.arr(i) = i;
            end
            s1 = sum(st.arr);

            c = {zeros(1, 3000)};
            for i = 1:3000
                c{1}(i) = 2 * i;
            end
            s2 = sum(c{1});

            deep = struct('a', struct('b', zeros(1, 1000)));
            for i = 1:1000
                deep.a.b(i) = i;
            end
            s3 = sum(deep.a.b);
        end
        [ans1, ans2, ans3] = run_nested();
    )");
    EXPECT_DOUBLE_EQ(getVar("ans1"), 3000.0 * 3001.0 / 2.0);
    EXPECT_DOUBLE_EQ(getVar("ans2"), 3000.0 * 3001.0);
    EXPECT_DOUBLE_EQ(getVar("ans3"), 1000.0 * 1001.0 / 2.0);

    // 2. COW preservation when struct, leaf array, or cell is aliased
    eval(R"(
        s = struct('arr', [10 20 30]);
        t = s;
        leaf = s.arr;
        s.arr(2) = 99;

        c = {[4 5 6]};
        d = c;
        cleaf = c{1};
        c{1}(3) = 88;
    )");
    EXPECT_DOUBLE_EQ(evalScalar("s.arr(2)"), 99.0);
    EXPECT_DOUBLE_EQ(evalScalar("t.arr(2)"), 20.0);
    EXPECT_DOUBLE_EQ(evalScalar("leaf(2)"), 20.0);
    EXPECT_DOUBLE_EQ(evalScalar("c{1}(3)"), 88.0);
    EXPECT_DOUBLE_EQ(evalScalar("d{1}(3)"), 6.0);
    EXPECT_DOUBLE_EQ(evalScalar("cleaf(3)"), 6.0);
}

TEST_P(Wave4PerfTest, NestedMutationExceptionRollbackLeavesContainerUntouched)
{
    eval(R"(
        function [len1, v1, len2, v2, clen, cv] = test_rollback()
            s = struct('arr', [10 20 30]);
            try
                s.arr(0) = 99;
            catch
            end
            len1 = numel(s.arr);
            v1 = s.arr(1) + s.arr(2) + s.arr(3);

            try
                s.arr(1:6) = [1 2];
            catch
            end
            len2 = numel(s.arr);
            v2 = s.arr(1) + s.arr(2) + s.arr(3);

            c = {[7 8 9]};
            try
                c{1}(1:5) = [1 2];
            catch
            end
            clen = numel(c{1});
            cv = c{1}(1) + c{1}(2) + c{1}(3);
        end
        [len1, v1, len2, v2, clen, cv] = test_rollback();
    )");
    EXPECT_DOUBLE_EQ(getVar("len1"), 3.0);
    EXPECT_DOUBLE_EQ(getVar("v1"), 60.0);
    EXPECT_DOUBLE_EQ(getVar("len2"), 3.0);
    EXPECT_DOUBLE_EQ(getVar("v2"), 60.0);
    EXPECT_DOUBLE_EQ(getVar("clen"), 3.0);
    EXPECT_DOUBLE_EQ(getVar("cv"), 24.0);
}

TEST_P(Wave4PerfTest, DynamicCellAndStructEndPlusOneGrowthIsAmortizedLinear)
{
    eval(R"(
        function [nc, csum, ns, ssum] = test_grow()
            c = {};
            for i = 1:2500
                c{end+1} = i;
            end
            nc = numel(c);
            csum = c{1} + c{2500};

            s = struct('x', {});
            for i = 1:1500
                s(end+1).x = i * 3;
            end
            ns = numel(s);
            ssum = s(1).x + s(1500).x;
        end
        [nc, csum, ns, ssum] = test_grow();
    )");
    EXPECT_DOUBLE_EQ(getVar("nc"), 2500.0);
    EXPECT_DOUBLE_EQ(getVar("csum"), 2501.0);
    EXPECT_DOUBLE_EQ(getVar("ns"), 1500.0);
    EXPECT_DOUBLE_EQ(getVar("ssum"), 4503.0);
}

TEST_P(Wave4PerfTest, CallMultiInlineCacheAndRedefinitionInvalidation)
{
    eval(R"(
        function [a, b] = pair_fn(x)
            a = x + 1;
            b = x * 2;
        end
        function total = driver(n)
            total = 0;
            for k = 1:n
                [u, v] = pair_fn(k);
                [mx, idx] = max([u, v]);
                total = total + mx + idx;
            end
        end
        r1 = driver(1000);
    )");
    // For k=1: u=2, v=2 -> mx=2, idx=1 (3). For k>=2: v=2*k > k+1 -> mx=2*k, idx=2.
    // Sum_{k=1..1000}: k=1 gives 3; k=2..1000 gives sum(2*k + 2) = 2*(1000*1001/2 - 1) + 2*999 = 1002996.
    // Total = 1002999.
    EXPECT_DOUBLE_EQ(getVar("r1"), 1002999.0);

    // Redefine pair_fn and verify inline cache epoch invalidates stale target!
    eval(R"(
        function [a, b] = pair_fn(x)
            a = x + 10;
            b = x + 20;
        end
        r2 = driver(5);
    )");
    // For k=1..5: b = k+20 > k+10 -> mx = k+20, idx = 2 -> sum_{k=1..5}(k + 22) = 15 + 110 = 125.
    EXPECT_DOUBLE_EQ(getVar("r2"), 125.0);
}

TEST_P(Wave4PerfTest, FuseEwiseEvaluatesSideEffectingOperandExactlyOnce)
{
    eval(R"(
        function y = counted_vec(n)
            persistent calls;
            if isempty(calls)
                calls = 0;
            end
            calls = calls + 1;
            if n == 0
                y = calls;
            else
                y = 1:n;
            end
        end
        function [c_small, c_large, diff_small, diff_large] = run_fuse_check()
            % N = 16 declines fusion (< 1024) and runs fallback path
            a = sin(counted_vec(16)) + cos(1:16);
            c_small = counted_vec(0) - 1;
            ref_a = sin(1:16) + cos(1:16);
            diff_small = max(abs(a - ref_a));

            % N = 2048 triggers fusion kernel
            b = sin(counted_vec(2048)) + cos(1:2048);
            c_large = counted_vec(0) - 3;
            ref_b = sin(1:2048) + cos(1:2048);
            diff_large = max(abs(b - ref_b));
        end
        [c_small, c_large, diff_small, diff_large] = run_fuse_check();
    )");
    EXPECT_DOUBLE_EQ(getVar("c_small"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("c_large"), 1.0);
    EXPECT_LT(getVar("diff_small"), 1e-12);
    EXPECT_LT(getVar("diff_large"), 1e-12);
}

TEST_P(Wave4PerfTest, MFileCacheUsesMtimeWithoutReReadingFileOnEveryEval)
{
    auto fs = keel::make_unique<CountingMemoryFS>("memw4");
    CountingMemoryFS *fsPtr = fs.get();
    fsPtr->put("/pkg/triple_val.m",
               "function y = triple_val(x)\n    y = 3 * x;\nend\n",
               /*mtime=*/1700000000,
               /*mtimeNs=*/1700000000111222333LL);
    engine.registerVirtualFS(std::move(fs));
    engine.addPath("memw4:/pkg");

    EXPECT_DOUBLE_EQ(evalScalar("triple_val(7)"), 21.0);
    EXPECT_EQ(fsPtr->readCount, 1);

    // Repeated top-level eval() calls run refreshStaleMFiles() — must NOT re-read file!
    for (int i = 1; i <= 5; ++i) {
        EXPECT_DOUBLE_EQ(evalScalar("triple_val(" + std::to_string(i) + ")"), 3.0 * i);
    }
    EXPECT_EQ(fsPtr->readCount, 1);

    // Sub-second overwrite (same second mtime, updated mtimeNs, same file length!)
    fsPtr->put("/pkg/triple_val.m",
               "function y = triple_val(x)\n    y = 9 * x;\nend\n",
               /*mtime=*/1700000000,
               /*mtimeNs=*/1700000000111222999LL);
    EXPECT_DOUBLE_EQ(evalScalar("triple_val(7)"), 63.0);
    EXPECT_EQ(fsPtr->readCount, 2);
}

TEST_P(Wave4PerfTest, BareScriptInvocationByName)
{
    auto fs = keel::make_unique<CountingMemoryFS>("memscr");
    fs->put("/scripts/seed_vars.m",
            "a = 17;\nb = 25;\n",
            /*mtime=*/1700000000,
            /*mtimeNs=*/1700000000000000000LL);
    engine.registerVirtualFS(std::move(fs));
    engine.addPath("memscr:/scripts");

    // Calling a .m script by bare statement must execute with nargout=0 and
    // populate the caller's workspace (regression for compiler.cpp compileExprStmt).
    eval("seed_vars;\nc = a + b;");
    EXPECT_DOUBLE_EQ(getVar("c"), 42.0);
    // Calling a script as a function with a return target must still throw.
    EXPECT_THROW(eval("x = seed_vars;"), std::exception);
}

TEST_P(Wave4PerfTest, ComplexAndSingleMtimesPlusFastMatrixPower)
{
    // Complex GEMM (80x70 * 70x65 triggers SIMD tiled GemmComplexKernel)
    eval(R"(
        rng(42);
        A = randn(80, 70) + 1i * randn(80, 70);
        B = randn(70, 65) + 1i * randn(70, 65);
        C = A * B;
        % Verify against real/imag decomposition
        C_ref = (real(A)*real(B) - imag(A)*imag(B)) + 1i * (real(A)*imag(B) + imag(A)*real(B));
        err_cplx = max(abs(C(:) - C_ref(:)));

        As = single(randn(64, 48));
        Bs = single(randn(48, 50));
        Cs = As * Bs;
        Cs_ref = single(double(As) * double(Bs));
        err_sng = double(max(abs(Cs(:) - Cs_ref(:))));

        % O(log n) binary matrix exponentiation: 10^9 shear power
        M = [1, 2; 0, 1]^1000000000;
        m12 = M(1, 2);
        Minv = [2, 0; 0, 4]^(-5);
        minv22 = Minv(2, 2);
    )");
    EXPECT_LT(getVar("err_cplx"), 1e-11);
    EXPECT_LT(getVar("err_sng"), 1e-4);
    EXPECT_DOUBLE_EQ(getVar("m12"), 2000000000.0);
    EXPECT_NEAR(getVar("minv22"), keel::pow(4.0, -5.0), 1e-15);
}

TEST_P(Wave4PerfTest, QzDecompositionGeneralAndSingularBForNGe4)
{
    eval(R"(
        rng(123);
        A = randn(5, 5);
        B = randn(5, 5);
        [AA, BB, Q, Z] = qz(A, B);
        res_a = norm(Q * A * Z - AA, 'fro');
        res_b = norm(Q * B * Z - BB, 'fro');
        orth_q = norm(Q * Q' - eye(5), 'fro');
        orth_z = norm(Z * Z' - eye(5), 'fro');
        strict_lower_b = norm(tril(BB, -1), 'fro');
        strict_lower2_a = norm(tril(AA, -2), 'fro');

        % Singular B (row/col zero) for n = 4
        As = [2 1 0 3; -1 4 2 1; 0 1 3 -2; 1 -1 2 5];
        Bs = [1 2 0 1; 0 0 0 0; 0 3 1 -1; 0 1 2 4];
        [AAs, BBs, Qs, Zs] = qz(As, Bs);
        sres_a = norm(Qs * As * Zs - AAs, 'fro');
        sres_b = norm(Qs * Bs * Zs - BBs, 'fro');
        slower_b = norm(tril(BBs, -1), 'fro');
    )");
    EXPECT_LT(getVar("res_a"), 1e-9);
    EXPECT_LT(getVar("res_b"), 1e-9);
    EXPECT_LT(getVar("orth_q"), 1e-10);
    EXPECT_LT(getVar("orth_z"), 1e-10);
    EXPECT_LT(getVar("strict_lower_b"), 1e-9);
    EXPECT_LT(getVar("strict_lower2_a"), 1e-9);

    EXPECT_LT(getVar("sres_a"), 1e-9);
    EXPECT_LT(getVar("sres_b"), 1e-9);
    EXPECT_LT(getVar("slower_b"), 1e-9);
}

TEST_P(Wave4PerfTest, EigRepeatedEigenvaluesGeneralizedSingularBAndPolyAndCholupdate)
{
    eval(R"(
        % Non-symmetric matrix with repeated diagonalizable eigenvalue 5 (multiplicity 2)
        S = [1 2 0 1; 0 3 1 -1; 1 0 2 2; -1 1 0 3];
        A = S * diag([5, 5, -2, 3]) / S;
        [V, D] = eig(A);
        eig_res = norm(A * V - V * D, 'fro');
        eig_rank = rank(V, 1e-7);

        % Generalized eig(A, B) with singular B
        Ag = [4 1 0; 1 3 1; 0 1 2];
        Bg = [2 0 0; 0 0 0; 0 0 4];
        [Vg, Dg] = eig(Ag, Bg);
        % Finite generalized eigenvalues must satisfy Ag*v = lambda*Bg*v
        gen_err = 0;
        finite_cnt = 0;
        for j = 1:3
            lam = Dg(j, j);
            if isfinite(lam)
                finite_cnt = finite_cnt + 1;
                gen_err = max(gen_err, norm(Ag * Vg(:, j) - lam * Bg * Vg(:, j)));
            end
        end

        % O(n^3) characteristic polynomial via eigenvalues
        p = poly(diag(1:10));
        p0 = p(1);
        p1 = p(2);
        p10 = p(11);

        % O(n^2) Givens cholupdate ('+' and '-')
        M = [9 3 1 2; 3 8 2 1; 1 2 7 2; 2 1 2 6];
        R = chol(M);
        x = [1.0; -0.5; 0.8; 0.3];
        Rp = cholupdate(R, x, '+');
        Rm = cholupdate(R, x, '-');
        chol_up_err = norm(Rp' * Rp - (M + x * x'), 'fro');
        chol_dn_err = norm(Rm' * Rm - (M - x * x'), 'fro');
        chol_tri_err = norm(tril(Rm, -1), 'fro');

        chol_threw = 0;
        try
            cholupdate(R, [100; 0; 0; 0], '-');
        catch
            chol_threw = 1;
        end
    )");
    EXPECT_LT(getVar("eig_res"), 1e-10);
    EXPECT_DOUBLE_EQ(getVar("eig_rank"), 4.0);
    EXPECT_DOUBLE_EQ(getVar("finite_cnt"), 2.0);
    EXPECT_LT(getVar("gen_err"), 1e-10);

    EXPECT_NEAR(getVar("p0"), 1.0, 1e-12);
    EXPECT_NEAR(getVar("p1"), -55.0, 1e-9);
    EXPECT_NEAR(getVar("p10"), 3628800.0, 1e-4);

    EXPECT_LT(getVar("chol_up_err"), 1e-11);
    EXPECT_LT(getVar("chol_dn_err"), 1e-11);
    EXPECT_DOUBLE_EQ(getVar("chol_tri_err"), 0.0);
    EXPECT_DOUBLE_EQ(getVar("chol_threw"), 1.0);
}

TEST_P(Wave4PerfTest, CoreEngineDebloatedOfAlienCommAndDspSystemObjects)
{
    EXPECT_EQ(engine.findClass("comm.OFDMModulator"), nullptr);
    EXPECT_EQ(engine.findClass("comm.QPSKModulator"), nullptr);
    EXPECT_EQ(engine.findClass("comm.SymbolSynchronizer"), nullptr);
    EXPECT_EQ(engine.findClass("dsp.FIRInterpolator"), nullptr);
    EXPECT_EQ(engine.findClass("dsp.IIRFilter"), nullptr);
    EXPECT_FALSE(engine.hasFunction("eyediagram"));
    EXPECT_FALSE(engine.hasFunction("scatterplot"));
    EXPECT_FALSE(engine.hasFunction("iqimbal"));
}

TEST_P(Wave4PerfTest, DirectGatherBroadcastAndComplexFusionFastPaths)
{
    eval(R"(
        % 1. Direct DOUBLE(DOUBLE_ARRAY) gather: matrix shape, vector shape, complex narrowing, errors.
        sig = (1:100)' * 0.5;
        idx_mat = (1:8)' + (0:4) * 10;
        g_mat = sig(idx_mat);
        g_mat_ok = isequal(size(g_mat), [8, 5]) && max(abs(g_mat(:) - idx_mat(:) * 0.5)) == 0;

        idx_row = [3, 7, 11, 2, 99];
        g_vec = sig(idx_row);
        g_vec_ok = isequal(size(g_vec), [5, 1]) && max(abs(g_vec - idx_row' * 0.5)) == 0;

        row_src = (1:20) * 2.0;
        g_rvec = row_src([4; 1; 9]);
        g_rvec_ok = isequal(size(g_rvec), [1, 3]) && isequal(g_rvec, [8, 2, 18]);

        z_src = [1 + 0i, 2 + 0i, 3 + 4i, 5 + 0i];
        gz_real = z_src([1, 2, 4]);
        gz_cplx = z_src([1, 3; 2, 4]);
        g_cplx_ok = isreal(gz_real) && ~isreal(gz_cplx) && isequal(size(gz_cplx), [2, 2]) && gz_cplx(1, 2) == (3 + 4i);

        g_err_oob = 0;
        try, tmp = sig([1, 2, 101]); catch, g_err_oob = 1; end
        g_err_frac = 0;
        try, tmp = sig([1, 2.5, 3]); catch, g_err_frac = 1; end
        g_err_nan = 0;
        try, tmp = sig([1, NaN, 3]); catch, g_err_nan = 1; end

        % 2. SIMD 2D column/row/scalar broadcast (incl. outR==2 flat path).
        A2 = reshape(1:66, 2, 33) * 1.0;
        b2 = [2.0; 5.0];
        q2 = A2 ./ b2;
        q2_ref = [A2(1, :) / 2.0; A2(2, :) / 5.0];
        bc_r2_err = max(abs(q2(:) - q2_ref(:)));

        Mbig = reshape(1:1024, 64, 16) * 0.25;
        wcol = (1:64)' * 0.1;
        wrow = (1:16) * 0.3;
        bc_col_err = max(max(abs((Mbig .* wcol) - (Mbig .* repmat(wcol, 1, 16)))));
        bc_row_err = max(max(abs((Mbig - wrow) - (Mbig - repmat(wrow, 64, 1)))));

        % 3. Direct dim=1 sum and mean (R=2, R=3, R=128).
        s2_err = max(abs(sum(A2, 1) - (A2(1, :) + A2(2, :))));
        M3 = reshape(1:90, 3, 30) * 1.0;
        s3_err = max(abs(sum(M3, 1) - (M3(1, :) + M3(2, :) + M3(3, :))));
        M128 = reshape(1:384, 128, 3) * 0.5;
        m128_err = max(abs(mean(M128, 1) - [mean(M128(:,1)), mean(M128(:,2)), mean(M128(:,3))]));

        % 4. Fused abs(Z).^2 (including matrix multiply + ctranspose + Inf+NaN*1i).
        En = [1+2i, -3+1i; 0.5-1i, 2+0.5i; -1+0.2i, 1.5-2i];
        Ak = reshape(1:99, 3, 33) * 0.1 + 1i * reshape(99:-1:1, 3, 33) * 0.05;
        p_fused = abs(En' * Ak).^2;
        Z_tmp = En' * Ak;
        p_ref = real(Z_tmp).^2 + imag(Z_tmp).^2;
        abs_sq_err = max(abs(p_fused(:) - p_ref(:)));
        z_inf = [complex(Inf, NaN), 3 + 4i, 0 + 0i, 1 - 2i];
        p_inf = abs(z_inf).^2;
        abs_sq_inf_ok = isinf(p_inf(1)) && p_inf(1) > 0 && abs(p_inf(2) - 25.0) < 1e-12 && p_inf(3) == 0 && abs(p_inf(4) - 5.0) < 1e-12;

        % 5. Fused real(sum(conj(A) .* B, dim)) across dim=1, dim=2, self-dot, matrix-mul, default dim.
        Rk = [3, 1+1i, -0.5i; 1-1i, 4, 0.2+0.3i; 0.5i, 0.2-0.3i, 2.5];
        B = Rk * Ak;
        d1_mul = real(sum(conj(Ak) .* (Rk * Ak), 1));
        d1_ref = zeros(1, 33);
        for c = 1:33
            d1_ref(c) = real(Ak(:, c)' * B(:, c));
        end
        dot_mul_err = max(abs(d1_mul - d1_ref));

        d1_self = real(sum(conj(B) .* B, 1));
        d1_self_ref = sum(real(B).^2 + imag(B).^2, 1);
        dot_self_err = max(abs(d1_self - d1_self_ref));

        d2_rev = real(sum(Ak .* conj(B), 2));
        d2_ref = zeros(3, 1);
        for r = 1:3
            d2_ref(r) = real(Ak(r, :) * B(r, :)');
        end
        dot_d2_err = max(abs(d2_rev - d2_ref));

        d_def = real(sum(conj(Ak) .* B));
        dot_def_err = max(abs(d_def - d1_ref));

        % 6. Complex SIMD elementwise narrowing (imag cancels to exact 0 -> real).
        Z1 = reshape(1:16, 4, 4) + 1i * reshape(16:-1:1, 4, 4);
        Z2 = conj(Z1);
        Z_sum_real = Z1 + Z2;
        Z_prod_real = Z1 .* Z2;
        cx_narrow_ok = isreal(Z_sum_real) && isreal(Z_prod_real) && max(abs(Z_sum_real(:) - 2 * real(Z1(:)))) < 1e-12;
    )");

    EXPECT_DOUBLE_EQ(getVar("g_mat_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("g_vec_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("g_rvec_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("g_cplx_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("g_err_oob"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("g_err_frac"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("g_err_nan"), 1.0);

    EXPECT_LT(getVar("bc_r2_err"), 1e-13);
    EXPECT_LT(getVar("bc_col_err"), 1e-12);
    EXPECT_LT(getVar("bc_row_err"), 1e-12);

    EXPECT_LT(getVar("s2_err"), 1e-13);
    EXPECT_LT(getVar("s3_err"), 1e-13);
    EXPECT_LT(getVar("m128_err"), 1e-13);

    EXPECT_LT(getVar("abs_sq_err"), 1e-11);
    EXPECT_DOUBLE_EQ(getVar("abs_sq_inf_ok"), 1.0);

    EXPECT_LT(getVar("dot_mul_err"), 1e-11);
    EXPECT_LT(getVar("dot_self_err"), 1e-11);
    EXPECT_LT(getVar("dot_d2_err"), 1e-11);
    EXPECT_LT(getVar("dot_def_err"), 1e-11);
    EXPECT_DOUBLE_EQ(getVar("cx_narrow_ok"), 1.0);
}

TEST_P(Wave4PerfTest, ImageAlphaDataManualCLimAndBatchedRealFft) {
    eval(R"(
        fig = figure('Visible', 'off');
        ax = axes(fig);
        C1 = [1 2 3; 4 5 6];
        h = imagesc(ax, C1);
        cb = colorbar(ax);

        % 1. Auto CLim initially tracks CData range [1, 6]
        cl_auto1 = get(ax, 'CLim');
        cb_auto1 = get(cb, 'Limits');
        auto1_ok = isequal(cl_auto1, [1 6]) && isequal(cb_auto1, [1 6]);

        % 2. Logical AlphaData preserves logical class (MATLAB parity) and exact values
        am = logical([1 0 1; 0 1 0]);
        set(h, 'AlphaData', am);
        got_am = get(h, 'AlphaData');
        alpha_ok = islogical(got_am) && strcmp(class(got_am), 'logical') && isequal(got_am, am);

        % 3. Manual CLim stays fixed when CData updates, while XLim/YLim still track resized CData
        set(ax, 'CLim', [-15 0]);
        C2 = [10 NaN 30 40; Inf 20 -5 25; 12 18 22 28];
        set(h, 'CData', C2);
        cl_man = get(ax, 'CLim');
        xl_man = get(ax, 'XLim');
        yl_man = get(ax, 'YLim');
        manual_ok = strcmp(get(ax, 'CLimMode'), 'manual') && isequal(cl_man, [-15 0]) && ...
                    max(abs(xl_man - [2/3 10/3])) < 1e-12 && max(abs(yl_man - [0.75 2.25])) < 1e-12;

        % 4. Switching CLimMode back to 'auto' forces full CData rescan (ignoring NaN/Inf) and syncs colorbar
        set(ax, 'CLimMode', 'auto');
        cl_auto2 = get(ax, 'CLim');
        cb_auto2 = get(cb, 'Limits');
        reauto_ok = strcmp(get(ax, 'CLimMode'), 'auto') && isequal(cl_auto2, [-5 40]) && isequal(cb_auto2, [-5 40]);

        % 5. clim('auto') path after manual override
        clim(ax, [0 1]);
        set(h, 'CData', [-100 50; NaN 200]);
        clim(ax, 'auto');
        clim_fn_ok = isequal(get(ax, 'CLim'), [-100 200]);

        close(fig);

        % 6. Batched real-input FFT (8192 x 7) matches C2C FFT and inverts cleanly
        rng(42);
        Xr = randn(8192, 7);
        Yr = fft(Xr, 8192, 1);
        Yc = fft(complex(Xr, 0), 8192, 1);
        fft_parity_err = max(abs(Yr(:) - Yc(:)));
        Xi = ifft(Yr, 8192, 1);
        ifft_rt_err = max(abs(Xi(:) - Xr(:)));
    )");

    EXPECT_DOUBLE_EQ(getVar("auto1_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("alpha_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("manual_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("reauto_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("clim_fn_ok"), 1.0);
    EXPECT_LT(getVar("fft_parity_err"), 1e-10);
    EXPECT_LT(getVar("ifft_rt_err"), 1e-11);
}

TEST_P(Wave4PerfTest, Stage1SimdMtTransposeCastsAndFlipParity) {
    eval(R"(
        % Non-tile-aligned sizes exceeding 256 KB parallel threshold:
        % 517 x 643 = 332,431 elems (~2.66 MB in double, ~665 KB in uint16, ~332 KB in uint8)
        M = reshape(1:(517*643), 517, 643);

        % 1. 2D transpose roundtrip & spot checks across 8B, 4B, 2B, 1B, 16B
        Mt = M.';
        tr_f64_ok = isequal(size(Mt), [643 517]) && Mt(643, 1) == M(1, 643) && ...
                    Mt(1, 517) == M(517, 1) && isequal(Mt.', M);

        Ms = single(M);
        tr_f32_ok = isequal((Ms.').', Ms) && Ms.'(300, 200) == Ms(200, 300);

        Mu16 = uint16(mod(M, 65535));
        tr_u16_ok = isequal((Mu16.').', Mu16) && Mu16.'(643, 517) == Mu16(517, 643);

        Mu8 = uint8(mod(M, 255));
        tr_u8_ok = isequal((Mu8.').', Mu8) && Mu8.'(640, 515) == Mu8(515, 640);

        Mc = complex(M(1:131, 1:197), -M(1:131, 1:197) * 0.5);
        Mct = Mc';
        Mnt = Mc.';
        tr_c64_ok = isequal(Mnt.', Mc) && isequal(Mct', Mc) && ...
                    real(Mct(197, 131)) == real(Mc(131, 197)) && ...
                    imag(Mct(197, 131)) == -imag(Mc(131, 197)) && ...
                    imag(Mnt(197, 131)) == imag(Mc(131, 197));

        % 2. 3D pagetranspose
        P3 = reshape(1:(67*71*5), 67, 71, 5);
        P3t = pagetranspose(P3);
        tr_3d_ok = isequal(size(P3t), [71 67 5]) && isequal(pagetranspose(P3t), P3);

        % 3. Parallel fliplr & flipud across element sizes
        fl_ok = isequal(fliplr(fliplr(M)), M) && isequal(flipud(flipud(M)), M) && ...
                isequal(flipud(flipud(Mu16)), Mu16) && isequal(flipud(flipud(Mu8)), Mu8) && ...
                isfield(struct('a', 1), 'a');
        fl_spot_ok = (fliplr(M)(1, 1) == M(1, 643)) && (flipud(M)(1, 1) == M(517, 1));

        % 4. SIMD+MT numeric casts: exact half-away-from-zero rounding, NaN->0, saturation, promotions
        below_half = 0.5 - eps(0.5)/2;
        edge = [NaN, -Inf, Inf, -200, 300, -0.5, 0.5, -2.5, 2.5, below_half, -below_half, 127.4, 127.5];
        big = repmat(edge, 1, 4000); % 52,000 elements (> 32K parallel cast threshold)
        bi8  = int8(big);
        bu8  = uint8(big);
        bi16 = int16(big);
        bu16 = uint16(big);
        bi32 = int32(big);
        bu32 = uint32(big);

        exp_i8  = int8([0, -128, 127, -128, 127, -1, 1, -3, 3, 0, 0, 127, 127]);
        exp_u8  = uint8([0, 0, 255, 0, 255, 0, 1, 0, 3, 0, 0, 127, 128]);
        exp_i16 = int16([0, -32768, 32767, -200, 300, -1, 1, -3, 3, 0, 0, 127, 128]);
        exp_u16 = uint16([0, 0, 65535, 0, 300, 0, 1, 0, 3, 0, 0, 127, 128]);

        cast_down_ok = isequal(bi8(1:13), exp_i8) && isequal(bi8(end-12:end), exp_i8) && ...
                       isequal(bu8(1:13), exp_u8) && isequal(bu8(end-12:end), exp_u8) && ...
                       isequal(bi16(1:13), exp_i16) && isequal(bu16(1:13), exp_u16) && ...
                       double(bi32(10)) == 0 && double(bu32(10)) == 0 && ...
                       double(bi32(6)) == -1 && double(bu32(7)) == 1;

        cast_up_ok = isequal(double(Mu16), mod(M, 65535)) && ...
                     isequal(double(Mu8), mod(M, 255)) && ...
                     isequal(double(int16(Mu8)), mod(M, 255)) && ...
                     isequal(double(single(Mu16)), mod(M, 65535));
    )");

    EXPECT_DOUBLE_EQ(getVar("tr_f64_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("tr_f32_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("tr_u16_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("tr_u8_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("tr_c64_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("tr_3d_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("fl_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("fl_spot_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("cast_down_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("cast_up_ok"), 1.0);
}

TEST_P(Wave4PerfTest, Stage2ParallelRadixSortAccumAndMedianParity) {
    eval(R"(
        % 1. 1-output and 2-output sort over >= 65536 elements (parallel radix_sort & radix_sort_by_key)
        N = 120000;
        idx0 = (1:N).';
        x = mod(idx0 * 7919 + 12345, 4096) - 2048;
        s1 = sort(x);
        [s2, ord2] = sort(x);
        s1_desc = sort(x, 'descend');
        [s2_desc, ord2_desc] = sort(x, 'descend');

        sort_val_ok = isequal(s1, s2) && isequal(s1_desc, s2_desc) && ...
                      all(diff(s1) >= 0) && all(diff(s1_desc) <= 0);
        % Stability check on duplicate keys: equal values must keep ascending original indices!
        eq_asc = (diff(s2) == 0);
        eq_desc = (diff(s2_desc) == 0);
        d_ord2 = diff(ord2);
        d_ord2_desc = diff(ord2_desc);
        sort_stable_ok = all(d_ord2(eq_asc) > 0) && all(d_ord2_desc(eq_desc) > 0);

        % Special IEEE-754 floats (+0.0, -0.0, +-Inf, NaN, MissingPlacement)
        sp = [NaN, 0.0, -0.0, Inf, -Inf, 3.5, -2.5];
        [sp_s, sp_i] = sort(sp);
        sp_nf = sort(sp, 'MissingPlacement', 'first');
        sort_special_ok = isinf(sp_s(1)) && sp_s(1) < 0 && sp_s(2) == -2.5 && ...
                          sp_i(3) == 2 && sp_i(4) == 3 && ...
                          isnan(sp_s(7)) && isnan(sp_nf(1));

        % Integer / single / logical 1-output sort preserves native class
        u16_s = sort(uint16([50000, 10, 65535, 0]));
        sort_class_ok = strcmp(class(u16_s), 'uint16') && isequal(u16_s, uint16([0, 10, 50000, 65535]));

        % 2. Parallel L2 histogram accumarray (scalar and vector vals)
        subs = mod(idx0 * 31337, 1024) + 1;
        h_sc = accumarray(subs, 1, [1024 1]);
        h_vc = accumarray(subs, x, [1024 1]);
        accum_ok = (sum(h_sc) == N) && (abs(sum(h_vc) - sum(x)) < 1e-9) && ...
                   (h_sc(subs(1)) == sum(subs == subs(1)));

        % 3. Parallel 2-pass logical indexing & read-only parallel radix-select median
        mask = (x > -500);
        sel = x(mask);
        med_odd  = median(sel(1:65537));
        med_even = median(sel(1:65538));
        ref_odd_s  = sort(sel(1:65537));
        ref_even_s = sort(sel(1:65538));
        med_ok = (med_odd == ref_odd_s(32769)) && ...
                 (med_even == 0.5 * (ref_even_s(32769) + ref_even_s(32770))) && ...
                 isnan(median([sel; NaN]));
    )");

    EXPECT_DOUBLE_EQ(getVar("sort_val_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("sort_stable_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("sort_special_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("sort_class_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("accum_ok"), 1.0);
    EXPECT_DOUBLE_EQ(getVar("med_ok"), 1.0);
}

TEST_P(Wave4PerfTest, Stage3Parallel2DReductionsBroadcastAndFusionParity) {
    const char *script = R"(
        function [s1, s2, sq2, eq, bl, u8a, u16c, u16s, lsum2, m2] = run_s3(X, B, M, w1, w2)
            s1  = sum(X .* M, 1);
            s2  = sum(X .* M, 2);
            sq2 = sum((X .^ 2) .* M, 2);
            eq  = min(max(X ./ B - 1, -1), 1) .* 32767.5;
            bl  = (X .* w1 + eq .* w2) ./ (w1 + w2);
            nv  = min(max((X - 10) ./ max(500 - 10, 1), 0), 1);
            u8a = uint8(255 * (1 - nv));
            u16c = uint16(floor(min(max(X * 100, 0), 65535)));
            u16s = uint16(floor(bl - min(bl(:))));
            lsum2 = sum(X > 250, 2);
            m2 = mean(X, 2);
        end
        idx = reshape(1:(263*311), 263, 311);
        X = mod(idx * 17 + 5, 600);
        B = mod(idx * 13 + 7, 500) + 1;
        M = double(X > 100);
        w1 = (1:263).' * 0.5;
        w2 = (263:-1:1).' * 0.25 + 1;
        [s1, s2, sq2, eq, bl, u8a, u16c, u16s, lsum2, m2] = run_s3(X, B, M, w1, w2);
    )";

    engine.setFusion(true);
    engine.resetFusionHits();
    eval(script);
    EXPECT_GE(engine.fusionHits(), static_cast<keel::usize>(8));
    eval(R"(
        f_s1 = s1; f_s2 = s2; f_sq2 = sq2; f_eq = eq; f_bl = bl;
        f_u8a = u8a; f_u16c = u16c; f_u16s = u16s; f_lsum2 = lsum2; f_m2 = m2;
        clear run_s3;
    )");

    engine.setFusion(false);
    eval(script);
    engine.setFusion(true);

    eval(R"(
        exact_ok = isequal(f_s1, s1) && isequal(f_s2, s2) && isequal(f_sq2, sq2) && ...
                   isequal(f_eq, eq) && isequal(f_bl, bl) && isequal(f_u8a, u8a) && ...
                   isequal(f_u16c, u16c) && isequal(f_u16s, u16s) && ...
                   isequal(f_lsum2, sum(double(X > 250), 2)) && ...
                   max(abs(f_m2 - sum(X, 2) / 311)) == 0;
    )");
    EXPECT_DOUBLE_EQ(getVar("exact_ok"), 1.0);
}

TEST_P(Wave4PerfTest, Stage4VmSliceSuperinstructionsBufferReuseAndCowReshapeParity) {
    const char *script = R"(
        function [gx, gy, yF, od, cow_ok, fh_ok] = run_s4(X, C)
            [H, W] = size(X);
            gx = zeros(H, W);
            gy = zeros(H, W);
            gx(:, 2:end-1) = X(:, 1:end-2) - X(:, 3:end);
            gy(2:end-1, :) = X(1:end-2, :) - X(3:end, :);
            gx(1, :) = 0; gx(end, :) = 0;
            gy(:, 1) = 0; gy(:, end) = 0;

            yF = zeros(H, W);
            xp = X(1, :);
            yb = 0.25 .* xp;
            yp = yb;
            for i = 1:H
                xc = X(i, :);
                yc = 0.3 .* xc + 0.2 .* xp - (-0.4) .* yp - 0.1 .* yb;
                yF(i, :) = yc;
                xp = xc;
                yb = yp;
                yp = yc;
            end

            od = zeros(H, W);
            od(:, W) = X(:, W);
            yB = X(H, :);
            for r = H-1:-1:1
                cr = C(r, :);
                yB = (cr .* yB + X(r, :)) ./ (cr + 1);
                od(r, :) = 0.5 .* (yF(r, :) + yB);
            end

            % COW DataBuffer sharing test for reshape and x(:)
            x1 = X(1);
            x2 = X(2);
            R = reshape(X, H * W, 1);
            V = X(:);
            R(1) = -999;
            V(2) = -888;
            cow_ok = (X(1) == x1) && (X(2) == x2) && (R(1) == -999) && (V(2) == -888) && ...
                     isequal(size(V), [H * W, 1]);

            % Local function handles with 1 and 2 args must still dispatch properly
            fh1 = @(z) z + 7;
            fh2 = @(a, b) a * b + 3;
            fh_ok = (fh1(5) == 12) && (fh2(4, 6) == 27);
        end

        idx = reshape(1:(197*257), 197, 257);
        X = mod(idx * 19 + 3, 700) * 0.5;
        C = mod(idx * 11 + 1, 50) * 0.1 + 0.2;
        [gx, gy, yF, od, cow_ok, fh_ok] = run_s4(X, C);
    )";

    engine.setFusion(true);
    engine.resetFusionHits();
    eval(script);
    if (GetParam() == m_test::BackendParam::VM) {
        EXPECT_GE(engine.fusionHits(), static_cast<keel::usize>(2));
    }
    eval(R"(
        f_gx = gx; f_gy = gy; f_yF = yF; f_od = od;
        clear run_s4;
    )");

    engine.setFusion(false);
    eval(script);
    engine.setFusion(true);

    eval(R"(
        s4_ok = isequal(f_gx, gx) && isequal(f_gy, gy) && ...
                isequal(f_yF, yF) && isequal(f_od, od) && cow_ok && fh_ok;
    )");
    EXPECT_DOUBLE_EQ(getVar("s4_ok"), 1.0);
}

TEST_P(Wave4PerfTest, Stage5ColumnAndRowTiledRecurrenceLoopParity) {
    const char *script = R"(
        function [outR, outC, cowB, xp_out, yB_out, oob_caught] = run_s5(X, C)
            [H, W] = size(X);

            % 1. Row-tiled forward + backward recurrence with builtins & post-loop live Vecs
            yF = zeros(H, W);
            xp = X(1, :);
            yb = 0.25 .* xp;
            yp = yb;
            for i = 1:H
                xc = X(i, :);
                yc = 0.35 .* xc + 0.15 .* xp - (-0.3) .* yp - 0.1 .* yb;
                yc = min(max(yc, -1e6), 1e6);
                yF(i, :) = yc;
                xp = xc;
                yb = yp;
                yp = yc;
            end
            xp_out = xp + yp - yb;

            outR = zeros(H, W);
            outR(H, :) = X(H, :);
            yB = X(H, :);
            for r = H-1:-1:1
                cr = C(r, :);
                yB = (cr .* yB + abs(X(r, :))) ./ (cr + 1);
                outR(r, :) = 0.5 .* (yF(r, :) + yB);
            end
            yB_out = yB;

            % 2. Column-tiled forward + backward recurrence (COL_GET / COL_SET)
            outC = zeros(H, W);
            outC(:, 1) = X(:, 1);
            for c = 2:W
                outC(:, c) = (0.6 .* outC(:, c-1) + X(:, c)) ./ 1.6;
            end
            cB = X(:, W);
            for c = W-1:-1:1
                cB = 0.5 .* cB + 0.5 .* X(:, c);
                outC(:, c) = outC(:, c) + 0.25 .* cB;
            end

            % 3. COW safety when destination starts as a copy of input X
            cowB = X;
            for r = 2:H
                cowB(r, :) = 0.5 .* cowB(r-1, :) + 0.5 .* X(r, :);
            end

            % 4. OOB index on last iteration must decline tiled path and throw cleanly
            oob_caught = 0;
            try
                Z = zeros(H, W);
                for r = 1:(H + 1)
                    Z(r, :) = X(r, :);
                end
            catch
                oob_caught = 1;
            end
        end

        idx = reshape(1:(137*199), 137, 199);
        X = (mod(idx * 23 + 7, 800) - 200) * 0.25;
        X_orig = X;
        C = mod(idx * 13 + 3, 40) * 0.1 + 0.5;
        [outR, outC, cowB, xp_out, yB_out, oob_caught] = run_s5(X, C);
    )";

    engine.setFusion(true);
    engine.resetFusionHits();
    eval(script);
    if (GetParam() == m_test::BackendParam::VM) {
        EXPECT_GE(engine.fusionHits(), static_cast<keel::usize>(5));
    }
    eval(R"(
        f_outR = outR; f_outC = outC; f_cowB = cowB;
        f_xp = xp_out; f_yB = yB_out; f_oob = oob_caught;
        f_x_untouched = isequal(X, X_orig);
        clear run_s5;
    )");

    engine.setFusion(false);
    eval(script);
    engine.setFusion(true);

    eval(R"(
        s5_ok = isequal(f_outR, outR) && isequal(f_outC, outC) && ...
                isequal(f_cowB, cowB) && isequal(f_xp, xp_out) && ...
                isequal(f_yB, yB_out) && (f_oob == 1) && (oob_caught == 1) && f_x_untouched;
    )");
    EXPECT_DOUBLE_EQ(getVar("s5_ok"), 1.0);
}

INSTANTIATE_DUAL(Wave4PerfTest);

} // namespace
