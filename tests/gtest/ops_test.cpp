#include <gtest/gtest.h>
#include <numkit/builtin/ops.hpp>
#include <numkit/core/standard_library.hpp>
#include <numkit/core/engine.hpp>

using namespace numkit;

class OpsTest : public ::testing::Test {
protected:
    void SetUp() override {
        engine = makeStandardEngine();
    }

    keel::UniquePtr<Engine> engine;
};

TEST_F(OpsTest, BinaryArithmetic) {
    Value r1 = engine->eval("3 + 4;");
    EXPECT_DOUBLE_EQ(r1.toScalar(), 7.0);

    Value r2 = engine->eval("10 - 4;");
    EXPECT_DOUBLE_EQ(r2.toScalar(), 6.0);

    Value r3 = engine->eval("3 * 5;");
    EXPECT_DOUBLE_EQ(r3.toScalar(), 15.0);

    Value r4 = engine->eval("15 / 3;");
    EXPECT_DOUBLE_EQ(r4.toScalar(), 5.0);

    Value r5 = engine->eval("2 ^ 3;");
    EXPECT_DOUBLE_EQ(r5.toScalar(), 8.0);
}

TEST_F(OpsTest, DirectCppArithmeticAPI) {
    Value a = Value::scalar(10.0);
    Value b = Value::scalar(4.0);

    EXPECT_DOUBLE_EQ(builtin::plus(a, b).toScalar(), 14.0);
    EXPECT_DOUBLE_EQ(builtin::minus(a, b).toScalar(), 6.0);
    EXPECT_DOUBLE_EQ(builtin::times(a, b).toScalar(), 40.0);
    EXPECT_DOUBLE_EQ(builtin::rdivide(a, b).toScalar(), 2.5);
    EXPECT_DOUBLE_EQ(builtin::ldivide(b, a).toScalar(), 2.5); // ldivide(4, 10) = 10 / 4
    EXPECT_DOUBLE_EQ(builtin::mrdivide(a, b).toScalar(), 2.5);
    EXPECT_DOUBLE_EQ(builtin::mldivide(b, a).toScalar(), 2.5);
    EXPECT_DOUBLE_EQ(builtin::power(a, Value::scalar(2.0)).toScalar(), 100.0);
    EXPECT_DOUBLE_EQ(builtin::mpower(a, Value::scalar(2.0)).toScalar(), 100.0);
    EXPECT_DOUBLE_EQ(builtin::uplus(a).toScalar(), 10.0);
    EXPECT_DOUBLE_EQ(builtin::uminus(a).toScalar(), -10.0);

    // Matrix multiplication
    Value matA = engine->eval("[1 2; 3 4];");
    Value matB = engine->eval("[2 0; 1 2];");
    Value matC = builtin::mtimes(matA, matB);
    EXPECT_EQ(matC.dims().rows(), 2u);
    EXPECT_EQ(matC.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(matC.elemAsDouble(0), 4.0);  // 1*2 + 2*1 = 4
    EXPECT_DOUBLE_EQ(matC.elemAsDouble(1), 10.0); // 3*2 + 4*1 = 10
    EXPECT_DOUBLE_EQ(matC.elemAsDouble(2), 4.0);  // 1*0 + 2*2 = 4
    EXPECT_DOUBLE_EQ(matC.elemAsDouble(3), 8.0);  // 3*0 + 4*2 = 8

    // pagemtimes
    Value pageC = builtin::pagemtimes(matA, matB);
    EXPECT_EQ(pageC.dims().rows(), 2u);
    EXPECT_EQ(pageC.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(pageC.elemAsDouble(0), 4.0);
}

TEST_F(OpsTest, DirectCppRelationalAPI) {
    Value s3 = Value::scalar(3.0);
    Value s5 = Value::scalar(5.0);

    EXPECT_TRUE(builtin::eq(s5, s5).toBool());
    EXPECT_FALSE(builtin::eq(s5, s3).toBool());
    EXPECT_TRUE(builtin::ne(s5, s3).toBool());
    EXPECT_FALSE(builtin::ne(s5, s5).toBool());

    EXPECT_TRUE(builtin::lt(s3, s5).toBool());
    EXPECT_FALSE(builtin::lt(s5, s3).toBool());
    EXPECT_FALSE(builtin::lt(s5, s5).toBool());

    EXPECT_TRUE(builtin::le(s3, s5).toBool());
    EXPECT_TRUE(builtin::le(s5, s5).toBool());
    EXPECT_FALSE(builtin::le(s5, s3).toBool());

    EXPECT_TRUE(builtin::gt(s5, s3).toBool());
    EXPECT_FALSE(builtin::gt(s3, s5).toBool());
    EXPECT_FALSE(builtin::gt(s5, s5).toBool());

    EXPECT_TRUE(builtin::ge(s5, s3).toBool());
    EXPECT_TRUE(builtin::ge(s5, s5).toBool());
    EXPECT_FALSE(builtin::ge(s3, s5).toBool());

    // Matrix broadcasting comparison
    Value mat = engine->eval("[1 5; 3 7];");
    Value gt4 = builtin::gt(mat, Value::scalar(4.0));
    EXPECT_EQ(gt4.dims().rows(), 2u);
    EXPECT_EQ(gt4.dims().cols(), 2u);
    EXPECT_FALSE(gt4.logicalData()[0]); // 1 > 4 -> false
    EXPECT_FALSE(gt4.logicalData()[1]); // 3 > 4 -> false
    EXPECT_TRUE(gt4.logicalData()[2]);  // 5 > 4 -> true
    EXPECT_TRUE(gt4.logicalData()[3]);  // 7 > 4 -> true
}

TEST_F(OpsTest, DirectCppLogicalAndTransposeAPI) {
    Value t = Value::logicalScalar(true);
    Value f = Value::logicalScalar(false);

    EXPECT_FALSE(builtin::logical_and(t, f).toBool());
    EXPECT_FALSE(builtin::and_op(t, f).toBool());
    EXPECT_TRUE(builtin::logical_and(t, t).toBool());

    EXPECT_TRUE(builtin::logical_or(t, f).toBool());
    EXPECT_TRUE(builtin::or_op(t, f).toBool());
    EXPECT_FALSE(builtin::logical_or(f, f).toBool());

    EXPECT_FALSE(builtin::logical_not(t).toBool());
    EXPECT_FALSE(builtin::not_op(t).toBool());
    EXPECT_TRUE(builtin::logical_not(f).toBool());

    EXPECT_TRUE(builtin::logical_xor(t, f).toBool());
    EXPECT_TRUE(builtin::xor_op(t, f).toBool());
    EXPECT_FALSE(builtin::logical_xor(t, t).toBool());
    EXPECT_FALSE(builtin::logical_xor(f, f).toBool());

    // any / all reductions
    Value vZero = engine->eval("[0 0 0];");
    Value vMixed = engine->eval("[0 1 0];");
    Value vOnes = engine->eval("[1 1 1];");

    EXPECT_FALSE(builtin::any(vZero).toBool());
    EXPECT_TRUE(builtin::any(vMixed).toBool());
    EXPECT_TRUE(builtin::all(vOnes).toBool());
    EXPECT_FALSE(builtin::all(vMixed).toBool());

    // Transposition
    Value mat = engine->eval("[1 2 3; 4 5 6];"); // 2x3
    Value matT = builtin::transpose(mat);        // 3x2
    EXPECT_EQ(matT.dims().rows(), 3u);
    EXPECT_EQ(matT.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(matT.elemAsDouble(0), 1.0);
    EXPECT_DOUBLE_EQ(matT.elemAsDouble(1), 2.0);
    EXPECT_DOUBLE_EQ(matT.elemAsDouble(2), 3.0);
    EXPECT_DOUBLE_EQ(matT.elemAsDouble(3), 4.0);

    Value matCT = builtin::ctranspose(mat);
    EXPECT_EQ(matCT.dims().rows(), 3u);
    EXPECT_EQ(matCT.dims().cols(), 2u);
}

TEST_F(OpsTest, RelationalAndLogical) {
    Value r1 = engine->eval("5 > 3;");
    EXPECT_TRUE(r1.toBool());

    Value r2 = engine->eval("2 == 3;");
    EXPECT_FALSE(r2.toBool());

    Value r3 = engine->eval("1 & 0;");
    EXPECT_FALSE(r3.toBool());

    Value r4 = engine->eval("1 | 0;");
    EXPECT_TRUE(r4.toBool());

    Value r5 = engine->eval("~1;");
    EXPECT_FALSE(r5.toBool());
}

TEST_F(OpsTest, FunctionalAliases) {
    Value r1 = engine->eval("plus(10, 20);");
    EXPECT_DOUBLE_EQ(r1.toScalar(), 30.0);

    Value r2 = engine->eval("times(3, 7);");
    EXPECT_DOUBLE_EQ(r2.toScalar(), 21.0);

    Value r3 = engine->eval("xor([1 0], [0 0]);");
    EXPECT_GT(r3.numel(), 0u);
}

TEST_F(OpsTest, StageC1ComplexSimdAndMixedBroadcast) {
    // 1. Large 3D mixed COMPLEX .* DOUBLE and COMPLEX ./ DOUBLE (exceeds parallel threshold)
    Value r3d = engine->eval(
        "rng(42); A = complex(randn(64, 64, 24), randn(64, 64, 24)); "
        "h = randn(64, 1, 1) + 2; "
        "M = A .* h; Q = M ./ h; max(abs(Q(:) - A(:)))");
    EXPECT_LT(r3d.toScalar(), 1e-13);

    // 2. Complex ./ Complex Smith's SIMD division + non-coalescing 4D broadcast
    Value div4d = engine->eval(
        "A4 = complex(reshape(1:240, [5, 4, 3, 4]), reshape(241:480, [5, 4, 3, 4])); "
        "B4 = complex(reshape(1:12, [1, 4, 1, 3])', reshape(13:24, [1, 4, 1, 3])'); "
        "B4 = reshape(complex(1:16, 17:32), [1, 4, 1, 4]); "
        "Q4 = (A4 .* B4) ./ B4; max(abs(Q4(:) - A4(:)))");
    EXPECT_LT(div4d.toScalar(), 1e-12);

    // 3. conj(Z) .* Z and Z - Z narrow to real DOUBLE and real SINGLE
    Value narD = engine->eval("Z = complex(randn(128, 300), randn(128, 300)); P = Z .* conj(Z); isreal(P) && isa(P, 'double')");
    EXPECT_TRUE(narD.toBool());
    Value narS = engine->eval("Zs = complex(single(randn(128, 300)), single(randn(128, 300))); Ps = Zs .* conj(Zs); isreal(Ps) && isa(Ps, 'single')");
    EXPECT_TRUE(narS.toBool());

    // 4. Complex fast powers (.^2, .^3, .^(-1), .^0.5) and division edge cases (Inf/0/NaN)
    Value powChk = engine->eval(
        "Z = [3+4i, -2+5i, 1-1i, 0.5+0.25i]; "
        "e1 = max(abs(Z.^2 - (Z .* Z))); "
        "e2 = max(abs(Z.^3 - (Z .* Z .* Z))); "
        "e3 = max(abs(Z.^(-1) - (1 ./ Z))); "
        "e4 = max(abs((Z.^0.5).^2 - Z)); "
        "max([e1, e2, e3, e4])");
    EXPECT_LT(powChk.toScalar(), 1e-13);

    Value edgeDiv = engine->eval("q = (1+2i) ./ [0, inf, nan]; [isinf(real(q(1))), q(2) == 0, isnan(real(q(3)))]");
    EXPECT_TRUE(edgeDiv.elemAsDouble(0) == 1.0);
    EXPECT_TRUE(edgeDiv.elemAsDouble(1) == 1.0);
    EXPECT_TRUE(edgeDiv.elemAsDouble(2) == 1.0);
}

TEST_F(OpsTest, StageC2VmathBroadcastAndFastPowers) {
    // 1. hypot / atan2 / atan2d / mod / rem with 2D & 3D broadcast and scalar expansion (double & single)
    Value hypBcast = engine->eval(
        "X = randn(400, 32); y = randn(400, 1); "
        "H = hypot(X, y); Href = sqrt(X.^2 + y.^2); "
        "A = atan2(X, y); Ad = atan2d(X, y); "
        "max([max(abs(H(:) - Href(:))), max(abs(Ad(:) - A(:) * (180 / pi)))])");
    EXPECT_LT(hypBcast.toScalar(), 1e-12);

    Value hypSng = engine->eval(
        "Xs = single(randn(128, 16, 4)); ys = single(randn(1, 16, 1)); "
        "Hs = hypot(Xs, ys); H0 = hypot(Xs, 3.0); "
        "isa(Hs, 'single') && isa(H0, 'single') && max(abs(Hs(:) - sqrt(Xs(:).^2 + repmat(ys, [128, 1, 4])(:).^2))) < 1e-5");
    EXPECT_TRUE(hypSng.toBool());

    Value modRemBcast = engine->eval(
        "A = reshape(-50:69, [12, 10]); b = (1:10) + 0.5; "
        "M = mod(A, b); R = rem(A, b); "
        "Ms = mod(single(A), single(2.5)); Rs = rem(single(A), single(2.5)); "
        "isa(Ms, 'single') && isa(Rs, 'single') && max(abs(M(:,3) - mod(A(:,3), b(3)))) < 1e-13 && max(abs(R(:,3) - rem(A(:,3), b(3)))) < 1e-13");
    EXPECT_TRUE(modRemBcast.toBool());

    // 2. Fast powers (.^3, .^4, .^(-1), .^(-2), .^0.5, .^-0.5) & pow2(F, E)
    Value pFast = engine->eval(
        "x = linspace(0.5, 5.0, 500); "
        "e = max([max(abs(x.^3 - x.*x.*x)), max(abs(x.^4 - (x.*x).^2)), "
        "         max(abs(x.^(-2) - 1./(x.*x))), max(abs(x.^0.5 - sqrt(x))), "
        "         max(abs(x.^(-0.5) - 1./sqrt(x))), max(abs(pow2(x, 3) - x * 8))]); e");
    EXPECT_LT(pFast.toScalar(), 1e-13);
}

TEST_F(OpsTest, StageC3TransposeGemmSingleBlasPagemtimesAndComplexReduce) {
    // 1. Transpose-fused GEMM & in-place MULADD across double, single, and complex
    Value trGemm = engine->eval(
        "rng(7); A = complex(randn(96, 48), randn(96, 48)); B = complex(randn(96, 32), randn(96, 32)); "
        "At = transpose(A); Ac = ctranspose(A); Bt = transpose(B); Bc = ctranspose(B); "
        "e1 = max(abs(reshape(A.' * B - At * B, [], 1))); "
        "e2 = max(abs(reshape(A' * B - Ac * B, [], 1))); "
        "e3 = max(abs(reshape(At * Bt.' - At * B, [], 1))); "
        "e4 = max(abs(reshape(Ac * Bc' - Ac * B, [], 1))); "
        "C = complex(ones(48, 32), ones(48, 32)); Cref = C + At * B; C = C + A.' * B; "
        "e5 = max(abs(C(:) - Cref(:))); "
        "max([e1, e2, e3, e4, e5])");
    EXPECT_LT(trGemm.toScalar(), 1e-12);

    // 2. Native SINGLE mtimes + transpose-fused GEMM
    Value sngGemm = engine->eval(
        "As = single(randn(64, 40)); Bs = single(randn(64, 24)); "
        "Cs = As' * Bs; Cref = single(double(As)' * double(Bs)); "
        "isa(Cs, 'single') && max(abs(Cs(:) - Cref(:))) < 1e-4");
    EXPECT_TRUE(sngGemm.toBool());

    // 3. Complex & Single pagemtimes (including [1xK]*[KxK] and 'transpose'/'ctranspose')
    Value pgChk = engine->eval(
        "E = complex(randn(1, 32, 40), randn(1, 32, 40)); "
        "Xp = complex(randn(32, 32, 40), randn(32, 32, 40)); "
        "Ec = pagectranspose(E); "
        "P = pagemtimes(pagemtimes(E, Xp), 'none', E, 'transpose'); "
        "Pc = pagemtimes(pagemtimes(Ec, 'ctranspose', Xp, 'none'), 'none', E, 'ctranspose'); "
        "err = 0; "
        "for k = 1:40, "
        "  err = max(err, abs(P(1,1,k) - E(:,:,k) * Xp(:,:,k) * (E(:,:,k).'))); "
        "  err = max(err, abs(Pc(1,1,k) - E(:,:,k) * Xp(:,:,k) * (E(:,:,k)'))); "
        "end; err");
    EXPECT_LT(pgChk.toScalar(), 1e-11);

    // 4. Complex reductions along dim 1, 2, 3 (L1-strip B > 1 path) & dot
    Value cxRed = engine->eval(
        "Z = complex(randn(300, 32, 4), randn(300, 32, 4)); "
        "S2 = sum(Z, 2); M2 = mean(Z, 2); "
        "Sref = sum(real(Z), 2) + 1i * sum(imag(Z), 2); "
        "D = dot(Z(:,:,1), Z(:,:,2)); Dref = sum(conj(Z(:,:,1)) .* Z(:,:,2), 1); "
        "max([max(abs(S2(:) - Sref(:))), max(abs(M2(:) - Sref(:)/32)), max(abs(D(:) - Dref(:)))])");
    EXPECT_LT(cxRed.toScalar(), 1e-12);

    // 5. Tall-skinny K-split parallel GEMM (M, N <= 64, K >= 1024) for double, single, and complex
    Value kSplitChk = engine->eval(
        "rng(19); "
        "Ak = complex(randn(2300, 32), randn(2300, 32)); "
        "Bk = complex(randn(2300, 24), randn(2300, 24)); "
        "G1 = Ak.' * Bk; G1ref = Ak(1:1000,:).' * Bk(1:1000,:) + Ak(1001:end,:).' * Bk(1001:end,:); "
        "G2 = Ak' * Bk;  G2ref = Ak(1:1000,:)' * Bk(1:1000,:) + Ak(1001:end,:)' * Bk(1001:end,:); "
        "Cacc = complex(ones(32, 24), -ones(32, 24)); Cref = Cacc + G1ref; Cacc = Cacc + Ak.' * Bk; "
        "Ad = real(Ak); Bd = real(Bk); Gd = (Ad.') * Bd; "
        "Gdref = Ad(1:1000,:).' * Bd(1:1000,:) + Ad(1001:end,:).' * Bd(1001:end,:); "
        "As = single(Ad); Bs = single(Bd); Gs = (As.') * Bs; "
        "double(max([max(abs(G1(:) - G1ref(:))), max(abs(G2(:) - G2ref(:))), "
        "            max(abs(Cacc(:) - Cref(:))), max(abs(Gd(:) - Gdref(:)))]) < 1e-10 "
        "       && max(abs(Gs(:) - single(Gdref(:)))) < 2e-3)");
    EXPECT_DOUBLE_EQ(kSplitChk.toScalar(), 1.0);
}

TEST_F(OpsTest, StageC4ComplexInPlaceFmaAndFusedRules) {
    // 1. Complex & Single VM in-place binary ops + EMULADD/MULADD + narrowing when imag cancels
    Value inPlaceParity = engine->eval(R"(
        rng(11);
        E = complex(randn(600, 16), randn(600, 16));
        st = exp(1i * 0.15 * randn(600, 16));
        E_ref = E;
        for k = 1:4
            E = E .* st;
            E = E + 0.25 * st;
            E_ref = (E_ref .* st) + 0.25 * st;
        end
        e1 = max(abs(E(:) - E_ref(:)));

        % Narrowing check on in-place subtraction of identical imaginary part
        Z_nar = complex(ones(32, 32), ones(32, 32));
        Z_sub = complex(zeros(32, 32), ones(32, 32));
        Z_nar = Z_nar - Z_sub;
        nar_ok = isreal(Z_nar) && all(Z_nar(:) == 1);

        % Single in-place & MAC check
        Ss = single(randn(512, 8));
        As = single(randn(512, 8));
        Bs = single(randn(512, 8));
        Sref = Ss + As .* Bs;
        Ss = Ss + As .* Bs;
        sng_ok = isa(Ss, 'single') && max(abs(Ss(:) - Sref(:))) < 1e-5;
        double(e1 < 1e-12 && nar_ok && sng_ok)
    )");
    EXPECT_DOUBLE_EQ(inPlaceParity.toScalar(), 1.0);

    // 2. Euler sincos fusion (scalar*array & outer-product), mul_conj, abs_sq_sum_dim, and matmul_mul_sum_dim
    engine->setFusion(true);
    engine->resetFusionHits();
    Value fusedRes = engine->eval(R"(
        rng(19);
        tau = randn(1200, 16);
        f_col = (1:160).' * 0.05;
        t_row = (1:32) * 0.02;
        U = complex(randn(1200, 16), randn(1200, 16));
        V = complex(randn(1200, 16), randn(1200, 16));
        vc = complex(randn(1200, 1), randn(1200, 1));
        Xk = complex(randn(16, 16), randn(16, 16));

        E1 = exp(-1i * 2 * pi * 2.5 * tau);
        E2 = exp(-1i * 2 * pi * f_col * t_row);
        MC1 = U .* conj(V);
        MC2 = U .* conj(vc);
        BE = sum(abs(reshape(U, 600, [])).^2, 2);
        Q2 = sum((U * Xk) .* V, 2);
        Q1 = sum(V .* (U * Xk), 1);
        1
    )");
    EXPECT_GE(engine->fusionHits(), static_cast<keel::usize>(6));

    engine->setFusion(false);
    Value parityOk = engine->eval(R"(
        E1_u = exp(-1i * 2 * pi * 2.5 * tau);
        E2_u = exp(-1i * 2 * pi * f_col * t_row);
        MC1_u = U .* conj(V);
        MC2_u = U .* conj(vc);
        BE_u = sum(abs(reshape(U, 600, [])).^2, 2);
        Q2_u = sum((U * Xk) .* V, 2);
        Q1_u = sum(V .* (U * Xk), 1);
        max([max(abs(E1(:) - E1_u(:))), max(abs(E2(:) - E2_u(:))), ...
             max(abs(MC1(:) - MC1_u(:))), max(abs(MC2(:) - MC2_u(:))), ...
             max(abs(BE(:) - BE_u(:))), max(abs(Q2(:) - Q2_u(:))), max(abs(Q1(:) - Q1_u(:)))])
    )");
    engine->setFusion(true);
    EXPECT_LT(parityOk.toScalar(), 1e-11);
}

TEST_F(OpsTest, StageC5CowSliceViewsAndFastInterp1) {
    // 1. COW Slice View: zero-copy read sharing, slice mutation detach, parent mutation detach,
    //    nested slice + reshape of slice, and survival after `clear` of parent!
    Value cowOk = engine->eval(R"(
        A = reshape(1:(64 * 10 * 4), [64, 10, 4]);
        s_col  = A(:, 3, 2);
        s_page = A(:, :, 3);
        s_nest = s_page(:, 5);
        s_resh = reshape(s_page, [320, 2]);

        % Mutate slice -> parent A and sibling slices MUST NOT change
        orig_a1 = A(1, 3, 2);
        s_col(1) = -777;
        ok1 = (A(1, 3, 2) == orig_a1) && (s_col(1) == -777);

        % Mutate parent A in-place -> existing slice views s_page, s_nest, s_resh MUST retain old values!
        old_p1 = s_page(1, 5);
        A(1, 5, 3) = -999;
        ok2 = (s_page(1, 5) == old_p1) && (s_nest(1) == old_p1) && (s_resh(4 * 64 + 1, 1) == old_p1) && (A(1, 5, 3) == -999);

        % Clear parent C while keeping complex slice view alive!
        C = complex(randn(128, 8, 4), randn(128, 8, 4));
        c_ref = C(:, 4, 2) + 0;
        c_view = C(:, 4, 2);
        clear C;
        ok3 = max(abs(c_view - c_ref)) == 0;

        % All-real slice of a complex 3D array must narrow to real double
        Cz = complex(ones(64, 4, 2), zeros(64, 4, 2));
        Cz(1, 1, 1) = 1 + 2i;
        s_real = Cz(:, :, 2);
        ok4 = isreal(s_real) && isa(s_real, 'double');

        double(ok1 && ok2 && ok3 && ok4)
    )");
    EXPECT_DOUBLE_EQ(cowOk.toScalar(), 1.0);

    // 2. Fast O(1) uniform-grid interp1 across double, single, complex, matrix Y, and N-D xq
    Value interpOk = engine->eval(R"(
        x_uni = linspace(0, 10, 1001).';
        x_non = x_uni; x_non(800) = x_non(800) + 1e-4; % perturb 1 knot away from xq(1:200) to force general path
        yc = exp(1i * 0.7 * x_uni) + 0.2 * x_uni;
        xq = linspace(-0.5, 10.5, 400).';

        % Uniform vs non-uniform away from knot 500 must match
        u_lin = interp1(x_uni, yc, xq(1:200), 'linear', 0);
        n_lin = interp1(x_non, yc, xq(1:200), 'linear', 0);
        e_lin = max(abs(u_lin - n_lin));

        u_near = interp1(x_uni, yc, xq(1:200), 'nearest', 0);
        n_near = interp1(x_non, yc, xq(1:200), 'nearest', 0);
        e_near = max(abs(u_near - n_near));

        % Multi-column matrix Y + single precision + 2D query Xq
        Ymat = [sin(x_uni), cos(x_uni), x_uni.^2];
        Ym_q = interp1(x_uni, Ymat, [0.25; 1.5; 7.75], 'linear');
        ys_q = interp1(single(x_uni), single(sin(x_uni)), single(reshape(linspace(0, 9, 24), [4, 6])), 'linear');
        ok_s = isa(ys_q, 'single') && isequal(size(ys_q), [4, 6]) && max(abs(double(ys_q(:)) - sin(linspace(0, 9, 24).'))) < 1e-3;
        ok_m = isequal(size(Ym_q), [3, 3]) && abs(Ym_q(2, 3) - 2.25) < 1e-4;

        % Fused complex(zeros(size(t))) & ewise_blend
        cz = complex(zeros(size(ys_q)));
        ok_cz = ~isreal(cz) && isequal(size(cz), [4, 6]) && all(cz(:) == 0);

        double(e_lin < 1e-14 && e_near == 0 && ok_s && ok_m && ok_cz)
    )");
    EXPECT_DOUBLE_EQ(interpOk.toScalar(), 1.0);
}
