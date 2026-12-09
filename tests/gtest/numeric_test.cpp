// toolboxes/builtin/tests/numeric_test.cpp
// Phase 7: hypot/nthroot/expm1/log1p/gcd/lcm/bit*

#include <keel/math.h>
#include "dual_engine_fixture.hpp"
#include <cmath>

using namespace m_test;

class NumericTest : public DualEngineTest
{};

// ── hypot ───────────────────────────────────────────────────

TEST_P(NumericTest, HypotScalar)
{
    EXPECT_DOUBLE_EQ(evalScalar("hypot(3, 4);"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("hypot(0, 0);"), 0.0);
}

TEST_P(NumericTest, HypotVectorBroadcast)
{
    eval("v = hypot([3 5 8], [4 12 15]);");
    auto *v = getVarPtr("v");
    EXPECT_DOUBLE_EQ(v->doubleData()[0], 5.0);
    EXPECT_DOUBLE_EQ(v->doubleData()[1], 13.0);
    EXPECT_DOUBLE_EQ(v->doubleData()[2], 17.0);
}

TEST_P(NumericTest, HypotOverflowSafe)
{
    // hypot avoids intermediate overflow; sqrt(x^2+y^2) would overflow.
    EXPECT_NEAR(evalScalar("hypot(1e200, 1e200);"),
                keel::sqrt(2.0) * 1e200, 1e185);
}

// ── nthroot ─────────────────────────────────────────────────

TEST_P(NumericTest, NthrootBasic)
{
    EXPECT_NEAR(evalScalar("nthroot(8, 3);"), 2.0, 1e-12);
    EXPECT_NEAR(evalScalar("nthroot(81, 4);"), 3.0, 1e-12);
}

TEST_P(NumericTest, NthrootNegativeOddRoot)
{
    // -8 cube root = -2 (real)
    EXPECT_NEAR(evalScalar("nthroot(-8, 3);"), -2.0, 1e-12);
    EXPECT_NEAR(evalScalar("nthroot(-32, 5);"), -2.0, 1e-12);
}

TEST_P(NumericTest, NthrootNegativeEvenRootIsNaN)
{
    EXPECT_TRUE(keel::is_nan(evalScalar("nthroot(-4, 2);")));
}

// ── expm1 / log1p ──────────────────────────────────────────

TEST_P(NumericTest, Expm1NearZero)
{
    // exp(x) - 1 for small x — accurate via expm1
    EXPECT_NEAR(evalScalar("expm1(1e-15);"), 1e-15, 1e-25);
    EXPECT_NEAR(evalScalar("expm1(0);"), 0.0, 1e-12);
    EXPECT_NEAR(evalScalar("expm1(1);"), keel::exp(1.0) - 1.0, 1e-12);
}

TEST_P(NumericTest, Log1pNearZero)
{
    EXPECT_NEAR(evalScalar("log1p(1e-15);"), 1e-15, 1e-25);
    EXPECT_NEAR(evalScalar("log1p(0);"), 0.0, 1e-12);
    EXPECT_NEAR(evalScalar("log1p(1);"), keel::log(2.0), 1e-12);
}

TEST_P(NumericTest, Expm1Vector)
{
    eval("v = expm1([0 1 -1]);");
    auto *v = getVarPtr("v");
    EXPECT_NEAR(v->doubleData()[0], 0.0, 1e-12);
    EXPECT_NEAR(v->doubleData()[1], keel::exp(1.0) - 1.0, 1e-12);
    EXPECT_NEAR(v->doubleData()[2], keel::exp(-1.0) - 1.0, 1e-12);
}

// ── gcd / lcm ──────────────────────────────────────────────

TEST_P(NumericTest, GcdBasic)
{
    EXPECT_DOUBLE_EQ(evalScalar("gcd(12, 18);"), 6.0);
    EXPECT_DOUBLE_EQ(evalScalar("gcd(7, 5);"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("gcd(0, 5);"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("gcd(0, 0);"), 0.0);
}

TEST_P(NumericTest, GcdNegative)
{
    // gcd is always non-negative
    EXPECT_DOUBLE_EQ(evalScalar("gcd(-12, 18);"), 6.0);
    EXPECT_DOUBLE_EQ(evalScalar("gcd(-12, -18);"), 6.0);
}

TEST_P(NumericTest, GcdVector)
{
    eval("v = gcd([12 15 8], [18 25 12]);");
    auto *v = getVarPtr("v");
    EXPECT_DOUBLE_EQ(v->doubleData()[0], 6.0);
    EXPECT_DOUBLE_EQ(v->doubleData()[1], 5.0);
    EXPECT_DOUBLE_EQ(v->doubleData()[2], 4.0);
}

// [g,u,v]=gcd(a,b): Bezout coefficients with a*u+b*v=g (MATLAB R2025b).
// nk previously only supported the 1-output form. DEEP-PROBE 2026-05-30.
TEST_P(NumericTest, GcdExtendedBezout)
{
    eval("[g,u,v] = gcd(12, 18);");
    EXPECT_DOUBLE_EQ(evalScalar("g"), 6.0);
    EXPECT_DOUBLE_EQ(evalScalar("u"), -1.0);
    EXPECT_DOUBLE_EQ(evalScalar("v"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("12*u + 18*v"), 6.0);   // Bezout identity
    eval("[g2,u2,v2] = gcd(8, 5);");
    EXPECT_DOUBLE_EQ(evalScalar("u2"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("v2"), -3.0);
    // Negatives: g >= 0, coefficients normalized with it.
    eval("[g3,u3,v3] = gcd(-12, 18);");
    EXPECT_DOUBLE_EQ(evalScalar("g3"), 6.0);
    EXPECT_DOUBLE_EQ(evalScalar("u3"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("v3"), 1.0);
    // gcd(0,0) -> [0,0,0].
    eval("[g4,u4,v4] = gcd(0, 0);");
    EXPECT_DOUBLE_EQ(evalScalar("g4"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("u4"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("v4"), 0.0);
    // Elementwise over vectors.
    eval("[gv,uv,vv] = gcd([12 8], [18 5]);");
    EXPECT_DOUBLE_EQ(evalScalar("uv(1)"), -1.0);
    EXPECT_DOUBLE_EQ(evalScalar("vv(2)"), -3.0);
    // 1-output form still works.
    EXPECT_DOUBLE_EQ(evalScalar("gcd(12, 18)"), 6.0);
}

TEST_P(NumericTest, LcmBasic)
{
    EXPECT_DOUBLE_EQ(evalScalar("lcm(4, 6);"), 12.0);
    EXPECT_DOUBLE_EQ(evalScalar("lcm(7, 5);"), 35.0);
    EXPECT_DOUBLE_EQ(evalScalar("lcm(0, 5);"), 0.0);
}

TEST_P(NumericTest, LcmGcdRelationship)
{
    // gcd(a, b) * lcm(a, b) == |a*b|
    const double a = 36, b = 24;
    eval("g = gcd(36, 24); l = lcm(36, 24);");
    EXPECT_DOUBLE_EQ(getVar("g") * getVar("l"), a * b);
}

// ── bitand / bitor / bitxor ────────────────────────────────

TEST_P(NumericTest, BitandBasic)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitand(12, 10);"), 8.0);  // 1100 & 1010 = 1000
    EXPECT_DOUBLE_EQ(evalScalar("bitand(255, 15);"), 15.0);
}

TEST_P(NumericTest, BitorBasic)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitor(12, 10);"), 14.0); // 1100 | 1010 = 1110
    EXPECT_DOUBLE_EQ(evalScalar("bitor(0, 0);"), 0.0);
}

TEST_P(NumericTest, BitxorBasic)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitxor(12, 10);"), 6.0);  // 1100 ^ 1010 = 0110
    EXPECT_DOUBLE_EQ(evalScalar("bitxor(255, 255);"), 0.0);
}

TEST_P(NumericTest, BitwiseElementwise)
{
    eval("v = bitand([12 255 1], [10 15 3]);");
    auto *v = getVarPtr("v");
    EXPECT_DOUBLE_EQ(v->doubleData()[0], 8.0);
    EXPECT_DOUBLE_EQ(v->doubleData()[1], 15.0);
    EXPECT_DOUBLE_EQ(v->doubleData()[2], 1.0);
}

// ── bitshift ────────────────────────────────────────────────

TEST_P(NumericTest, BitshiftLeft)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitshift(1, 4);"), 16.0);
    EXPECT_DOUBLE_EQ(evalScalar("bitshift(3, 2);"), 12.0);
}

TEST_P(NumericTest, BitshiftRight)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitshift(16, -2);"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("bitshift(255, -4);"), 15.0);
}

TEST_P(NumericTest, BitshiftZero)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitshift(42, 0);"), 42.0);
}

// ── bitcmp ──────────────────────────────────────────────────

TEST_P(NumericTest, BitcmpUint8)
{
    // ~0xAA = 0x55 in 8-bit
    EXPECT_DOUBLE_EQ(evalScalar("bitcmp(170, 'uint8');"), 85.0);
    EXPECT_DOUBLE_EQ(evalScalar("bitcmp(0, 'uint8');"), 255.0);
    EXPECT_DOUBLE_EQ(evalScalar("bitcmp(255, 'uint8');"), 0.0);
}

TEST_P(NumericTest, BitcmpUint16)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitcmp(0, 'uint16');"), 65535.0);
    EXPECT_DOUBLE_EQ(evalScalar("bitcmp(1, 'uint16');"), 65534.0);
}

TEST_P(NumericTest, BitcmpUint32)
{
    EXPECT_DOUBLE_EQ(evalScalar("bitcmp(0, 'uint32');"), 4294967295.0);
}

TEST_P(NumericTest, DecicOde15iAndBvpinitBvp4c)
{
    // decic + ode15i on implicit ODE: yp + 2*y = 0, y(0) = 1 => y(t) = exp(-2*t)
    eval("f_imp = @(t, y, yp) yp + 2*y;");
    eval("[y0_m, yp0_m, resn] = decic(f_imp, 0, 1, 1, 0, 0);");
    EXPECT_NEAR(getVar("y0_m"), 1.0, 1e-10);
    EXPECT_NEAR(getVar("yp0_m"), -2.0, 1e-8);
    EXPECT_LT(getVar("resn"), 1e-9);
    eval("[ti, yi] = ode15i(f_imp, [0 1], y0_m, yp0_m);");
    EXPECT_NEAR(evalScalar("yi(end);"), keel::exp(-2.0), 1e-3);

    // bvpinit + bvp4c + deval on y'' + y = 0, y(0) = 0, y(pi/2) = 1 => y(x) = sin(x)
    eval("ode_bvp = @(x, y) [y(2); -y(1)];");
    eval("bc_bvp  = @(ya, yb) [ya(1); yb(1) - 1];");
    eval("solinit = bvpinit(linspace(0, pi/2, 10), [0; 1]);");
    eval("sol = bvp4c(ode_bvp, bc_bvp, solinit);");
    EXPECT_NEAR(evalScalar("deval(sol, pi/4, 1);"), keel::sin(keel::kPi / 4.0), 1e-4);
    EXPECT_NEAR(evalScalar("deval(sol, pi/4, 2);"), keel::cos(keel::kPi / 4.0), 1e-4);
}

TEST_P(NumericTest, VmathSingleComplexAndFusionParity)
{
    eval("x = linspace(-0.8, 0.8, 2048);");
    eval("xs = single(x);");
    eval("ys_sin = sin(xs); ys_cos = cos(xs); ys_tan = tan(xs); ys_asin = asin(xs);");
    EXPECT_DOUBLE_EQ(evalScalar("double(isa(ys_sin, 'single'));"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(isa(ys_tan, 'single'));"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(isa(ys_asin, 'single'));"), 1.0);
    EXPECT_LT(evalScalar("max(abs(double(ys_sin) - sin(x)));"), 5e-7);
    EXPECT_LT(evalScalar("max(abs(double(ys_cos) - cos(x)));"), 5e-7);
    EXPECT_LT(evalScalar("max(abs(double(ys_tan) - tan(x)));"), 1e-6);
    EXPECT_LT(evalScalar("max(abs(double(ys_asin) - asin(x)));"), 5e-7);

    // Out-of-domain single -> SingleComplex promotion
    eval("ys_oob = asin(single([-2, 0.5, 2]));");
    EXPECT_DOUBLE_EQ(evalScalar("double(isa(ys_oob, 'single'));"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(~isreal(ys_oob));"), 1.0);
    EXPECT_LT(evalScalar("max(abs(double(ys_oob) - asin([-2, 0.5, 2])));"), 1e-6);

    // Fused single affine bit-exactness vs unfused
    eval("t_unfused = 2.5 .* xs + single(0.3); ref_s = sin(t_unfused);");
    eval("fused_s = sin(2.5 .* xs + single(0.3));");
    EXPECT_DOUBLE_EQ(evalScalar("double(isequaln(fused_s, ref_s));"), 1.0);

    // Complex SIMD batch (full suite: trig, inverse trig, hyperbolic, exp/log, sqrt, pow, real/imag)
    eval("xc = complex(x, 0.4 .* x + 0.1);");
    EXPECT_LT(evalScalar("max(abs(sin(xc).^2 + cos(xc).^2 - 1));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(tan(xc) - sin(xc) ./ cos(xc)));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(cosh(xc).^2 - sinh(xc).^2 - 1));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(tanh(xc) - sinh(xc) ./ cosh(xc)));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(sin(asin(xc)) - xc));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(cos(acos(xc)) - xc));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(tan(atan(xc)) - xc));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(sinh(asinh(xc)) - xc));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(cosh(acosh(xc + 2)) - (xc + 2)));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(tanh(atanh(0.5 .* xc)) - 0.5 .* xc));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(expm1(1e-6 .* xc) - (exp(1e-6 .* xc) - 1)));"), 1e-15);
    EXPECT_LT(evalScalar("max(abs(exp(log(xc)) - xc));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(log2(xc) .* log(2) - log(xc)));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(log10(xc) .* log(10) - log(xc)));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(log1p(1e-6 .* xc) - log(1 + 1e-6 .* xc)));"), 1e-15);
    EXPECT_LT(evalScalar("max(abs(sqrt(xc).^2 - xc));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(xc.^0.5 - sqrt(xc)));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs((2 + 0.5i).^xc - exp(xc .* log(2 + 0.5i))));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(xc.^(0.3 .* xc) - exp(0.3 .* xc .* log(xc))));"), 1e-13);
    EXPECT_LT(evalScalar("max(abs(complex(real(xc), imag(xc)) - xc));"), 1e-15);
    EXPECT_LT(evalScalar("max(abs(abs(exp(1i .* x)) - 1));"), 1e-14);
    EXPECT_LT(evalScalar("max(abs(conj(conj(xc)) - xc));"), 1e-15);

    // Single & double batch erf / erfc / pol2cart
    eval("es = erf(xs); ecs = erfc(xs);");
    EXPECT_DOUBLE_EQ(evalScalar("double(isa(es, 'single') && isa(ecs, 'single'));"), 1.0);
    EXPECT_LT(evalScalar("max(abs(double(es) + double(ecs) - 1));"), 1e-6);
    EXPECT_LT(evalScalar("max(abs(erf(x) + erfc(x) - 1));"), 1e-14);
    eval("[px, py] = pol2cart(xs, single(abs(x) + 0.5)); [th, rh] = cart2pol(px, py);");
    EXPECT_DOUBLE_EQ(evalScalar("double(isa(px, 'single') && isa(th, 'single'));"), 1.0);
    EXPECT_LT(evalScalar("max(abs(double(rh) - (abs(x) + 0.5)));"), 1e-6);
}

TEST_P(NumericTest, ComplexSingleEndToEndParity)
{
    eval("z = single([1+2i, 3-4i; -1+0.5i, 2+1i]);");
    eval("w = whos('z');");
    EXPECT_DOUBLE_EQ(evalScalar("w.bytes;"), 32.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(strcmp(w.class, 'single'));"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(w.complex);"), 1.0);
    EXPECT_EQ(eval("z;").type(), numkit::ValueType::COMPLEX_SINGLE);

    // Mixed single / complex-single arithmetic and transpose / ctranspose
    eval("z_plus = z + single(2);");
    EXPECT_EQ(eval("z_plus;").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_LT(evalScalar("max(abs(double(z_plus) - (double(z) + 2)), [], 'all');"), 1e-6);
    eval("z_prod = z .* single([1 2; 3 4]); z_mat = z * z'; z_tp = z.';");
    EXPECT_EQ(eval("z_prod;").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(eval("z_mat;").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(eval("z_tp;").type(), numkit::ValueType::COMPLEX_SINGLE);

    // Reductions, transforms, roots, concatenation, indexing, and real narrowing
    EXPECT_EQ(eval("sum(z);").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(eval("min(z);").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(eval("max(z);").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_DOUBLE_EQ(evalScalar("double(all(any(z)));"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("double(all(all(z)));"), 1.0);

    eval("fz = fft(single([1+1i, 2-1i, 3+0.5i, 4]));");
    EXPECT_EQ(eval("fz;").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_LT(evalScalar("max(abs(double(fz) - fft([1+1i, 2-1i, 3+0.5i, 4])));"), 1e-5);

    eval("rz = roots(single([1, 0, 1]));");
    EXPECT_EQ(eval("rz;").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_LT(evalScalar("max(abs(abs(double(rz)) - 1));"), 1e-6);

    eval("zc = [z, single([5; 6])];");
    EXPECT_EQ(eval("zc;").type(), numkit::ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(eval("z(1, 2);").type(), numkit::ValueType::COMPLEX_SINGLE);

    eval("zr = z - 1i .* imag(z);");
    EXPECT_EQ(eval("zr;").type(), numkit::ValueType::SINGLE);
    EXPECT_DOUBLE_EQ(evalScalar("double(isreal(zr) && isa(zr, 'single'));"), 1.0);
}

INSTANTIATE_DUAL(NumericTest);
