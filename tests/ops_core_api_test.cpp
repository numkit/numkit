// Engine-free direct C++ API tests for core tensor/datatype builtins (<numkit/builtin/builtin.hpp>).

#include <gtest/gtest.h>

#include <keel/complex.h>
#include <keel/core.h>
#include <keel/math.h>
#include <numkit/builtin/builtin.hpp>
#include <numkit/sys/rng.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <initializer_list>

namespace nb = numkit::builtin;
namespace ns = numkit::sys;
using numkit::Value;
using numkit::ValueType;

namespace {

Value makeRowVec(std::initializer_list<double> vals)
{
    Value v = Value::matrix(1u, vals.size(), ValueType::DOUBLE);
    double *dst = v.doubleDataMut();
    keel::usize i = 0u;
    for (double x : vals) dst[i++] = x;
    return v;
}

Value makeColVec(std::initializer_list<double> vals)
{
    Value v = Value::matrix(vals.size(), 1u, ValueType::DOUBLE);
    double *dst = v.doubleDataMut();
    keel::usize i = 0u;
    for (double x : vals) dst[i++] = x;
    return v;
}

} // namespace

TEST(OpsCoreApiTest, ArithmeticAndInnerProduct)
{
    const Value a = makeRowVec({1.0, 2.0, 3.0});
    const Value b = makeRowVec({4.0, 5.0, 6.0});
    const Value s = nb::plus(a, b);
    EXPECT_EQ(s.dims().rows(), 1u);
    EXPECT_EQ(s.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(s(0), 5.0);
    EXPECT_DOUBLE_EQ(s(2), 9.0);

    const Value p = nb::times(a, Value::scalar(2.0));
    EXPECT_DOUBLE_EQ(p(1), 4.0);

    // 1x3 * 3x1 exercises the shared dotMatScalar real fast path.
    const Value bCol = makeColVec({4.0, 5.0, 6.0});
    const Value dotVal = nb::mtimes(a, bCol);
    EXPECT_TRUE(dotVal.isScalar());
    EXPECT_DOUBLE_EQ(dotVal.toScalar(), 32.0);

    // Complex 1x2 * 2x1 exercises the complex dotMatScalar fast path.
    Value ca = Value::matrix(1u, 2u, ValueType::COMPLEX);
    ca.complexDataMut()[0] = keel::c64(1.0, 2.0);
    ca.complexDataMut()[1] = keel::c64(3.0, -1.0);
    Value cb = Value::matrix(2u, 1u, ValueType::COMPLEX);
    cb.complexDataMut()[0] = keel::c64(2.0, 1.0);
    cb.complexDataMut()[1] = keel::c64(0.0, 4.0);
    const Value cdot = nb::mtimes(ca, cb);
    EXPECT_TRUE(cdot.isComplex());
    EXPECT_DOUBLE_EQ(cdot.toComplexScalar().real(), 4.0);
    EXPECT_DOUBLE_EQ(cdot.toComplexScalar().imag(), 17.0);
}

TEST(OpsCoreApiTest, ElementaryMathAndComplexPromotion)
{
    const Value x = makeRowVec({0.0, keel::kPi / 2.0});
    const Value y = nb::sin(x);
    EXPECT_NEAR(y(0), 0.0, 1e-12);
    EXPECT_NEAR(y(1), 1.0, 1e-12);

    const Value r = nb::round(makeRowVec({-2.5, 2.5}));
    EXPECT_DOUBLE_EQ(r(0), -3.0);
    EXPECT_DOUBLE_EQ(r(1), 3.0);

    const Value cx = nb::complex(makeRowVec({1.0, 2.0}), makeRowVec({3.0, -4.0}));
    EXPECT_TRUE(cx.isComplex());
    EXPECT_DOUBLE_EQ(cx.complexData()[1].real(), 2.0);
    EXPECT_DOUBLE_EQ(cx.complexData()[1].imag(), -4.0);

    const Value a1 = nb::asecd(Value::scalar(2.0));
    EXPECT_NEAR(a1.toScalar(), 60.0, 1e-11);

    const Value a2 = nb::asecd(Value::scalar(0.5));
    EXPECT_TRUE(a2.isComplex());
    EXPECT_NE(a2.toComplexScalar().imag(), 0.0);
}

TEST(OpsCoreApiTest, ArrayManipulationGridsAndSort)
{
    const Value l = nb::linspace(0.0, 10.0, 6);
    EXPECT_EQ(l.numel(), 6u);
    EXPECT_DOUBLE_EQ(l(0), 0.0);
    EXPECT_DOUBLE_EQ(l(5), 10.0);

    const Value mat = nb::reshape(l, 2u, 3u);
    EXPECT_EQ(mat.dims().rows(), 2u);
    EXPECT_EQ(mat.dims().cols(), 3u);

    const auto [gx, gy] = nb::meshgrid(makeRowVec({1.0, 2.0}), makeRowVec({10.0, 20.0, 30.0}));
    EXPECT_EQ(gx.dims().rows(), 3u);
    EXPECT_EQ(gx.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(gx(2, 1), 2.0);
    EXPECT_DOUBLE_EQ(gy(2, 1), 30.0);

    const auto [nx, ny] = nb::ndgrid(makeRowVec({1.0, 2.0}), makeRowVec({10.0, 20.0, 30.0}));
    EXPECT_EQ(nx.dims().rows(), 2u);
    EXPECT_EQ(nx.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(nx(1, 2), 2.0);
    EXPECT_DOUBLE_EQ(ny(1, 2), 30.0);

    const auto [sv, idx] = nb::sort(makeRowVec({3.0, 1.0, 2.0}));
    EXPECT_DOUBLE_EQ(sv(0), 1.0);
    EXPECT_DOUBLE_EQ(sv(2), 3.0);
    EXPECT_DOUBLE_EQ(idx(0), 2.0);
}

TEST(OpsCoreApiTest, ReductionsAndLogical)
{
    const Value v = makeRowVec({1.0, 2.0, 3.0, 2.0});
    EXPECT_DOUBLE_EQ(nb::sum(v).toScalar(), 8.0);
    EXPECT_DOUBLE_EQ(nb::mean(v).toScalar(), 2.0);
    EXPECT_TRUE(nb::anyOf(v).toBool());
    EXPECT_TRUE(nb::allOf(v).toBool());
}

TEST(OpsCoreApiTest, DatatypesTextAndRng)
{
    const Value ch = nb::toChar(makeRowVec({65.0, 66.0, 67.0}));
    EXPECT_TRUE(ch.isChar());
    EXPECT_EQ(ch.toString(), "ABC");

    const Value st = nb::toString(makeRowVec({1.0, 2.5}));
    EXPECT_TRUE(st.isString());
    EXPECT_EQ(st.stringElemRef(1), "2.5");

    const Value lg = nb::logical(makeRowVec({0.0, -3.0, 2.0}));
    EXPECT_TRUE(lg.isLogical());
    EXPECT_EQ(lg.logicalData()[0], 0u);
    EXPECT_EQ(lg.logicalData()[1], 1u);

    const Value nanVec = makeRowVec({1.0, keel::Limits<double>::quiet_nan()});
    const Value miss = nb::ismissing(nanVec);
    EXPECT_EQ(miss.logicalData()[0], 0u);
    EXPECT_EQ(miss.logicalData()[1], 1u);

    ns::RngContext rng;
    rng.seed(42u);
    const Value rn = ns::rand(rng, 2u, 3u);
    EXPECT_EQ(rn.dims().rows(), 2u);
    EXPECT_EQ(rn.dims().cols(), 3u);
    const Value ri = ns::randi(rng, 10, 1u, 4u);
    EXPECT_EQ(ri.numel(), 4u);
}

TEST(OpsCoreApiTest, EqualityTopkrowsFindManipAndMatpow)
{
    const Value nanA = makeRowVec({1.0, keel::Limits<double>::quiet_nan()});
    const Value nanB = makeRowVec({1.0, keel::Limits<double>::quiet_nan()});
    EXPECT_FALSE(nb::valuesEqual(nanA, nanB, false));
    EXPECT_TRUE(nb::valuesEqual(nanA, nanB, true));

    Value m = Value::matrix(3u, 2u, ValueType::DOUBLE);
    m.elem(0, 0) = 1.0; m.elem(0, 1) = 10.0;
    m.elem(1, 0) = 1.0; m.elem(1, 1) = 20.0;
    m.elem(2, 0) = 2.0; m.elem(2, 1) = 5.0;
    const keel::i32 tkCols[2] = {1, 2};
    const bool tkDesc[2] = {false, true};
    const auto [tkB, tkI] = nb::topkrows(
        m, 2u, keel::ArrayRef<keel::i32>(tkCols, 2u), keel::ArrayRef<bool>(tkDesc, 2u));
    EXPECT_DOUBLE_EQ(tkB(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(tkB(0, 1), 20.0);
    EXPECT_DOUBLE_EQ(tkI(0), 2.0);
    EXPECT_DOUBLE_EQ(tkI(1), 1.0);

    Value cm = Value::matrix(3u, 1u, ValueType::COMPLEX);
    cm.complexDataMut()[0] = keel::c64(-5.0, 0.0);
    cm.complexDataMut()[1] = keel::c64(1.0, 3.0);
    cm.complexDataMut()[2] = keel::c64(2.0, 0.0);
    const Value tkAbs = nb::topkrowsValues(cm, 1u, {}, {}, "abs");
    EXPECT_DOUBLE_EQ(tkAbs.complexData()[0].real(), -5.0);

    const auto [fr, fc, fv] = nb::find<3>(m, 2u, true);
    EXPECT_EQ(fr.numel(), 2u);
    EXPECT_DOUBLE_EQ(fr(0), 2.0);
    EXPECT_DOUBLE_EQ(fc(0), 2.0);
    EXPECT_DOUBLE_EQ(fv(0), 20.0);
    EXPECT_DOUBLE_EQ(fv(1), 5.0);

    const Value rot = nb::rot90(m, 1);
    EXPECT_EQ(rot.dims().rows(), 2u);
    EXPECT_EQ(rot.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(rot(0, 0), 10.0);

    const Value trl = nb::tril(m, 0);
    EXPECT_DOUBLE_EQ(trl(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(trl(1, 1), 20.0);

    const auto [sx, sy, sz] = nb::sphere(4u);
    EXPECT_EQ(sx.dims().rows(), 5u);
    EXPECT_DOUBLE_EQ(sz(0, 0), -1.0);
    const auto [cx, cy, cz] = nb::cylinder(makeRowVec({2.0, 4.0}), 4u);
    EXPECT_EQ(cx.dims().rows(), 2u);
    EXPECT_EQ(cy.dims().cols(), 5u);
    EXPECT_DOUBLE_EQ(cz(1, 0), 1.0);
    const auto [ex, ey, ez] = nb::ellipsoid(1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 4u);
    EXPECT_DOUBLE_EQ(ex(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(ey(0, 0), 2.0);
    EXPECT_NEAR(ez(4, 0), 7.0, 1e-13);

    Value spd = Value::matrix(2u, 2u, ValueType::DOUBLE);
    spd.elem(0, 0) = 2.0; spd.elem(0, 1) = 1.0;
    spd.elem(1, 0) = 1.0; spd.elem(1, 1) = 2.0;
    const Value root = nb::mpower(spd, Value::scalar(0.5));
    const Value rec = nb::mtimes(root, root);
    EXPECT_NEAR(rec(0, 0), 2.0, 1e-12);
    EXPECT_NEAR(rec(0, 1), 1.0, 1e-12);
}

TEST(OpsCoreApiTest, PromotedValueApisAcrossAllBuiltinDomains)
{
    // ops / elfun / matfun
    EXPECT_DOUBLE_EQ(nb::bitshift(Value::scalar(3.0), Value::scalar(2.0)).toScalar(), 12.0);
    EXPECT_DOUBLE_EQ(nb::bitget(nb::bitset(Value::scalar(0.0), Value::scalar(3.0)), Value::scalar(3.0)).toScalar(), 1.0);
    EXPECT_NEAR(nb::round(Value::scalar(3.14159), Value::scalar(2.0)).toScalar(), 3.14, 1e-12);

    Value log2Outs[2];
    nb::log2(Value::scalar(12.0), keel::MutArrayRef<Value>(log2Outs, 2u));
    EXPECT_NEAR(log2Outs[0].toScalar(), 0.75, 1e-12);
    EXPECT_DOUBLE_EQ(log2Outs[1].toScalar(), 4.0);

    Value polOuts[2];
    nb::pol2cart(Value::scalar(0.0), Value::scalar(5.0), Value(), keel::MutArrayRef<Value>(polOuts, 2u));
    EXPECT_NEAR(polOuts[0].toScalar(), 5.0, 1e-12);
    EXPECT_NEAR(polOuts[1].toScalar(), 0.0, 1e-12);
    EXPECT_DOUBLE_EQ(nb::idivide(nb::int32(Value::scalar(7.0)), Value::scalar(2.0), Value::fromString("round")).toScalar(), 4.0);

    // datafun option-aware & RNG
    const Value vecNan = makeRowVec({1.0, keel::Limits<double>::quiet_nan(), 4.0, 2.0});
    const Value omitOpts[1] = {Value::fromString("omitnan")};
    EXPECT_DOUBLE_EQ(nb::sum(vecNan, keel::ArrayRef<Value>(omitOpts, 1u)).toScalar(), 7.0);

    Value maxOuts[2];
    nb::max(vecNan, keel::ArrayRef<Value>(omitOpts, 1u), keel::MutArrayRef<Value>(maxOuts, 2u));
    EXPECT_DOUBLE_EQ(maxOuts[0].toScalar(), 4.0);
    EXPECT_DOUBLE_EQ(maxOuts[1].toScalar(), 3.0);

    const Value seq = makeRowVec({1.0, 2.0, 4.0});
    EXPECT_DOUBLE_EQ(nb::cumsum(seq, keel::ArrayRef<Value>{})(2), 7.0);
    EXPECT_DOUBLE_EQ(nb::diff(seq, keel::ArrayRef<Value>{})(1), 2.0);

    ns::RngContext rngCtx;
    const Value seedArg[1] = {Value::scalar(123.0)};
    Value rngOut[1];
    nb::rng(keel::ArrayRef<Value>(seedArg, 1u), &rngCtx, keel::MutArrayRef<Value>(rngOut, 1u));
    const Value szArgs[2] = {Value::scalar(2.0), Value::scalar(3.0)};
    const Value rMat = nb::rand(keel::ArrayRef<Value>(szArgs, 2u), &rngCtx);
    EXPECT_EQ(rMat.dims().rows(), 2u);
    EXPECT_EQ(rMat.dims().cols(), 3u);

    // elmat
    const Value zeroArgs[4] = {Value::scalar(2.0), Value::scalar(2.0), Value::fromString("like"), Value::scalar(1.0)};
    const Value zMat = nb::zeros(keel::ArrayRef<Value>(zeroArgs, 4u));
    EXPECT_EQ(zMat.type(), ValueType::DOUBLE);
    EXPECT_EQ(zMat.numel(), 4u);

    const Value rep = nb::repmat(makeRowVec({5.0, 6.0}), Value::scalar(2.0), keel::ArrayRef<Value>{});
    EXPECT_EQ(rep.dims().rows(), 2u);
    EXPECT_EQ(rep.dims().cols(), 4u);

    Value sortOuts[2];
    nb::sort(makeRowVec({3.0, 1.0, 2.0}), keel::ArrayRef<Value>{}, keel::MutArrayRef<Value>(sortOuts, 2u));
    EXPECT_DOUBLE_EQ(sortOuts[0](0), 1.0);
    EXPECT_DOUBLE_EQ(sortOuts[1](0), 2.0);

    // datatypes & strfun
    const Value castRes = nb::cast(Value::scalar(3.9), Value::fromString("int32"));
    EXPECT_EQ(castRes.type(), ValueType::INT32);
    EXPECT_DOUBLE_EQ(castRes.toScalar(), 4.0);

    const Value tc = nb::typecast(castRes, Value::fromString("uint8"));
    EXPECT_EQ(tc.type(), ValueType::UINT8);
    EXPECT_EQ(tc.numel(), 4u);

    const Value nanArr = makeRowVec({1.0, keel::Limits<double>::quiet_nan()});
    const Value eqArgs[2] = {nanArr, nanArr};
    EXPECT_FALSE(nb::isequal(keel::ArrayRef<Value>(eqArgs, 2u)).toBool());
    EXPECT_TRUE(nb::isequaln(keel::ArrayRef<Value>(eqArgs, 2u)).toBool());

    const Value spArgs2[3] = {Value::fromString("%d-%s"), Value::scalar(7.0), Value::fromString("ok")};
    EXPECT_EQ(nb::sprintfCall(keel::ArrayRef<Value>(spArgs2, 3u)).toString(), "7-ok");

    Value scanOuts[2];
    const Value scanOpts[2] = {Value::fromString("10 20 30"), Value::fromString("%f")};
    nb::sscanf(keel::ArrayRef<Value>(scanOpts, 2u), keel::MutArrayRef<Value>(scanOuts, 2u));
    EXPECT_EQ(scanOuts[0].numel(), 3u);
    EXPECT_DOUBLE_EQ(scanOuts[1].toScalar(), 3.0);

    Value rxOut[1];
    nb::regexp(Value::fromString("abc123def"), Value::fromString("[0-9]+"),
               keel::ArrayRef<Value>{}, keel::MutArrayRef<Value>(rxOut, 1u));
    EXPECT_DOUBLE_EQ(rxOut[0].toScalar(), 4.0);

    EXPECT_EQ(nb::num2str(Value::scalar(42.0)).toString(), "42");
}

TEST(OpsCoreApiTest, ComplexSingleNativeStorageAndOps)
{
    EXPECT_EQ(numkit::elementSize(ValueType::COMPLEX_SINGLE), 8u);
    EXPECT_STREQ(numkit::mtypeName(ValueType::COMPLEX_SINGLE), "single");

    const Value zs = nb::single(Value::complexScalar(1.5, -2.5));
    EXPECT_EQ(zs.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_TRUE(zs.isComplex());
    EXPECT_EQ(zs.rawBytes(), 8u);
    EXPECT_FLOAT_EQ(zs.complexSingleData()[0].real(), 1.5f);
    EXPECT_FLOAT_EQ(zs.complexSingleData()[0].imag(), -2.5f);

    Value reS = Value::matrix(1u, 3u, ValueType::SINGLE);
    Value imS = Value::matrix(1u, 3u, ValueType::SINGLE);
    reS.singleDataMut()[0] = 3.0f;  reS.singleDataMut()[1] = -1.0f; reS.singleDataMut()[2] = 0.0f;
    imS.singleDataMut()[0] = 4.0f;  imS.singleDataMut()[1] = 2.0f;  imS.singleDataMut()[2] = -5.0f;

    const Value zv = nb::complex(reS, imS);
    EXPECT_EQ(zv.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(zv.rawBytes(), 24u);

    const Value rv = nb::real(zv);
    const Value iv = nb::imag(zv);
    const Value av = nb::abs(zv);
    EXPECT_EQ(rv.type(), ValueType::SINGLE);
    EXPECT_EQ(iv.type(), ValueType::SINGLE);
    EXPECT_EQ(av.type(), ValueType::SINGLE);
    EXPECT_FLOAT_EQ(av.singleData()[0], 5.0f);

    const Value cv = nb::conj(zv);
    const Value sv = nb::sign(zv);
    EXPECT_EQ(cv.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_FLOAT_EQ(cv.complexSingleData()[0].imag(), -4.0f);
    EXPECT_EQ(sv.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_NEAR(sv.complexSingleData()[0].real(), 0.6f, 1e-6f);
    EXPECT_NEAR(sv.complexSingleData()[0].imag(), 0.8f, 1e-6f);

    const Value added = nb::plus(zv, Value::scalar(2.0));
    const Value scaled = nb::times(zv, zs);
    EXPECT_EQ(added.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(scaled.type(), ValueType::COMPLEX_SINGLE);

    Value colS = Value::matrix(3u, 1u, ValueType::COMPLEX_SINGLE);
    colS.complexSingleDataMut()[0] = keel::c32(1.0f, 0.0f);
    colS.complexSingleDataMut()[1] = keel::c32(2.0f, 1.0f);
    colS.complexSingleDataMut()[2] = keel::c32(0.0f, -1.0f);
    EXPECT_EQ(nb::mtimes(zv, colS).type(), ValueType::COMPLEX_SINGLE);

    EXPECT_EQ(nb::sum(zv).type(), ValueType::COMPLEX_SINGLE);
    auto [minV, minI] = nb::min(zv);
    auto [maxV, maxI] = nb::max(zv);
    EXPECT_EQ(minV.type(), ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(maxV.type(), ValueType::COMPLEX_SINGLE);
    (void)minI;
    (void)maxI;

    EXPECT_TRUE(nb::any(zv, 0).toBool());
    EXPECT_TRUE(nb::all(zv, 0).toBool());

    Value sortOuts[2];
    nb::sort(zv, keel::ArrayRef<Value>{}, keel::MutArrayRef<Value>(sortOuts, 2u));
    EXPECT_EQ(sortOuts[0].type(), ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(nb::cumsum(zv).type(), ValueType::COMPLEX_SINGLE);
    EXPECT_EQ(nb::diff(zv).type(), ValueType::COMPLEX_SINGLE);

    // Narrow back to SINGLE when imaginary components cancel to zero
    const Value canceled = nb::plus(zv, cv);
    EXPECT_EQ(canceled.type(), ValueType::SINGLE);
    EXPECT_FLOAT_EQ(canceled.singleData()[0], 6.0f);
}
