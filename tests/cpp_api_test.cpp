// Direct C++20 API tests for <numkit/numkit.hpp>, <numkit/io.hpp>, and <numkit/value/text_format.hpp>
// verifying engine creation, nargout-free multi-output IO, and Value/module C++ surfaces.

#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/hash_map.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/io.hpp>
#include <numkit/numkit.hpp>
#include <numkit/sys/vfs.hpp>
#include <numkit/value/text_format.hpp>

namespace ni = numkit::io;
using numkit::Value;
using numkit::ValueType;

namespace {

keel::UniquePtr<numkit::sys::CallbackFS> makeMemFs(
    keel::HashMap<keel::String, keel::String> &store, keel::StringRef scheme)
{
    return keel::make_unique<numkit::sys::CallbackFS>(
        scheme,
        [&store](keel::StringRef p) {
            if (const auto *v = store.get(keel::String::from(p)))
                return v->clone();
            return keel::String{};
        },
        [&store](keel::StringRef p, keel::StringRef content) {
            store.put(keel::String::from(p), keel::String::from(content));
        },
        [&store](keel::StringRef p) {
            return store.get(keel::String::from(p)) != nullptr;
        });
}

} // namespace

TEST(NumkitCppApiTest, StandardEngineAndFormattedIo)
{
    auto engine = numkit::makeStandardEngine();
    ASSERT_TRUE(engine != nullptr);

    const Value res = engine->eval("x = sum([10, 20, 30]);");
    EXPECT_DOUBLE_EQ(res.toScalar(), 60.0);

    Value spArgs[1] = {Value::scalar(7.0)};
    const Value spOut = numkit::sprintfValue(Value::fromString("n=%d"), keel::ArrayRef<Value>(spArgs, 1));
    EXPECT_EQ(spOut.toString(), "n=7");

    // nargout-free multi-output sscanf: 2-slot MutArrayRef populates [A, count].
    Value scArgs[2] = {Value::fromString("12 34 56"), Value::fromString("%d")};
    Value scOuts[2];
    numkit::sscanf(keel::ArrayRef<Value>(scArgs, 2), keel::MutArrayRef<Value>(scOuts, 2));
    EXPECT_EQ(scOuts[0].numel(), 3u);
    EXPECT_DOUBLE_EQ(scOuts[0](1), 34.0);
    EXPECT_DOUBLE_EQ(scOuts[1].toScalar(), 3.0);
}

TEST(NumkitCppApiTest, PureTextAndPathHelpers)
{
    const Value m = ni::csvreadFromString("1,2,3\n4,5,6\n");
    EXPECT_EQ(m.dims().rows(), 2u);
    EXPECT_EQ(m.dims().cols(), 3u);
    EXPECT_DOUBLE_EQ(m(1, 2), 6.0);

    const Value rm = ni::readmatrixFromString("a;b\n10;20\n30;40\n");
    EXPECT_EQ(rm.dims().rows(), 2u);
    EXPECT_DOUBLE_EQ(rm(1, 0), 30.0);

    const keel::StringRef parts[3] = {"alpha", "beta", "gamma.txt"};
    const Value full = ni::fullfile(keel::ArrayRef<keel::StringRef>(parts, 3));
    EXPECT_NE(full.toString().find("gamma.txt"), keel::kInvalidIndex);

    const auto [folder, name, ext] = ni::fileparts<3>("dir/sub/sample.csv");
    EXPECT_EQ(name.toString(), "sample");
    EXPECT_EQ(ext.toString(), ".csv");
    EXPECT_FALSE(folder.toString().empty());
}

TEST(NumkitCppApiTest, NargoutFreeFileIoAndSaveLoad)
{
    auto engine = numkit::makeStandardEngine();
    keel::HashMap<keel::String, keel::String> memFiles;
    engine->registerVirtualFS(makeMemFs(memFiles, "memtest"));

    auto &fs = engine->fsContext();

    // Write and read back binary bytes via numkit::io::{fopen,fwrite,fread,fclose}.
    Value openOptsW[1] = {Value::fromString("wb")};
    Value fidOut[1];
    ni::fopen(Value::fromString("memtest:/bin.dat"), keel::ArrayRef<Value>(openOptsW, 1), &fs,
              keel::MutArrayRef<Value>(fidOut, 1), engine->allocator());
    ASSERT_GE(fidOut[0].toScalar(), 0.0);

    Value payload = Value::matrix(1u, 3u, ValueType::UINT8, engine->allocator());
    payload.uint8DataMut()[0] = 10u;
    payload.uint8DataMut()[1] = 20u;
    payload.uint8DataMut()[2] = 30u;
    Value wrOpts[1] = {Value::fromString("uint8")};
    Value wrCount = ni::fwrite(fidOut[0], payload, keel::ArrayRef<Value>(wrOpts, 1), &fs, engine->allocator());
    EXPECT_DOUBLE_EQ(wrCount.toScalar(), 3.0);

    (void)ni::fclose(fidOut[0], &fs, engine->allocator());

    Value openOptsR[1] = {Value::fromString("rb")};
    ni::fopen(Value::fromString("memtest:/bin.dat"), keel::ArrayRef<Value>(openOptsR, 1), &fs,
              keel::MutArrayRef<Value>(fidOut, 1), engine->allocator());
    ASSERT_GE(fidOut[0].toScalar(), 0.0);

    Value rdOpts[2] = {Value::scalar(3.0), Value::fromString("uint8=>double")};
    Value rdOuts[2];
    ni::fread(fidOut[0], keel::ArrayRef<Value>(rdOpts, 2), &fs,
              keel::MutArrayRef<Value>(rdOuts, 2), engine->allocator());
    EXPECT_EQ(rdOuts[0].numel(), 3u);
    EXPECT_DOUBLE_EQ(rdOuts[0](1), 20.0);
    EXPECT_DOUBLE_EQ(rdOuts[1].toScalar(), 3.0);

    (void)ni::fclose(fidOut[0], &fs, engine->allocator());

    // Save + load via numkit::io::saveMat / loadMat
    Value vars = Value::structure(engine->allocator());
    vars.field("savedVar") = Value::scalar(123.5, engine->allocator());
    ni::saveMat(vars, "memtest:/ws.mat", 5, false, false, &fs, engine->allocator());

    const Value loaded = ni::loadMat("memtest:/ws.mat", {}, &fs, engine->allocator());
    EXPECT_TRUE(loaded.isStruct());
    EXPECT_DOUBLE_EQ(loaded.field("savedVar").toScalar(), 123.5);
}
