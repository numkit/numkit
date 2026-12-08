// Direct C++20 API tests for <numkit/numkit.hpp>, <numkit/io/...>, and <numkit/runtime/...>
// verifying engine creation, nargout-free multi-output IO, and Value/builtin C++ surfaces.

#include <gtest/gtest.h>

#include <keel/core.h>
#include <keel/hash_map.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/io/file_io/fileio.hpp>
#include <numkit/io/paths/paths.hpp>
#include <numkit/io/text/csv.hpp>
#include <numkit/io/text/extras.hpp>
#include <numkit/numkit.hpp>
#include <numkit/runtime/saveload.hpp>
#include <numkit/sys/vfs.hpp>

namespace nb = numkit::builtin;
namespace ni = numkit::io;
namespace nr = numkit::runtime;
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
    const Value spOut = nb::sprintf(Value::fromString("n=%d"), keel::ArrayRef<Value>(spArgs, 1));
    EXPECT_EQ(spOut.toString(), "n=7");

    // nargout-free multi-output sscanf: 2-slot MutArrayRef populates [A, count].
    Value scArgs[2] = {Value::fromString("12 34 56"), Value::fromString("%d")};
    Value scOuts[2];
    nb::sscanf(keel::ArrayRef<Value>(scArgs, 2), keel::MutArrayRef<Value>(scOuts, 2));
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

    const auto [folder, name, ext] = ni::fileparts("dir/sub/sample.csv");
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

    // Write and read back binary bytes via nargout-free io::fopen/fwrite/fread/fclose.
    Value openW[2] = {Value::fromString("memtest:/bin.dat"), Value::fromString("wb")};
    Value fidOut[1];
    ni::fopen(fs, keel::ArrayRef<Value>(openW, 2), keel::MutArrayRef<Value>(fidOut, 1), engine->allocator());
    ASSERT_GE(fidOut[0].toScalar(), 0.0);

    Value payload = Value::matrix(1u, 3u, ValueType::UINT8, engine->allocator());
    payload.uint8DataMut()[0] = 10u;
    payload.uint8DataMut()[1] = 20u;
    payload.uint8DataMut()[2] = 30u;
    Value wrArgs[3] = {fidOut[0], payload, Value::fromString("uint8")};
    Value wrOut[1];
    ni::fwrite(fs, keel::ArrayRef<Value>(wrArgs, 3), keel::MutArrayRef<Value>(wrOut, 1), engine->allocator());
    EXPECT_DOUBLE_EQ(wrOut[0].toScalar(), 3.0);

    ni::fclose(fs, keel::ArrayRef<Value>(fidOut, 1), keel::MutArrayRef<Value>(wrOut, 1), engine->allocator());

    Value openR[2] = {Value::fromString("memtest:/bin.dat"), Value::fromString("rb")};
    ni::fopen(fs, keel::ArrayRef<Value>(openR, 2), keel::MutArrayRef<Value>(fidOut, 1), engine->allocator());
    ASSERT_GE(fidOut[0].toScalar(), 0.0);

    Value rdArgs[3] = {fidOut[0], Value::scalar(3.0), Value::fromString("uint8=>double")};
    Value rdOuts[2];
    ni::fread(fs, keel::ArrayRef<Value>(rdArgs, 3), keel::MutArrayRef<Value>(rdOuts, 2), engine->allocator());
    EXPECT_EQ(rdOuts[0].numel(), 3u);
    EXPECT_DOUBLE_EQ(rdOuts[0](1), 20.0);
    EXPECT_DOUBLE_EQ(rdOuts[1].toScalar(), 3.0);

    ni::fclose(fs, keel::ArrayRef<Value>(fidOut, 1), keel::MutArrayRef<Value>(wrOut, 1), engine->allocator());

    // Save + load (empty outs = workspace assign, 1-slot outs = return struct).
    (void)engine->eval("savedVar = 123.5;");
    Value svArgs[2] = {Value::fromString("memtest:/ws.mat"), Value::fromString("savedVar")};
    nr::save(*engine, engine->workspaceEnv(), keel::ArrayRef<Value>(svArgs, 2));

    Value ldArgs[1] = {Value::fromString("memtest:/ws.mat")};
    Value ldOut[1];
    nr::load(*engine, engine->workspaceEnv(), keel::ArrayRef<Value>(ldArgs, 1), keel::MutArrayRef<Value>(ldOut, 1));
    EXPECT_TRUE(ldOut[0].isStruct());
    EXPECT_DOUBLE_EQ(ldOut[0].field("savedVar").toScalar(), 123.5);

    (void)engine->eval("clear savedVar;");
    nr::load(*engine, engine->workspaceEnv(), keel::ArrayRef<Value>(ldArgs, 1), keel::MutArrayRef<Value>{});
    EXPECT_DOUBLE_EQ(engine->eval("savedVar").toScalar(), 123.5);
}
