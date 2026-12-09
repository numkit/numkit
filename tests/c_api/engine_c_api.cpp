// tests/c_api/engine_c_api.cpp
//
// Standalone C-ABI tests for `numkit/numkit` (`numkit_c` Full Engine).
#include <numkit/core/c_api.h>

#include <chrono>
#include <gtest/gtest.h>
#include <thread>

namespace {

int doubleHostFn(void * /*userData*/,
                 const numkit_val *const *args,
                 size_t nargs,
                 size_t /*nargout*/,
                 numkit_val **outs,
                 numkit_error *err)
{
    if (nargs < 1) return 1;
    double v = numkit_val_as_double(args[0], err);
    if (err->code != 0) return 1;
    if (outs != nullptr) {
        outs[0] = numkit_val_scalar(2.0 * v);
    }
    return 0;
}

} // namespace

TEST(NumkitEngineCApi, EvalWorkspaceCallbackAndResolve)
{
    const int64_t base = numkit_debug_live_values();
    numkit_error err{};
    numkit_engine_ctx *ctx = numkit_engine_create(&err);
    ASSERT_NE(ctx, nullptr) << err.message;

    numkit_val *res = numkit_engine_eval(ctx, "M = magic(4); sum(diag(M))", &err);
    ASSERT_NE(res, nullptr) << err.message;
    EXPECT_DOUBLE_EQ(numkit_val_as_double(res, &err), 34.0);
    numkit_val_release(res);

    numkit_val *mVar = numkit_engine_workspace_get(ctx, "M", &err);
    ASSERT_NE(mVar, nullptr) << err.message;
    EXPECT_EQ(numkit_val_numel(mVar), 16u);
    numkit_val_release(mVar);

    numkit_val *kVal = numkit_val_scalar(3.5);
    ASSERT_EQ(numkit_engine_workspace_set(ctx, "k", kVal, &err), 0);
    numkit_val_release(kVal);

    ASSERT_EQ(numkit_engine_register_fn(ctx, nullptr, "host_twice", &doubleHostFn, nullptr, &err), 0);
    numkit_val *cbRes = numkit_engine_eval(ctx, "host_twice(k + 1.5)", &err);
    ASSERT_NE(cbRes, nullptr) << err.message;
    EXPECT_DOUBLE_EQ(numkit_val_as_double(cbRes, &err), 10.0);
    numkit_val_release(cbRes);

    numkit_val *cbAssigned = numkit_engine_eval(ctx, "y = host_twice(k + 2.5); y", &err);
    ASSERT_NE(cbAssigned, nullptr) << err.message;
    EXPECT_DOUBLE_EQ(numkit_val_as_double(cbAssigned, &err), 12.0);
    numkit_val_release(cbAssigned);

    const numkit_fn *sinFn = numkit_engine_resolve(ctx, nullptr, "sin");
    ASSERT_NE(sinFn, nullptr);
    numkit_val *zero = numkit_val_scalar(0.0);
    const numkit_val *in[1] = {zero};
    numkit_val *sinOut = nullptr;
    ASSERT_EQ(numkit_engine_invoke(ctx, sinFn, in, 1, 1, &sinOut, &err), 0);
    EXPECT_DOUBLE_EQ(numkit_val_as_double(sinOut, &err), 0.0);
    numkit_val_release(sinOut);
    numkit_val_release(zero);

    numkit_engine_destroy(ctx);
    EXPECT_EQ(numkit_debug_live_values(), base);
}

TEST(NumkitEngineCApi, CooperativeCancelFromHostThread)
{
    const int64_t base = numkit_debug_live_values();
    numkit_error err{};
    numkit_engine_ctx *ctx = numkit_engine_create(&err);
    ASSERT_NE(ctx, nullptr) << err.message;
    EXPECT_EQ(numkit_engine_is_cancel_requested(ctx), 0);

    std::thread canceller([ctx]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        numkit_engine_request_cancel(ctx);
    });
    numkit_val *interrupted = numkit_engine_eval(ctx, "x = 0; while true; x = x + 1; end", &err);
    canceller.join();

    EXPECT_EQ(interrupted, nullptr);
    EXPECT_NE(err.code, 0);
    EXPECT_EQ(numkit_engine_is_cancel_requested(ctx), 1);

    numkit_engine_clear_cancel(ctx);
    EXPECT_EQ(numkit_engine_is_cancel_requested(ctx), 0);

    numkit_val *ok = numkit_engine_eval(ctx, "6 * 7", &err);
    ASSERT_NE(ok, nullptr) << err.message;
    EXPECT_DOUBLE_EQ(numkit_val_as_double(ok, &err), 42.0);
    numkit_val_release(ok);

    numkit_engine_destroy(ctx);
    EXPECT_EQ(numkit_debug_live_values(), base);
}

TEST(NumkitEngineCApi, MemoryQuotaTimeoutAndHandleCycleTeardown)
{
    const int64_t base = numkit_debug_live_values();
    numkit_error err{};
    numkit_engine_ctx *ctx = numkit_engine_create(&err);
    ASSERT_NE(ctx, nullptr) << err.message;

    // 1. Live memory telemetry and hard memory limit via C-API.
    const size_t initialUsed = numkit_engine_memory_usage(ctx);
    EXPECT_GT(initialUsed, 0u);
    numkit_engine_set_memory_limit(ctx, initialUsed + 2u * 1024u * 1024u);
    EXPECT_EQ(numkit_engine_get_memory_limit(ctx), initialUsed + 2u * 1024u * 1024u);

    numkit_val *oomRes = numkit_engine_eval(ctx, "zeros(2000, 2000)", &err);
    EXPECT_EQ(oomRes, nullptr);
    EXPECT_NE(err.code, 0);

    numkit_engine_set_memory_limit(ctx, 0);
    EXPECT_EQ(numkit_engine_get_memory_limit(ctx), 0u);

    // 2. Execution timeout via C-API.
    numkit_engine_set_timeout_ms(ctx, 30);
    EXPECT_EQ(numkit_engine_get_timeout_ms(ctx), 30u);
    numkit_val *toRes = numkit_engine_eval(ctx, "while true; end", &err);
    EXPECT_EQ(toRes, nullptr);
    EXPECT_NE(err.code, 0);

    numkit_engine_set_timeout_ms(ctx, 0);
    numkit_val *ok = numkit_engine_eval(ctx, "21 * 2", &err);
    ASSERT_NE(ok, nullptr) << err.message;
    EXPECT_DOUBLE_EQ(numkit_val_as_double(ok, &err), 42.0);
    numkit_val_release(ok);

    // 3. Leave a cyclic classdef < handle graph in workspace and destroy ctx:
    //    numkit_debug_live_values() must return cleanly to `base` with zero leaks.
    numkit_val *cyc = numkit_engine_eval(
        ctx,
        "classdef Cyc < handle; properties; Peer; Data; end; end\n"
        "a = Cyc(); b = Cyc(); a.Data = ones(10, 10); a.Peer = b; b.Peer = a; 1",
        &err);
    ASSERT_NE(cyc, nullptr) << err.message;
    numkit_val_release(cyc);

    numkit_engine_destroy(ctx);
    EXPECT_EQ(numkit_debug_live_values(), base);
}
