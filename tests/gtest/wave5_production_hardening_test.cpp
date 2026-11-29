// tests/gtest/wave5_production_hardening_test.cpp
//
// Production-hardening verification suite covering:
//   1. Per-engine memory quotas, non-allocating numkit:OutOfMemory recovery,
//      container OOM safety, and Value-outliving-Engine allocator lifetime.
//   2. Handle object lifecycle: delete(h), h.delete(), isvalid(h), h == g,
//      deleted-handle access rejection, deterministic user `function delete(obj)`
//      destructors, and 3-pass Trial-Deletion cycle collection (including C++
//      host-stack root preservation).
//   3. Monotonic execution timeouts (uncatchable by user try/catch), pause()
//      cancellation responsiveness, per-engine pause state isolation, and L1
//      PluginContext::checkCancelled().
//   4. 16-bit widened CALL_METHOD_MULTI (>15 inputs and >15 outputs), 32-bit
//      SourceLoc line numbers (>65,535 lines), and smart top-level script
//      batch compilation with mid-script function-shadowing & clear parity.
//   5. Deterministic parser/compiler/runtime torture & fuzz corpus.

#include "dual_engine_fixture.hpp"
#include <keel/time.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace numkit;
using m_test::DualEngineTest;

class ProductionHardeningDualTest : public DualEngineTest {};

// ============================================================================
// Block 1: Memory Quota, OOM Catch/Recovery, & Lifetime Safety
// ============================================================================

TEST_P(ProductionHardeningDualTest, MemoryQuotaCatchAndSessionRecovery)
{
    const keel::usize baseline = engine.memoryUsageBytes();
    engine.setMaxMemoryBytes(baseline + 2u * 1024u * 1024u); // +2 MiB headroom
    EXPECT_EQ(engine.maxMemoryBytes(), baseline + 2u * 1024u * 1024u);

    // Uncaught 32 MiB allocation throws numkit:OutOfMemory cleanly.
    bool caughtHost = false;
    try {
        eval("big = zeros(2000, 2000);");
    } catch (const numkit::Error &e) {
        caughtHost = true;
        EXPECT_EQ(e.identifier(), "numkit:OutOfMemory") << e.what();
    }
    EXPECT_TRUE(caughtHost);

    // Catching numkit:OutOfMemory inside try/catch ME works even at quota limit.
    eval("caughtId = ''; "
         "try; "
         "    huge = ones(1500, 1500); "
         "catch ME; "
         "    caughtId = ME.identifier; "
         "end");
    EXPECT_EQ(evalString("caughtId"), "numkit:OutOfMemory");

    // keel::Array<Value> container allocation (16 MiB cell array) also throws
    // numkit:OutOfMemory via the installed keel OOM handler instead of aborting.
    eval("caughtCellId = ''; "
         "try; "
         "    c = cell(1000, 1000); "
         "catch ME; "
         "    caughtCellId = ME.identifier; "
         "end");
    EXPECT_EQ(evalString("caughtCellId"), "numkit:OutOfMemory");

    // Engine session remains healthy and accurate after multiple OOMs.
    engine.setMaxMemoryBytes(0);
    EXPECT_DOUBLE_EQ(evalScalar("M = magic(5); sum(M(:))"), 325.0);
}

TEST(ProductionHardeningStandalone, ValueOutlivesEngineWithoutUAF)
{
    Value survivingMatrix;
    Value survivingHandle;
    {
        StandardEngine shortLived;
        shortLived.setMaxMemoryBytes(16u * 1024u * 1024u);
        survivingMatrix = shortLived.eval("reshape(1:100, 10, 10)");
        shortLived.eval(
            "classdef Box < handle\n"
            "    properties\n"
            "        Data = 123\n"
            "        Next\n"
            "    end\n"
            "end\n");
        survivingHandle = shortLived.eval("b = Box(); b.Next = b; b");
    }
    // Engine and its cyclic handle graph have been torn down; surviving Values
    // still safely read/destroy their buffers via refcounted QuotaAllocator.
    ASSERT_EQ(survivingMatrix.numel(), 100u);
    EXPECT_DOUBLE_EQ(survivingMatrix(0), 1.0);
    EXPECT_DOUBLE_EQ(survivingMatrix(99), 100.0);
    ASSERT_TRUE(survivingHandle.isObject());
    ASSERT_NE(survivingHandle.objectStateConst(), nullptr);
    EXPECT_TRUE(survivingHandle.objectStateConst()->deleted);
}

// ============================================================================
// Block 2: Handle Lifecycle, Destructors, & 3-Pass Trial-Deletion Cycle GC
// ============================================================================

TEST_P(ProductionHardeningDualTest, HandleDeleteIsValidEqualityAndInvalidAccess)
{
    eval(
        "classdef Node < handle\n"
        "    properties\n"
        "        Val = 10\n"
        "    end\n"
        "    methods\n"
        "        function y = twice(obj)\n"
        "            y = obj.Val * 2;\n"
        "        end\n"
        "    end\n"
        "end\n");

    eval("a = Node(); a.Val = 21; b = a; c = Node();");
    EXPECT_TRUE(evalBool("isvalid(a)"));
    EXPECT_TRUE(evalBool("a.isvalid()"));
    EXPECT_TRUE(evalBool("a == b"));
    EXPECT_FALSE(evalBool("a == c"));
    EXPECT_TRUE(evalBool("a ~= c"));
    EXPECT_DOUBLE_EQ(evalScalar("a.twice()"), 42.0);

    // Deleting `a` invalidates `b` (shared handle state) while `c` stays valid.
    eval("delete(a);");
    EXPECT_FALSE(evalBool("isvalid(a)"));
    EXPECT_FALSE(evalBool("isvalid(b)"));
    EXPECT_TRUE(evalBool("isvalid(c)"));
    EXPECT_TRUE(evalBool("isequal(isvalid([a, c]), [false, true])"));
    EXPECT_TRUE(evalBool("a == b"));

    // Idempotent repeat delete via both builtin and method syntax.
    eval("delete(a); b.delete();");
    EXPECT_NE(evalString("formatteddisplaytext(a)").find("deleted"), std::string::npos);

    // Property get, property set, and normal method calls on deleted handle throw.
    auto expectInvalidHandle = [&](const char *expr) {
        bool threw = false;
        try {
            eval(expr);
        } catch (const numkit::Error &e) {
            threw = true;
            EXPECT_EQ(e.identifier(), "numkit:class:InvalidHandle") << expr << ": " << e.what();
        }
        EXPECT_TRUE(threw) << expr;
    };
    expectInvalidHandle("x = a.Val;");
    expectInvalidHandle("a.Val = 99;");
    expectInvalidHandle("y = a.twice();");
}

TEST_P(ProductionHardeningDualTest, HandleDestructorAndTrialDeletionCycleGC)
{
    eval(
        "classdef Tracked < handle\n"
        "    properties\n"
        "        Id = 0\n"
        "        Peer = []\n"
        "        Bag = {}\n"
        "        Meta = struct()\n"
        "    end\n"
        "    methods\n"
        "        function obj = Tracked(id)\n"
        "            if nargin > 0\n"
        "                obj.Id = id;\n"
        "            end\n"
        "        end\n"
        "        function delete(obj)\n"
        "            global DLOG;\n"
        "            DLOG = [DLOG, obj.Id];\n"
        "        end\n"
        "    end\n"
        "end\n");
    eval("global DLOG; DLOG = [];");

    // 1. Scope-exit automatic destructor execution inside a user function.
    eval(
        "function makeTemp()\n"
        "    t = Tracked(101);\n"
        "end\n"
        "makeTemp();\n");
    EXPECT_DOUBLE_EQ(evalScalar("global DLOG; numel(DLOG)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("global DLOG; DLOG(1)"), 101.0);

    // 2. Explicit delete runs destructor immediately and NOT a second time on clear.
    eval("e = Tracked(202); delete(e); clear e;");
    EXPECT_DOUBLE_EQ(evalScalar("global DLOG; numel(DLOG)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("global DLOG; DLOG(2)"), 202.0);

    // 3. Cyclic graphs (direct + through cell/struct) vs C++ host-held cycle!
    eval("c1 = Tracked(301); c2 = Tracked(302); c1.Peer = c2; c2.Peer = c1;");
    eval("s1 = Tracked(401); s2 = Tracked(402); s3 = Tracked(403); "
         "s1.Bag = {s2}; s2.Meta. next = s3; s3.Peer = s1;");
    Value hostHeld = eval("h1 = Tracked(901); h2 = Tracked(902); h1.Peer = h2; h2.Peer = h1; h1");

    // Clear all workspace variables: c1/c2 and s1/s2/s3 become unreachable cycles
    // and MUST be collected, whereas h1/h2 are still reachable from C++ `hostHeld`!
    eval("clear c1 c2 s1 s2 s3 h1 h2;");
    EXPECT_DOUBLE_EQ(evalScalar("global DLOG; numel(DLOG)"), 7.0);
    EXPECT_FALSE(evalBool("global DLOG; any(DLOG == 901) || any(DLOG == 902)"));
    EXPECT_TRUE(engine.isValidHandleObject(hostHeld).toBool());

    // Now release the C++ host reference and run cycle collection -> 901 & 902 finalize!
    hostHeld = Value();
    EXPECT_EQ(engine.collectHandleCycles(), 2u);
    EXPECT_DOUBLE_EQ(evalScalar("global DLOG; numel(DLOG)"), 9.0);
    EXPECT_TRUE(evalBool("global DLOG; any(DLOG == 901) && any(DLOG == 902)"));

    // 4. Mass O(1) finalizer pool churn: 1,500 handle instances with user `delete`.
    eval("global DLOG; DLOG = []; "
         "for idx = 1:1500\n"
         "    tmp = Tracked(1);\n"
         "end\n"
         "clear tmp idx;");
    EXPECT_DOUBLE_EQ(evalScalar("global DLOG; numel(DLOG)"), 1500.0);
}

TEST_P(ProductionHardeningDualTest, DestructorCannotSwallowExecutionTimeoutAndStillMarksDeleted)
{
    eval(
        "classdef HangOnDelete < handle\n"
        "    properties\n"
        "        Peer\n"
        "    end\n"
        "    methods\n"
        "        function delete(obj)\n"
        "            while true\n"
        "            end\n"
        "        end\n"
        "    end\n"
        "end\n");
    eval("hd1 = HangOnDelete(); hd2 = HangOnDelete(); hd1.Peer = hd2; hd2.Peer = hd1;");

    engine.setExecutionTimeoutMs(35);
    bool timedOut = false;
    try {
        eval("delete(hd1);");
    } catch (const numkit::Error &e) {
        timedOut = true;
        EXPECT_EQ(e.identifier(), "numkit:ExecutionTimeout") << e.what();
    }
    engine.setExecutionTimeoutMs(0);
    EXPECT_TRUE(timedOut);
    // Even though `delete(hd1)` timed out, FinalizeStateGuard still marked `hd1`
    // deleted and cleared its cyclic properties cleanly.
    EXPECT_FALSE(evalBool("isvalid(hd1)"));
    eval("delete(hd1);"); // Idempotent no-op now that hd1 is already deleted.
}

TEST_P(ProductionHardeningDualTest, PeriodicCycleGCBoundsMemoryUnderChurn)
{
    eval(
        "classdef Link < handle\n"
        "    properties\n"
        "        Other\n"
        "        Payload\n"
        "    end\n"
        "end\n");
    const keel::usize beforeBytes = engine.memoryUsageBytes();
    // Allocate 1,200 cyclic pairs each holding an 8 KiB payload (~19.2 MiB total
    // if leaked; periodic GC at 1,024 handles reclaims unreachable cycles).
    eval(
        "for k = 1:1200\n"
        "    a = Link(); b = Link();\n"
        "    a.Payload = zeros(1, 1024);\n"
        "    b.Payload = zeros(1, 1024);\n"
        "    a.Other = b; b.Other = a;\n"
        "end\n"
        "clear a b k;\n");
    const keel::usize afterBytes = engine.memoryUsageBytes();
    EXPECT_LT(afterBytes, beforeBytes + 4u * 1024u * 1024u);
}

// ============================================================================
// Block 3: Execution Timeout, Pause Slice Cancel, & PluginContext Cancel
// ============================================================================

TEST_P(ProductionHardeningDualTest, ExecutionTimeoutUncatchableByUserTryCatch)
{
    engine.setExecutionTimeoutMs(35);
    EXPECT_EQ(engine.executionTimeoutMs(), 35u);

    const keel::u64 t0 = keel::monotonic_ms();
    bool timedOut = false;
    try {
        // Malicious script trying to swallow errors inside nested try/catch.
        eval("while true; try; while true; end; catch; end; end");
    } catch (const numkit::Error &e) {
        timedOut = true;
        EXPECT_EQ(e.identifier(), "numkit:ExecutionTimeout") << e.what();
    }
    const keel::u64 elapsedMs = keel::monotonic_ms() - t0;
    EXPECT_TRUE(timedOut);
    EXPECT_LT(elapsedMs, 2000u);

    // Pause(10) also aborts promptly on timeout instead of sleeping 10 seconds.
    bool pauseTimedOut = false;
    const keel::u64 tp0 = keel::monotonic_ms();
    try {
        eval("pause(10);");
    } catch (const numkit::Error &e) {
        pauseTimedOut = true;
        EXPECT_EQ(e.identifier(), "numkit:ExecutionTimeout");
    }
    EXPECT_TRUE(pauseTimedOut);
    EXPECT_LT(keel::monotonic_ms() - tp0, 2000u);

    //PluginContext::checkCancelled() aborts long C++ plugin loops too.
    engine.registerFunction("spin_plugin_test", [](keel::ArrayRef<Value>, keel::usize,
                                                   keel::MutArrayRef<Value> outs,
                                                   CallContext &ctx) {
        for (;;) {
            ctx.engine->checkCancelled();
        }
        outs[0] = Value();
    });
    bool pluginTimedOut = false;
    try {
        eval("spin_plugin_test();");
    } catch (const numkit::Error &e) {
        pluginTimedOut = true;
        EXPECT_EQ(e.identifier(), "numkit:ExecutionTimeout");
    }
    EXPECT_TRUE(pluginTimedOut);

    // Disabling timeout restores normal execution immediately.
    engine.setExecutionTimeoutMs(0);
    EXPECT_DOUBLE_EQ(evalScalar("sum(1:100)"), 5050.0);
}

TEST(ProductionHardeningStandalone, PauseStateIsolatedAcrossEngines)
{
    StandardEngine engA;
    StandardEngine engB;
    engA.eval("pause('off');");
    EXPECT_EQ(engA.eval("pause('query')").toString().as_ref(), "off");
    EXPECT_EQ(engB.eval("pause('query')").toString().as_ref(), "on");
}

// ============================================================================
// Blocks 4 & 5: Wide CALL_METHOD_MULTI, 32-Bit SourceLoc, & Script Batching
// ============================================================================

TEST_P(ProductionHardeningDualTest, WideCallMethodMulti20ArgsAnd20Outputs)
{
    eval(
        "classdef WideCalc\n"
        "    properties\n"
        "        Bias = 100\n"
        "    end\n"
        "    methods\n"
        "        function [o1,o2,o3,o4,o5,o6,o7,o8,o9,o10,"
        "                  o11,o12,o13,o14,o15,o16,o17,o18,o19,o20] = "
        "                 fan(obj, a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,"
        "                         a11,a12,a13,a14,a15,a16,a17,a18,a19,a20)\n"
        "            o1 = obj.Bias + a1;   o2 = obj.Bias + a2;   o3 = obj.Bias + a3;\n"
        "            o4 = obj.Bias + a4;   o5 = obj.Bias + a5;   o6 = obj.Bias + a6;\n"
        "            o7 = obj.Bias + a7;   o8 = obj.Bias + a8;   o9 = obj.Bias + a9;\n"
        "            o10 = obj.Bias + a10; o11 = obj.Bias + a11; o12 = obj.Bias + a12;\n"
        "            o13 = obj.Bias + a13; o14 = obj.Bias + a14; o15 = obj.Bias + a15;\n"
        "            o16 = obj.Bias + a16; o17 = obj.Bias + a17; o18 = obj.Bias + a18;\n"
        "            o19 = obj.Bias + a19; o20 = obj.Bias + a20;\n"
        "        end\n"
        "    end\n"
        "end\n");

    eval("w = WideCalc(); "
         "[r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20] = "
         "w.fan(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20);");
    EXPECT_DOUBLE_EQ(evalScalar("r1"), 101.0);
    EXPECT_DOUBLE_EQ(evalScalar("r16"), 116.0);
    EXPECT_DOUBLE_EQ(evalScalar("r20"), 120.0);
}

TEST_P(ProductionHardeningDualTest, SourceLocPreservesLineNumbersAbove65535)
{
    std::string bigSrc;
    bigSrc.reserve(70100);
    bigSrc.assign(70000, '\n'); // 70,000 leading newlines -> line 70,001
    bigSrc += "function boomHighLine()\n"; // line 70,001
    bigSrc += "    x = 1;\n";              // line 70,002
    bigSrc += "    error('high_line');\n"; // line 70,003
    bigSrc += "end\n";                     // line 70,004
    eval(bigSrc);

    eval("stackLine = 0; "
         "try; "
         "    boomHighLine(); "
         "catch ME; "
         "    stackLine = ME.stack(1).line; "
         "end");
    EXPECT_DOUBLE_EQ(evalScalar("stackLine"), 70003.0);
}

TEST_P(ProductionHardeningDualTest, LargeFlatScriptBatchingAndMidScriptShadowingParity)
{
    // 3,000 top-level statements with >3,000 distinct variables (would previously
    // run 3,000 separate compiler/VM passes, or overflow a naive single chunk if >65k).
    std::string script;
    script.reserve(64000);
    script += "v0 = 1;\n";
    for (int i = 1; i <= 3000; ++i) {
        script += "v" + std::to_string(i) + " = v" + std::to_string(i - 1) + " + 1;\n";
    }
    eval(script);
    EXPECT_DOUBLE_EQ(evalScalar("v3000"), 3001.0);

    // Mid-script function call -> variable shadowing -> clear -> function call again!
    eval(
        "y1 = sin(0);\n"
        "sin = [10, 20, 30];\n"
        "y2 = sin(2);\n"
        "w = whos('sin');\n"
        "hasSinVar = (numel(w) == 1);\n"
        "clear sin;\n"
        "y3 = sin(0);\n");
    EXPECT_DOUBLE_EQ(evalScalar("y1"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("y2"), 20.0);
    EXPECT_TRUE(evalBool("hasSinVar"));
    EXPECT_DOUBLE_EQ(evalScalar("y3"), 0.0);
}

// ============================================================================
// Block 6: Deterministic Parser / Compiler / Runtime Torture & Fuzz Suite
// ============================================================================

TEST_P(ProductionHardeningDualTest, TortureAndFuzzCorpusNeverCrashesOrCorruptsSession)
{
    engine.setExecutionTimeoutMs(100);
    engine.setMaxMemoryBytes(engine.memoryUsageBytes() + 16u * 1024u * 1024u);

    const std::vector<std::string> edgeCorpus = {
        "",
        "   \t\r\n  ",
        "%%%\n% comment only",
        "...",
        "1 + ... \n * 2",
        "[[[[[[[[[[1]]]]]]]]]]",
        "{{{{{{{{{{'a'}}}}}}}}}}",
        "((((((((((1 + 2))))))))))",
        "function; end",
        "classdef; end",
        "classdef Bad < ; properties x = ; end; end",
        "try; catch; catch; end",
        "for = 1:10; end",
        "while; end",
        "switch; case; otherwise; end",
        "a..b = 1;",
        "a.(1).(2){3}(4) = [];",
        "[a, ~, b, [c]] = deal(1, 2);",
        "@() @() @() 42",
        "1e9999999999999999999999",
        "'unterminated string literal",
        "\"unterminated double string",
        "zeros(-1, 5)",
        "1 / 0 + 0 / 0 - inf",
        "eval('eval(''1+1'')')",
        "global ; persistent ;",
    };

    for (const auto &snippet : edgeCorpus) {
        auto res = engine.evalSafe(snippet);
        (void)res;
    }

    // Deterministic xorshift64 token/character mutator fuzzing 200 inputs.
    static constexpr const char *kTokens[] = {
        "x", "y", "1", "0", "-1", "pi", "[]", "{}", "()", "+", "-", ".*", "/",
        "^", "'", ".'", "=", ";", ",", ":", "~", "&", "|", "&&", "||", "@(t)",
        "if ", "else ", "end;", "for k=1:2;", "try;", "catch ME;", "sin(", ")",
        "[", "]", "{", "}", ".f", "\n"
    };
    constexpr std::size_t nToks = sizeof(kTokens) / sizeof(kTokens[0]);
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto nextRand = [&]() -> std::uint64_t {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };

    for (int iter = 0; iter < 200; ++iter) {
        const std::size_t len = 1u + static_cast<std::size_t>(nextRand() % 28u);
        std::string fuzzCode;
        fuzzCode.reserve(len * 5u);
        for (std::size_t t = 0; t < len; ++t) {
            fuzzCode += kTokens[nextRand() % nToks];
        }
        auto res = engine.evalSafe(fuzzCode);
        (void)res;
    }

    // Reset limits and verify session integrity after 225+ malformed/random runs.
    engine.setExecutionTimeoutMs(0);
    engine.setMaxMemoryBytes(0);
    engine.clearCancel();
    eval("clear all;");
    EXPECT_DOUBLE_EQ(evalScalar("det([4 7; 2 6])"), 10.0);
}

INSTANTIATE_DUAL(ProductionHardeningDualTest);

} // namespace
