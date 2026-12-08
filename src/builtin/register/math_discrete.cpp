// Register adapters for discrete math, histograms, and set operations.
// Compute logic lives engine-free in modules/ops (`numkit/builtin/datafun.hpp`).

#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/builtin/datafun.hpp>
#include <numkit/builtin/specfun.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::builtin {

namespace detail {

namespace {

inline bool wantsFlag(keel::ArrayRef<Value> args, keel::usize start, keel::StringRef flag)
{
    for (keel::usize i = start; i < args.size(); ++i)
        if (args[i].isText() && keel::StringRef(args[i].toString()).equals_ignore_ascii_case(flag))
            return true;
    return false;
}

inline keel::MutArrayRef<Value> activeOuts(keel::MutArrayRef<Value> outs, keel::usize nargout) noexcept
{
    const keel::usize n = keel::min<keel::usize>(keel::max<keel::usize>(nargout, 1u), outs.size());
    return outs.slice(0u, n);
}

} // namespace

void builtin_unique(keel::ArrayRef<Value> args, keel::usize nargout,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "unique");
    auto *mr = ctx.engine->allocator();

    bool useRows = false;
    bool stable  = false;
    bool last    = false;
    for (keel::usize i = 1; i < args.size(); ++i) {
        if (!args[i].isText())
            throw Error("unique: extra arguments must be string flags",
                        0, 0, "unique", "", "numkit:unique:badArg");
        const keel::String s = args[i].toString();
        const keel::StringRef sr(s);
        if (sr.equals_ignore_ascii_case("rows"))        useRows = true;
        else if (sr.equals_ignore_ascii_case("stable")) stable  = true;
        else if (sr.equals_ignore_ascii_case("sorted")) stable  = false;
        else if (sr.equals_ignore_ascii_case("first"))  last    = false;
        else if (sr.equals_ignore_ascii_case("last"))   last    = true;
        else
            throw Error(keel::format("unique: unknown flag '{}'", s),
                        0, 0, "unique", "", "numkit:unique:badFlag");
    }

    if (useRows) {
        if (nargout <= 1) {
            outs[0] = uniqueRows(args[0], stable, mr);
            return;
        }
        auto [c, ia, ic] = uniqueRowsWithIndices(args[0], stable, last, mr);
        outs[0] = keel::move(c);
        if (nargout > 1) outs[1] = keel::move(ia);
        if (nargout > 2) outs[2] = keel::move(ic);
        return;
    }

    if (nargout <= 1) {
        outs[0] = unique(args[0], stable, mr);
        return;
    }
    auto [c, ia, ic] = uniqueWithIndices(args[0], stable, last, mr);
    outs[0] = keel::move(c);
    if (nargout > 1) outs[1] = keel::move(ia);
    if (nargout > 2) outs[2] = keel::move(ic);
}

void builtin_histcounts(keel::ArrayRef<Value> args, keel::usize nargout,
                        keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "histcounts");
    auto *mr = ctx.engine->allocator();

    HistNorm norm = HistNorm::Count;
    Value edges = Value::Empty;
    bool haveEdges = false;
    HistBinSpec spec;

    auto requireNumBins = [](keel::f64 v) {
        if (!(keel::is_finite(v) && v >= 1.0 && v == keel::floor(v)))
            throw Error("histcounts: number of bins must be a positive integer",
                        0, 0, "histcounts", "", "numkit:histcounts:badNumBins");
    };

    keel::usize optStart = 1;
    if (args.size() >= 2 && args[1].type() != ValueType::CHAR) {
        if (args[1].numel() == 1) {
            requireNumBins(args[1].toScalar());
            spec.hasNumBins = true;
            spec.numBins = args[1].toScalar();
        } else {
            edges = args[1];
            haveEdges = true;
        }
        optStart = 2;
    }

    for (keel::usize i = optStart; i + 1 < args.size(); ++i) {
        if (args[i].type() != ValueType::CHAR) continue;
        const keel::String keyStr = args[i].toString();
        const keel::StringRef key(keyStr);
        if (key.equals_ignore_ascii_case("normalization")) {
            if (args[i + 1].type() != ValueType::CHAR)
                throw Error("histcounts: 'Normalization' value must be a string",
                            0, 0, "histcounts", "", "numkit:histcounts:badNorm");
            const keel::String mStr = args[i + 1].toString();
            const keel::StringRef m(mStr);
            if      (m.equals_ignore_ascii_case("count"))        norm = HistNorm::Count;
            else if (m.equals_ignore_ascii_case("probability"))  norm = HistNorm::Probability;
            else if (m.equals_ignore_ascii_case("countdensity")) norm = HistNorm::CountDensity;
            else if (m.equals_ignore_ascii_case("pdf"))          norm = HistNorm::Pdf;
            else if (m.equals_ignore_ascii_case("cumcount"))     norm = HistNorm::CumCount;
            else if (m.equals_ignore_ascii_case("cdf"))          norm = HistNorm::Cdf;
            else
                throw Error(keel::format("histcounts: unknown Normalization '{}'", m),
                            0, 0, "histcounts", "", "numkit:histcounts:badNorm");
            ++i;
        } else if (key.equals_ignore_ascii_case("binedges")) {
            edges = args[i + 1];
            haveEdges = true;
            ++i;
        } else if (key.equals_ignore_ascii_case("numbins")) {
            requireNumBins(args[i + 1].toScalar());
            spec.hasNumBins = true;
            spec.numBins = args[i + 1].toScalar();
            ++i;
        } else if (key.equals_ignore_ascii_case("binwidth")) {
            const keel::f64 w = args[i + 1].toScalar();
            if (!(keel::is_finite(w) && w > 0.0))
                throw Error("histcounts: 'BinWidth' must be a positive scalar",
                            0, 0, "histcounts", "", "numkit:histcounts:badBinWidth");
            spec.hasBinWidth = true;
            spec.binWidth = w;
            ++i;
        } else if (key.equals_ignore_ascii_case("binlimits")) {
            const Value &bl = args[i + 1];
            if ((!bl.isNumeric() && !bl.isLogical()) || bl.isComplex() || bl.numel() != 2)
                throw Error("histcounts: 'BinLimits' must be a two-element real numeric vector",
                            0, 0, "histcounts", "", "numkit:histcounts:badBinLimits");
            spec.hasBinLimits = true;
            keel::f64 blBuf[2];
            bl.copyAsDouble(blBuf);
            spec.limLo = blBuf[0];
            spec.limHi = blBuf[1];
            ++i;
        } else if (key.equals_ignore_ascii_case("binmethod")) {
            if (args[i + 1].type() != ValueType::CHAR)
                throw Error("histcounts: 'BinMethod' value must be a string",
                            0, 0, "histcounts", "", "numkit:histcounts:badBinMethod");
            const keel::String mStr = args[i + 1].toString();
            const keel::StringRef m(mStr);
            if      (m.equals_ignore_ascii_case("auto"))     spec.method = HistBinMethod::Auto;
            else if (m.equals_ignore_ascii_case("scott"))    spec.method = HistBinMethod::Scott;
            else if (m.equals_ignore_ascii_case("fd"))       spec.method = HistBinMethod::Fd;
            else if (m.equals_ignore_ascii_case("integers")) spec.method = HistBinMethod::Integers;
            else if (m.equals_ignore_ascii_case("sturges"))  spec.method = HistBinMethod::Sturges;
            else if (m.equals_ignore_ascii_case("sqrt"))     spec.method = HistBinMethod::Sqrt;
            else
                throw Error(keel::format("histcounts: 'BinMethod' '{}' not supported", m),
                            0, 0, "histcounts", "", "numkit:histcounts:badBinMethod");
            ++i;
        } else {
            throw Error(keel::format("histcounts: option '{}' not supported", key),
                        0, 0, "histcounts", "", "numkit:histcounts:badOption");
        }
    }

    histcounts(args[0], edges, haveEdges, spec, norm, activeOuts(outs, nargout), mr);
}

void builtin_histc(keel::ArrayRef<Value> args, keel::usize nargout,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 3, "histc");
    argcheck::checkNargin(args.size(), 2, 3, "histc");
    const bool hasDim = (args.size() >= 3);
    const keel::i32 dim = hasDim ? argcheck::dimArg(args[2], "histc") : 0;
    histc(args[0], args[1], dim, hasDim, activeOuts(outs, nargout), ctx.engine->allocator());
}

void builtin_ismember(keel::ArrayRef<Value> args, keel::usize nargout,
                      keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "ismember");
    argcheck::checkNargin(args.size(), 2, 4, "ismember");
    auto *mr = ctx.engine->allocator();
    if (wantsFlag(args, 2, "rows")) {
        auto [tf, loc] = ismemberRows(args[0], args[1], /*wantLoc=*/nargout > 1, mr);
        outs[0] = keel::move(tf);
        if (nargout > 1) outs[1] = keel::move(loc);
        return;
    }
    if (nargout > 1) {
        auto [tf, loc] = ismemberWithLoc(args[0], args[1], mr);
        outs[0] = keel::move(tf);
        outs[1] = keel::move(loc);
        return;
    }
    outs[0] = ismember(args[0], args[1], mr);
}

void builtin_union(keel::ArrayRef<Value> args, keel::usize nargout,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "union");
    argcheck::checkNargin(args.size(), 2, 4, "union");
    auto outView = activeOuts(outs, nargout);
    auto *mr = ctx.engine->allocator();
    if (wantsFlag(args, 2, "rows"))
        setUnionRows(args[0], args[1], outView, mr);
    else
        setUnion(args[0], args[1], wantsFlag(args, 2, "stable"), outView, mr);
}

void builtin_intersect(keel::ArrayRef<Value> args, keel::usize nargout,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "intersect");
    argcheck::checkNargin(args.size(), 2, 4, "intersect");
    auto outView = activeOuts(outs, nargout);
    auto *mr = ctx.engine->allocator();
    if (wantsFlag(args, 2, "rows"))
        setIntersectRows(args[0], args[1], outView, mr);
    else
        setIntersect(args[0], args[1], wantsFlag(args, 2, "stable"), outView, mr);
}

void builtin_setdiff(keel::ArrayRef<Value> args, keel::usize nargout,
                     keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "setdiff");
    argcheck::checkNargin(args.size(), 2, 4, "setdiff");
    auto outView = activeOuts(outs, nargout);
    auto *mr = ctx.engine->allocator();
    if (wantsFlag(args, 2, "rows"))
        setDiffRows(args[0], args[1], outView, mr);
    else
        setDiff(args[0], args[1], wantsFlag(args, 2, "stable"), outView, mr);
}

void builtin_discretize(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                        keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "discretize");
    outs[0] = discretize(args[0], args[1], ctx.engine->allocator());
}

void builtin_primes(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "primes");
    outs[0] = primes(args[0].toScalar(), ctx.engine->allocator());
}

void builtin_isprime(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                     keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "isprime");
    outs[0] = isprime(args[0], ctx.engine->allocator());
}

void builtin_factor(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "factor");
    if (!args[0].isScalar())
        throw Error("factor: argument must be a scalar",
                    0, 0, "factor", "", "numkit:factor:notScalar");
    outs[0] = factor(args[0].toScalar(), ctx.engine->allocator());
}

void builtin_perms(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "perms");
    outs[0] = perms(args[0], ctx.engine->allocator());
}

void builtin_factorial(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "factorial");
    outs[0] = factorial(args[0], ctx.engine->allocator());
}

void builtin_nchoosek(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                      keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "nchoosek");
    auto *mr = ctx.engine->allocator();
    if (args[0].isScalar())
        outs[0] = nchoosek(args[0].toScalar(), args[1].toScalar(), mr);
    else
        outs[0] = nchoosekCombinations(args[0], args[1].toScalar(), mr);
}

void builtin_setxor(keel::ArrayRef<Value> args, keel::usize nargout,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "setxor");
    argcheck::checkNargin(args.size(), 2, 4, "setxor");
    auto outView = activeOuts(outs, nargout);
    auto *mr = ctx.engine->allocator();
    if (wantsFlag(args, 2, "rows"))
        setxorRows(args[0], args[1], outView, mr);
    else
        setxor(args[0], args[1], outView, mr);
}

void builtin_allunique(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "allunique");
    outs[0] = allunique(args[0], ctx.engine->allocator());
}

void builtin_numunique(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 2, "numunique");
    outs[0] = numunique(args[0], ctx.engine->allocator());
}

void builtin_ismembertol(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                         keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, "ismembertol");
    keel::f64 tol = (args.size() >= 3 && !args[2].isEmpty())
                        ? args[2].toScalar()
                        : 1e-6;
    outs[0] = ismembertol(args[0], args[1], tol, ctx.engine->allocator());
}

void builtin_uniquetol(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                       keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, "uniquetol");
    keel::f64 tol = (args.size() >= 2 && !args[1].isEmpty())
                        ? args[1].toScalar()
                        : 1e-6;
    outs[0] = uniquetol(args[0], tol, ctx.engine->allocator());
}

} // namespace detail

} // namespace numkit::builtin
