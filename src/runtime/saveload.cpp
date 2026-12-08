// runtime/src/saveload.cpp
//
// Workspace-persistence builtins (save / load). Dispatches between the
// ASCII backend (saveload_ascii.cpp) and the binary .mat backend
// (saveload_mat.cpp) based on flags and the filename's extension —
// matching default conventions (binary .mat unless `-ascii` is given).

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/runtime/saveload.hpp>

#include <numkit/core/engine.hpp>
#include <numkit/core/environment.hpp>
#include <numkit/core/types.hpp>
#include <numkit/sys/vfs.hpp>
namespace numkit::runtime {

// ── Backends ─────────────────────────────────────────────────────────

void saveAscii(Engine &engine, Environment &env,
               keel::StringRef filename,
               keel::ArrayRef<keel::String> varnames);

void loadAscii(Engine &engine, Environment &env,
               keel::StringRef filename,
               keel::MutArrayRef<Value> outs);

struct SaveMatFlags {
    keel::i32 matVersion = 5;
    bool explicitVersion = false;
    bool noCompression = false;
    bool appendMode = false;
    keel::String structVarName;
};

void saveMat(Engine &engine, Environment &env,
             keel::StringRef filename,
             keel::ArrayRef<keel::String> varnames,
             const SaveMatFlags &flags);

void loadMat(Engine &engine, Environment &env,
             keel::StringRef filename,
             keel::ArrayRef<keel::String> varnames,
             keel::MutArrayRef<Value> outs);

namespace {

bool extractScalarTextArg(const Value &v, keel::String &out)
{
    if (v.isChar()) {
        out = v.toString();
        return true;
    }
    if (v.isString() && v.numel() == 1) {
        out = v.stringElem(0);
        return true;
    }
    return false;
}

bool endsWithIgnoreCase(keel::StringRef s, keel::StringRef suffix)
{
    if (s.size() < suffix.size()) return false;
    for (keel::usize i = 0; i < suffix.size(); ++i) {
        char a = s[s.size() - suffix.size() + i];
        char b = suffix[i];
        if (keel::to_ascii_lower(a)
            != keel::to_ascii_lower(b))
            return false;
    }
    return true;
}

} // namespace

// ════════════════════════════════════════════════════════════════════════
// save / load Entry Points
// ════════════════════════════════════════════════════════════════════════

void save(Engine &engine, Environment &env, keel::ArrayRef<Value> args)
{
    keel::String filename;
    if (args.empty() || !extractScalarTextArg(args[0], filename))
        throw Error("save: filename required");
    engine.syncFrameToEnv(&env);

    // Three-way mode pick: explicit flag wins; otherwise extension hint;
    // otherwise default to binary mat.
    enum class Mode { Auto, Ascii, Mat };
    Mode mode = Mode::Auto;
    // matVersion follows -vN flag convention: 4 = MAT4, 5/6 = MAT5,
    // 7 = MAT5 + zlib, 73 = MAT 7.3 (HDF5). `-mat` alone defaults to 5.
    // Whichever `-vN` appears last wins.
    SaveMatFlags matFlags{};
    matFlags.matVersion = 5;

    keel::ArenaTemp scratch = keel::get_scratch(engine.allocator());
    keel::Array<keel::String> varnames(scratch.allocator());
    for (keel::usize i = 1; i < args.size(); ++i) {
        keel::String s;
        if (!extractScalarTextArg(args[i], s))
            continue;
        if (s == "-ascii") { mode = Mode::Ascii; continue; }
        if (s == "-mat") { mode = Mode::Mat; continue; }
        if (s == "-v4") { mode = Mode::Mat; matFlags.matVersion = 4; matFlags.explicitVersion = true; continue; }
        if (s == "-v6") { mode = Mode::Mat; matFlags.matVersion = 6; matFlags.explicitVersion = true; continue; }
        if (s == "-v7") { mode = Mode::Mat; matFlags.matVersion = 7; matFlags.explicitVersion = true; continue; }
        if (s == "-v7.3") { mode = Mode::Mat; matFlags.matVersion = 73; matFlags.explicitVersion = true; continue; }
        if (s == "-nocompression") { mode = Mode::Mat; matFlags.noCompression = true; continue; }
        if (s == "-append") { mode = Mode::Mat; matFlags.appendMode = true; continue; }
        if (s == "-struct") {
            mode = Mode::Mat;
            if (i + 1 >= args.size() || !extractScalarTextArg(args[i + 1], matFlags.structVarName)) {
                throw Error("save: -struct requires a struct variable name");
            }
            ++i;
            continue;
        }
        if (!s.empty() && s.front() == '-')
            throw Error(keel::format("save: unsupported flag '{}'", s));
        varnames.push_back(keel::move(s));
    }

    if (mode == Mode::Auto) {
        if (endsWithIgnoreCase(filename.as_ref(), ".mat")) {
            mode = Mode::Mat;
        } else if (filename.find('.') == keel::kInvalidIndex) {
            filename.append(".mat");
            mode = Mode::Mat;
        } else {
            mode = Mode::Ascii;
        }
    } else if (mode == Mode::Mat && filename.find('.') == keel::kInvalidIndex) {
        filename.append(".mat");
    }

    if (mode == Mode::Mat) {
        saveMat(engine, env, filename.as_ref(), varnames.as_ref(), matFlags);
    } else {
        saveAscii(engine, env, filename.as_ref(), varnames.as_ref());
    }
}

void load(Engine &engine, Environment &env, keel::ArrayRef<Value> args,
          keel::MutArrayRef<Value> outs)
{
    keel::String filename;
    if (args.empty() || !extractScalarTextArg(args[0], filename))
        throw Error("load: filename required");

    enum class Mode { Auto, Ascii, Mat };
    Mode mode = Mode::Auto;
    keel::ArenaTemp scratch = keel::get_scratch(engine.allocator());
    keel::Array<keel::String> varnames(scratch.allocator());
    for (keel::usize i = 1; i < args.size(); ++i) {
        keel::String s;
        if (!extractScalarTextArg(args[i], s)) continue;
        if (s == "-ascii") { mode = Mode::Ascii; continue; }
        if (s == "-mat" || s == "-v4" || s == "-v6" || s == "-v7" || s == "-v7.3") {
            mode = Mode::Mat;
            continue;
        }
        if (!s.empty() && s.front() == '-')
            throw Error(keel::format("load: unsupported flag '{}'", s));
        varnames.push_back(keel::move(s));
    }

    auto fileExists = [&](keel::StringRef cand) -> bool {
        try {
            auto rp = engine.resolvePath(cand);
            if (!rp.fs || !rp.fs->exists(rp.path.as_ref())) return false;
            auto st = rp.fs->stat(rp.path.as_ref());
            return st && st->kind == FileStat::Kind::File;
        } catch (...) {
            return false;
        }
    };

    const bool hasExt = filename.find('.') != keel::kInvalidIndex;
    keel::String withMat = keel::format("{}.mat", filename);
    if (!hasExt && fileExists(withMat.as_ref())) {
        filename = keel::move(withMat);
    } else if (!fileExists(filename.as_ref())) {
        if (!endsWithIgnoreCase(filename.as_ref(), ".mat") && fileExists(withMat.as_ref())) {
            filename = keel::move(withMat);
        } else {
            for (const auto &dir : engine.path()) {
                keel::String prefix = dir.clone();
                if (!prefix.empty() && prefix.back() != '/' && prefix.back() != '\\')
                    prefix.push_back('/');
                if (!endsWithIgnoreCase(filename.as_ref(), ".mat")) {
                    keel::String candMat = keel::format("{}{}.mat", prefix, filename);
                    if (fileExists(candMat.as_ref())) {
                        filename = keel::move(candMat);
                        break;
                    }
                }
                keel::String cand = keel::format("{}{}", prefix, filename);
                if (fileExists(cand.as_ref())) {
                    filename = keel::move(cand);
                    break;
                }
            }
        }
    }

    if (mode == Mode::Auto)
        mode = endsWithIgnoreCase(filename.as_ref(), ".mat") ? Mode::Mat : Mode::Ascii;

    if (mode == Mode::Mat) {
        loadMat(engine, env, filename.as_ref(), varnames.as_ref(), outs);
    } else {
        loadAscii(engine, env, filename.as_ref(), outs);
    }
}

// ════════════════════════════════════════════════════════════════════════
// Adapters
// ════════════════════════════════════════════════════════════════════════

namespace detail {

void rt_save(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    (void)nargout;
    (void)outs;
    save(coreEngine(ctx), *ctx.env, args);
}

void rt_load(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    const keel::usize want = (nargout < outs.size()) ? nargout : outs.size();
    load(coreEngine(ctx), *ctx.env, args, keel::MutArrayRef<Value>(outs.data(), want));
}

} // namespace detail

} // namespace numkit::runtime
