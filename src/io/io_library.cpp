// toolboxes/io/src/io_library.cpp
//
// Consolidated CallContext adapters and registration hub for the Data Import
// and Export library (`io.file_io.*`, `io.text.*`, `io.paths.*`).
// Compute bodies remain Engine-free in `file_io/`, `text/`, and `paths/`.

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/io/file_io/fileio.hpp>
#include <numkit/io/library.hpp>
#include <numkit/io/paths/paths.hpp>
#include <numkit/io/text/csv.hpp>
#include <numkit/io/text/extras.hpp>

#include <numkit/core/engine.hpp>
#include <numkit/core/types.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::io::detail {

namespace {

inline keel::MutArrayRef<Value> sliceOuts(keel::MutArrayRef<Value> outs, keel::usize nargout) noexcept
{
    return keel::MutArrayRef<Value>(
        outs.data(),
        keel::min(keel::max<keel::usize>(nargout, 1u), outs.size()));
}

keel::String requireTextArg(const Value &v, const char *msg, const char *fn, const char *id)
{
    if (!v.isText())
        throw Error(msg, 0, 0, fn, "", id);
    return v.toString();
}

// ── file_io adapters ────────────────────────────────────────────────────

void io_fopen(keel::ArrayRef<Value> args, keel::usize nargout,
              keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "fopen");
    auto *mr = ctx.engine->allocator();
    auto outSlice = sliceOuts(outs, nargout);
    if (!args.empty() && args[0].isText()) {
        const keel::String rawPath = args[0].toString();
        const keel::String mode = (args.size() >= 2 && args[1].isText())
                                      ? args[1].toString()
                                      : keel::String::from("r");
        const bool isReadOnly = !mode.empty() && mode[0] == 'r'
                                && mode.find('+') == keel::kInvalidIndex;
        if (isReadOnly && rawPath != "all") {
            auto &fsc = coreEngine(ctx).fsContext();
            auto cwdRp = fsc.resolvePath(rawPath.as_ref());
            const bool foundInCwd = cwdRp.fs
                && (cwdRp.fs->exists(cwdRp.path)
                    || (fsc.cwd().empty() && cwdRp.fs->exists(rawPath)));
            if (!foundInCwd) {
                auto rp = ctx.engine->resolvePath(rawPath.as_ref());
                if (rp.fs && rp.fs->exists(rp.path) && rp.path != rawPath) {
                    keel::Array<Value> resolvedArgs(args.size());
                    resolvedArgs[0] = Value::fromString(rp.path, mr);
                    for (keel::usize i = 1; i < args.size(); ++i)
                        resolvedArgs[i] = args[i];
                    fopen(fsc,
                          keel::ArrayRef<Value>(resolvedArgs.data(), resolvedArgs.size()),
                          outSlice, mr);
                    return;
                }
            }
        }
    }
    fopen(coreEngine(ctx).fsContext(), args, outSlice, mr);
}

#define NUMKIT_IO_FILEIO(FN, MIN_A, MAX_A)                                                       \
    void io_##FN(keel::ArrayRef<Value> args, keel::usize nargout,                                \
                 keel::MutArrayRef<Value> outs, CallContext &ctx)                                \
    {                                                                                            \
        argcheck::checkNargin(args.size(), MIN_A, MAX_A, #FN);                                   \
        FN(coreEngine(ctx).fsContext(), args, sliceOuts(outs, nargout), ctx.engine->allocator());\
    }

NUMKIT_IO_FILEIO(fclose,  1, 1)
NUMKIT_IO_FILEIO(fgetl,   1, 1)
NUMKIT_IO_FILEIO(fgets,   1, 2)
NUMKIT_IO_FILEIO(feof,    1, 1)
NUMKIT_IO_FILEIO(ferror,  1, 2)
NUMKIT_IO_FILEIO(ftell,   1, 1)
NUMKIT_IO_FILEIO(fseek,   2, 3)
NUMKIT_IO_FILEIO(frewind, 1, 1)
NUMKIT_IO_FILEIO(fread,   1, 5)
NUMKIT_IO_FILEIO(fwrite,  2, 5)

#undef NUMKIT_IO_FILEIO

// ── text/csv adapters ───────────────────────────────────────────────────

keel::Array<Value> withResolvedReadPath(Engine &eng, keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    keel::Array<Value> out(mr);
    out.reserve(args.size());
    for (keel::usize i = 0; i < args.size(); ++i)
        out.push_back(args[i]);
    if (out.empty() || !out[0].isText())
        return out;
    const keel::String fname = out[0].toString();
    try {
        auto direct = eng.fsContext().resolvePath(fname.as_ref());
        if (direct.fs && direct.fs->exists(direct.path.as_ref()))
            return out;
        auto rp = eng.resolvePath(fname.as_ref());
        if (rp.fs && rp.fs->exists(rp.path.as_ref()))
            out[0] = Value::fromString(rp.path.as_ref(), mr);
    } catch (...) {
    }
    return out;
}

void io_csvread(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 4, "csvread");
    auto *mr = ctx.engine->allocator();
    auto resolvedArgs = withResolvedReadPath(coreEngine(ctx), args, mr);
    outs[0] = csvread(coreEngine(ctx).fsContext(), resolvedArgs.as_ref(), mr);
}

void io_csvwrite(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                 keel::MutArrayRef<Value> /*outs*/, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 4, "csvwrite");
    csvwrite(coreEngine(ctx).fsContext(), args);
}

void io_dlmread(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 5, "dlmread");
    auto *mr = ctx.engine->allocator();
    auto resolvedArgs = withResolvedReadPath(coreEngine(ctx), args, mr);
    outs[0] = dlmread(coreEngine(ctx).fsContext(), resolvedArgs.as_ref(), mr);
}

void io_dlmwrite(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                 keel::MutArrayRef<Value> /*outs*/, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 10, "dlmwrite");
    csvwrite(coreEngine(ctx).fsContext(), keel::ArrayRef<Value>(args.data(), 2));
}

// ── text/extras + type adapters ─────────────────────────────────────────

void io_fileread(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "fileread");
    const keel::String filename = requireTextArg(
        args[0], "fileread: requires a filename string", "fileread", "numkit:fileread:nargin");
    outs[0] = fileread(coreEngine(ctx).fsContext(), filename, ctx.engine->allocator());
}

void io_readlines(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "readlines");
    const keel::String filename = requireTextArg(
        args[0], "readlines: requires a filename string", "readlines", "numkit:readlines:nargin");
    outs[0] = readlines(coreEngine(ctx).fsContext(), filename, ctx.engine->allocator());
}

void io_writelines(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "writelines");
    const keel::String filename = requireTextArg(
        args[1], "writelines: filename must be a string", "writelines", "numkit:writelines:badFilename");
    writelines(coreEngine(ctx).fsContext(), args[0], filename);
    outs[0] = Value();
}

void io_readmatrix(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                   keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "readmatrix");
    const keel::String filename = requireTextArg(
        args[0], "readmatrix: requires a filename string", "readmatrix", "numkit:readmatrix:nargin");
    outs[0] = readmatrix(coreEngine(ctx).fsContext(), filename, ctx.engine->allocator());
}

void io_writematrix(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                    keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 2, 2, "writematrix");
    const keel::String filename = requireTextArg(
        args[1], "writematrix: filename must be a string", "writematrix", "numkit:writematrix:badFilename");
    writematrix(coreEngine(ctx).fsContext(), args[0], filename);
    outs[0] = Value();
}

void io_type(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
             keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "type");
    const keel::String filename = requireTextArg(
        args[0], "type: requires a filename string", "type", "numkit:type:nargin");
    auto sink = [&ctx](keel::StringRef s) { coreEngine(ctx).outputText(s); };
    type(coreEngine(ctx).fsContext(), sink, filename);
    outs[0] = Value();
}

// ── paths adapters ──────────────────────────────────────────────────────

void io_filesep(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 0, "filesep");
    outs[0] = filesep(ctx.engine->allocator());
}

void io_fullfile(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    if (args.empty()) {
        outs[0] = Value::matrix(1, 0, ValueType::CHAR, ctx.engine->allocator());
        return;
    }
    keel::Array<keel::String> parts;
    parts.reserve(args.size());
    for (const auto &a : args) {
        parts.push_back(requireTextArg(
            a, "fullfile: all arguments must be strings", "fullfile", "numkit:fullfile:badArg"));
    }
    outs[0] = fullfile(keel::ArrayRef<keel::String>(parts.data(), parts.size()), ctx.engine->allocator());
}

void io_fileparts(keel::ArrayRef<Value> args, keel::usize nargout,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "fileparts");
    const keel::String path = requireTextArg(
        args[0], "fileparts: requires a string path", "fileparts", "numkit:fileparts:nargin");
    auto [folder, name, ext] = fileparts(path, ctx.engine->allocator());
    outs[0] = keel::move(folder);
    if (nargout > 1) outs[1] = keel::move(name);
    if (nargout > 2) outs[2] = keel::move(ext);
}

void io_tempdir(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 0, "tempdir");
    outs[0] = tempdir(coreEngine(ctx).fsContext(), ctx.engine->allocator());
}

void io_tempname(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                 keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0, 1, "tempname");
    outs[0] = tempname(coreEngine(ctx).fsContext(), ctx.engine->allocator());
}

// Reference engine: recursive DFS; skips @class folders, +package folders,
// `private`, and hidden dot-directories (.git etc.). Returns
// "root;root/sub1;root/sub1/sub2;..." as a semicolon-joined string.
void genpathCollect(Engine &eng, keel::StringRef dir, keel::String &out)
{
    if (!out.empty())
        out.push_back(';');
    out.append(dir);
    try {
        auto rp = eng.resolvePath(dir);
        if (!rp.fs) return;
        auto entries = rp.fs->listDir(rp.path);
        for (const auto &e : entries) {
            if (!e.isDirectory || e.name.empty()) continue;
            // Reference-engine genpath filters: @class, +package, private, .hidden
            if (e.name[0] == '@' || e.name[0] == '+' || e.name[0] == '.'
                || e.name == "private")
                continue;
            keel::String sub(dir);
            sub.push_back('/');
            sub.append(e.name);
            genpathCollect(eng, sub, out);
        }
    } catch (...) {
        // Path not listable — just include the root.
    }
}

void io_genpath(keel::ArrayRef<Value> args, keel::usize /*nargout*/,
                keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 1, 1, "genpath");
    if (!args[0].isChar())
        throw Error("genpath: requires a string directory name",
                     0, 0, "genpath", "", "numkit:genpath:nargin");
    keel::String result;
    const keel::String root = args[0].toString();
    genpathCollect(coreEngine(ctx), root, result);
    outs[0] = Value::fromString(result, ctx.engine->allocator());
}

struct IoBuiltinEntry {
    const char *sub;
    const char *name;
    BuiltinFn fn;
};

constexpr IoBuiltinEntry kIoEntries[] = {
    {"file_io", "fopen",       &io_fopen},
    {"file_io", "fclose",      &io_fclose},
    {"file_io", "fgetl",       &io_fgetl},
    {"file_io", "fgets",       &io_fgets},
    {"file_io", "feof",        &io_feof},
    {"file_io", "ferror",      &io_ferror},
    {"file_io", "ftell",       &io_ftell},
    {"file_io", "fseek",       &io_fseek},
    {"file_io", "frewind",     &io_frewind},
    {"file_io", "fread",       &io_fread},
    {"file_io", "fwrite",      &io_fwrite},

    {"text",    "csvread",     &io_csvread},
    {"text",    "csvwrite",    &io_csvwrite},
    {"text",    "dlmread",     &io_dlmread},
    {"text",    "dlmwrite",    &io_dlmwrite},
    {"text",    "fileread",    &io_fileread},
    {"text",    "readlines",   &io_readlines},
    {"text",    "writelines",  &io_writelines},
    {"text",    "readmatrix",  &io_readmatrix},
    {"text",    "writematrix", &io_writematrix},
    {"text",    "type",        &io_type},

    {"paths",   "filesep",     &io_filesep},
    {"paths",   "fullfile",    &io_fullfile},
    {"paths",   "fileparts",   &io_fileparts},
    {"paths",   "tempdir",     &io_tempdir},
    {"paths",   "tempname",    &io_tempname},
    {"paths",   "genpath",     &io_genpath},
};

} // namespace

} // namespace numkit::io::detail

namespace numkit {

void IoLibrary::install(Engine &engine)
{
    using io::detail::kIoEntries;
    for (const auto &e : kIoEntries) {
        keel::SmallString<64> ns("io.");
        ns.append(e.sub);
        engine.registerFunction(ns, e.name, e.fn);
    }
}

} // namespace numkit
