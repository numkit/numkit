// src/engine/engine_search_path.cpp
// Search path (addPath/rmPath), builtin M/class source retention, and
// on-demand .m-file loading, caching, stale refresh, and rehash.
#include <keel/array.h>
#include <keel/io.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/hash_set.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>
#include <numkit/core/engine.hpp>
#include <numkit/value/error.hpp>
#include "compiler/compiler.hpp"
#include <numkit/core/lexer.hpp>
#include <numkit/core/parser.hpp>
#include "engine/engine_internal.hpp"

namespace numkit {

void Engine::addPath(keel::StringRef dir)
{
    if (dir.find(';') != keel::kInvalidIndex) {
        keel::usize start = 0;
        while (start <= dir.size()) {
            keel::usize pos = dir.find(';', start);
            keel::StringRef part = (pos == keel::kInvalidIndex)
                ? dir.substr(start)
                : dir.substr(start, pos - start);
            if (!part.empty()) addPath(part);
            if (pos == keel::kInvalidIndex) break;
            start = pos + 1;
        }
        return;
    }
    if (dir.empty() || dir == "-begin" || dir == "-end" || dir == "-frozen")
        return;
    keel::String effectiveDir = keel::String::from(dir);
    try {
        ResolvedPath rp = fsCtx_.resolvePath(dir);
        if (rp.fs && rp.fs->exists(rp.path)) {
            keel::String fsName = rp.fs->name();
            effectiveDir = (fsName != "native")
                ? keel::format("{}:{}", fsName, rp.path)
                : rp.path.clone();
        }
    } catch (const keel::Exception &) {
        // Unregistered VFS prefix or invalid path — keep literal `dir` entry.
    }
    // De-dup: ignore if already present.
    for (const auto &p : mFileReg_->mPath) {
        if (p == effectiveDir || p == dir) return;
    }
    mFileReg_->mFileMissCache.clear();
    mFileReg_->mPath.push_back(keel::move(effectiveDir));
    bumpCallCacheEpoch();
}

void Engine::rmPath(keel::StringRef dir)
{
    if (dir.find(';') != keel::kInvalidIndex) {
        keel::usize start = 0;
        while (start <= dir.size()) {
            keel::usize pos = dir.find(';', start);
            keel::StringRef part = (pos == keel::kInvalidIndex)
                ? dir.substr(start)
                : dir.substr(start, pos - start);
            if (!part.empty()) rmPath(part);
            if (pos == keel::kInvalidIndex) break;
            start = pos + 1;
        }
        return;
    }
    keel::String effectiveDir = keel::String::from(dir);
    try {
        ResolvedPath rp = fsCtx_.resolvePath(dir);
        if (rp.fs) {
            keel::String fsName = rp.fs->name();
            effectiveDir = (fsName != "native")
                ? keel::format("{}:{}", fsName, rp.path)
                : rp.path.clone();
        }
    } catch (const keel::Exception &) {
        // Unregistered VFS prefix or invalid path — keep literal `dir` entry.
    }
    for (keel::usize i = 0; i < mFileReg_->mPath.size(); ++i) {
        if (mFileReg_->mPath[i] == dir || mFileReg_->mPath[i] == effectiveDir) {
            mFileReg_->mFileMissCache.clear();
            mFileReg_->mPath.remove_at(i);
            bumpCallCacheEpoch();
            break;
        }
    }
}

void Engine::adoptUserFunction(keel::StringRef name,
                                UserFunction uf,
                                bool scriptScope)
{
    clearPersistentForFunc(name);
    auto arc = keel::make_arc<UserFunction>(keel::move(uf));
    if (scriptScope)
        funcReg_->scriptLocalUserFuncs.put(keel::String::from(name), keel::move(arc));
    else
        funcReg_->userFuncs.put(keel::String::from(name), keel::move(arc));
    bumpCallCacheEpoch();
}

void Engine::registerBuiltinMSource(keel::StringRef src)
{
    funcReg_->builtinMSourceTexts.push_back(keel::String::from(src));
    adoptBuiltinMSource_(src);
}

// Parse and register one startup m-source: the parse+adopt half of
// registerBuiltinMSource, factored out so reinstallBuiltinSources() can
// replay a retained text without re-appending it to the retention list.
void Engine::adoptBuiltinMSource_(keel::StringRef src)
{
    Lexer lexer(src);
    Parser parser(lexer.tokenize());
    auto ast = parser.parse();
    // Persistently register one parsed `function` def (mirrors the m-file
    // loader): VM compiled chunk via registerFunctionAs + TW via funcReg_->userFuncs.
    auto adopt = [this](const ASTNode *fd) {
        UserFunction func;
        func.name = fd->strValue.clone();
        func.params = fd->paramNames.clone();
        func.returns = fd->returnNames.clone();
        func.body = keel::Arc<const ASTNode>(cloneNode(fd->children[0].get()));
        func.closureEnv = nullptr;
        if (compiler_) {
            try {
                compiler_->registerFunctionAs(func.name, fd);
            } catch (const std::exception &) {
                // Non-fatal at adopt time — funcReg_->userFuncs remains populated and
                // VM call sites re-trigger compilation via ensureClassMethodChunk.
            }
        }
        keel::String key = func.name.clone();
        funcReg_->userFuncs.put(keel::move(key), keel::make_arc<UserFunction>(keel::move(func)));
        bumpCallCacheEpoch();
    };
    if (ast->type == NodeType::FUNCTION_DEF) {
        adopt(ast.get());
    } else {
        for (const auto &c : ast->children)
            if (c && c->type == NodeType::FUNCTION_DEF)
                adopt(c.get());
    }
}

void Engine::registerBuiltinClassSource(keel::StringRef src)
{
    classReg_->builtinClassSourceTexts.push_back(keel::String::from(src));
    adoptBuiltinClassSource_(src);
}

// Parse and register each top-level CLASSDEF_DEF in one startup source —
// the identical registerClassDef call the compiler makes for a classdef
// statement, so direct registration is equivalent to evalSafe minus the
// (codeless) run.
void Engine::adoptBuiltinClassSource_(keel::StringRef src)
{
    Lexer lexer(src);
    Parser parser(lexer.tokenize());
    auto ast = parser.parse();
    if (ast->type == NodeType::CLASSDEF_DEF) {
        registerClassDef(ast.get());
    } else {
        for (const auto &c : ast->children)
            if (c && c->type == NodeType::CLASSDEF_DEF)
                registerClassDef(c.get());
    }
}

// The reference engine reloads cleared functions/classes from disk on the next call;
// engine-startup registrations have no disk backing, so after
// clearUserFunctions()/clearClassDefs() wipe them, re-register from the
// retained texts. Parser/registry work only — no VM run — safe to call
// from inside the `clear` external mid-chunk.
void Engine::reinstallBuiltinSources()
{
    for (const auto &src : funcReg_->builtinMSourceTexts)
        adoptBuiltinMSource_(src);
    for (const auto &src : classReg_->builtinClassSourceTexts)
        adoptBuiltinClassSource_(src);
}

void Engine::evictUserFunction_(keel::StringRef name)
{
    funcReg_->userFuncs.remove(name);
    clearPersistentForFunc(name);
    const keel::String subPrefix = keel::format("{}>", name);
    keel::Array<keel::String> staleSubs;
    for (auto [k, v] : funcReg_->userFuncs) {
        (void)v;
        if (k.size() > subPrefix.size() && k.starts_with(subPrefix))
            staleSubs.push_back(k.clone());
    }
    for (const auto &sk : staleSubs) {
        funcReg_->userFuncs.remove(sk);
        clearPersistentForFunc(sk);
    }
    if (compiler_)
        compiler_->eraseCompiledFunc(name);
}

void Engine::rehashMFiles()
{
    // Drop cache entries AND the user-function/compiled mirrors created
    // by resolveMFile_. Functions registered by execFunctionDef from
    // top-level scripts are kept — only m-file-loaded ones should go.
    // The compiler stores chunks under the same key resolveMFile_ used
    // (qualified for +pkg/foo.m, bare for plain foo.m), so erase that exact
    // key — NOT clearCompiledFuncs(), which would also nuke script-defined
    // compiled functions (contradicting the "kept" promise above).
    keel::Array<keel::String> unregisteredClasses;
    for (auto [name, entry] : mFileReg_->mFileCache) {
        evictUserFunction_(name);
        if (classReg_->classDefs.contains(name)) {
            // A class loaded from `Name.m`: evicting the bare chunk above is not
            // enough — the class machinery (registry, descriptor, `Name>method`
            // chunks, qualified externals) and the bare constructor external all
            // persist and would shadow the edited file. Drop them so the next
            // reference re-reads and re-registers. (mFileCache_ is still
            // populated here, so the ctor-external guard passes.)
            dropFileClassCtorExternal_(name);
            unregisterClassDef(name);
            unregisteredClasses.push_back(name.clone());
        } else if (entry.hasExternal) {
            dropFileClassCtorExternal_(name);
        }
    }
    mFileReg_->mFileCache.clear();
    mFileReg_->mFileMissCache.clear();
    bumpCallCacheEpoch();

    // An INLINE subclass of a just-unregistered file base survives rehash still
    // holding the old base snapshot (it is not in mFileCache_, so the loop above
    // didn't touch it). File subclasses need no help — they were unregistered
    // too and reload lazily on next use.
    reloadEvictedClassBases_(unregisteredClasses);
}

void Engine::refreshStaleMFiles()
{
    mFileReg_->mFileMissCache.clear();
    if (mFileReg_->mFileCache.empty())
        return;
    keel::Array<keel::String> stale;
    keel::Array<keel::String> evictedClasses;
    for (auto [name, entry] : mFileReg_->mFileCache) {
        ResolvedPath rp;
        try {
            rp = resolvePath(entry.fullPath);
        } catch (...) {
            stale.push_back(name.clone());
            continue;
        }
        if (!rp.fs || !rp.fs->exists(rp.path)) {
            stale.push_back(name.clone());
            continue;
        }
        auto st = rp.fs->stat(rp.path);
        const bool haveCachedStat = (entry.mtime != 0 || entry.mtimeNs != 0);
        const bool haveCurStat = st.has_value() && (st->mtime != 0 || st->mtimeNs != 0);
        if (haveCachedStat && haveCurStat) {
            const bool sameMtime = (entry.mtimeNs != 0 && st->mtimeNs != 0)
                ? (st->mtimeNs == entry.mtimeNs)
                : (st->mtime == entry.mtime);
            const bool sameSize = (entry.fileSize < 0) || (st->size == entry.fileSize);
            if (!sameMtime || !sameSize)
                stale.push_back(name.clone());
        } else {
            try {
                keel::String content = rp.fs->readFile(rp.path);
                if (entry.sourceCode && content.as_ref() != entry.sourceCode->as_ref())
                    stale.push_back(name.clone());
            } catch (...) {
                stale.push_back(name.clone());
            }
        }
    }
    if (!stale.empty())
        bumpCallCacheEpoch();
    for (const auto &name : stale) {
        if (const auto *entry = mFileReg_->mFileCache.get(name)) {
            const bool hadExternal = entry->hasExternal;
            evictUserFunction_(name);
            if (classReg_->classDefs.contains(name)) {
                dropFileClassCtorExternal_(name);
                unregisterClassDef(name);
                evictedClasses.push_back(name.clone());
            } else if (hadExternal) {
                dropFileClassCtorExternal_(name);
            }
            mFileReg_->mFileCache.remove(name);
        }
    }
    // Without this cascade an inline subclass of an evicted base keeps its
    // stale base snapshot (d9ab393f regression: the manual `rehash` that
    // follows this refresh found nothing left to reload).
    reloadEvictedClassBases_(evictedClasses);
}

void Engine::reloadEvictedClassBases_(keel::ArrayRef<keel::String> bases)
{
    for (const auto &base : bases) {
        if (findClass(base))
            continue; // already pulled back in by an earlier base's reload
        bool hasLiveDependent = false;
        for (auto [cn, desc] : classReg_->classDefs) {
            (void)cn;
            if (keel::find(desc->superclasses.begin(), desc->superclasses.end(), base)
                != desc->superclasses.end()) {
                hasLiveDependent = true;
                break;
            }
        }
        if (hasLiveDependent)
            resolveMFile_(base); // reload from the edited file + cascade to subclasses
    }
}

static keel::usize findLastPathSep(keel::StringRef s) noexcept
{
    for (keel::usize i = s.size(); i > 0; --i) {
        if (s[i - 1] == '/' || s[i - 1] == '\\')
            return i - 1;
    }
    return keel::kInvalidIndex;
}

const UserFunction *Engine::resolveMFile_(keel::StringRef name)
{
    // Negative-lookup fast path: avoid walking searchDirs and hitting OS
    // filesystem stat/exists on every builtin call inside a hot loop.
    const keel::String *curDir = currentScriptDir();
    keel::StringRef curDirRef = curDir ? curDir->as_ref() : keel::StringRef{};
    keel::String missKey = !curDirRef.empty()
                               ? keel::format("{}\n{}", curDirRef, name)
                               : keel::String::from(name);
    if (mFileReg_->mFileMissCache.contains(missKey))
        return nullptr;

    // Build search-path list: script-dir first (if any), then current working
    // folder (pwd), then mPath_. The reference engine always resolves the
    // current working folder ahead of entries on the search path.
    keel::String actualCwd = fsCtx_.cwd().clone();
    if (actualCwd.empty()) {
        if (auto *nfs = findVirtualFS("native"))
            actualCwd = nfs->cwd();
    }
    keel::Array<keel::StringRef> searchDirs;
    searchDirs.reserve(mFileReg_->mPath.size() + 2);
    if (!curDirRef.empty())
        searchDirs.push_back(curDirRef);
    if (!actualCwd.empty() && actualCwd.as_ref() != curDirRef)
        searchDirs.push_back(actualCwd.as_ref());
    for (const auto &p : mFileReg_->mPath)
        searchDirs.push_back(p.as_ref());

    // Decompose dotted name. "pkg.sub.foo" → +pkg/+sub/foo.m. The leaf
    // (last segment) is the function name and what we cache under; the
    // earlier segments become +<seg>/ directory components per
    // the reference engine's package-folder convention.
    keel::String leafName = keel::String::from(name);
    keel::String nsPrefix;            // "+pkg/+sub/" form, empty for unqualified
    {
        keel::usize dot = name.find('.');
        if (dot != keel::kInvalidIndex) {
            keel::StringRef tail = name;
            while ((dot = tail.find('.')) != keel::kInvalidIndex) {
                nsPrefix.push_back('+');
                nsPrefix.append(tail.substr(0, dot));
                nsPrefix.push_back('/');
                tail = tail.substr(dot + 1);
            }
            leafName.assign(tail);
        }
    }

    for (keel::StringRef dir : searchDirs) {
        keel::String userPath = keel::String::from(dir);
        if (!userPath.empty() && userPath.back() != '/' && userPath.back() != '\\')
            userPath.push_back('/');
        userPath.append(nsPrefix);
        userPath.append(leafName);
        userPath.append(".m");

        ResolvedPath rp;
        try {
            rp = resolvePath(userPath);
        } catch (const std::exception &) {
            continue;
        }
        if (!rp.fs || !rp.fs->exists(rp.path))
            continue;
        keel::StringRef rpPath = rp.path.as_ref();
        keel::String rpFsName = rp.fs->name();
        {
            keel::String wantFile = keel::format("{}.m", leafName);
            const keel::usize slashPos = findLastPathSep(rpPath);
            keel::StringRef parentDir = (slashPos == keel::kInvalidIndex)
                                            ? keel::StringRef(".")
                                            : rpPath.substr(0, slashPos);
            auto entries = rp.fs->listDir(parentDir);
            if (!entries.empty()) {
                bool exactFound = false;
                for (const auto &ent : entries) {
                    if (ent.name.as_ref() == wantFile) {
                        exactFound = true;
                        break;
                    }
                }
                if (!exactFound)
                    continue;
            }
        }

        const keel::String cachePath = (rpFsName != "native")
            ? keel::format("{}:{}", rpFsName, rpPath)
            : keel::String::from(rpPath);

        // Cache hit? Validate via mtime; re-parse if stale.
        if (const auto *ce = mFileReg_->mFileCache.get(name);
            ce && (ce->fullPath == cachePath || ce->fullPath == userPath)) {
            auto st = rp.fs->stat(rp.path);
            const bool haveCachedStat = (ce->mtime != 0 || ce->mtimeNs != 0);
            const bool haveCurStat = st.has_value() && (st->mtime != 0 || st->mtimeNs != 0);
            if (haveCachedStat && haveCurStat) {
                const bool sameMtime = (ce->mtimeNs != 0 && st->mtimeNs != 0)
                    ? (st->mtimeNs == ce->mtimeNs)
                    : (st->mtime == ce->mtime);
                const bool sameSize = (ce->fileSize < 0) || (st->size == ce->fileSize);
                if (sameMtime && sameSize) {
                    if (auto *uf = lookupUserFunctionLocal(name))
                        return uf;
                    if (ce->hasExternal && funcReg_->externalFuncs.contains(name))
                        return nullptr;
                }
            }
            // Stale or no mtime — drop and re-parse.
            const bool hadExternal = ce->hasExternal;
            if (hadExternal)
                dropFileClassCtorExternal_(name);
            mFileReg_->mFileCache.remove(name);
            evictUserFunction_(name);
            bumpCallCacheEpoch();
        }

        // Read + parse + extract FUNCTION_DEF. The file EXISTS (checked above),
        // so a read/lex/parse failure is a real error in the matched m-file —
        // surface it (with the path) instead of silently skipping to the next
        // search dir, which would mask a syntax error as "undefined function".
        // The reference engine likewise reports the first path-matched file's error.
        auto loadError = [&](const std::exception &e) -> Error {
            return Error(keel::format("error loading '{}': {}", userPath, e.what()),
                         0, 0, "", "", "numkit:mfile:loadError");
        };
        keel::String content;
        try {
            content = rp.fs->readFile(rp.path);
        } catch (const std::exception &e) {
            throw loadError(e);
        }

        Lexer lexer(content);
        keel::Array<Token> tokens;
        try {
            tokens = lexer.tokenize();
        } catch (const std::exception &e) {
            throw loadError(e);
        }
        Parser parser(keel::move(tokens));
        ASTNodePtr ast;
        try {
            ast = parser.parse();
        } catch (const std::exception &e) {
            throw loadError(e);
        }
        if (!ast) continue;

        // First top-level FUNCTION_DEF whose name matches the leaf. The
        // function-def name inside a +pkg/foo.m file is "foo" — the
        // package qualification lives in the path, not the source.
        const ASTNode *funcDef = nullptr;
        if (ast->type == NodeType::BLOCK) {
            for (const auto &c : ast->children) {
                if (c && c->type == NodeType::FUNCTION_DEF && c->strValue == leafName) {
                    funcDef = c.get();
                    break;
                }
            }
            if (!funcDef && !ast->children.empty() && ast->children[0]
                && ast->children[0]->type == NodeType::FUNCTION_DEF) {
                funcDef = ast->children[0].get();
            }
        } else if (ast->type == NodeType::FUNCTION_DEF) {
            funcDef = ast.get();
        }

        // classdef file `Name.m`: register the class and a constructor
        // external under `name` so this very call resolves (subsequent calls
        // hit findClass directly). Mirrors the FUNCTION_DEF path's caching.
        // Provenance (dir extracted exactly like the run() builtin does
        // it — root-level files keep "/", separator-less paths keep "")
        // backs mfilename() inside the loaded code: file functions report
        // this file, classdef methods report the class file, and sibling
        // lookups keep working transitively through function calls.
        keel::String scriptDir;
        {
            const keel::usize slash = findLastPathSep(rpPath);
            if (slash == 0)
                scriptDir.push_back(rpPath[0]);
            else if (slash != keel::kInvalidIndex)
                scriptDir.assign(rpPath.substr(0, slash));
        }

        if (!funcDef) {
            const ASTNode *classDef = nullptr;
            if (ast->type == NodeType::BLOCK) {
                for (const auto &c : ast->children)
                    if (c && c->type == NodeType::CLASSDEF_DEF && c->strValue == leafName) {
                        classDef = c.get();
                        break;
                    }
            } else if (ast->type == NodeType::CLASSDEF_DEF && ast->strValue == leafName) {
                classDef = ast.get();
            }
            if (classDef) {
                // Register under the QUALIFIED lookup name so a `+pkg/Name.m`
                // class is identified as `pkg.Name` (class()/isa()/registry keys)
                // — the source node carries only the leaf. The ctor external and
                // mFileCache_ key below already use the qualified `name`, so all
                // three now agree (clear/rehash evict cleanly).
                registerClassDefFrom(classDef, name, rpFsName, scriptDir, rpPath);
                keel::String cn = keel::String::from(name);
                registerDynamicFunction(name, [cn = keel::move(cn)](keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
                                            CallContext &ctx) {
                    const BuiltinClass *c = ctx.engine->findClass(cn);
                    if (!c || !c->construct) {
                        auto msg = keel::format("classdef '{}' has no constructor", cn);
                        throw numkit::Error(msg.c_str());
                    }
                    outs[0] = coreEngine(ctx).constructChecked(c, args, ctx);
                });
                MFileCacheEntry ce;
                ce.fullPath = cachePath.clone();
                if (auto st = rp.fs->stat(rp.path)) {
                    ce.mtime = st->mtime;
                    ce.mtimeNs = st->mtimeNs;
                    ce.fileSize = st->size;
                }
                ce.sourceCode = keel::make_arc<const keel::String>(keel::move(content));
                ce.hasExternal = true;
                mFileReg_->mFileCache.put(keel::String::from(name), keel::move(ce));
                bumpCallCacheEpoch();
                return nullptr; // class + ctor-external resolve the call
            }
            if (!hasExternalFunction(name) && !findExternal(name, nullptr)) {
                keel::String scriptName = leafName.clone();
                keel::String fsName = keel::String::from(rpFsName);
                keel::String sDir = scriptDir.clone();
                keel::String sPath = keel::String::from(rpPath);
                auto srcPtr = keel::make_arc<const keel::String>(keel::move(content));
                registerDynamicFunction(name, [scriptName = keel::move(scriptName),
                                        fsName = keel::move(fsName),
                                        sDir = keel::move(sDir),
                                        sPath = keel::move(sPath),
                                        srcPtr](
                                           keel::ArrayRef<Value> args, keel::usize nargout,
                                           keel::MutArrayRef<Value> outs, CallContext &ctx) {
                    if (!args.empty() || nargout > 0)
                        throw Error(keel::format("Attempt to execute SCRIPT {} as a function.", scriptName),
                                    0, 0, scriptName, "", "numkit:script:CalledAsFunction");
                    auto keepSrc = srcPtr;
                    const keel::String keepFs = fsName.clone();
                    const keel::String keepDir = sDir.clone();
                    const keel::String keepPath = sPath.clone();
                    Environment *scope = ctx.env ? ctx.env : &coreEngine(ctx).workspaceEnv();
                    coreEngine(ctx).pushScriptOrigin(keepFs, keepDir, keepPath);
                    try {
                        coreEngine(ctx).eval(*keepSrc, scope);
                    } catch (...) {
                        coreEngine(ctx).popScriptOrigin();
                        throw;
                    }
                    coreEngine(ctx).popScriptOrigin();
                    if (!outs.empty()) {
                        const Value *ansVal = scope->getLocal("ans");
                        outs[0] = (ansVal && !ansVal->isUnset() && !ansVal->isDeleted())
                                      ? *ansVal
                                      : Value();
                    }
                });
                MFileCacheEntry ce;
                ce.fullPath = cachePath.clone();
                if (auto st = rp.fs->stat(rp.path)) {
                    ce.mtime = st->mtime;
                    ce.mtimeNs = st->mtimeNs;
                    ce.fileSize = st->size;
                }
                ce.sourceCode = keel::move(srcPtr);
                ce.hasExternal = true;
                mFileReg_->mFileCache.put(keel::String::from(name), keel::move(ce));
                bumpCallCacheEpoch();
                return nullptr;
            }
            continue;
        }

        // Build UserFunction (mirrors TreeWalker::execFunctionDef). We
        // store under the QUALIFIED key (`name`) so multiple packages
        // can host functions with the same leaf without colliding.
        UserFunction func;
        func.name = keel::String::from(name);
        // Collect file-private local (sub)functions up front so BOTH the main
        // function and every subfunction resolve bare subfunction calls and
        // `@sub` handles to their file-qualified `"main>sub"` keys without
        // colliding across files or polluting the global function namespace.
        keel::Arc<keel::HashMap<keel::String, keel::String>> fileSubfuncs;
        keel::Array<const ASTNode *> subFuncDefs;
        if (ast->type == NodeType::BLOCK) {
            for (const auto &c : ast->children) {
                if (!c || c->type != NodeType::FUNCTION_DEF || c.get() == funcDef)
                    continue;
                const keel::String &ln = c->strValue;
                if (ln.empty() || ln == name || ln == leafName || c->children.empty())
                    continue;
                if (!fileSubfuncs)
                    fileSubfuncs = keel::make_arc<keel::HashMap<keel::String, keel::String>>();
                if (fileSubfuncs->contains(ln))
                    continue;
                fileSubfuncs->put(ln.clone(), keel::format("{}>{}", name, ln));
                subFuncDefs.push_back(c.get());
            }
        }
        // If the main function header name differs from the file name, allow
        // self-calls using the header name inside the file too.
        if (!funcDef->strValue.empty() && funcDef->strValue != name) {
            if (!fileSubfuncs)
                fileSubfuncs = keel::make_arc<keel::HashMap<keel::String, keel::String>>();
            if (!fileSubfuncs->contains(funcDef->strValue))
                fileSubfuncs->put(funcDef->strValue.clone(), keel::String::from(name));
        }

        func.params = funcDef->paramNames.clone();
        func.returns = funcDef->returnNames.clone();
        func.body = keel::Arc<const ASTNode>(cloneNode(funcDef->children[0].get()));
        func.closureEnv = nullptr;
        func.originKnown = true;
        func.sourceFs = keel::String::from(rpFsName);
        func.sourceDir = scriptDir.clone();
        func.sourceFile = keel::String::from(rpPath);
        func.fileSubfuncs = fileSubfuncs;

        // Register for VM dispatch (mirrors what execFunctionDef +
        // beginScript pre-compile pass do for in-script function defs).
        // Bind under the QUALIFIED name so two packages with the same
        // leaf (`+a/foo.m` and `+b/foo.m`) don't collide in
        // compiledFuncs_. registerFunctionAs also writes
        // engine_.funcReg_->userFuncs[qualified] — but we still set it
        // explicitly below so non-VM-backed calls work even when the
        // compiler is unavailable or rejects the chunk.
        auto srcArc = keel::make_arc<const keel::String>(keel::move(content));

        if (compiler_) {
            try {
                // Provenance rides along so anonymous functions compiled
                // inside the body capture THIS file (their origin frame
                // is not active yet at resolve-time compilation).
                compiler_->registerFunctionAs(name, funcDef, rpFsName,
                                              scriptDir, rpPath, fileSubfuncs, srcArc);
            } catch (const std::exception &) {
                // Defer compile errors (e.g. bare 'end') until actual invocation.
            }
        }
        funcReg_->userFuncs.put(keel::String::from(name), keel::make_arc<UserFunction>(keel::move(func)));
        if (compiler_)
            compiler_->setChunkOrigin(name, rpFsName, scriptDir, rpPath);

        // Cache stat metadata for mtime-based invalidation.
        MFileCacheEntry e;
        e.fullPath = cachePath.clone();
        if (auto st = rp.fs->stat(rp.path)) {
            e.mtime = st->mtime;
            e.mtimeNs = st->mtimeNs;
            e.fileSize = st->size;
        }
        e.sourceCode = srcArc;
        mFileReg_->mFileCache.put(keel::String::from(name), keel::move(e));
        bumpCallCacheEpoch();

        // Register each file-private subfunction under `"main>sub"`.
        for (const ASTNode *sf : subFuncDefs) {
            const keel::String &ln = sf->strValue;
            const keel::String subKey = keel::format("{}>{}", name, ln);
            if (compiler_) {
                try {
                    compiler_->registerFunctionAs(subKey, sf, rpFsName,
                                                  scriptDir, rpPath, fileSubfuncs, srcArc);
                } catch (const std::exception &) {
                    /* TW still dispatches via funcReg_->userFuncs */
                }
            }
            UserFunction lf;
            lf.name         = subKey.clone();
            lf.params       = sf->paramNames.clone();
            lf.returns      = sf->returnNames.clone();
            lf.body         = keel::Arc<const ASTNode>(cloneNode(sf->children[0].get()));
            lf.closureEnv   = nullptr;
            lf.originKnown  = true;
            lf.sourceFs     = keel::String::from(rpFsName);
            lf.sourceDir    = scriptDir.clone();
            lf.sourceFile   = keel::String::from(rpPath);
            lf.fileSubfuncs = fileSubfuncs;
            funcReg_->userFuncs.put(subKey.clone(), keel::make_arc<UserFunction>(keel::move(lf)));
            if (compiler_)
                compiler_->setChunkOrigin(subKey, rpFsName, scriptDir, rpPath);
        }

        return lookupUserFunctionLocal(name);
    }
    mFileReg_->mFileMissCache.insert(keel::move(missKey));
    return nullptr;
}
} // namespace numkit
