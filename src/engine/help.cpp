// src/bundle/src/help/help.cpp
//
// Help system C++ API and Engine registration adapters for NK bundle.

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <numkit/core/help.hpp>
#include "engine/help_catalog.hpp"
#include "engine/engine_internal.hpp"
#include <numkit/core/engine.hpp>
#include <numkit/value/value.hpp>

namespace numkit::bundle {

// ════════════════════════════════════════════════════════════════════════
// C++ API
// ════════════════════════════════════════════════════════════════════════

keel::String help(keel::StringRef query)
{
    const auto &catalog = HelpCatalog::instance();
    if (query.empty()) {
        return catalog.formatAllCategories();
    }
    const HelpCategory *cat = catalog.findCategory(query);
    if (cat) {
        return catalog.formatCategory(cat->name);
    }
    const HelpEntry *func = catalog.findFunction(query);
    if (func) {
        return catalog.formatFunction(func->name);
    }
    return keel::format("'{}' not found. Type 'help' for a list of topics.\n", query);
}

Value help(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    keel::String query = args.empty() ? keel::String{} : args[0].toString();
    return Value::fromString(help(query), mr);
}

keel::Array<keel::String> what(keel::StringRef category)
{
    const auto &catalog = HelpCatalog::instance();
    const HelpCategory *cat = catalog.findCategory(category);
    if (cat) {
        return catalog.getCategoryFunctions(cat->name);
    }
    return catalog.getCategoryFunctions(category);
}

Value what(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    const auto &catalog = HelpCatalog::instance();
    keel::String topic = args.empty() ? keel::String::from("elmat") : args[0].toString();
    const HelpCategory *cat = catalog.findCategory(topic);
    keel::Array<keel::String> funcs = what(topic);

    Value cellM = Value::cell(funcs.size(), 1, mr);
    for (keel::usize i = 0; i < funcs.size(); ++i) {
        cellM.cellAt(i) = Value::fromString(funcs[i], mr);
    }
    Value st = Value::structure(mr);
    st.structFields().put(keel::String::from("path"),
                          Value::fromString(cat ? cat->name.as_ref() : topic.as_ref(), mr));
    st.structFields().put(keel::String::from("m"), keel::move(cellM));
    st.structFields().put(keel::String::from("classes"), Value::cell(0, 1, mr));
    st.structFields().put(keel::String::from("packages"), Value::cell(0, 1, mr));
    return st;
}

keel::Array<keel::String> builtins(keel::StringRef category)
{
    const auto &catalog = HelpCatalog::instance();
    if (category.empty()) {
        return catalog.getAllFunctions();
    }
    return catalog.getCategoryFunctions(category);
}

Value builtins(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    keel::String topic = args.empty() ? keel::String{} : args[0].toString();
    keel::Array<keel::String> funcs = builtins(topic);
    Value cellOut = Value::cell(funcs.size(), 1, mr);
    for (keel::usize i = 0; i < funcs.size(); ++i) {
        cellOut.cellAt(i) = Value::fromString(funcs[i], mr);
    }
    return cellOut;
}

keel::Array<keel::String> categories()
{
    const auto &catalog = HelpCatalog::instance();
    keel::Array<keel::String> cats;
    cats.reserve(catalog.categories().size());
    for (const auto &c : catalog.categories()) {
        cats.push_back(c.name.clone());
    }
    return cats;
}

Value categories(keel::Allocator *mr)
{
    const auto &catalog = HelpCatalog::instance();
    Value cellOut = Value::cell(catalog.categories().size(), 1, mr);
    for (keel::usize i = 0; i < catalog.categories().size(); ++i) {
        cellOut.cellAt(i) = Value::fromString(catalog.categories()[i].name, mr);
    }
    return cellOut;
}

// ════════════════════════════════════════════════════════════════════════
// Engine Registration Adapters
// ════════════════════════════════════════════════════════════════════════

namespace detail {

static keel::String canonicalTopicAlias(keel::StringRef nameRef) {
    keel::String name;
    name.reserve(nameRef.size());
    for (char c : nameRef) name.push_back(keel::to_ascii_lower(c));
    if (name == "images" || name == "image_processing") return keel::String::from("image");
    if (name == "signals" || name == "signal_processing") return keel::String::from("signal");
    if (name == "optimization") return keel::String::from("optim");
    if (name == "statistics") return keel::String::from("stats");
    if (name == "plots" || name == "plot") return keel::String::from("graphics");
    if (name == "communications" || name == "comms") return keel::String::from("comm");
    if (name == "wavelets") return keel::String::from("wavelet");
    if (name == "sound" || name == "sounds") return keel::String::from("audio");
    return name;
}

static const DynamicHelpTopic *findDynamicTopic(const Engine &eng, keel::StringRef query) {
    const SessionState *st = eng.sessionState();
    if (!st) return nullptr;
    const keel::String target = canonicalTopicAlias(query);
    for (const auto &t : st->dynamicHelpTopics) {
        if (canonicalTopicAlias(t.category) == target)
            return &t;
    }
    return nullptr;
}

static const DynamicHelpItem *findDynamicItem(const Engine &eng, keel::StringRef query) {
    const SessionState *st = eng.sessionState();
    if (!st) return nullptr;
    for (const auto &t : st->dynamicHelpTopics) {
        for (const auto &it : t.items) {
            if (it.name.equals_ignore_ascii_case(query))
                return &it;
        }
    }
    return nullptr;
}

static keel::String formatAllWithDynamicTopics(const HelpCatalog &catalog, const Engine &eng) {
    keel::String out;
    out.append("NK Help Topics:\n\n");
    out.append("  Fundamentals:\n");
    for (const auto &c : catalog.categories()) {
        out.append("    ");
        out.append(c.name);
        for (keel::usize p = c.name.size(); p < 14; ++p) out.push_back(' ');
        out.append(" - ");
        out.append(c.title);
        out.push_back('\n');
    }
    const SessionState *st = eng.sessionState();
    bool hasExtraFund = false;
    bool hasToolboxes = false;
    if (st) {
        for (const auto &t : st->dynamicHelpTopics) {
            if (t.isToolbox) hasToolboxes = true;
            else hasExtraFund = true;
        }
    }
    if (hasExtraFund && st) {
        for (const auto &t : st->dynamicHelpTopics) {
            if (t.isToolbox) continue;
            out.append("    ");
            out.append(t.category);
            for (keel::usize p = t.category.size(); p < 14; ++p) out.push_back(' ');
            out.append(" - ");
            out.append(t.title);
            out.push_back('\n');
        }
    }
    if (hasToolboxes && st) {
        out.append("\n  Toolboxes:\n");
        for (const auto &t : st->dynamicHelpTopics) {
            if (!t.isToolbox) continue;
            out.append("    ");
            out.append(t.category);
            for (keel::usize p = t.category.size(); p < 14; ++p) out.push_back(' ');
            out.append(" - ");
            out.append(t.title);
            out.push_back('\n');
        }
    }
    out.append("\nType \"help <topic>\" for a list of functions in that topic.\n");
    out.append("Type \"help <function>\" for documentation on a specific function.\n");
    return out;
}

static void helpAdapter(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx) {
    const auto &catalog = HelpCatalog::instance();
    const Engine &eng = coreEngine(ctx);
    keel::String text;

    if (args.empty()) {
        text = formatAllWithDynamicTopics(catalog, eng);
    } else {
        keel::String query = args[0].isChar() ? args[0].toString() : keel::String{};
        if (query.empty() && args[0].isString()) query = args[0].toString();

        const HelpCategory *cat = catalog.findCategory(query);
        if (cat) {
            text = catalog.formatCategory(cat->name);
        } else if (const DynamicHelpTopic *dcat = findDynamicTopic(eng, query)) {
            text = keel::format("  {}\n\n", dcat->title);
            for (const auto &it : dcat->items) {
                text.append("    ");
                text.append(it.name);
                for (keel::usize p = it.name.size(); p < 14; ++p) text.push_back(' ');
                text.append(" - ");
                text.append(it.summary);
                text.push_back('\n');
            }
            text.push_back('\n');
        } else {
            const HelpEntry *func = catalog.findFunction(query);
            if (func) {
                text = catalog.formatFunction(func->name);
            } else if (const DynamicHelpItem *dit = findDynamicItem(eng, query)) {
                keel::String upperName = dit->name.clone();
                for (char &c : upperName) c = keel::to_ascii_upper(c);
                text = keel::format(" {} {}\n\n    {}\n", upperName, dit->summary, dit->signature);
            } else if (eng.hasUserFunction(query)) {
                text = keel::format("{} is a user-defined function.\n", query);
            } else if (eng.hasExternalFunction(query)) {
                text = keel::format("{} is a built-in function.\n", query);
            } else {
                text = keel::format("'{}' not found. Type 'help' for a list of topics.\n", query);
            }
        }
    }

    if (nargout > 0) {
        outs[0] = Value::fromString(text, ctx.engine->allocator());
    } else {
        coreEngine(ctx).outputText(text);
        outs[0] = Value();
    }
}

static void whatAdapter(keel::ArrayRef<Value> args, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx) {
    const auto &catalog = HelpCatalog::instance();
    const Engine &eng = coreEngine(ctx);
    keel::String topic = args.empty() ? keel::String::from("elmat")
                                      : (args[0].isText() ? args[0].toString() : keel::String{});
    const HelpCategory *cat = catalog.findCategory(topic);
    const DynamicHelpTopic *dcat = cat ? nullptr : findDynamicTopic(eng, topic);
    keel::Array<keel::String> funcs = cat ? catalog.getCategoryFunctions(cat->name) : keel::Array<keel::String>{};
    if (dcat) {
        for (const auto &it : dcat->items)
            funcs.push_back(it.name.clone());
        keel::sort(funcs.begin(), funcs.end());
    }
    if (nargout > 0) {
        auto *mr = ctx.engine->allocator();
        Value cellM = Value::cell(funcs.size(), 1, mr);
        for (keel::usize i = 0; i < funcs.size(); ++i)
            cellM.cellAt(i) = Value::fromString(funcs[i], mr);
        Value st = Value::structure(mr);
        const keel::StringRef resolvedTopic = cat ? cat->name.as_ref()
                                                  : (dcat ? dcat->category.as_ref() : topic.as_ref());
        st.structFields().put(keel::String::from("path"), Value::fromString(resolvedTopic, mr));
        st.structFields().put(keel::String::from("m"), keel::move(cellM));
        st.structFields().put(keel::String::from("classes"), Value::cell(0, 1, mr));
        st.structFields().put(keel::String::from("packages"), Value::cell(0, 1, mr));
        outs[0] = keel::move(st);
    } else {
        keel::StringRef title = cat ? cat->title.as_ref()
                                    : (dcat ? dcat->title.as_ref() : topic.as_ref());

        keel::String out = keel::format("Functions in {} ({}):\n\n", topic, title);
        for (keel::usize i = 0; i < funcs.size(); ++i) {
            keel::format_into(out, "{:<16}", funcs[i]);
            if ((i + 1) % 4 == 0 || i + 1 == funcs.size()) out.push_back('\n');
        }
        out.push_back('\n');
        coreEngine(ctx).outputText(out);
        outs[0] = Value();
    }
}

static void builtinsAdapter(keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
    const auto &catalog = HelpCatalog::instance();
    const Engine &eng = coreEngine(ctx);
    keel::String topic = args.empty() ? keel::String{} : args[0].toString();
    keel::Array<keel::String> funcs;
    if (topic.empty()) {
        funcs = catalog.getAllFunctions();
        if (const SessionState *st = eng.sessionState()) {
            for (const auto &t : st->dynamicHelpTopics) {
                for (const auto &it : t.items)
                    funcs.push_back(it.name.clone());
            }
            keel::sort(funcs.begin(), funcs.end());
        }
    } else if (const DynamicHelpTopic *dcat = findDynamicTopic(eng, topic)) {
        for (const auto &it : dcat->items)
            funcs.push_back(it.name.clone());
        keel::sort(funcs.begin(), funcs.end());
    } else {
        funcs = catalog.getCategoryFunctions(topic);
    }
    auto *mr = ctx.engine->allocator();
    Value cellOut = Value::cell(funcs.size(), 1, mr);
    for (keel::usize i = 0; i < funcs.size(); ++i)
        cellOut.cellAt(i) = Value::fromString(funcs[i], mr);
    outs[0] = keel::move(cellOut);
}

static void categoriesAdapter(keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
    const auto &catalog = HelpCatalog::instance();
    const Engine &eng = coreEngine(ctx);
    keel::Array<keel::String> names;
    for (const auto &c : catalog.categories())
        names.push_back(c.name.clone());
    if (const SessionState *st = eng.sessionState()) {
        for (const auto &t : st->dynamicHelpTopics)
            names.push_back(t.category.clone());
    }
    auto *mr = ctx.engine->allocator();
    Value cellOut = Value::cell(names.size(), 1, mr);
    for (keel::usize i = 0; i < names.size(); ++i)
        cellOut.cellAt(i) = Value::fromString(names[i], mr);
    outs[0] = keel::move(cellOut);
}

static void inmemAdapter(keel::ArrayRef<Value>, keel::usize nargout, keel::MutArrayRef<Value> outs, CallContext &ctx) {
    keel::Array<keel::String> userFuncs;
    keel::Array<keel::String> classes;

    for (const auto &name : coreEngine(ctx).namespaces()) {
        classes.push_back(name.clone());
    }

    Value mCell = Value::cell(userFuncs.size(), 1, ctx.engine->allocator());
    for (keel::usize i = 0; i < userFuncs.size(); ++i) {
        mCell.cellAt(i) = Value::fromString(userFuncs[i], ctx.engine->allocator());
    }
    outs[0] = keel::move(mCell);

    if (nargout > 1) {
        outs[1] = Value::cell(0, 1, ctx.engine->allocator()); // MEX
    }
    if (nargout > 2) {
        Value cCell = Value::cell(classes.size(), 1, ctx.engine->allocator());
        for (keel::usize i = 0; i < classes.size(); ++i) {
            cCell.cellAt(i) = Value::fromString(classes[i], ctx.engine->allocator());
        }
        outs[2] = keel::move(cCell);
    }
}

} // namespace detail

void HelpLibrary::install(Engine &engine)
{
    engine.registerFunction("help",       &detail::helpAdapter);
    engine.registerFunction("doc",        &detail::helpAdapter);
    engine.registerFunction("what",       &detail::whatAdapter);
    engine.registerFunction("builtins",   &detail::builtinsAdapter);
    engine.registerFunction("categories", &detail::categoriesAdapter);
    engine.registerFunction("inmem",      &detail::inmemAdapter);
}

} // namespace numkit::bundle
