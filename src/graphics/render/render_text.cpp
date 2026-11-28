// src/graphics/render/render_text.cpp
//
// Thread-safe TrueType/OpenType system font resolver & cache (via keel::font),
// UTF-8 text measurement, TeX-to-UTF-8 symbol decoder, and 5x7 ASCII fallback.

#include "render/render_internal.hpp"

#include <keel/algo.h>
#include <keel/fs.h>
#include <keel/memory.h>
#include <keel/smart_ptr.h>
#include <keel/sync.h>
#include <keel/utf8.h>

namespace numkit::figrender {

namespace {

constexpr char asciiLower(char c) noexcept
{
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool asciiEqNoCase(keel::StringRef a, keel::StringRef b) noexcept
{
    if (a.size() != b.size())
        return false;
    for (keel::usize i = 0; i < a.size(); ++i) {
        if (asciiLower(a[i]) != asciiLower(b[i]))
            return false;
    }
    return true;
}

bool asciiContainsNoCase(keel::StringRef hay, keel::StringRef needle) noexcept
{
    if (needle.empty())
        return true;
    if (needle.size() > hay.size())
        return false;
    for (keel::usize i = 0; i + needle.size() <= hay.size(); ++i) {
        bool ok = true;
        for (keel::usize j = 0; j < needle.size(); ++j) {
            if (asciiLower(hay[i + j]) != asciiLower(needle[j])) {
                ok = false;
                break;
            }
        }
        if (ok)
            return true;
    }
    return false;
}

bool endsWithNoCase(keel::StringRef s, keel::StringRef suffix) noexcept
{
    if (suffix.size() > s.size())
        return false;
    return asciiEqNoCase(s.substr(s.size() - suffix.size()), suffix);
}

enum class CoreFamily : keel::u8 {
    Sans = 0,
    Serif = 1,
    Mono = 2,
};

struct LoadedFace {
    keel::String path;
    keel::Array<keel::u8> bytes;
    keel::font::FontFace face;
};

struct CatalogEntry {
    keel::String path;
    keel::String family;
    keel::u16 weightClass = 400u;
    bool italic = false;
    bool monospace = false;
};

struct CoreSlot {
    keel::Arc<LoadedFace> styles[4]; // 0=Regular, 1=Bold, 2=Italic, 3=BoldItalic
    bool loaded = false;
};

struct PlotFontCache {
    keel::Mutex mu;
    CoreSlot core[3]; // Sans, Serif, Mono
    bool catalogScanned = false;
    keel::Array<CatalogEntry> catalog;
    keel::Array<keel::Arc<LoadedFace>> loadedByPath;

    keel::Arc<LoadedFace> loadPathLocked(keel::StringRef path)
    {
        if (path.empty())
            return {};
        for (const auto &lf : loadedByPath) {
            if (lf && lf->path == path)
                return lf;
        }
        auto r = keel::fs_read_file(path);
        if (!r.is_ok() || r->empty())
            return {};
        auto lf = keel::make_arc<LoadedFace>();
        lf->path = keel::String::from(path);
        lf->bytes = keel::move(*r);
        if (!lf->face.load(lf->bytes.as_ref()))
            return {};
        loadedByPath.push_back(lf);
        return lf;
    }

    void ensureCoreLoadedLocked(CoreFamily cf)
    {
        CoreSlot &slot = core[keel::as<keel::usize>(cf)];
        if (slot.loaded)
            return;
        slot.loaded = true;

        struct StyleQuad {
            const char *reg;
            const char *bold;
            const char *ital;
            const char *boldItal;
        };

        static const StyleQuad kSans[] = {
            {"/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"},
            {"/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSans-Italic.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSans-BoldItalic.ttf"},
            {"/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
             "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
             "/usr/share/fonts/truetype/noto/NotoSans-Italic.ttf",
             "/usr/share/fonts/truetype/noto/NotoSans-BoldItalic.ttf"},
            {"/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"},
            {"/usr/share/fonts/TTF/DejaVuSans.ttf",
             "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
             "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf"},
            {"/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
             "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
             "/usr/share/fonts/liberation-sans/LiberationSans-Italic.ttf",
             "/usr/share/fonts/liberation-sans/LiberationSans-BoldItalic.ttf"},
            {"/System/Library/Fonts/Supplemental/Arial.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
             "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf"},
            {"/Library/Fonts/Arial.ttf",
             "/Library/Fonts/Arial Bold.ttf",
             "/Library/Fonts/Arial Italic.ttf",
             "/Library/Fonts/Arial Bold Italic.ttf"},
            {"C:/Windows/Fonts/arial.ttf",
             "C:/Windows/Fonts/arialbd.ttf",
             "C:/Windows/Fonts/ariali.ttf",
             "C:/Windows/Fonts/arialbi.ttf"},
        };

        static const StyleQuad kSerif[] = {
            {"/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf"},
            {"/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationSerif-BoldItalic.ttf"},
            {"/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf"},
            {"/usr/share/fonts/TTF/DejaVuSerif.ttf",
             "/usr/share/fonts/TTF/DejaVuSerif-Bold.ttf",
             "/usr/share/fonts/TTF/DejaVuSerif-Italic.ttf",
             "/usr/share/fonts/TTF/DejaVuSerif-BoldItalic.ttf"},
            {"/System/Library/Fonts/Supplemental/Times New Roman.ttf",
             "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
             "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
             "/System/Library/Fonts/Supplemental/Times New Roman Bold Italic.ttf"},
            {"C:/Windows/Fonts/times.ttf",
             "C:/Windows/Fonts/timesbd.ttf",
             "C:/Windows/Fonts/timesi.ttf",
             "C:/Windows/Fonts/timesbi.ttf"},
        };

        static const StyleQuad kMono[] = {
            {"/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Italic.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf"},
            {"/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationMono-Italic.ttf",
             "/usr/share/fonts/truetype/liberation2/LiberationMono-BoldItalic.ttf"},
            {"/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf"},
            {"/usr/share/fonts/TTF/DejaVuSansMono.ttf",
             "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
             "/usr/share/fonts/TTF/DejaVuSansMono-Oblique.ttf",
             "/usr/share/fonts/TTF/DejaVuSansMono-BoldOblique.ttf"},
            {"/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
             "/usr/share/fonts/truetype/noto/NotoSansMono-Bold.ttf",
             nullptr, nullptr},
            {"/System/Library/Fonts/Supplemental/Courier New.ttf",
             "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
             "/System/Library/Fonts/Supplemental/Courier New Italic.ttf",
             "/System/Library/Fonts/Supplemental/Courier New Bold Italic.ttf"},
            {"C:/Windows/Fonts/cour.ttf",
             "C:/Windows/Fonts/courbd.ttf",
             "C:/Windows/Fonts/couri.ttf",
             "C:/Windows/Fonts/courbi.ttf"},
        };

        const StyleQuad *cands = (cf == CoreFamily::Serif) ? kSerif
                               : (cf == CoreFamily::Mono)  ? kMono : kSans;
        const keel::usize nCands = (cf == CoreFamily::Serif) ? (sizeof(kSerif) / sizeof(kSerif[0]))
                                 : (cf == CoreFamily::Mono)  ? (sizeof(kMono) / sizeof(kMono[0]))
                                                             : (sizeof(kSans) / sizeof(kSans[0]));

        for (keel::usize i = 0; i < nCands; ++i) {
            auto reg = loadPathLocked(cands[i].reg);
            if (!reg)
                continue;
            slot.styles[0] = reg;
            if (cands[i].bold)     slot.styles[1] = loadPathLocked(cands[i].bold);
            if (cands[i].ital)     slot.styles[2] = loadPathLocked(cands[i].ital);
            if (cands[i].boldItal) slot.styles[3] = loadPathLocked(cands[i].boldItal);
            break;
        }
    }

    void ensureCatalogScannedLocked()
    {
        if (catalogScanned)
            return;
        catalogScanned = true;

        keel::Array<keel::String> roots;
        static const char *const kSystemDirs[] = {
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            "/System/Library/Fonts",
            "/Library/Fonts",
            "C:/Windows/Fonts",
        };
        for (const char *d : kSystemDirs) {
            if (keel::fs_is_dir(d))
                roots.push_back(keel::String::from(d));
        }
        if (auto home = keel::fs_home_dir(); home.is_ok() && !home->empty()) {
            keel::String p1 = keel::path_join(home->as_ref(), ".local/share/fonts");
            if (keel::fs_is_dir(p1))
                roots.push_back(keel::move(p1));
            keel::String p2 = keel::path_join(home->as_ref(), ".fonts");
            if (keel::fs_is_dir(p2))
                roots.push_back(keel::move(p2));
        }

        for (const keel::String &root : roots) {
            (void)keel::fs_walk_dir(root, [&](const keel::DirEntry &e) -> bool {
                if (!e.is_file)
                    return true;
                if (!endsWithNoCase(e.name, ".ttf") && !endsWithNoCase(e.name, ".otf"))
                    return true;
                auto st = keel::fs_stat(e.full_path);
                if (!st.is_ok() || st->size == 0u || st->size > 3u * 1024u * 1024u)
                    return true;
                auto bytes = keel::fs_read_file(e.full_path);
                if (!bytes.is_ok() || bytes->empty())
                    return true;
                keel::font::FontFace tmp;
                if (!tmp.load(bytes->as_ref()))
                    return true;
                const keel::StringRef fam = tmp.family_name();
                if (fam.empty())
                    return true;
                CatalogEntry ce;
                ce.path = keel::String::from(e.full_path);
                ce.family = keel::String::from(fam);
                ce.weightClass = tmp.weight_class();
                ce.italic = tmp.is_italic();
                ce.monospace = tmp.is_monospace();
                catalog.push_back(keel::move(ce));
                return true;
            });
        }
    }

    const keel::font::FontFace *pickFromSlotLocked(const CoreSlot &slot, bool bold, bool italic,
                                                   bool &synthBold, bool &synthItalic) noexcept
    {
        const keel::usize want = (bold ? 1u : 0u) | (italic ? 2u : 0u);
        if (slot.styles[want] && slot.styles[want]->face.is_valid()) {
            synthBold = false;
            synthItalic = false;
            return &slot.styles[want]->face;
        }
        if (bold && italic) {
            if (slot.styles[1] && slot.styles[1]->face.is_valid()) {
                synthBold = false;
                synthItalic = true;
                return &slot.styles[1]->face;
            }
            if (slot.styles[2] && slot.styles[2]->face.is_valid()) {
                synthBold = true;
                synthItalic = false;
                return &slot.styles[2]->face;
            }
        }
        if (slot.styles[0] && slot.styles[0]->face.is_valid()) {
            synthBold = bold;
            synthItalic = italic;
            return &slot.styles[0]->face;
        }
        synthBold = false;
        synthItalic = false;
        return nullptr;
    }

    const keel::font::FontFace *lookupCatalogLocked(keel::StringRef family, bool bold, bool italic,
                                                    bool &synthBold, bool &synthItalic)
    {
        ensureCatalogScannedLocked();
        const CatalogEntry *best = nullptr;
        keel::i32 bestScore = -100000;
        for (const CatalogEntry &ce : catalog) {
            const bool exact = asciiEqNoCase(ce.family, family);
            const bool partial = !exact && asciiContainsNoCase(ce.family, family);
            if (!exact && !partial)
                continue;
            const bool isBold = (ce.weightClass >= 600u);
            keel::i32 score = exact ? 1000 : 200;
            if (isBold == bold)
                score += 100;
            else if (bold && !isBold)
                score += 20; // Regular can be synthetically bolded better than Bold thinned
            if (ce.italic == italic)
                score += 100;
            else if (italic && !ce.italic)
                score += 30; // Upright can be synthetically italicized
            if (ce.weightClass == (bold ? 700u : 400u))
                score += 20;
            if (score > bestScore) {
                bestScore = score;
                best = &ce;
            }
        }
        if (!best)
            return nullptr;
        auto lf = loadPathLocked(best->path);
        if (!lf || !lf->face.is_valid())
            return nullptr;
        const bool isBold = (best->weightClass >= 600u);
        synthBold = bold && !isBold;
        synthItalic = italic && !best->italic;
        return &lf->face;
    }

    const keel::font::FontFace *resolve(keel::StringRef family, bool bold, bool italic,
                                        bool &synthBold, bool &synthItalic)
    {
        keel::LockGuard lock(mu);

        // Trim whitespace around family name.
        while (!family.empty() && family.front() == ' ') family = family.substr(1);
        while (!family.empty() && family.back() == ' ')  family = family.substr(0, family.size() - 1);

        // 1. Fast-path standard aliases (zero directory scan).
        if (family.empty() || asciiEqNoCase(family, "helvetica") || asciiEqNoCase(family, "arial")
            || asciiEqNoCase(family, "sans-serif") || asciiEqNoCase(family, "default")
            || asciiEqNoCase(family, "liberation sans")) {
            ensureCoreLoadedLocked(CoreFamily::Sans);
            return pickFromSlotLocked(core[0], bold, italic, synthBold, synthItalic);
        }
        if (asciiEqNoCase(family, "times") || asciiEqNoCase(family, "times new roman")
            || asciiEqNoCase(family, "serif") || asciiEqNoCase(family, "liberation serif")) {
            ensureCoreLoadedLocked(CoreFamily::Serif);
            if (const auto *f = pickFromSlotLocked(core[1], bold, italic, synthBold, synthItalic))
                return f;
        }
        if (asciiEqNoCase(family, "courier") || asciiEqNoCase(family, "courier new")
            || asciiEqNoCase(family, "fixedwidth") || asciiEqNoCase(family, "monospace")
            || asciiEqNoCase(family, "liberation mono")) {
            ensureCoreLoadedLocked(CoreFamily::Mono);
            if (const auto *f = pickFromSlotLocked(core[2], bold, italic, synthBold, synthItalic))
                return f;
        }

        // 2. Named system font lookup (exact / partial match on SFNT family_name).
        if (const auto *f = lookupCatalogLocked(family, bold, italic, synthBold, synthItalic))
            return f;

        // 3. Semantic fallback by family keywords (serif / mono / sans).
        if (asciiContainsNoCase(family, "mono") || asciiContainsNoCase(family, "courier")
            || asciiContainsNoCase(family, "consol") || asciiContainsNoCase(family, "fixed")
            || asciiContainsNoCase(family, "code")) {
            ensureCoreLoadedLocked(CoreFamily::Mono);
            if (const auto *f = pickFromSlotLocked(core[2], bold, italic, synthBold, synthItalic))
                return f;
        }
        if (asciiContainsNoCase(family, "serif") || asciiContainsNoCase(family, "times")
            || asciiContainsNoCase(family, "roman") || asciiContainsNoCase(family, "georgia")
            || asciiContainsNoCase(family, "garamond") || asciiContainsNoCase(family, "palatino")) {
            ensureCoreLoadedLocked(CoreFamily::Serif);
            if (const auto *f = pickFromSlotLocked(core[1], bold, italic, synthBold, synthItalic))
                return f;
        }
        ensureCoreLoadedLocked(CoreFamily::Sans);
        return pickFromSlotLocked(core[0], bold, italic, synthBold, synthItalic);
    }

    keel::Array<keel::String> listFamilies()
    {
        keel::LockGuard lock(mu);
        ensureCoreLoadedLocked(CoreFamily::Sans);
        ensureCoreLoadedLocked(CoreFamily::Serif);
        ensureCoreLoadedLocked(CoreFamily::Mono);
        ensureCatalogScannedLocked();

        keel::Array<keel::String> names;
        auto addUnique = [&](keel::StringRef name) {
            if (name.empty())
                return;
            for (const keel::String &ex : names) {
                if (asciiEqNoCase(ex, name))
                    return;
            }
            names.push_back(keel::String::from(name));
        };

        // Include standard logical aliases when backed by installed fonts.
        if (core[0].styles[0]) addUnique("Helvetica");
        if (core[1].styles[0]) addUnique("Times");
        if (core[2].styles[0]) addUnique("Courier");

        for (const CatalogEntry &ce : catalog)
            addUnique(ce.family);

        if (names.empty()) {
            addUnique("Helvetica");
            addUnique("Times");
            addUnique("Courier");
        }

        keel::sort(names.begin(), names.end(),
                   [](const keel::String &a, const keel::String &b) {
                       return a.as_ref() < b.as_ref();
                   });
        return names;
    }
};

PlotFontCache &plotFontCache()
{
    static PlotFontCache cache;
    return cache;
}

} // namespace

keel::Array<keel::String> listSystemFonts()
{
    return plotFontCache().listFamilies();
}

namespace detail {

const keel::font::FontFace *getPlotFontFace(keel::StringRef family, bool bold, bool italic,
                                            bool &syntheticBold, bool &syntheticItalic)
{
    return plotFontCache().resolve(family, bold, italic, syntheticBold, syntheticItalic);
}

keel::String decodeTexToUtf8(keel::StringRef src)
{
    if (src.find('\\') == keel::kInvalidIndex && src.find('^') == keel::kInvalidIndex)
        return keel::String::from(src);

    struct TexEntry {
        const char *name;
        const char *utf8;
    };
    static const TexEntry kTexSymbols[] = {
        {"rightarrow", "\xE2\x86\x92"},
        {"leftarrow",  "\xE2\x86\x90"},
        {"varepsilon", "\xCE\xB5"},
        {"vartheta",   "\xCF\x91"},
        {"varsigma",   "\xCF\x82"},
        {"epsilon",    "\xCE\xB5"},
        {"upsilon",    "\xCF\x85"},
        {"Upsilon",    "\xCE\xA5"},
        {"approx",     "\xE2\x89\x88"},
        {"lambda",     "\xCE\xBB"},
        {"Lambda",     "\xCE\x9B"},
        {"varphi",     "\xCF\x86"},
        {"propto",     "\xE2\x88\x9D"},
        {"partial",    "\xE2\x88\x82"},
        {"alpha",      "\xCE\xB1"},
        {"gamma",      "\xCE\xB3"},
        {"Gamma",      "\xCE\x93"},
        {"delta",      "\xCE\xB4"},
        {"Delta",      "\xCE\x94"},
        {"theta",      "\xCE\xB8"},
        {"Theta",      "\xCE\x98"},
        {"kappa",      "\xCE\xBA"},
        {"sigma",      "\xCF\x83"},
        {"Sigma",      "\xCE\xA3"},
        {"omega",      "\xCF\x89"},
        {"Omega",      "\xCE\xA9"},
        {"times",      "\xC3\x97"},
        {"infty",      "\xE2\x88\x9E"},
        {"nabla",      "\xE2\x88\x87"},
        {"equiv",      "\xE2\x89\xA1"},
        {"beta",       "\xCE\xB2"},
        {"zeta",       "\xCE\xB6"},
        {"iota",       "\xCE\xB9"},
        {"circ",       "\xC2\xB0"},
        {"cdot",       "\xC2\xB7"},
        {"sqrt",       "\xE2\x88\x9A"},
        {"eta",        "\xCE\xB7"},
        {"rho",        "\xCF\x81"},
        {"tau",        "\xCF\x84"},
        {"phi",        "\xCF\x86"},
        {"Phi",        "\xCE\xA6"},
        {"chi",        "\xCF\x87"},
        {"psi",        "\xCF\x88"},
        {"Psi",        "\xCE\xA8"},
        {"deg",        "\xC2\xB0"},
        {"div",        "\xC3\xB7"},
        {"leq",        "\xE2\x89\xA4"},
        {"geq",        "\xE2\x89\xA5"},
        {"neq",        "\xE2\x89\xA0"},
        {"mu",         "\xCE\xBC"},
        {"nu",         "\xCE\xBD"},
        {"xi",         "\xCE\xBE"},
        {"Xi",         "\xCE\x9E"},
        {"pi",         "\xCF\x80"},
        {"Pi",         "\xCE\xA0"},
        {"pm",         "\xC2\xB1"},
        {"le",         "\xE2\x89\xA4"},
        {"ge",         "\xE2\x89\xA5"},
        {"ne",         "\xE2\x89\xA0"},
    };

    keel::String out;
    out.reserve(src.size());
    keel::usize i = 0;
    while (i < src.size()) {
        if (src[i] == '^') {
            if (i + 6 <= src.size() && src.substr(i, 6) == "^\\circ") {
                out.append("\xC2\xB0");
                i += 6;
                continue;
            }
            if (i + 8 <= src.size() && src.substr(i, 8) == "^{\\circ}") {
                out.append("\xC2\xB0");
                i += 8;
                continue;
            }
        }
        if (src[i] == '\\' && i + 1 < src.size()) {
            keel::usize end = i + 1;
            while (end < src.size() && keel::is_ascii_alpha(src[end]))
                ++end;
            if (end > i + 1) {
                const keel::StringRef cmd = src.substr(i + 1, end - (i + 1));
                bool matched = false;
                for (const TexEntry &e : kTexSymbols) {
                    if (cmd == e.name) {
                        out.append(e.utf8);
                        i = end;
                        matched = true;
                        break;
                    }
                }
                if (matched)
                    continue;
            }
        }
        out.push_back(src[i]);
        ++i;
    }
    return out;
}

keel::f64 measureTextWidthPx(keel::StringRef utf8Text, keel::f64 fontSizePx,
                             bool bold, bool italic, keel::StringRef family)
{
    if (utf8Text.empty())
        return 0.0;
    bool synthBold = false, synthItalic = false;
    const keel::font::FontFace *face = getPlotFontFace(family, bold, italic, synthBold, synthItalic);
    if (!face)
        return keel::as<keel::f64>(keel::utf8_codepoint_count(utf8Text)) * 0.6 * fontSizePx;

    const keel::f32 sz = keel::as<keel::f32>(fontSizePx);
    keel::f64 width = 0.0;
    keel::u32 prevGid = 0;
    bool hasPrev = false;
    keel::usize off = 0;
    while (off < utf8Text.size()) {
        const keel::u32 cp = keel::utf8_decode_next(utf8Text, off);
        const keel::u32 gid = face->glyph_index(cp);
        if (hasPrev)
            width += keel::as<keel::f64>(face->kerning_px(prevGid, gid, sz, keel::font::Hinting::Light));
        width += keel::as<keel::f64>(face->advance_width_px(gid, sz, keel::font::Hinting::Light, synthBold));
        prevGid = gid;
        hasPrev = true;
    }
    return width;
}

keel::f64 fontCapHeightPx(keel::f64 fontSizePx, bool bold, bool italic, keel::StringRef family)
{
    bool synthBold = false, synthItalic = false;
    const keel::font::FontFace *face = getPlotFontFace(family, bold, italic, synthBold, synthItalic);
    if (face && face->units_per_em() > 0 && face->cap_height() > 0) {
        return fontSizePx * keel::as<keel::f64>(face->cap_height())
               / keel::as<keel::f64>(face->units_per_em());
    }
    return fontSizePx * 0.72;
}

// Public-domain 5x7 column-encoded bitmap font (ASCII 0x20..0x7E) used only
// when no system TrueType font is available.
const keel::u8 *font5x7(char c) noexcept
{
    static const keel::u8 kFont[][5] = {
        {0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},
        {0x14,0x7F,0x14,0x7F,0x14},{0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},
        {0x36,0x49,0x56,0x20,0x50},{0x00,0x08,0x07,0x03,0x00},{0x00,0x1C,0x22,0x41,0x00},
        {0x00,0x41,0x22,0x1C,0x00},{0x2A,0x1C,0x7F,0x1C,0x2A},{0x08,0x08,0x3E,0x08,0x08},
        {0x00,0x80,0x70,0x30,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x00,0x60,0x60,0x00},
        {0x20,0x10,0x08,0x04,0x02},{0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},
        {0x72,0x49,0x49,0x49,0x46},{0x21,0x41,0x49,0x4D,0x33},{0x18,0x14,0x12,0x7F,0x10},
        {0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x31},{0x41,0x21,0x11,0x09,0x07},
        {0x36,0x49,0x49,0x49,0x36},{0x46,0x49,0x49,0x29,0x1E},{0x00,0x00,0x14,0x00,0x00},
        {0x00,0x40,0x34,0x00,0x00},{0x00,0x08,0x14,0x22,0x41},{0x14,0x14,0x14,0x14,0x14},
        {0x00,0x41,0x22,0x14,0x08},{0x02,0x01,0x59,0x09,0x06},{0x3E,0x41,0x5D,0x59,0x4E},
        {0x7C,0x12,0x11,0x12,0x7C},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
        {0x7F,0x41,0x41,0x41,0x3E},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},
        {0x3E,0x41,0x41,0x51,0x73},{0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},
        {0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},{0x7F,0x40,0x40,0x40,0x40},
        {0x7F,0x02,0x1C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
        {0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},
        {0x26,0x49,0x49,0x49,0x32},{0x03,0x01,0x7F,0x01,0x03},{0x3F,0x40,0x40,0x40,0x3F},
        {0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},{0x63,0x14,0x08,0x14,0x63},
        {0x03,0x04,0x78,0x04,0x03},{0x61,0x59,0x49,0x4D,0x43},{0x00,0x7F,0x41,0x41,0x41},
        {0x02,0x04,0x08,0x10,0x20},{0x00,0x41,0x41,0x41,0x7F},{0x04,0x02,0x01,0x02,0x04},
        {0x40,0x40,0x40,0x40,0x40},{0x00,0x03,0x07,0x08,0x00},{0x20,0x54,0x54,0x78,0x40},
        {0x7F,0x28,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x28},{0x38,0x44,0x44,0x28,0x7F},
        {0x38,0x54,0x54,0x54,0x18},{0x00,0x08,0x7E,0x09,0x02},{0x18,0xA4,0xA4,0x9C,0x78},
        {0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x40,0x3D,0x00},
        {0x7F,0x10,0x28,0x44,0x00},{0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x78,0x04,0x78},
        {0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},{0xFC,0x18,0x24,0x24,0x18},
        {0x18,0x24,0x24,0x18,0xFC},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x24},
        {0x04,0x04,0x3F,0x44,0x24},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},
        {0x3C,0x40,0x30,0x40,0x3C},{0x44,0x28,0x10,0x28,0x44},{0x4C,0x90,0x90,0x90,0x7C},
        {0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},{0x00,0x00,0x77,0x00,0x00},
        {0x00,0x41,0x36,0x08,0x00},{0x02,0x01,0x02,0x04,0x02}
    };
    static_assert(sizeof(kFont) / sizeof(kFont[0]) == 95,
                  "font5x7 must cover ASCII 0x20..0x7E");
    if (c < 0x20 || c > 0x7E)
        c = '?';
    return kFont[c - 0x20];
}

} // namespace detail
} // namespace numkit::figrender
