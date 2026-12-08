// src/io/io_internal.hpp
//
// Private size-argument helpers shared between fileio.cpp (fread),
// scan.cpp (sscanf), and scan_io.cpp (fscanf).

#pragma once

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/ref.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::ops {

// ── SizeSpec: fread / fscanf size-argument parsing ───────────────────
struct SizeSpec
{
    enum class Kind { Flat, Matrix };
    Kind kind;
    keel::usize limit;
    keel::usize rows;
    keel::usize cols;
    bool matrix() const { return kind == Kind::Matrix; }
};

inline SizeSpec parseReadSize(const Value &sz, const char *fn)
{
    if (sz.isScalar()) {
        keel::f64 s = sz.toScalar();
        if (keel::is_inf(s))
            return SizeSpec{SizeSpec::Kind::Flat, keel::Limits<keel::usize>::kMax, 0, 0};
        if (s < 0 || !keel::is_finite(s))
            throw Error(keel::format("{}: size must be Inf or a non-negative integer", fn));
        return SizeSpec{SizeSpec::Kind::Flat, keel::as<keel::usize>(s), 0, 0};
    }
    if (sz.numel() == 2) {
        keel::ArenaTemp scratch = keel::get_scratch();
        const keel::ArrayRef<keel::f64> sv = sz.viewDouble(scratch);
        keel::f64 r = sv[0];
        keel::f64 c = sv[1];
        if (r < 0 || !keel::is_finite(r) || keel::is_inf(r))
            throw Error(keel::format("{}: rows in [m n] must be finite non-negative", fn));
        keel::usize rows = keel::as<keel::usize>(r);
        keel::usize cols;
        keel::usize limit;
        if (keel::is_inf(c)) {
            cols = keel::Limits<keel::usize>::kMax;
            limit = keel::Limits<keel::usize>::kMax;
        } else {
            if (c < 0 || !keel::is_finite(c))
                throw Error(keel::format("{}: cols in [m n] must be finite non-negative or Inf", fn));
            cols = keel::as<keel::usize>(c);
            limit = rows * cols;
        }
        return SizeSpec{SizeSpec::Kind::Matrix, limit, rows, cols};
    }
    throw Error(keel::format("{}: size must be scalar, Inf, or a 2-element vector", fn));
}

} // namespace numkit::ops
