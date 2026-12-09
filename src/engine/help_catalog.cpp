#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include "engine/help_catalog.hpp"

#include <initializer_list>

namespace numkit::bundle {

namespace {
keel::String toLowerStr(keel::StringRef s) {
    keel::String out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(keel::to_ascii_lower(c));
    }
    return out;
}

keel::String toUpperStr(keel::StringRef s) {
    keel::String out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(keel::to_ascii_upper(c));
    }
    return out;
}

void appendPadRight(keel::String &out, keel::StringRef s, keel::usize width) {
    out.append(s);
    if (s.size() >= width) {
        out.push_back(' ');
    } else {
        for (keel::usize i = s.size(); i < width; ++i)
            out.push_back(' ');
    }
}
} // namespace

const HelpCatalog &HelpCatalog::instance() {
    static HelpCatalog cat;
    return cat;
}

HelpCatalog::HelpCatalog() {
    initCategories();
}

const HelpCategory *HelpCatalog::findCategory(keel::StringRef nameRef) const {
    keel::String name = toLowerStr(nameRef);
    if (name == "images" || name == "image_processing") name.assign("image");
    if (name == "signals" || name == "signal_processing") name.assign("signal");
    if (name == "optimization") name.assign("optim");
    if (name == "statistics") name.assign("stats");
    if (name == "linalg") name.assign("matfun");
    if (name == "matrix") name.assign("elmat");
    if (name == "math") name.assign("elfun");
    if (name == "strings") name.assign("strfun");
    if (name == "time" || name == "dates") name.assign("timefun");
    if (name == "io" || name == "file" || name == "files") name.assign("iofun");
    if (name == "plots" || name == "plot") name.assign("graphics");
    if (name == "operators" || name == "operator" || name == "arithmetic") name.assign("ops");
    if (name == "general" || name == "language" || name == "errors" || name == "diag" || name == "diagnostics") name.assign("lang");
    if (name == "communications" || name == "comms") name.assign("comm");
    if (name == "wavelets") name.assign("wavelet");
    if (name == "sound" || name == "sounds") name.assign("audio");

    if (const auto *idx = categoryIndex_.get(name); idx && *idx < categories_.size()) {
        return &categories_[*idx];
    }
    return nullptr;
}

const HelpEntry *HelpCatalog::findFunction(keel::StringRef nameRef) const {
    keel::String name = toLowerStr(nameRef);
    return functionIndex_.get(name);
}

keel::String HelpCatalog::formatAllCategories() const {
    keel::String out;
    out.append("NK Help Topics:\n\n");
    out.append("  Fundamentals:\n");
    for (keel::usize i = 0; i < 12 && i < categories_.size(); ++i) {
        out.append("    ");
        appendPadRight(out, categories_[i].name, 14);
        out.append("- ");
        out.append(categories_[i].title);
        out.push_back('\n');
    }
    if (categories_.size() > 12) {
        out.append("\n  Toolboxes:\n");
        for (keel::usize i = 12; i < categories_.size(); ++i) {
            out.append("    ");
            appendPadRight(out, categories_[i].name, 14);
            out.append("- ");
            out.append(categories_[i].title);
            out.push_back('\n');
        }
    }
    out.append("\nType \"help <topic>\" for a list of functions in that topic.\n");
    out.append("Type \"help <function>\" for documentation on a specific function.\n");
    return out;
}

keel::String HelpCatalog::formatCategory(keel::StringRef catName) const {
    const HelpCategory *cat = findCategory(catName);
    if (!cat) {
        return keel::format("Topic '{}' not found. Type 'help' for a list of available topics.\n", catName);
    }

    keel::String out;
    out.append("  ");
    out.append(cat->title);
    out.append("\n\n");
    for (const auto &sec : cat->sections) {
        out.append("  ");
        out.append(sec.title);
        out.push_back('\n');
        for (const auto &entry : sec.entries) {
            out.append("    ");
            appendPadRight(out, entry.name, 14);
            out.append("- ");
            out.append(entry.summary);
            out.push_back('\n');
        }
        out.push_back('\n');
    }
    return out;
}

keel::String HelpCatalog::formatFunction(keel::StringRef funcName) const {
    const HelpEntry *entry = findFunction(funcName);
    if (!entry) {
        return keel::format("'{}' not found. Type 'help' for a list of topics.\n", funcName);
    }

    keel::String upperName = toUpperStr(entry->name);
    return keel::format(" {} {}\n\n    {}\n\n    {}\n",
                        upperName, entry->summary, entry->signature, entry->doc);
}

keel::Array<keel::String> HelpCatalog::getCategoryFunctions(keel::StringRef catName) const {
    keel::Array<keel::String> list;
    const HelpCategory *cat = findCategory(catName);
    if (cat) {
        for (const auto &sec : cat->sections) {
            for (const auto &entry : sec.entries) {
                list.push_back(entry.name.clone());
            }
        }
    }
    keel::sort(list.begin(), list.end());
    return list;
}

keel::Array<keel::String> HelpCatalog::getAllFunctions() const {
    keel::Array<keel::String> list;
    list.reserve(functionIndex_.size());
    for (auto [name, _] : functionIndex_) {
        list.push_back(name.clone());
    }
    keel::sort(list.begin(), list.end());
    return list;
}

void HelpCatalog::initCategories() {
    struct RawEntry {
        const char *name;
        const char *summary;
        const char *signature;
        const char *doc;
    };
    struct RawSection {
        const char *title;
        std::initializer_list<RawEntry> entries;
    };
    struct RawCategory {
        const char *name;
        const char *title;
        std::initializer_list<RawSection> sections;
    };

    const std::initializer_list<RawCategory> rawCategories = {
        // ── 1. elmat: Elementary matrices and matrix manipulation ────────
        {
            "elmat",
            "Elementary matrices and matrix manipulation.",
            {
                {
                    "Elementary matrices.",
                    {
                        {"zeros", "Zeros array.", "zeros(N) or zeros(M, N)", "zeros(M,N) returns an M-by-N matrix of zeros."},
                        {"ones", "Ones array.", "ones(N) or ones(M, N)", "ones(M,N) returns an M-by-N matrix of ones."},
                        {"eye", "Identity matrix.", "eye(N) or eye(M, N)", "eye(N) returns an N-by-N identity matrix."},
                        {"rand", "Uniformly distributed random numbers.", "rand(M, N)", "rand(M,N) returns an M-by-N matrix of random numbers in (0, 1)."},
                        {"randn", "Normally distributed random numbers.", "randn(M, N)", "randn(M,N) returns an M-by-N matrix of standard normal random numbers."},
                        {"randi", "Pseudorandom integers from uniform discrete distribution.", "randi(IMAX, M, N)", "randi(IMAX, M, N) returns random integers between 1 and IMAX."},
                        {"linspace", "Linearly spaced vector.", "linspace(X1, X2, N)", "linspace(X1, X2, N) generates N linearly spaced points between X1 and X2."},
                        {"logspace", "Logarithmically spaced vector.", "logspace(D1, D2, N)", "logspace(D1, D2, N) generates N logarithmically spaced points between 10^D1 and 10^D2."},
                        {"freqspace", "Frequency spacing for frequency response.", "freqspace(N)", "freqspace returns the frequency range for frequency response."},
                        {"meshgrid", "2-D and 3-D grids for plotting.", "[X, Y] = meshgrid(x, y)", "meshgrid transforms domain vectors x and y into 2-D grid arrays X and Y."},
                        {"ndgrid", "Rectangular grid in N-D space.", "[X1, X2] = ndgrid(x1, x2)", "ndgrid generates N-D coordinate grids."}
                    }
                },
                {
                    "Basic array information.",
                    {
                        {"size", "Size of array.", "D = size(X)", "size(X) returns the dimensions of array X."},
                        {"length", "Length of vector.", "L = length(X)", "length(X) returns the size of the longest dimension of X."},
                        {"ndims", "Number of array dimensions.", "N = ndims(X)", "ndims(X) returns the number of dimensions in array X."},
                        {"numel", "Number of elements in array.", "N = numel(X)", "numel(X) returns the total number of elements in X."},
                        {"isempty", "True for empty array.", "TF = isempty(X)", "isempty(X) returns true if X has any zero dimension."},
                        {"isequal", "True if arrays are numerically equal.", "TF = isequal(A, B)", "isequal(A, B) returns true if A and B have identical size and values."},
                        {"isequaln", "True if arrays are equal, treating NaNs as equal.", "TF = isequaln(A, B)", "isequaln treats NaN elements as equal."}
                    }
                },
                {
                    "Matrix manipulation.",
                    {
                        {"cat", "Concatenate arrays.", "C = cat(DIM, A, B, ...)", "cat concatenates arrays along the specified dimension DIM."},
                        {"horzcat", "Horizontal concatenation [A, B].", "C = [A, B] or horzcat(A, B)", "horzcat concatenates matrices horizontally."},
                        {"vertcat", "Vertical concatenation [A; B].", "C = [A; B] or vertcat(A, B)", "vertcat concatenates matrices vertically."},
                        {"reshape", "Reshape array.", "B = reshape(A, M, N)", "reshape(A, M, N) rearranges elements of A into an M-by-N matrix."},
                        {"diag", "Diagonal matrices and diagonals of matrix.", "D = diag(V, K)", "diag(V) extracts the diagonal or constructs a diagonal matrix."},
                        {"blkdiag", "Block diagonal concatenation.", "B = blkdiag(A, B, C)", "blkdiag constructs a block diagonal matrix from input matrices."},
                        {"tril", "Extract lower triangular part.", "L = tril(X, K)", "tril(X) returns the lower triangular part of matrix X."},
                        {"triu", "Extract upper triangular part.", "U = triu(X, K)", "triu(X) returns the upper triangular part of matrix X."},
                        {"fliplr", "Flip matrix in left/right direction.", "B = fliplr(A)", "fliplr flips matrix columns horizontally."},
                        {"flipud", "Flip matrix in up/down direction.", "B = flipud(A)", "flipud flips matrix rows vertically."},
                        {"flip", "Flip order of elements.", "B = flip(A, DIM)", "flip reverses elements along dimension DIM."},
                        {"rot90", "Rotate matrix 90 degrees.", "B = rot90(A, K)", "rot90 rotates matrix A by K*90 degrees counterclockwise."},
                        {"repmat", "Replicate and tile array.", "B = repmat(A, M, N)", "repmat tiles matrix A into an M-by-N block pattern."},
                        {"repelem", "Replicate elements of array.", "B = repelem(A, R, C)", "repelem replicates each element of A."},
                        {"permute", "Permute array dimensions.", "B = permute(A, ORDER)", "permute rearranges dimensions of N-D array A."},
                        {"ipermute", "Inverse permute array dimensions.", "A = ipermute(B, ORDER)", "ipermute inverts the effect of permute."},
                        {"shiftdim", "Shift array dimensions.", "B = shiftdim(A, N)", "shiftdim shifts the dimensions of A by N steps."},
                        {"circshift", "Shift array circularly.", "B = circshift(A, K)", "circshift circularly shifts array elements by K."},
                        {"squeeze", "Remove singleton dimensions.", "B = squeeze(A)", "squeeze removes dimensions of size 1 from N-D array A."},
                        {"find", "Find indices and values of non-zero elements.", "[row, col, v] = find(X)", "find returns linear or subscript indices of non-zero elements."},
                        {"sub2ind", "Linear index from multiple subscripts.", "IND = sub2ind(SZ, I, J)", "sub2ind converts row and column subscripts to linear index."},
                        {"ind2sub", "Multiple subscripts from linear index.", "[I, J] = ind2sub(SZ, IND)", "ind2sub converts linear index to row and column subscripts."},
                        {"bsxfun", "Binary singleton expansion function.", "C = bsxfun(FUN, A, B)", "bsxfun applies element-wise binary operation with singleton expansion."}
                    }
                },
                {
                    "Constants and type tests.",
                    {
                        {"eps", "Floating-point relative accuracy.", "E = eps(X)", "eps returns the distance from 1.0 to the next larger double precision number."},
                        {"pi", "Ratio of circle circumference to diameter.", "P = pi", "pi returns the floating-point value of 3.141592653589793."},
                        {"inf", "Infinity.", "inf", "inf represents IEEE infinity."},
                        {"nan", "Not-a-Number.", "nan", "nan represents IEEE Not-a-Number."},
                        {"isnan", "True for Not-a-Number elements.", "TF = isnan(X)", "isnan(X) returns logical array with true for NaN elements."},
                        {"isinf", "True for infinite elements.", "TF = isinf(X)", "isinf(X) returns logical array with true for +/- Inf elements."},
                        {"isfinite", "True for finite elements.", "TF = isfinite(X)", "isfinite(X) returns true for elements that are neither NaN nor Inf."},
                        {"isscalar", "True for scalar variable.", "TF = isscalar(X)", "isscalar(X) returns true if numel(X) == 1."},
                        {"isvector", "True for vector variable.", "TF = isvector(X)", "isvector(X) returns true for 1-D arrays."},
                        {"isrow", "True for row vector.", "TF = isrow(X)", "isrow(X) returns true for 1-by-N matrices."},
                        {"iscolumn", "True for column vector.", "TF = iscolumn(X)", "iscolumn(X) returns true for N-by-1 matrices."},
                        {"ismatrix", "True for 2-D matrix.", "TF = ismatrix(X)", "ismatrix(X) returns true for 2-D arrays."},
                        {"true", "True logical array.", "true(M, N)", "true(M, N) returns an M-by-N array of logical ones."},
                        {"false", "False logical array.", "false(M, N)", "false(M, N) returns an M-by-N array of logical zeros."}
                    }
                }
            }
        },

        // ── 2. elfun: Elementary math functions ──────────────────────────
        {
            "elfun",
            "Elementary math functions.",
            {
                {
                    "Trigonometric.",
                    {
                        {"sin", "Sine (in radians).", "Y = sin(X)", "sin(X) computes the sine of the elements of X in radians."},
                        {"sind", "Sine of argument in degrees.", "Y = sind(X)", "sind(X) computes the sine in degrees."},
                        {"sinh", "Hyperbolic sine.", "Y = sinh(X)", "sinh(X) computes the hyperbolic sine."},
                        {"asin", "Inverse sine.", "Y = asin(X)", "asin(X) computes the arcsine in radians."},
                        {"asind", "Inverse sine in degrees.", "Y = asind(X)", "asind(X) computes the arcsine in degrees."},
                        {"asinh", "Inverse hyperbolic sine.", "Y = asinh(X)", "asinh(X) computes the inverse hyperbolic sine."},
                        {"cos", "Cosine (in radians).", "Y = cos(X)", "cos(X) computes the cosine of the elements of X in radians."},
                        {"cosd", "Cosine of argument in degrees.", "Y = cosd(X)", "cosd(X) computes the cosine in degrees."},
                        {"cosh", "Hyperbolic cosine.", "Y = cosh(X)", "cosh(X) computes the hyperbolic cosine."},
                        {"acos", "Inverse cosine.", "Y = acos(X)", "acos(X) computes the arccosine in radians."},
                        {"acosd", "Inverse cosine in degrees.", "Y = acosd(X)", "acosd(X) computes the arccosine in degrees."},
                        {"acosh", "Inverse hyperbolic cosine.", "Y = acosh(X)", "acosh(X) computes the inverse hyperbolic cosine."},
                        {"tan", "Tangent (in radians).", "Y = tan(X)", "tan(X) computes the tangent of the elements of X in radians."},
                        {"tand", "Tangent of argument in degrees.", "Y = tand(X)", "tand(X) computes the tangent in degrees."},
                        {"tanh", "Hyperbolic tangent.", "Y = tanh(X)", "tanh(X) computes the hyperbolic tangent."},
                        {"atan", "Inverse tangent.", "Y = atan(X)", "atan(X) computes the arctangent in radians."},
                        {"atand", "Inverse tangent in degrees.", "Y = atand(X)", "atand(X) computes the arctangent in degrees."},
                        {"atan2", "Four-quadrant inverse tangent.", "Y = atan2(Y, X)", "atan2(Y, X) computes four-quadrant arctangent in [-pi, pi]."},
                        {"atan2d", "Four-quadrant inverse tangent in degrees.", "Y = atan2d(Y, X)", "atan2d computes four-quadrant arctangent in degrees."},
                        {"atanh", "Inverse hyperbolic tangent.", "Y = atanh(X)", "atanh(X) computes the inverse hyperbolic tangent."},
                        {"sec", "Secant.", "Y = sec(X)", "sec(X) computes the secant 1/cos(X)."},
                        {"csc", "Cosecant.", "Y = csc(X)", "csc(X) computes the cosecant 1/sin(X)."},
                        {"cot", "Cotangent.", "Y = cot(X)", "cot(X) computes the cotangent 1/tan(X)."},
                        {"hypot", "Square root of sum of squares.", "H = hypot(A, B)", "hypot(A, B) computes sqrt(A.^2 + B.^2) avoiding underflow/overflow."},
                        {"deg2rad", "Convert degrees to radians.", "R = deg2rad(D)", "deg2rad converts angle values from degrees to radians."},
                        {"rad2deg", "Convert radians to degrees.", "D = rad2deg(R)", "rad2deg converts angle values from radians to degrees."}
                    }
                },
                {
                    "Exponential and logarithmic.",
                    {
                        {"exp", "Exponential e^x.", "Y = exp(X)", "exp(X) computes the natural exponential e^x for each element."},
                        {"log", "Natural logarithm ln(x).", "Y = log(X)", "log(X) computes the natural logarithm ln(x)."},
                        {"log10", "Common (base 10) logarithm.", "Y = log10(X)", "log10(X) computes the base-10 logarithm."},
                        {"log2", "Base 2 logarithm and dissect floating point.", "Y = log2(X)", "log2(X) computes the base-2 logarithm."},
                        {"sqrt", "Square root.", "Y = sqrt(X)", "sqrt(X) computes the square root of each element."},
                        {"nthroot", "Real nth root of real numbers.", "Y = nthroot(X, N)", "nthroot returns the real nth root of elements of X."},
                        {"nextpow2", "Next higher power of 2.", "P = nextpow2(N)", "nextpow2 returns the smallest integer P such that 2^P >= abs(N)."},
                        {"pow2", "Base 2 power and scale floating point.", "Y = pow2(X)", "pow2(X) computes 2.^X."}
                    }
                },
                {
                    "Complex operations.",
                    {
                        {"abs", "Absolute value and complex magnitude.", "Y = abs(X)", "abs(X) computes the absolute value or complex magnitude |z|."},
                        {"angle", "Phase angle of complex numbers.", "P = angle(Z)", "angle(Z) returns the phase angles in radians in [-pi, pi]."},
                        {"complex", "Construct complex from real and imaginary.", "Z = complex(A, B)", "complex(A, B) creates complex array A + B*i."},
                        {"conj", "Complex conjugate.", "Y = conj(X)", "conj(X) reverses the sign of the imaginary parts."},
                        {"real", "Real part of complex number.", "Y = real(X)", "real(X) returns the real part of complex array X."},
                        {"imag", "Imaginary part of complex number.", "Y = imag(X)", "imag(X) returns the imaginary part of complex array X."},
                        {"isreal", "True for real array.", "TF = isreal(X)", "isreal(X) returns true if X does not contain complex elements."},
                        {"sign", "Signum function.", "Y = sign(X)", "sign(X) returns 1 for x>0, -1 for x<0, 0 for x=0, and x/abs(x) for complex x."},
                        {"unwrap", "Unwrap phase angles.", "Q = unwrap(P)", "unwrap corrects phase angles by adding multiples of +/- 2*pi."}
                    }
                },
                {
                    "Rounding and remainders.",
                    {
                        {"floor", "Round toward minus infinity.", "Y = floor(X)", "floor(X) rounds elements to the nearest integers <= X."},
                        {"ceil", "Round toward plus infinity.", "Y = ceil(X)", "ceil(X) rounds elements to the nearest integers >= X."},
                        {"round", "Round to nearest integer.", "Y = round(X)", "round(X) rounds elements to nearest integers (half away from zero)."},
                        {"fix", "Round toward zero.", "Y = fix(X)", "fix(X) rounds elements to nearest integers toward zero."},
                        {"mod", "Modulus after division.", "M = mod(X, Y)", "mod(X, Y) returns X - Y.*floor(X./Y)."},
                        {"rem", "Remainder after division.", "R = rem(X, Y)", "rem(X, Y) returns X - Y.*fix(X./Y)."}
                    }
                }
            }
        },

        // ── 3. ops: Operators and elementary operations ──────────────────
        {
            "ops",
            "Operators and elementary operations.",
            {
                {
                    "Arithmetic operators.",
                    {
                        {"plus", "Addition (+).", "C = plus(A, B) or A + B", "plus adds corresponding elements of arrays with broadcasting."},
                        {"uplus", "Unary plus (+).", "B = uplus(A) or +A", "uplus returns unchanged copy of numeric array."},
                        {"minus", "Subtraction (-).", "C = minus(A, B) or A - B", "minus subtracts B from A element-by-element."},
                        {"uminus", "Unary minus (-).", "B = uminus(A) or -A", "uminus negates each element of array A."},
                        {"times", "Element-wise multiplication (.*).", "C = times(A, B) or A .* B", "times multiplies arrays element-by-element with broadcasting."},
                        {"rdivide", "Right array division (./).", "C = rdivide(A, B) or A ./ B", "rdivide divides A by B element-by-element."},
                        {"ldivide", "Left array division (.\\\\).", "C = ldivide(A, B) or A .\\\\ B", "ldivide divides B by A element-by-element."},
                        {"power", "Element-wise power (.^).", "C = power(A, B) or A .^ B", "power raises elements of A to powers in B."},
                        {"mtimes", "Matrix multiplication (*).", "C = mtimes(A, B) or A * B", "mtimes computes algebraic matrix product of A and B."},
                        {"mrdivide", "Matrix right division (/): B / A = B * inv(A).", "X = mrdivide(B, A) or B / A", "mrdivide solves X * A = B for X."},
                        {"mldivide", "Matrix left division (\\\\): A \\\\ B = inv(A) * B.", "X = mldivide(A, B) or A \\\\ B", "mldivide solves linear system A * X = B."},
                        {"mpower", "Matrix power (^).", "C = mpower(A, B) or A ^ B", "mpower computes matrix exponential or repeated multiplication."},
                        {"pagemtimes", "Page-wise matrix multiplication.", "C = pagemtimes(A, B)", "pagemtimes evaluates matrix products page-by-page across N-D arrays."},
                        {"transpose", "Array non-conjugate transpose (.').", "B = transpose(A) or A.'", "transpose interchanges row and column indices of array."},
                        {"ctranspose", "Complex conjugate transpose (').", "B = ctranspose(A) or A'", "ctranspose computes Hermitian transpose (conjugate transpose)."}
                    }
                },
                {
                    "Relational operators.",
                    {
                        {"eq", "Equal (==).", "TF = eq(A, B) or A == B", "eq compares elements for equality, returning logical array."},
                        {"ne", "Not equal (~=).", "TF = ne(A, B) or A ~= B", "ne tests if corresponding elements are not equal."},
                        {"lt", "Less than (<).", "TF = lt(A, B) or A < B", "lt tests if A is strictly less than B element-wise."},
                        {"gt", "Greater than (>).", "TF = gt(A, B) or A > B", "gt tests if A is strictly greater than B element-wise."},
                        {"le", "Less than or equal (<=).", "TF = le(A, B) or A <= B", "le tests if A is less than or equal to B."},
                        {"ge", "Greater than or equal (>=).", "TF = ge(A, B) or A >= B", "ge tests if A is greater than or equal to B."}
                    }
                },
                {
                    "Logical and bitwise operators.",
                    {
                        {"and", "Logical AND (&).", "C = and(A, B) or A & B", "and performs element-wise logical AND."},
                        {"or", "Logical OR (|).", "C = or(A, B) or A | B", "or performs element-wise logical OR."},
                        {"not", "Logical NOT (~).", "B = not(A) or ~A", "not negates logical values of elements."},
                        {"xor", "Logical EXCLUSIVE-OR.", "C = xor(A, B)", "xor performs element-wise exclusive OR."},
                        {"any", "True if any element of vector is non-zero.", "TF = any(X, DIM)", "any tests if any elements along DIM are non-zero."},
                        {"all", "True if all elements of vector are non-zero.", "TF = all(X, DIM)", "all tests if all elements along DIM are non-zero."},
                        {"bitand", "Bitwise AND.", "C = bitand(A, B)", "bitand computes bitwise AND of integer inputs."},
                        {"bitor", "Bitwise OR.", "C = bitor(A, B)", "bitor computes bitwise OR of integer inputs."},
                        {"bitxor", "Bitwise XOR.", "C = bitxor(A, B)", "bitxor computes bitwise exclusive OR of integers."},
                        {"bitcmp", "Bitwise complement.", "C = bitcmp(A, N)", "bitcmp returns bitwise complement of unsigned integers."},
                        {"bitshift", "Bitwise shift.", "C = bitshift(A, K)", "bitshift shifts integer bits left (K>0) or right (K<0)."},
                        {"bitget", "Get bit at specified position.", "B = bitget(A, POS)", "bitget extracts bit values at bit position POS."},
                        {"bitset", "Set bit at specified position.", "C = bitset(A, POS, V)", "bitset sets bit at position POS to V (0 or 1)."}
                    }
                }
            }
        },

        // ── 4. matfun: Matrix functions - numerical linear algebra ───────
        {
            "matfun",
            "Matrix functions - numerical linear algebra.",
            {
                {
                    "Matrix analysis.",
                    {
                        {"norm", "Matrix or vector norm.", "N = norm(A, P)", "norm(A) calculates 1-, 2-, Inf-, or Frobenius norm."},
                        {"normest", "Estimate 2-norm of matrix.", "E = normest(A)", "normest estimates matrix 2-norm using power iteration."},
                        {"rank", "Matrix rank.", "K = rank(A, TOL)", "rank returns number of singular values greater than tolerance."},
                        {"det", "Matrix determinant.", "D = det(A)", "det computes algebraic determinant of square matrix."},
                        {"trace", "Sum of diagonal elements.", "T = trace(A)", "trace computes sum of main diagonal elements."},
                        {"null", "Null space of matrix.", "Z = null(A)", "null finds orthonormal basis for null space A*Z = 0."},
                        {"orth", "Orthonormal basis for range of matrix.", "Q = orth(A)", "orth computes orthonormal basis for range space of A."},
                        {"rref", "Reduced row echelon form.", "[R, JB] = rref(A)", "rref produces reduced row echelon form using Gauss-Jordan elimination."},
                        {"subspace", "Angle between two subspaces.", "THETA = subspace(A, B)", "subspace calculates angle in radians between column spaces of A and B."}
                    }
                },
                {
                    "Linear equations.",
                    {
                        {"inv", "Matrix inverse.", "Y = inv(X)", "inv(X) computes exact matrix inverse X^(-1)."},
                        {"pinv", "Moore-Penrose pseudoinverse.", "Y = pinv(X, TOL)", "pinv calculates Moore-Penrose pseudoinverse via SVD."},
                        {"linsolve", "Solve linear system of equations.", "X = linsolve(A, B, OPTS)", "linsolve solves linear system with optional structure flags."},
                        {"cond", "Condition number with respect to inversion.", "C = cond(A, P)", "cond computes matrix 2-norm condition number ratio."},
                        {"rcond", "Reciprocal condition number estimate.", "R = rcond(A)", "rcond returns 1-norm reciprocal condition estimate in (0, 1]."}
                    }
                },
                {
                    "Matrix factorizations.",
                    {
                        {"lu", "LU matrix factorization.", "[L, U, P] = lu(A)", "lu factors square or rectangular matrix into permutation, unit lower and upper triangular."},
                        {"decomposition", "Reusable matrix decomposition for solving linear systems.", "D = decomposition(A, TYPE)", "decomposition caches matrix factorizations (lu, chol, ldl, qr, cod, triangular, diagonal, banded, hessenberg, permutedTriangular) for fast repeated solves via D\\B and B/D."},
                        {"qr", "QR matrix factorization.", "[Q, R, P] = qr(A)", "qr factors matrix into orthogonal Q and upper triangular R."},
                        {"chol", "Cholesky factorization of positive definite matrix.", "R = chol(A)", "chol factors Hermitian positive-definite matrix into R'*R."},
                        {"cholupdate", "Rank 1 update to Cholesky factorization.", "R1 = cholupdate(R, X, OP)", "cholupdate updates Cholesky factor R after rank-1 modification."},
                        {"svd", "Singular value decomposition.", "[U, S, V] = svd(A)", "svd computes singular values and unitary matrices A = U*S*V'."},
                        {"gsvd", "Generalized singular value decomposition.", "[U, V, X, C, S] = gsvd(A, B)", "gsvd computes simultaneous SVD of matrices A and B."},
                        {"eig", "Eigenvalues and eigenvectors.", "[V, D] = eig(A)", "eig calculates eigenvalues and right eigenvectors of square matrix."},
                        {"schur", "Schur decomposition.", "[U, T] = schur(A)", "schur factors matrix into unitary U and quasi-upper-triangular T."},
                        {"ordschur", "Reorder eigenvalues in Schur factorization.", "[US, TS] = ordschur(U, T, SELECT)", "ordschur reorders diagonal blocks of Schur form."},
                        {"hess", "Hessenberg form of matrix.", "[P, H] = hess(A)", "hess computes unitary similarity reduction to upper Hessenberg form."},
                        {"qz", "QZ factorization for generalized eigenvalues.", "[AA, BB, Q, Z, V, W] = qz(A, B)", "qz computes generalized Schur decomposition."},
                        {"ordqz", "Reorder eigenvalues in QZ factorization.", "[AAS, BBS, QS, ZS] = ordqz(AA, BB, Q, Z, SELECT)", "ordqz reorders generalized eigenvalues in QZ form."},
                        {"rsf2csf", "Real to complex Schur form.", "[U, T] = rsf2csf(UR, TR)", "rsf2csf converts real Schur form to complex triangular Schur form."}
                    }
                },
                {
                    "Matrix functions.",
                    {
                        {"expm", "Matrix exponential e^A.", "E = expm(A)", "expm computes matrix exponential via Pade approximation with scaling."},
                        {"logm", "Matrix logarithm ln(A).", "L = logm(A)", "logm computes principal matrix logarithm."},
                        {"sqrtm", "Matrix square root A^(1/2).", "S = sqrtm(A)", "sqrtm computes principal matrix square root."},
                        {"funm", "Evaluate general matrix function.", "F = funm(A, @fun)", "funm evaluates analytic scalar function on square matrix via Parlett recurrence."},
                        {"kron", "Kronecker tensor product.", "K = kron(A, B)", "kron computes Kronecker matrix tensor product."},
                        {"sylvester", "Solve Sylvester matrix equation A*X + X*B = C.", "X = sylvester(A, B, C)", "sylvester solves Sylvester matrix equation using Bartels-Stewart algorithm."}
                    }
                }
            }
        },

        // ── 5. datafun: Data analysis and Fourier transforms ─────────────
        {
            "datafun",
            "Data analysis, summary statistics and Fourier transforms.",
            {
                {
                    "Basic summary statistics.",
                    {
                        {"max", "Largest elements in array.", "M = max(A, [], DIM)", "max returns maximum element values along dimension DIM."},
                        {"min", "Smallest elements in array.", "M = min(A, [], DIM)", "min returns minimum element values along dimension DIM."},
                        {"mean", "Average or mean value of array.", "M = mean(A, DIM)", "mean computes arithmetic mean along specified dimension."},
                        {"median", "Median value of array.", "M = median(A, DIM)", "median computes sample median value along dimension."},
                        {"std", "Standard deviation.", "S = std(A, W, DIM)", "std computes sample standard deviation (W=0 for N-1 normalization)."},
                        {"var", "Variance.", "V = var(A, W, DIM)", "var computes sample variance along specified dimension."},
                        {"sum", "Sum of array elements.", "S = sum(A, DIM)", "sum computes sum of elements along dimension DIM."},
                        {"prod", "Product of array elements.", "P = prod(A, DIM)", "prod computes product of elements along dimension DIM."},
                        {"cumsum", "Cumulative sum of elements.", "S = cumsum(A, DIM)", "cumsum computes running cumulative sum along dimension."},
                        {"cumprod", "Cumulative product of elements.", "P = cumprod(A, DIM)", "cumprod computes running cumulative product along dimension."},
                        {"cummax", "Cumulative maximum.", "M = cummax(A, DIM)", "cummax computes running maximum along dimension."},
                        {"cummin", "Cumulative minimum.", "M = cummin(A, DIM)", "cummin computes running minimum along dimension."},
                        {"diff", "Differences and approximate derivatives.", "Y = diff(X, N, DIM)", "diff computes Nth forward difference adjacent elements."},
                        {"gradient", "Numerical gradient.", "[FX, FY] = gradient(F)", "gradient computes central differences numerical gradient."},
                        {"trapz", "Trapezoidal numerical integration.", "Z = trapz(X, Y)", "trapz computes trapezoidal integration over discrete points."},
                        {"cumtrapz", "Cumulative trapezoidal integration.", "Z = cumtrapz(X, Y)", "cumtrapz computes cumulative trapezoidal integral."},
                        {"corrcoef", "Correlation coefficients matrix.", "R = corrcoef(X, Y)", "corrcoef computes Pearson linear correlation coefficient matrix."},
                        {"cov", "Covariance matrix.", "C = cov(X, Y)", "cov computes sample covariance matrix."},
                        {"sort", "Sort array elements in ascending or descending order.", "B = sort(A, DIM, MODE)", "sort sorts elements along dimension DIM in 'ascend' or 'descend' order."},
                        {"sortrows", "Sort matrix rows based on keys.", "B = sortrows(A, COL)", "sortrows sorts rows of matrix according to specified columns."},
                        {"issorted", "Determine if array is sorted.", "TF = issorted(A, DIM)", "issorted returns true if elements are in sorted order."},
                        {"accumarray", "Construct array by accumulation.", "A = accumarray(SUBS, VALS, SZ, FUN)", "accumarray groups values by subscript indices and reduces via FUN."}
                    }
                },
                {
                    "Fourier transforms.",
                    {
                        {"fft", "1-D Fast Fourier Transform.", "Y = fft(X, N, DIM)", "fft computes discrete Fourier transform using Cooley-Tukey FFT algorithm."},
                        {"ifft", "1-D Inverse Fast Fourier Transform.", "Y = ifft(X, N, DIM)", "ifft computes inverse discrete Fourier transform."},
                        {"fft2", "2-D Fast Fourier Transform.", "Y = fft2(X, M, N)", "fft2 computes 2-D discrete Fourier transform."},
                        {"ifft2", "2-D Inverse Fast Fourier Transform.", "Y = ifft2(X, M, N)", "ifft2 computes 2-D inverse discrete Fourier transform."},
                        {"fftn", "N-D Fast Fourier Transform.", "Y = fftn(X, SZ)", "fftn computes N-D discrete Fourier transform."},
                        {"ifftn", "N-D Inverse Fast Fourier Transform.", "Y = ifftn(X, SZ)", "ifftn computes N-D inverse discrete Fourier transform."},
                        {"fftshift", "Shift zero-frequency component to center of spectrum.", "Y = fftshift(X, DIM)", "fftshift swaps left and right halves of transform."},
                        {"ifftshift", "Inverse zero-frequency component shift.", "Y = ifftshift(X, DIM)", "ifftshift undoes the effect of fftshift."}
                    }
                }
            }
        },

        // ── 6. specfun: Special mathematical functions ───────────────────
        {
            "specfun",
            "Special mathematical functions.",
            {
                {
                    "Bessel and Airy functions.",
                    {
                        {"besselj", "Bessel function of the first kind J_nu(z).", "J = besselj(NU, Z)", "besselj computes Bessel functions of the first kind."},
                        {"bessely", "Bessel function of the second kind Y_nu(z).", "Y = bessely(NU, Z)", "bessely computes Bessel functions of the second kind (Neumann)."},
                        {"besseli", "Modified Bessel function of first kind I_nu(z).", "I = besseli(NU, Z)", "besseli computes modified Bessel functions of first kind."},
                        {"besselk", "Modified Bessel function of second kind K_nu(z).", "K = besselk(NU, Z)", "besselk computes modified Bessel functions of second kind."},
                        {"besselh", "Bessel functions of the third kind (Hankel).", "H = besselh(M, NU, Z)", "besselh computes Hankel functions H1 and H2."},
                        {"airy", "Airy functions Ai(x) and Bi(x).", "W = airy(K, Z)", "airy computes Airy functions and their derivatives."}
                    }
                },
                {
                    "Gamma, Beta and Error functions.",
                    {
                        {"gamma", "Gamma function Gamma(z).", "Y = gamma(X)", "gamma(X) evaluates the complete Gamma function."},
                        {"gammainc", "Incomplete gamma function.", "Y = gammainc(X, A, TAIL)", "gammainc evaluates regularized lower or upper incomplete gamma function."},
                        {"gammaln", "Logarithm of gamma function ln(Gamma(x)).", "Y = gammaln(X)", "gammaln computes logarithm of Gamma function avoiding overflow."},
                        {"psi", "Digamma and polygamma functions.", "Y = psi(K, X)", "psi computes derivatives of the logarithm of the gamma function."},
                        {"beta", "Beta function B(z, w).", "Y = beta(Z, W)", "beta evaluates Beta function B(z, w) = Gamma(z)*Gamma(w)/Gamma(z+w)."},
                        {"betainc", "Incomplete beta function.", "Y = betainc(X, A, B, TAIL)", "betainc evaluates regularized incomplete beta function."},
                        {"betaln", "Logarithm of beta function ln(B(z,w)).", "Y = betaln(Z, W)", "betaln computes logarithm of Beta function."},
                        {"erf", "Error function.", "Y = erf(X)", "erf(X) computes the Gauss error function 2/sqrt(pi) * int(0..x, exp(-t^2) dt)."},
                        {"erfc", "Complementary error function 1 - erf(x).", "Y = erfc(X)", "erfc(X) evaluates 1 - erf(X) with high precision for large X."},
                        {"erfinv", "Inverse error function.", "Y = erfinv(X)", "erfinv computes the inverse error function such that erf(erfinv(x)) = x."},
                        {"erfcinv", "Inverse complementary error function.", "Y = erfcinv(X)", "erfcinv computes inverse complementary error function."},
                        {"ellipke", "Complete elliptic integrals of first and second kind.", "[K, E] = ellipke(M)", "ellipke calculates complete elliptic integrals K(m) and E(m)."},
                        {"ellipj", "Jacobi elliptic functions sn, cn, dn.", "[SN, CN, DN] = ellipj(U, M)", "ellipj computes Jacobian elliptic functions."}
                    }
                },
                {
                    "Number theory.",
                    {
                        {"gcd", "Greatest common divisor.", "[G, C, D] = gcd(A, B)", "gcd computes greatest common divisor of integer values."},
                        {"lcm", "Least common multiple.", "L = lcm(A, B)", "lcm computes least common multiple of integers."},
                        {"factor", "Prime factor decomposition.", "F = factor(N)", "factor returns prime factors of positive integer N."},
                        {"isprime", "True for prime numbers.", "TF = isprime(X)", "isprime returns true for prime integers."},
                        {"primes", "Generate list of prime numbers <= N.", "P = primes(N)", "primes returns row vector of all primes less than or equal to N."},
                        {"nchoosek", "Binomial coefficient (n choose k) and combinations.", "C = nchoosek(N, K)", "nchoosek computes n! / (k! * (n-k)!)."},
                        {"factorial", "Factorial function n!.", "F = factorial(N)", "factorial computes product of integers 1 to N."}
                    }
                }
            }
        },

        // ── 7. polyfun: Polynomials and interpolation ────────────────────
        {
            "polyfun",
            "Polynomials, interpolation and numerical integration.",
            {
                {
                    "Polynomials.",
                    {
                        {"poly", "Polynomial with specified roots or characteristic polynomial.", "P = poly(R)", "poly returns polynomial coefficients given roots or matrix."},
                        {"roots", "Polynomial roots.", "R = roots(P)", "roots calculates complex roots of polynomial P via companion matrix eigenvalues."},
                        {"polyval", "Evaluate polynomial.", "Y = polyval(P, X)", "polyval evaluates polynomial P at points X using Horner's method."},
                        {"polyvalm", "Evaluate polynomial with matrix argument.", "Y = polyvalm(P, A)", "polyvalm evaluates matrix polynomial P(A)."},
                        {"polyfit", "Polynomial curve fitting (least squares).", "[P, S, MU] = polyfit(X, Y, N)", "polyfit finds least-squares polynomial fit of degree N."},
                        {"polyder", "Differentiate polynomial or polynomial product.", "K = polyder(P)", "polyder calculates derivative of polynomial P."},
                        {"polyint", "Integrate polynomial analytically.", "K = polyint(P, C)", "polyint returns analytical integral of polynomial with constant C."},
                        {"conv", "Convolution and polynomial multiplication.", "C = conv(A, B, SHAPE)", "conv multiplies polynomials or computes 1-D convolution."},
                        {"deconv", "Deconvolution and polynomial division.", "[Q, R] = deconv(B, A)", "deconv computes quotient and remainder polynomials B = A*Q + R."},
                        {"residue", "Partial fraction expansion (residues and poles).", "[R, P, K] = residue(B, A)", "residue converts rational transfer function to residue partial fractions."}
                    }
                },
                {
                    "Interpolation.",
                    {
                        {"interp1", "1-D data interpolation.", "YI = interp1(X, Y, XI, METHOD)", "interp1 interpolates 1-D data via 'linear', 'spline', 'pchip', 'nearest'."},
                        {"interp2", "2-D grid data interpolation.", "ZI = interp2(X, Y, Z, XI, YI, METHOD)", "interp2 interpolates 2-D gridded surface data."},
                        {"interp3", "3-D volume data interpolation.", "VI = interp3(X, Y, Z, V, XI, YI, ZI)", "interp3 performs tri-linear or cubic 3-D volume interpolation."},
                        {"interpn", "N-D gridded interpolation.", "VI = interpn(X1, X2, ..., V, Y1, Y2, ...)", "interpn performs multidimensional interpolation on regular grids."},
                        {"griddata", "Interpolate scattered data in 2-D.", "ZI = griddata(X, Y, Z, XI, YI, METHOD)", "griddata fits surface to scattered data points via Delaunay triangulation."},
                        {"spline", "Cubic spline data interpolation.", "YY = spline(X, Y, XX)", "spline evaluates cubic spline with not-a-knot end conditions."},
                        {"pchip", "Piecewise Cubic Hermite Interpolating Polynomial.", "YY = pchip(X, Y, XX)", "pchip constructs shape-preserving monotonic cubic interpolant."}
                    }
                }
            }
        },

        // ── 8. strfun: Character and string manipulation ─────────────────
        {
            "strfun",
            "Character and string manipulation.",
            {
                {
                    "String comparison and search.",
                    {
                        {"strcmp", "Compare strings.", "TF = strcmp(S1, S2)", "strcmp returns true if strings are identical."},
                        {"strncmp", "Compare first N characters of strings.", "TF = strncmp(S1, S2, N)", "strncmp compares initial N characters."},
                        {"strcmpi", "Compare strings ignoring case.", "TF = strcmpi(S1, S2)", "strcmpi performs case-insensitive comparison."},
                        {"strncmpi", "Compare first N characters ignoring case.", "TF = strncmpi(S1, S2, N)", "strncmpi compares first N characters case-insensitively."},
                        {"strfind", "Find one string within another.", "K = strfind(STR, PAT)", "strfind returns starting indices of pattern in string."},
                        {"strrep", "Find and replace substring.", "S = strrep(STR, OLD, NEW)", "strrep replaces occurrences of OLD with NEW."},
                        {"contains", "Determine if pattern is in string.", "TF = contains(STR, PAT)", "contains returns true if pattern is found."},
                        {"startsWith", "Determine if string starts with pattern.", "TF = startsWith(STR, PAT)", "startsWith returns true if string starts with pattern."},
                        {"endsWith", "Determine if string ends with pattern.", "TF = endsWith(STR, PAT)", "endsWith returns true if string ends with pattern."}
                    }
                },
                {
                    "String formatting and conversion.",
                    {
                        {"sprintf", "Format data into string.", "STR = sprintf(FORMAT, A, ...)", "sprintf formats data using C printf-style format specifiers."},
                        {"sscanf", "Read formatted data from string.", "[A, COUNT] = sscanf(STR, FORMAT)", "sscanf reads formatted data from string."},
                        {"strsplit", "Split string at delimiter.", "C = strsplit(STR, DELIM)", "strsplit splits string into cell array of substrings."},
                        {"strjoin", "Join strings with delimiter.", "S = strjoin(C, DELIM)", "strjoin joins elements of cellstr array into single string."},
                        {"strtrim", "Remove leading and trailing whitespace.", "S = strtrim(STR)", "strtrim trims whitespace from start and end."},
                        {"lower", "Convert string to lowercase.", "S = lower(STR)", "lower converts all characters to lowercase."},
                        {"upper", "Convert string to uppercase.", "S = upper(STR)", "upper converts all characters to uppercase."},
                        {"num2str", "Convert numbers to string.", "S = num2str(A, PREC)", "num2str converts numeric array to string representation."},
                        {"str2num", "Convert string to numeric matrix.", "X = str2num(STR)", "str2num parses string into numeric matrix."},
                        {"str2double", "Convert string to double precision value.", "X = str2double(STR)", "str2double converts text string to double."},
                        {"regexprep", "Replace string using regular expression.", "S = regexprep(STR, EXPR, REP)", "regexprep replaces regex matches."},
                        {"regexp", "Match regular expression.", "[START, END] = regexp(STR, EXPR)", "regexp finds matches of regular expression."},
                        {"regexpi", "Match regular expression ignoring case.", "[START, END] = regexpi(STR, EXPR)", "regexpi performs case-insensitive regex match."}
                    }
                }
            }
        },

        // ── 9. datatypes: Data types and structures ──────────────────────
        {
            "datatypes",
            "Data types, structures, cells and object introspection.",
            {
                {
                    "Structures and cells.",
                    {
                        {"struct", "Create structure array.", "S = struct('field1', val1, ...)", "struct creates scalar or struct arrays."},
                        {"cell", "Create cell array.", "C = cell(M, N)", "cell(M, N) creates an M-by-N cell array of empty matrices."},
                        {"isstruct", "True for structures.", "TF = isstruct(S)", "isstruct(S) returns true if S is a struct."},
                        {"iscell", "True for cell array.", "TF = iscell(C)", "iscell(C) returns true if C is a cell array."},
                        {"iscellstr", "True for cell array of strings.", "TF = iscellstr(C)", "iscellstr(C) returns true if C contains only strings."},
                        {"fieldnames", "Field names of structure or class.", "NAMES = fieldnames(S)", "fieldnames returns a cellstr of field names."},
                        {"isfield", "Determine if structure has field.", "TF = isfield(S, 'name')", "isfield returns true if field exists."},
                        {"getfield", "Get structure field contents.", "V = getfield(S, 'name')", "getfield retrieves field value."},
                        {"setfield", "Set structure field contents.", "S = setfield(S, 'name', V)", "setfield assigns value to structure field."},
                        {"rmfield", "Remove fields from structure.", "S = rmfield(S, 'name')", "rmfield deletes specified field from structure."},
                        {"orderfields", "Order fields of structure array.", "S2 = orderfields(S1)", "orderfields sorts fields alphabetically or according to template."},
                        {"cellfun", "Apply function to each cell in array.", "[A, B] = cellfun(@fun, C)", "cellfun evaluates function over all elements of cell array."},
                        {"arrayfun", "Apply function to each element of array.", "B = arrayfun(@fun, A)", "arrayfun evaluates function over array elements."},
                        {"structfun", "Apply function to each field in structure.", "B = structfun(@fun, S)", "structfun applies function to each field of structure."}
                    }
                },
                {
                    "Object model and class introspection.",
                    {
                        {"class", "Class name of object.", "CN = class(OBJ)", "class(OBJ) returns class name string."},
                        {"isa", "Determine if input is of specified class.", "TF = isa(OBJ, 'classname')", "isa tests if object belongs to class or superclass."},
                        {"isnumeric", "True for numeric array.", "TF = isnumeric(A)", "isnumeric returns true if input contains numeric elements."},
                        {"ischar", "True for character array.", "TF = ischar(A)", "ischar returns true for 1-D/2-D character matrices."},
                        {"isstring", "True for string array.", "TF = isstring(A)", "isstring returns true for string arrays."},
                        {"islogical", "True for logical array.", "TF = islogical(A)", "islogical returns true for boolean arrays."},
                        {"cast", "Cast variable to different data type.", "B = cast(A, 'newclass')", "cast converts variable to specified numeric or logical class."},
                        {"isobject", "True for OOP objects.", "TF = isobject(OBJ)", "isobject returns true for instances of classdef classes."},
                        {"isprop", "True if object declares property.", "TF = isprop(OBJ, 'propname')", "isprop tests if class has specified property."},
                        {"ismethod", "True if object declares method.", "TF = ismethod(OBJ, 'methodname')", "ismethod tests if class declares specified method."},
                        {"methods", "List class methods.", "M = methods('classname')", "methods returns cellstr of all accessible methods."},
                        {"properties", "List class property names.", "P = properties('classname')", "properties returns cellstr of public property names."},
                        {"containers.Map", "Key-value associative map container.", "M = containers.Map(keys, values)", "containers.Map creates key-value map collection."}
                    }
                }
            }
        },

        // ── 10. timefun: Time and dates ──────────────────────────────────
        {
            "timefun",
            "Time, dates and profiling.",
            {
                {
                    "Timing and clocks.",
                    {
                        {"tic", "Start stopwatch timer.", "tic or T = tic", "tic records current time for stopwatch measurement."},
                        {"toc", "Read stopwatch timer.", "T = toc or toc", "toc prints elapsed time since matching tic."},
                        {"clock", "Current date and time as vector.", "C = clock", "clock returns [year month day hour minute second]."},
                        {"date", "Current date string.", "D = date", "date returns formatted current date string."},
                        {"now", "Current date and time as serial date number.", "N = now", "now returns current serial date number."},
                        {"datestr", "Convert date vector or number to string.", "S = datestr(D, FORMAT)", "datestr formats date number or vector."},
                        {"datenum", "Convert date string or vector to serial date.", "N = datenum(S)", "datenum returns serial date number."},
                        {"pause", "Halt execution temporarily.", "pause(N)", "pause(N) halts execution for N seconds."},
                        {"cputime", "Total CPU time used by process.", "T = cputime", "cputime returns process elapsed CPU seconds."},
                        {"timeit", "Measure time required to run function.", "T = timeit(@fun)", "timeit measures benchmark execution time of function."}
                    }
                }
            }
        },

        // ── 11. lang: Language syntax, diagnostics and session ───────────
        {
            "lang",
            "Language syntax, diagnostics and session.",
            {
                {
                    "Language syntax and keywords.",
                    {
                        {"iskeyword", "True for keywords.", "TF = iskeyword('name')", "iskeyword returns true if name is a reserved keyword."},
                        {"isvarname", "True for valid variable names.", "TF = isvarname('name')", "isvarname tests if string conforms to identifier rules."},
                        {"getenv", "Get environment variable value.", "VAL = getenv('NAME')", "getenv reads operating system environment variable."},
                        {"setenv", "Set environment variable.", "setenv('NAME', 'VAL')", "setenv assigns value to environment variable in current process."}
                    }
                },
                {
                    "Error handling and diagnostics.",
                    {
                        {"error", "Throw exception and terminate function.", "error('msg')", "error aborts execution and reports message string."},
                        {"warning", "Display warning message.", "warning('msg')", "warning outputs diagnostic warning without halting execution."},
                        {"lastwarn", "Last warning message and identifier.", "[MSG, ID] = lastwarn", "lastwarn retrieves or resets the most recent warning."},
                        {"assert", "Generate error if condition is false.", "assert(COND, 'msg')", "assert throws error if logical condition evaluates to false."}
                    }
                },
                {
                    "Workspace and session management.",
                    {
                        {"clear", "Clear variables, functions, and session items from memory.", "clear or clear VAR1 VAR2", "clear removes specified items or all variables from workspace."},
                        {"clc", "Clear command window.", "clc", "clc clears the interactive terminal output."},
                        {"who", "List current variables in workspace.", "who", "who displays variable names in workspace."},
                        {"whos", "List current variables with size, bytes, and class.", "whos", "whos displays detailed table of workspace variables."},
                        {"which", "Locate functions and files.", "which NAME", "which displays origin (built-in, function, .m file) of NAME."},
                        {"exist", "Check existence of variable, script, function, or class.", "E = exist('name')", "exist returns 1 (var), 2 (file), 5 (builtin), 8 (class)."},
                        {"what", "List scripts and toolboxes in folder.", "what or what TOPIC", "what returns list of functions, classes, and packages."},
                        {"inmem", "List functions, classes, and MEX files loaded in memory.", "[M, MEX, C] = inmem", "inmem returns list of loaded functions and classes in session."},
                        {"help", "Display help for functions, categories, or toolboxes.", "help or help TOPIC", "help displays formatted reference documentation."},
                        {"path", "View or change search path.", "P = path", "path displays or modifies search path list."},
                        {"addpath", "Add directories to search path.", "addpath(DIR1, DIR2)", "addpath adds directories to start of search path."},
                        {"rmpath", "Remove directories from search path.", "rmpath(DIR1, DIR2)", "rmpath removes directories from search path."},
                        {"cd", "Change working directory.", "cd NEWDIR", "cd changes current working directory."},
                        {"pwd", "Current working directory.", "DIR = pwd", "pwd returns current working directory path."},
                        {"dir", "List folder contents.", "LIST = dir(PATH)", "dir returns struct array of files in folder."}
                    }
                }
            }
        },

        // ── 12. iofun: File input and output ─────────────────────────────
        {
            "iofun",
            "File input and output, workspace persistence.",
            {
                {
                    "File open, read, write and close.",
                    {
                        {"fopen", "Open file.", "FID = fopen(FILENAME, PERMISSION)", "fopen opens file for reading or writing with specified mode."},
                        {"fclose", "Close file.", "STATUS = fclose(FID)", "fclose closes open file identifier FID (or all open files)."},
                        {"fread", "Read binary data from file.", "[A, COUNT] = fread(FID, SIZE, PRECISION)", "fread reads binary data elements from file FID."},
                        {"fwrite", "Write binary data to file.", "COUNT = fwrite(FID, A, PRECISION)", "fwrite writes binary data from A to file FID."},
                        {"fprintf", "Write formatted data to file or screen.", "fprintf(FID, FORMAT, A, ...)", "fprintf prints formatted output to file FID or stdout."},
                        {"fscanf", "Read formatted data from file.", "[A, COUNT] = fscanf(FID, FORMAT, SIZE)", "fscanf reads formatted data matching format string."},
                        {"fgetl", "Read line from file, removing newline.", "TLINE = fgetl(FID)", "fgetl reads next line from file without newline character."},
                        {"fgets", "Read line from file, keeping newline.", "TLINE = fgets(FID)", "fgets reads next line from file preserving newline."},
                        {"fseek", "Set file position indicator.", "STATUS = fseek(FID, OFFSET, ORIGIN)", "fseek positions file pointer relative to origin."},
                        {"ftell", "Position in file.", "POS = ftell(FID)", "ftell returns the current byte position in file FID."},
                        {"feof", "Test for end-of-file.", "TF = feof(FID)", "feof returns true if file position is at EOF."},
                        {"frewind", "Rewind file pointer to beginning.", "frewind(FID)", "frewind moves file indicator back to start of file."},
                        {"fileread", "Read entire file contents into string.", "STR = fileread(FILENAME)", "fileread loads whole file into text string."},
                        {"tempname", "Unique temporary filename.", "NAME = tempname", "tempname returns unique path for temporary file."},
                        {"tempdir", "Path of temporary directory.", "DIR = tempdir", "tempdir returns system temporary directory path."}
                    }
                },
                {
                    "Workspace persistence.",
                    {
                        {"save", "Save workspace variables to file.", "save(FILENAME, VAR1, VAR2)", "save stores workspace variables in binary .MAT or ASCII formats."},
                        {"load", "Load variables from file into workspace.", "load(FILENAME, VAR1, ...)", "load reads variables from .MAT file into current workspace."}
                    }
                }
            }
        }
    };

    categories_.clear();
    categories_.reserve(rawCategories.size());
    for (const auto &rc : rawCategories) {
        HelpCategory hc;
        hc.name = keel::String::from(rc.name);
        hc.title = keel::String::from(rc.title);
        hc.sections.reserve(rc.sections.size());
        for (const auto &rs : rc.sections) {
            HelpSection hs;
            hs.title = keel::String::from(rs.title);
            hs.entries.reserve(rs.entries.size());
            for (const auto &re : rs.entries) {
                HelpEntry he;
                he.name = keel::String::from(re.name);
                he.summary = keel::String::from(re.summary);
                he.signature = keel::String::from(re.signature);
                he.doc = keel::String::from(re.doc);
                hs.entries.push_back(keel::move(he));
            }
            hc.sections.push_back(keel::move(hs));
        }
        categories_.push_back(keel::move(hc));
    }

    categoryIndex_.clear();
    functionIndex_.clear();

    for (keel::usize i = 0; i < categories_.size(); ++i) {
        const auto &cat = categories_[i];
        categoryIndex_.put(toLowerStr(cat.name), i);

        for (const auto &sec : cat.sections) {
            for (const auto &entry : sec.entries) {
                functionIndex_.put(toLowerStr(entry.name), entry.clone());
            }
        }
    }
}

} // namespace numkit::bundle
