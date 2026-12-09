// src/engine/standard_library.cpp
//
// StandardLibrary::install — wires language runtime, domain toolboxes, pkg,
// help, and SIMD fusion rules into an Engine.

#include <keel/memory.h>
#include <keel/smart_ptr.h>
#include <keel/linalg/blas3.h>
#include <numkit/core/standard_library.hpp>
#include <numkit/core/engine.hpp>
#include <numkit/core/help.hpp>
#include <numkit/math.hpp>
#include <numkit/linalg.hpp>
#include <numkit/dsp.hpp>
#include <numkit/ode.hpp>
#include <numkit/optim.hpp>
#include <numkit/io.hpp>
#include <numkit/hdf5.hpp>
#include "vm/fused_rules_shared.hpp"

namespace numkit {

namespace lang {
void install(Engine &engine);
} // namespace lang

namespace pkg {
void install(Engine &engine);
} // namespace pkg

// Defined in vm/fused_rules_stage3.cpp — registers element-wise fusion rules
// on the engine's FusionRule registry.
void registerFusionRules(Engine &engine);

namespace {

using namespace fusion_detail;

// Match `sum((A * B) .* C [, dim])` or `sum(C .* (A * B) [, dim])` (eliminates temporary M*N GEMM).
keel::Optional<keel::Array<const ASTNode *>> matchMatmulMulSumDim(const ASTNode *node)
{
    const ASTNode *sumCallee = calleeName(node);
    if (!sumCallee || sumCallee->strValue != "sum") return keel::kNullOpt;
    if (node->children.size() != 2 && node->children.size() != 3)
        return keel::kNullOpt;
    const ASTNode *prod = asBinOp(node->children[1].get(), ".*");
    if (!prod) return keel::kNullOpt;
    const ASTNode *lhs = prod->children[0].get();
    const ASTNode *rhs = prod->children[1].get();
    const ASTNode *mm  = asBinOp(lhs, "*");
    const ASTNode *cN  = rhs;
    if (!mm) {
        mm = asBinOp(rhs, "*");
        cN = lhs;
    }
    if (!mm) return keel::kNullOpt;
    const ASTNode *aN = mm->children[0].get();
    const ASTNode *bN = mm->children[1].get();
    if (!isPureScalarOrFusableSubexpr(aN) || !isPureScalarOrFusableSubexpr(bN) ||
        !isPureScalarOrFusableSubexpr(cN))
        return keel::kNullOpt;
    if (node->children.size() == 3) {
        const ASTNode *dimNode = node->children[2].get();
        if (!isPureLeaf(dimNode)) return keel::kNullOpt;
        return keel::Array<const ASTNode *>{aN, bN, cN, dimNode};
    }
    return keel::Array<const ASTNode *>{aN, bN, cN};
}

bool execMatmulMulSumDim(const Value *ops, keel::usize n, Value &out, keel::Allocator *mr)
{
    if (n != 3 && n != 4) return false;
    const Value &A = ops[0], &B = ops[1], &C = ops[2];
    if (A.isEmpty() || B.isEmpty() || C.isEmpty()) return false;
    if (A.isScalar() || B.isScalar() || C.isScalar()) return false;
    if (A.dims().is3D() || B.dims().is3D() || C.dims().is3D()) return false;
    if (A.dims().ndim() != 2 || B.dims().ndim() != 2 || C.dims().ndim() != 2) return false;

    const keel::usize M  = A.dims().rows();
    const keel::usize K1 = A.dims().cols();
    if (B.dims().rows() != K1) return false;
    const keel::usize N  = B.dims().cols();
    if (C.dims().rows() != M || C.dims().cols() != N) return false;
    if (M * N < kFusionMinElems) return false;

    keel::i32 dim = 1;
    if (n == 4) {
        if (!isRealDoubleScalar(ops[3])) return false;
        const keel::f64 dv = ops[3].toScalar();
        if (dv == 1.0) dim = 1;
        else if (dv == 2.0) dim = 2;
        else return false;
    } else {
        dim = (M > 1u) ? 1 : ((N > 1u) ? 2 : 1);
    }

    auto runSameType = [&]<class T>(T) -> bool {
        constexpr ValueType vt = detail::value_type_for<T>::type;
        if (A.type() != vt || B.type() != vt || C.type() != vt) return false;
        if constexpr (keel::IsSame<T, keel::f64>) {
            if ((dim == 2 && M == 1u) || (dim == 1 && N == 1u)) {
                keel::f64 s = 0.0;
                keel::linalg::blas::matmul_mul_sum_dim<keel::f64>(
                    A.doubleData(), B.doubleData(), C.doubleData(), &s, M, K1, N, dim);
                out = Value::scalar(s, mr);
                return true;
            }
        }
        const keel::usize outR = (dim == 2) ? M : 1u;
        const keel::usize outC = (dim == 2) ? 1u : N;
        out = Value::matrixUninit(outR, outC, vt, mr);
        keel::linalg::blas::matmul_mul_sum_dim<T>(
            A.data<T>(), B.data<T>(), C.data<T>(), out.dataMut<T>(), M, K1, N, dim);
        return true;
    };

    return runSameType(keel::f64{})
        || runSameType(keel::f32{})
        || runSameType(keel::c64{})
        || runSameType(keel::c32{});
}

void registerMatmulMulSumDimRule(Engine &engine)
{
    FusionRule r;
    r.name = "matmul_mul_sum_dim";
    r.match = matchMatmulMulSumDim;
    r.execute = execMatmulMulSumDim;
    addNarrowing(engine, keel::move(r));
}

} // namespace

void StandardLibrary::install(Engine &engine)
{
    // 1. Language runtime
    lang::install(engine);

    // 2. Domain math, linear algebra, DSP, ODE, optimization, and I/O modules
    numkit::math::install(engine);
    numkit::linalg::install(engine);
    numkit::dsp::install(engine);
    numkit::ode::install(engine);
    numkit::optim::install(engine);
    numkit::io::install(engine);
    numkit::hdf5::install(engine);

    // 3. Package manager CLI builtin
    pkg::install(engine);

    // 3b. Linked higher-layer standard extensions (e.g., numkit_graphics)
    Engine::runStandardLibraryHooks(engine);

    // 4. Help & Discovery system
    bundle::HelpLibrary::install(engine);

    // 5. SIMD fusion rules — registered after builtins & linalg exist
    registerFusionRules(engine);
    registerMatmulMulSumDimRule(engine);
}

keel::UniquePtr<Engine> makeStandardEngine(keel::Allocator *mr)
{
    auto engine = keel::make_unique<Engine>(mr);
    StandardLibrary::install(*engine);
    return engine;
}

} // namespace numkit
