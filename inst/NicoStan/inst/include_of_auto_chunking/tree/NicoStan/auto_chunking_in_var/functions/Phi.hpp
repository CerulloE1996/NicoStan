#pragma once
//// Phi of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/Phi.hpp (value Phi(x); its
//// reverse a.adj() += vi.adj() * INV_SQRT_TWO_PI * exp(-0.5 * x * x), so the partial is
//// INV_SQRT_TWO_PI * exp(-0.5 * x * x)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct Phi_run_by_chunks {

      static inline double value(const double x) { return stan::math::Phi(x); }
      //// (cut EW3: stock rev/fun/Phi.hpp's own line, a.adj() += vi.adj() * INV_SQRT_TWO_PI * std::exp(-0.5 * a.val() *
      ////  a.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)v;
            return adj * stan::math::INV_SQRT_TWO_PI * std::exp(-0.5 * x * x);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return stan::math::INV_SQRT_TWO_PI * std::exp(-0.5 * x * x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
