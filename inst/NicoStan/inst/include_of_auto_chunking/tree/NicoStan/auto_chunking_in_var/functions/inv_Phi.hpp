#pragma once
//// inv_Phi of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/inv_Phi.hpp (value
//// inv_Phi(p); its reverse p.adj() += vi.adj() * SQRT_TWO_PI / exp(-0.5 * vi.val() * vi.val()), so the partial is
//// SQRT_TWO_PI / exp(-0.5 * value * value)), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct inv_Phi_run_by_chunks {

      static inline double value(const double x) { return stan::math::inv_Phi(x); }
      //// (cut EW3: stock rev/fun/inv_Phi.hpp's own line, p.adj() += vi.adj() * SQRT_TWO_PI / std::exp(-0.5 * vi.val() *
      ////  vi.val()))
      static inline double adjoint(const double adj, const double x, const double v) {

            (void)x;
            return adj * stan::math::SQRT_TWO_PI / std::exp(-0.5 * v * v);

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return stan::math::SQRT_TWO_PI / std::exp(-0.5 * value * value);

      }

};

}  // namespace chunked_functions
}  // namespace nico
