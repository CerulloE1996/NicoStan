#pragma once
//// Phi_approx of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/Phi_approx.hpp (value
//// f = inv_logit(0.07056 * x * x^2 + 1.5976 * x); its reverse a.adj() += vi.adj() * da, da = f * (1 - f) *
//// (3.0 * 0.07056 * x^2 + 1.5976), so the partial is da), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct Phi_approx_run_by_chunks {

      static inline double value(const double x) {

            const double av_squared = x * x;
            return stan::math::inv_logit(0.07056 * x * av_squared + 1.5976 * x);

      }
      static inline double partial(const double x,
                                   const double value) {

            const double av_squared = x * x;
            return value * (1 - value) * (3.0 * 0.07056 * av_squared + 1.5976);

      }

};

}  // namespace chunked_functions
}  // namespace nico
