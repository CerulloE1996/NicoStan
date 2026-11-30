#pragma once
//// inv_erfc of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/inv_erfc.hpp (value
//// inv_erfc(x); its reverse a.adj() -= vi.adj() * exp(LOG_SQRT_PI - LOG_TWO + square(inv_erfc(x))), so the partial is
//// minus that exp), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct inv_erfc_run_by_chunks {

      static inline double value(const double x) { return stan::math::inv_erfc(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)x;
            return -std::exp(stan::math::LOG_SQRT_PI - stan::math::LOG_TWO + stan::math::square(value));

      }

};

}  // namespace chunked_functions
}  // namespace nico
