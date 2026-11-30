#pragma once
//// erf of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/erf.hpp (value erf(x),
//// which is std::erf (erf_fun of stan/math/prim/fun/erf.hpp); its reverse a.adj() += vi.adj() * TWO_OVER_SQRT_PI *
//// std::exp(-a.val() * a.val()), so the partial is TWO_OVER_SQRT_PI * std::exp(-x * x)), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct erf_run_by_chunks {

      static inline double value(const double x) { return std::erf(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return stan::math::TWO_OVER_SQRT_PI * std::exp(-x * x);

      }

};

}  // namespace chunked_functions
}  // namespace nico
