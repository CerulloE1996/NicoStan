#pragma once
//// erfc of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/erfc.hpp (value erfc(x),
//// which is std::erfc (erfc_fun of stan/math/prim/fun/erfc.hpp); its reverse a.adj() -= vi.adj() * TWO_OVER_SQRT_PI
//// * std::exp(-a.val() * a.val()), so the partial is -(TWO_OVER_SQRT_PI * std::exp(-x * x))), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct erfc_run_by_chunks {

      static inline double value(const double x) { return std::erfc(x); }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            return -(stan::math::TWO_OVER_SQRT_PI * std::exp(-x * x));

      }

};

}  // namespace chunked_functions
}  // namespace nico
