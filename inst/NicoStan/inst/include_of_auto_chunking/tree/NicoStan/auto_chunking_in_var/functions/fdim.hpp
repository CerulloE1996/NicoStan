#pragma once
//// fdim of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/fdim.hpp. Its value: a <= b gives a new var of 0.0 with no reverse, so partials 0;
//// otherwise the value a - b, and the reverse adds +vi.adj() into a and -vi.adj() into b, or sets each adjoint to
//// NaN when a or b is NaN (here the partial NaN, which turns the adjoint into NaN the same way). The value is Stan's
//// own double fdim (std::fdim: a - b when a > b, +0 otherwise, NaN when either is NaN), which is the var form's value
//// in every case. Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/fdim.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

struct fdim_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::fdim(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (a <= b) return 0.0;
            if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
            return 1.0;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (a <= b) return 0.0;
            if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
            return -1.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
