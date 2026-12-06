#pragma once
//// abs of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/abs.hpp, which is
//// fabs(a) of stan/math/rev/fun/fabs.hpp (a > 0: the value a, partial 1; a < 0: the value -a, partial -1; a == 0: the
//// value 0, partial 0; NaN: the value NaN and a.adj() = NaN, so the partial is NaN), run by
//// functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>

namespace nico {
namespace chunked_functions {

struct abs_run_by_chunks {

      static inline double value(const double x) {

            if (x > 0.0) {
                  return x;
            } else if (x < 0.0) {
                  return -x;
            } else if (x == 0) {
                  return 0.0;
            } else {
                  return stan::math::NOT_A_NUMBER;
            }

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            if (x > 0.0) {
                  return 1.0;
            } else if (x < 0.0) {
                  return -1.0;
            } else if (x == 0) {
                  return 0.0;
            } else {
                  return stan::math::NOT_A_NUMBER;
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
