#pragma once
//// fabs of a column of vars, chunk by chunk: Stan's own scalar maths of stan/math/rev/fun/fabs.hpp (a > 0: the value
//// a, partial 1; a < 0: the value -a, partial -1; a == 0: the value 0, partial 0; NaN: the value NaN and
//// a.adj() = NaN, so the partial is NaN), run by functions/elementwise_function_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_nan.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct fabs_run_by_chunks {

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

//// fabs of a var_value matrix, chunk by chunk: Stan's own maths of the var_value overload of stan/math/rev/fun/fabs.hpp
//// (the value: NaN for NaN, else std::abs(x); its reverse: a NaN element's adjoint set to NaN, x < 0 subtracts
//// vi.adj(), every other x (0 included) adds vi.adj(), so the partial is NaN, -1 or +1), run by
//// var_matrix_elementwise_by_chunks of functions/elementwise_function_run_by_chunks.hpp
struct fabs_of_a_var_matrix_run_by_chunks {

      static inline double value(const double x) {

            if (stan::math::is_nan(x)) {
                  return stan::math::NOT_A_NUMBER;
            } else {
                  return std::abs(x);
            }

      }
      static inline double partial(const double x,
                                   const double value) {

            (void)value;
            if (stan::math::is_nan(x)) {
                  return stan::math::NOT_A_NUMBER;
            } else if (x < 0.0) {
                  return -1.0;
            } else {
                  return 1.0;
            }

      }

};

}  // namespace chunked_functions
}  // namespace nico
