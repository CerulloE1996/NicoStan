#pragma once
//// log_falling_factorial of a pair (a column and a column, or a column and one number / one var), chunk by chunk:
//// Stan's own scalar maths of stan/math/rev/fun/log_falling_factorial.hpp (value log_falling_factorial(a, b) of
//// stan/math/prim/fun/log_falling_factorial.hpp; its reverse a.adj() += vi.adj() * (digamma(a + 1)
//// - digamma(a - b + 1)), b.adj() += vi.adj() * digamma(a - b + 1), and when a or b is NaN each var's adjoint is
//// set to NaN, which a NaN partial gives too), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/log_falling_factorial.hpp>

namespace nico {
namespace chunked_functions {

struct log_falling_factorial_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::log_falling_factorial(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (stan::math::is_any_nan(a, b)) return stan::math::NOT_A_NUMBER;
            return stan::math::digamma(a + 1) - stan::math::digamma(a - b + 1);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            if (stan::math::is_any_nan(a, b)) return stan::math::NOT_A_NUMBER;
            return stan::math::digamma(a - b + 1);

      }

};

}  // namespace chunked_functions
}  // namespace nico
