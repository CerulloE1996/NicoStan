#pragma once
//// log_rising_factorial of a pair (a column and a column, or a column and one number / one var), chunk by chunk:
//// Stan's own scalar maths of stan/math/rev/fun/log_rising_factorial.hpp (value log_rising_factorial(a, b) of
//// stan/math/prim/fun/log_rising_factorial.hpp; its reverse a.adj() += vi.adj() * (digamma(a + b) - digamma(a)),
//// b.adj() += vi.adj() * digamma(a + b)), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/log_rising_factorial.hpp>

namespace nico {
namespace chunked_functions {

struct log_rising_factorial_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::log_rising_factorial(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return stan::math::digamma(a + b) - stan::math::digamma(a);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return stan::math::digamma(a + b);

      }

};

}  // namespace chunked_functions
}  // namespace nico
