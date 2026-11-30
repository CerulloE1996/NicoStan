#pragma once
//// rising_factorial of a pair (a column of vars and one int n), chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/rising_factorial.hpp (value rising_factorial(a, n) of stan/math/prim/fun/rising_factorial.hpp;
//// its reverse a.adj() += vi.adj() * rising_factorial(a, n) * (digamma(a + n) - digamma(a)), rising_factorial(a, n)
//// being the value), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp. The int n reaches the
//// template as one int (a std::vector<int> or a column of ints is not an operand it takes, so those calls keep Stan's
//// route).
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/rising_factorial.hpp>

namespace nico {
namespace chunked_functions {

struct rising_factorial_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::rising_factorial(a, static_cast<int>(b));

      }
      //// (cut PR2: stock rev/fun/rising_factorial.hpp's own line, avi_->adj_ += adj_ * rising_factorial(a, n) *
      ////  (digamma(a + n) - digamma(a)); n an int, no add)
      static inline double adjoint_of_a(const double adj, const double a, const double b, const double value) {

            return adj * value * (stan::math::digamma(a + b) - stan::math::digamma(a));

      }
      static inline double adjoint_of_b(const double adj, const double a, const double b, const double value) {

            (void)adj;
            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            return value * (stan::math::digamma(a + b) - stan::math::digamma(a));

      }
      //// (b is the int n: a partial of an int is never used, the template takes no partial of a number, so 0)
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
