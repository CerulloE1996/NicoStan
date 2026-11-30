#pragma once
//// falling_factorial of a pair (a column of vars and one int n), chunk by chunk: Stan's own scalar maths of
//// stan/math/rev/fun/falling_factorial.hpp (falling_factorial(const var& a, int b): value falling_factorial(a, b) of
//// the double, Stan's own boost::math::falling_factorial with its checks; its reverse a.adj() += vi.adj() * vi.val()
//// * (digamma(a + 1) - digamma(a - b + 1))), run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp. n is
//// an int in every var form of Stan's, so it reaches here only as one int (a number of the pair, read as a double and
//// turned back into the int it was); a std::vector<int> of n is not an operand of the pair, so those calls keep
//// Stan's route.
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/falling_factorial.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct falling_factorial_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::falling_factorial(a, static_cast<int>(b));

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            const int n = static_cast<int>(b);
            return value * (stan::math::digamma(a + 1) - stan::math::digamma(a - n + 1));

      }
      //// (n is an int: Stan has no partial of it, and the template never asks for it, since an int operand has no
      ////  vars; 0)
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }
      //// (cut EP1: stock's own adjoint line, a.adj() += vi.adj() * vi.val() * digamma_ab, digamma_ab made first)
      static inline double adjoint_of_a(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            const int n = static_cast<int>(b);
            const double digamma_ab = stan::math::digamma(a + 1) - stan::math::digamma(a - n + 1);
            return adj * value * digamma_ab;

      }
      static inline double adjoint_of_b(const double adj,
                                        const double a,
                                        const double b,
                                        const double value) {

            (void)adj;
            (void)a;
            (void)b;
            (void)value;
            return 0.0;

      }

};

}  // namespace chunked_functions
}  // namespace nico
