#pragma once
//// lbeta of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/lbeta.hpp (value lbeta(a, b) of the doubles, Stan's own lbeta with its checks and its
//// Stirling branches; its reverse a.adj() += vi.adj() * (digamma(a) - digamma(a + b)),
//// b.adj() += vi.adj() * (digamma(b) - digamma(a + b)), the same in its var-number and number-var forms), run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct lbeta_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::lbeta(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return stan::math::digamma(a) - stan::math::digamma(a + b);

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return stan::math::digamma(b) - stan::math::digamma(a + b);

      }
      //// (both operands vars: stock's digamma_ab once, then a's and b's partials from it, as rev/fun/lbeta.hpp does)
      static inline void partials_of_a_and_b(const double a,
                                             const double b,
                                             const double value,
                                             double& partial_a,
                                             double& partial_b) {

            (void)value;
            const double digamma_ab = stan::math::digamma(a + b);
            partial_a = stan::math::digamma(a) - digamma_ab;
            partial_b = stan::math::digamma(b) - digamma_ab;

      }

};

}  // namespace chunked_functions
}  // namespace nico
