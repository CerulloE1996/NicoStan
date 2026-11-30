#pragma once
//// beta of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/beta.hpp (value beta(a, b) of the doubles, Stan's own exp(lgamma(a) + lgamma(b)
//// - lgamma(a + b)); its reverse a.adj() += vi.adj() * vi.val() * (digamma(a) - digamma(a + b)),
//// b.adj() += vi.adj() * vi.val() * (digamma(b) - digamma(a + b)), the same in its var-double and double-var forms),
//// run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct beta_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::beta(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            return value * (stan::math::digamma(a) - stan::math::digamma(a + b));

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            return value * (stan::math::digamma(b) - stan::math::digamma(a + b));

      }
      //// (cut PR2: stock rev/fun/beta.hpp's own lines in each of its three arms. a a parameter, b a number: a.adj() +=
      ////  vi.adj() * digamma_ab * vi.val(), digamma_ab = digamma(a) - digamma(a + b). b a parameter, a a number:
      ////  b.adj() += vi.adj() * digamma_ab, digamma_ab = (digamma(b) - digamma(a + b)) * beta_val. Both parameters:
      ////  digamma_ab = digamma(a + b) once, adj_val = vi.adj() * vi.val(), a.adj() += adj_val * (digamma(a) -
      ////  digamma_ab), b's likewise)
      static inline double adjoint_of_a(const double adj, const double a, const double b, const double value) {

            return adj * (stan::math::digamma(a) - stan::math::digamma(a + b)) * value;

      }
      static inline double adjoint_of_b(const double adj, const double a, const double b, const double value) {

            return adj * ((stan::math::digamma(b) - stan::math::digamma(a + b)) * value);

      }
      static inline void adjoints_of_a_and_b(const double adj,
                                             const double a,
                                             const double b,
                                             const double value,
                                             double& adjoint_a,
                                             double& adjoint_b) {

            const double digamma_ab = stan::math::digamma(a + b);
            const double digamma_a = stan::math::digamma(a) - digamma_ab;
            const double digamma_b = stan::math::digamma(b) - digamma_ab;
            const double adj_val = adj * value;
            adjoint_a = adj_val * digamma_a;
            adjoint_b = adj_val * digamma_b;

      }
      //// (both operands vars: stock's digamma_ab once, then a's and b's partials from it, as rev/fun/beta.hpp does)
      static inline void partials_of_a_and_b(const double a,
                                             const double b,
                                             const double value,
                                             double& partial_a,
                                             double& partial_b) {

            const double digamma_ab = stan::math::digamma(a + b);
            partial_a = value * (stan::math::digamma(a) - digamma_ab);
            partial_b = value * (stan::math::digamma(b) - digamma_ab);

      }

};

}  // namespace chunked_functions
}  // namespace nico
