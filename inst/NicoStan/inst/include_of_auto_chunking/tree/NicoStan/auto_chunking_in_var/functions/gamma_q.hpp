#pragma once
//// gamma_q of a pair (a column and a column, or a column and one number / one var), chunk by chunk: Stan's own scalar
//// maths of stan/math/rev/fun/gamma_q.hpp (value gamma_q(a, b) of the doubles, Stan's own boost::math::gamma_q; its
//// reverse, the same in all three forms, a.adj() += vi.adj() * grad_reg_inc_gamma(a, b, tgamma(a), digamma(a)) and
//// b.adj() -= vi.adj() * boost::math::gamma_p_derivative(a, b)). The partial of a is not closed form: it is Stan's
//// own double helper grad_reg_inc_gamma (default precision and steps, as Stan's call takes it); the partial of b is
//// Boost's own gamma_p_derivative, as Stan's call takes it. Run by
//// functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/gamma_q.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/tgamma.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

struct gamma_q_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::gamma_q(a, b);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return stan::math::grad_reg_inc_gamma(a, b, stan::math::tgamma(a), stan::math::digamma(a));

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            return -boost::math::gamma_p_derivative(a, b);

      }

};

}  // namespace chunked_functions
}  // namespace nico
