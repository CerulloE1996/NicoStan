#pragma once
//// binomial_coefficient_log of a pair (a column and a column, or a column and one number / one var / one int),
//// chunk by chunk: Stan's own scalar maths of stan/math/prim/fun/binomial_coefficient_log.hpp (there is no rev file:
//// the one template runs on vars through make_partials_propagator). Its value is Stan's own double
//// binomial_coefficient_log(n, k). Its partials are the ones that template gives, with its branches:
////  - n or k NaN: the value is NOT_A_NUMBER returned as a number, so no partial (0);
////  - n > -1 and k > n / 2 + 1e-8: the template returns binomial_coefficient_log(n, n - k), so with (p_n, p_k) the
////    partials at (n, n - k), the partial of n is p_n + p_k and the partial of k is -p_k (the chain through n - k);
////  - otherwise, with digamma_n_plus_1_mk = digamma(n + 1 - k): the partial of n is 0 when n == -1 and k == 0,
////    -inf when n == -1 and k != 0, else digamma(n + 1) - digamma_n_plus_1_mk; the partial of k is -inf when k == 0
////    and n == -1, +inf when k == -1, else digamma_n_plus_1_mk - digamma(k + 1).
//// These are closed form, written as the template writes them (no forward mode needed). The domain checks are in
//// the value (Stan's own double function throws as Stan's call does). An int n or k reaches here only as one int
//// (read as a double, exact); a std::vector<int> is not an operand of the pair, so those calls keep Stan's route.
//// Run by functions/elementwise_function_of_a_pair_run_by_chunks.hpp
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

struct binomial_coefficient_log_run_by_chunks {

      static inline double value(const double a,
                                 const double b) {

            return stan::math::binomial_coefficient_log(a, b);

      }
      //// (the partials of the template's own branch at (n, k): the one below its symmetric branch)
      static inline void partials_without_the_symmetric_branch(const double n,
                                                              const double k,
                                                              double& partial_of_n,
                                                              double& partial_of_k) {

            const double n_plus_1 = n + 1;
            const double n_plus_1_mk = n_plus_1 - k;
            const double digamma_n_plus_1_mk = stan::math::digamma(n_plus_1_mk);
            if (n == -1.0) {
                  if (k == 0) {
                        partial_of_n = 0;
                  } else {
                        partial_of_n = -std::numeric_limits<double>::infinity();
                  }
            } else {
                  partial_of_n = (stan::math::digamma(n_plus_1) - digamma_n_plus_1_mk);
            }
            if (k == 0 && n == -1.0) {
                  partial_of_k = -std::numeric_limits<double>::infinity();
            } else if (k == -1) {
                  partial_of_k = std::numeric_limits<double>::infinity();
            } else {
                  partial_of_k = (digamma_n_plus_1_mk - stan::math::digamma(k + 1));
            }

      }
      static inline void partials(const double n,
                                  const double k,
                                  double& partial_of_n,
                                  double& partial_of_k) {

            if (std::isnan(n) || std::isnan(k)) {
                  partial_of_n = 0.0;
                  partial_of_k = 0.0;
                  return;
            }
            if (n > -1 && k > n / 2.0 + 1e-8) {
                  //// (Stan's call returns binomial_coefficient_log(n, n - k): the chain through n - k)
                  double p_n = 0.0;
                  double p_k = 0.0;
                  partials(n, n - k, p_n, p_k);
                  partial_of_n = p_n + p_k;
                  partial_of_k = -p_k;
                  return;
            }
            partials_without_the_symmetric_branch(n, k, partial_of_n, partial_of_k);

      }
      static inline double partial_of_a(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            double partial_of_n = 0.0;
            double partial_of_k = 0.0;
            partials(a, b, partial_of_n, partial_of_k);
            return partial_of_n;

      }
      static inline double partial_of_b(const double a,
                                        const double b,
                                        const double value) {

            (void)value;
            double partial_of_n = 0.0;
            double partial_of_k = 0.0;
            partials(a, b, partial_of_n, partial_of_k);
            return partial_of_k;

      }

};

}  // namespace chunked_functions
}  // namespace nico
