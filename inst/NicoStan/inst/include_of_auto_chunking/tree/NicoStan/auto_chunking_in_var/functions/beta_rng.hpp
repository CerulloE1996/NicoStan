#pragma once
//// beta_rng with an array of draws (alpha or beta a container), copied from functions/normal_rng.hpp: Stan's own body
//// of stan/math/prim/prob/beta_rng.hpp (its checks, its two branches and its draws in its order from the same
//// generator), written into the storage made once instead of the VectorBuilder (std::vector<double> of N) Stan makes.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <boost/random/gamma_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_shape1, typename T_shape2, class RNG>
inline const std::vector<double>& beta_rng_into_storage_made_once(const T_shape1& alpha, const T_shape2& beta,
                                                                   RNG& rng) {

      using boost::variate_generator;
      using boost::random::gamma_distribution;
      using boost::random::uniform_real_distribution;
      using T_alpha_ref = stan::ref_type_t<T_shape1>;
      using T_beta_ref = stan::ref_type_t<T_shape2>;
      static constexpr const char* function = "beta_rng";
      stan::math::check_consistent_sizes(function, "First shape parameter", alpha, "Second shape Parameter", beta);
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_positive_finite(function, "First shape parameter", alpha_ref);
      stan::math::check_positive_finite(function, "Second shape parameter", beta_ref);
      stan::scalar_seq_view<T_alpha_ref> alpha_vec(alpha_ref);
      stan::scalar_seq_view<T_beta_ref> beta_vec(beta_ref);
      const std::size_t N = stan::math::max_size(alpha, beta);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, uniform_real_distribution<> > uniform_of_stan(rng, uniform_real_distribution<>(0.0, 1.0));
      for (std::size_t n = 0; n < N; ++n) {
            //// (stock's comment: if alpha and beta are large, the usual ratio of gammas; if any is small, work in log
            ////  space with Marsaglia and Tsang's trick)
            if (alpha_vec[n] > 1.0 && beta_vec[n] > 1.0) {
                  variate_generator<RNG&, gamma_distribution<> > gamma_alpha_of_stan(
                      rng, gamma_distribution<>(alpha_vec[n], 1.0));
                  variate_generator<RNG&, gamma_distribution<> > gamma_beta_of_stan(
                      rng, gamma_distribution<>(beta_vec[n], 1.0));
                  double a = gamma_alpha_of_stan();
                  double b = gamma_beta_of_stan();
                  output[n] = a / (a + b);
            } else {
                  variate_generator<RNG&, gamma_distribution<> > gamma_alpha_of_stan(
                      rng, gamma_distribution<>(alpha_vec[n] + 1, 1.0));
                  variate_generator<RNG&, gamma_distribution<> > gamma_beta_of_stan(
                      rng, gamma_distribution<>(beta_vec[n] + 1, 1.0));
                  double log_a = std::log(uniform_of_stan()) / alpha_vec[n] + std::log(gamma_alpha_of_stan());
                  double log_b = std::log(uniform_of_stan()) / beta_vec[n] + std::log(gamma_beta_of_stan());
                  double log_sum = stan::math::log_sum_exp(log_a, log_b);
                  output[n] = std::exp(log_a - log_sum);
            }
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
