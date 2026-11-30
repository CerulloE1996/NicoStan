#pragma once
//// skew_double_exponential_rng with an array of draws (mu, sigma or tau a container), its draws into the storage made
//// once (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/skew_double_exponential_rng.hpp (stock 2.37.0 lines 36-77), its checks in its order and its
//// draws in its order from the same generator, written into the storage made once instead of the VectorBuilder
//// (std::vector<double> of N) Stan makes, and given as a view. (copied from functions/normal_rng.hpp; Stan's one
//// generator made before the loop, kept as Stan makes it)
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_scale, typename T_skewness, class RNG>
inline const std::vector<double>& skew_double_exponential_rng_into_storage_made_once(const T_loc& mu,
                                                                                     const T_scale& sigma,
                                                                                     const T_skewness& tau,
                                                                                     RNG& rng) {

      using boost::variate_generator;
      using boost::random::uniform_real_distribution;
      using std::log;
      using T_mu_ref = stan::ref_type_t<T_loc>;
      using T_sigma_ref = stan::ref_type_t<T_scale>;
      using T_tau_ref = stan::ref_type_t<T_skewness>;
      static constexpr const char* function = "skew_double_exponential_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Scale Parameter", sigma,
                                         "Skewness Parameter", tau);
      T_mu_ref mu_ref = mu;
      T_sigma_ref sigma_ref = sigma;
      T_tau_ref tau_ref = tau;
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::math::check_bounded(function, "Skewness parameter", tau_ref, 0.0, 1.0);
      stan::scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
      stan::scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
      stan::scalar_seq_view<T_tau_ref> tau_vec(tau_ref);
      const std::size_t N = stan::math::max_size(mu, sigma, tau);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, uniform_real_distribution<> > z_rng{rng, uniform_real_distribution<>(0.0, 1.0)};
      for (std::size_t n = 0; n < N; ++n) {
            double z = z_rng();
            if (z < tau_vec[n]) {
                  output[n] = log(z / tau_vec[n]) * sigma_vec[n] / (2.0 * (1.0 - tau_vec[n])) + mu_vec[n];
            } else {
                  output[n] = log((1.0 - z) / (1.0 - tau_vec[n])) * (-sigma_vec[n]) / (2.0 * tau_vec[n]) + mu_vec[n];
            }
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
