#pragma once
//// neg_binomial_2_log_rng with an array of draws (eta or phi a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/neg_binomial_2_log_rng.hpp (stock 2.37.0 lines 35-87), its checks in its order and its draws in
//// its order from the same generator (exp(eta) / phi and its check, a gamma draw, Stan's three checks of it, then a
//// Poisson draw), written into the storage made once instead of the VectorBuilder (std::vector<int> of N) Stan makes,
//// and given as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <boost/random/gamma_distribution.hpp>
#include <boost/random/poisson_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_inv, class RNG>
inline const std::vector<int>& neg_binomial_2_log_rng_into_storage_made_once(const T_loc& eta,
                                                                              const T_inv& phi,
                                                                              RNG& rng) {

      using boost::gamma_distribution;
      using boost::variate_generator;
      using boost::random::poisson_distribution;
      using T_eta_ref = stan::ref_type_t<T_loc>;
      using T_phi_ref = stan::ref_type_t<T_inv>;
      static constexpr const char* function = "neg_binomial_2_log_rng";
      stan::math::check_consistent_sizes(function, "Log-location parameter", eta, "Inverse dispersion parameter", phi);
      T_eta_ref eta_ref = eta;
      T_phi_ref phi_ref = phi;
      stan::math::check_finite(function, "Log-location parameter", eta_ref);
      stan::math::check_positive_finite(function, "Inverse dispersion parameter", phi_ref);
      stan::scalar_seq_view<T_eta_ref> eta_vec(eta_ref);
      stan::scalar_seq_view<T_phi_ref> phi_vec(phi_ref);
      const std::size_t N = stan::math::max_size(eta, phi);
      void* place_of_the_view = nullptr;
      int* const output = draws_in_storage_made_once<int>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            double exp_eta_div_phi = std::exp(static_cast<double>(eta_vec[n])) / phi_vec[n];
            //// (gamma_rng params must be positive and finite)
            stan::math::check_positive_finite(function,
                                              "Exponential of the log-location parameter divided by the precision "
                                              "parameter",
                                              exp_eta_div_phi);
            double rng_from_gamma = variate_generator<RNG&, gamma_distribution<> >(
                rng, gamma_distribution<>(phi_vec[n], exp_eta_div_phi))();
            //// (same as the constraints for poisson_rng)
            stan::math::check_less(function, "Random number that came from gamma distribution", rng_from_gamma,
                                   stan::math::POISSON_MAX_RATE);
            stan::math::check_not_nan(function, "Random number that came from gamma distribution", rng_from_gamma);
            stan::math::check_nonnegative(function, "Random number that came from gamma distribution", rng_from_gamma);
            output[n] = variate_generator<RNG&, poisson_distribution<> >(rng, poisson_distribution<>(rng_from_gamma))();
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
