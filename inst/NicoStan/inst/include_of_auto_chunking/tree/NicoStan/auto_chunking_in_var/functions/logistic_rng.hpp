#pragma once
//// logistic_rng with an array of draws (mu or sigma a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/logistic_rng.hpp
//// (the tree's own header, its body between the nico_body_of_the_call lines), its checks in its order and its draws in
//// its order from the same generator, written into the storage made once instead of the VectorBuilder
//// (std::vector<double> of N) Stan makes, and given as a view. Stan makes one exponential(1) variate_generator before
//// its loop; boost's exponential_distribution<> holds only its rate (no state between draws), so the one made before
//// the loop here, a distribution object called on rng, gives the same draws in the same order.
//// Copied from functions/normal_rng.hpp.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <boost/random/exponential_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_scale, class RNG>
inline const std::vector<double>& logistic_rng_into_storage_made_once(const T_loc& mu,
                                                                       const T_scale& sigma,
                                                                       RNG& rng) {

      using boost::variate_generator;
      using boost::random::exponential_distribution;
      using T_mu_ref = stan::ref_type_t<T_loc>;
      using T_sigma_ref = stan::ref_type_t<T_scale>;
      static constexpr const char* function = "logistic_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Scale Parameter", sigma);
      T_mu_ref mu_ref = mu;
      T_sigma_ref sigma_ref = sigma;
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
      stan::scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
      const std::size_t N = stan::math::max_size(mu, sigma);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      variate_generator<RNG&, exponential_distribution<> > generator_of_the_exponential_draws(
          rng, exponential_distribution<>(1));
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = mu_vec[n] - sigma_vec[n] * std::log(generator_of_the_exponential_draws()
                                                            / generator_of_the_exponential_draws());
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
