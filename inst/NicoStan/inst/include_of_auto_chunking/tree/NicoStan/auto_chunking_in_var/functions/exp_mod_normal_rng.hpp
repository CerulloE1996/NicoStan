#pragma once
//// exp_mod_normal_rng with an array of draws (mu, sigma or lambda a container), its draws into the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of stan/math/prim/prob/exp_mod_normal_rng.hpp
//// (the tree's own header, its body below the gate), its checks in its order and its draws in its order from the same
//// generator (Stan's own scalar normal_rng and exponential_rng, element by element as Stan), written into the storage
//// made once instead of the VectorBuilder (std::vector<double> of N) Stan makes.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/prob/normal_rng.hpp>
#include <stan/math/prim/prob/exponential_rng.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_scale, typename T_inv_scale, class RNG>
inline const std::vector<double>& exp_mod_normal_rng_into_storage_made_once(const T_loc& mu,
                                                                             const T_scale& sigma,
                                                                             const T_inv_scale& lambda,
                                                                             RNG& rng) {

      static constexpr const char* function = "exp_mod_normal_rng";
      using T_mu_ref = stan::ref_type_t<T_loc>;
      using T_sigma_ref = stan::ref_type_t<T_scale>;
      using T_lambda_ref = stan::ref_type_t<T_inv_scale>;
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Scale Parameter", sigma,
                                         "Inv_scale Parameter", lambda);
      T_mu_ref mu_ref = mu;
      T_sigma_ref sigma_ref = sigma;
      T_lambda_ref lambda_ref = lambda;
      stan::math::check_finite(function, "Location parameter", mu_ref);
      stan::math::check_positive_finite(function, "Scale parameter", sigma_ref);
      stan::math::check_positive_finite(function, "Inv_scale parameter", lambda_ref);
      stan::scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
      stan::scalar_seq_view<T_sigma_ref> sigma_vec(sigma_ref);
      stan::scalar_seq_view<T_lambda_ref> lambda_vec(lambda_ref);
      const std::size_t N = stan::math::max_size(mu, sigma, lambda);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            output[n] = stan::math::normal_rng(mu_vec[n], sigma_vec[n], rng)
                        + stan::math::exponential_rng(lambda_vec[n], rng);
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
