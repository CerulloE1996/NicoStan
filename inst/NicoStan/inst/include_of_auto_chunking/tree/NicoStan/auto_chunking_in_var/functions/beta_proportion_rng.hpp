#pragma once
//// beta_proportion_rng with an array of draws (mu or kappa a container), copied from functions/normal_rng.hpp: Stan's
//// own body of stan/math/prim/prob/beta_proportion_rng.hpp (its checks and its scalar beta_rng draws in its order from
//// the same generator), written into the storage made once instead of the VectorBuilder Stan makes, as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/prob/beta_rng.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_loc, typename T_prec, class RNG>
inline const std::vector<double>& beta_proportion_rng_into_storage_made_once(const T_loc& mu, const T_prec& kappa,
                                                                              RNG& rng) {

      using T_mu_ref = stan::ref_type_t<T_loc>;
      using T_kappa_ref = stan::ref_type_t<T_prec>;
      static constexpr const char* function = "beta_proportion_rng";
      stan::math::check_consistent_sizes(function, "Location parameter", mu, "Precision parameter", kappa);
      T_mu_ref mu_ref = mu;
      T_kappa_ref kappa_ref = kappa;
      stan::math::check_positive(function, "Location parameter", mu_ref);
      stan::math::check_less(function, "Location parameter", mu_ref, 1.0);
      stan::math::check_positive_finite(function, "Precision parameter", kappa_ref);
      stan::scalar_seq_view<T_mu_ref> mu_vec(mu_ref);
      stan::scalar_seq_view<T_kappa_ref> kappa_vec(kappa_ref);
      const std::size_t N = stan::math::max_size(mu, kappa);
      void* place_of_the_view = nullptr;
      double* const output = draws_in_storage_made_once<double>(N, place_of_the_view);
      for (std::size_t n = 0; n < N; ++n) {
            double alpha = mu_vec[n] * kappa_vec[n];
            double beta = kappa_vec[n] - alpha;
            output[n] = stan::math::beta_rng(alpha, beta, rng);
      }
      return view_of_the_draws(output, N, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
