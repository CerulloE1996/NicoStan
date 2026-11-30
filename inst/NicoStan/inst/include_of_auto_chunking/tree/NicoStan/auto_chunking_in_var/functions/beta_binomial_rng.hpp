#pragma once
//// beta_binomial_rng with an array of draws, copied from functions/normal_rng.hpp: Stan's own body of
//// stan/math/prim/prob/beta_binomial_rng.hpp (its checks in its order, then p = beta_rng(alpha, beta, rng) and
//// binomial_rng(N, p, rng) from the same generator). Both inner calls give their arrays as views in the storage made
//// once (functions/beta_rng.hpp, functions/binomial_rng.hpp), and this gives binomial_rng's view, so no array is made.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/prob/beta_rng.hpp>
#include <stan/math/prim/prob/binomial_rng.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_N, typename T_shape1, typename T_shape2, class RNG>
inline const std::vector<int>& beta_binomial_rng_into_storage_made_once(const T_N& N, const T_shape1& alpha,
                                                                         const T_shape2& beta, RNG& rng) {

      using T_N_ref = stan::ref_type_t<T_N>;
      using T_alpha_ref = stan::ref_type_t<T_shape1>;
      using T_beta_ref = stan::ref_type_t<T_shape2>;
      static constexpr const char* function = "beta_binomial_rng";
      stan::math::check_consistent_sizes(function, "First prior sample size parameter", alpha,
                                         "Second prior sample size parameter", beta);
      T_N_ref N_ref = N;
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_nonnegative(function, "Population size parameter", N_ref);
      stan::math::check_positive_finite(function, "First prior sample size parameter", alpha_ref);
      stan::math::check_positive_finite(function, "Second prior sample size parameter", beta_ref);
      const auto& p = stan::math::beta_rng(alpha_ref, beta_ref, rng);
      return stan::math::binomial_rng(N_ref, p, rng);

}

}  // namespace chunked_functions
}  // namespace nico
