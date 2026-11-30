#pragma once
//// beta_neg_binomial_rng with an array of draws, copied from functions/normal_rng.hpp: Stan's own body of
//// stan/math/prim/prob/beta_neg_binomial_rng.hpp (its checks in its order, p = beta_rng(alpha, beta, rng), the odds
//// exp(log(p) - log1m(p)) element by element, then neg_binomial_rng(r, odds, rng) from the same generator). p is
//// beta_rng's view in the storage made once (functions/beta_rng.hpp), and the odds are written into the storage made
//// once instead of the VectorBuilder (std::vector<double> of size_p) Stan makes.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/prob/beta_rng.hpp>
#include <stan/math/prim/prob/neg_binomial_rng.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_r, typename T_alpha, typename T_beta, typename RNG>
inline const std::vector<int>& beta_neg_binomial_rng_into_storage_made_once(const T_r& r, const T_alpha& alpha,
                                                                   const T_beta& beta, RNG& rng) {

      using T_r_ref = stan::ref_type_t<T_r>;
      using T_alpha_ref = stan::ref_type_t<T_alpha>;
      using T_beta_ref = stan::ref_type_t<T_beta>;
      static constexpr const char* function = "beta_neg_binomial_rng";
      stan::math::check_consistent_sizes(function, "Number of successes parameter", r, "Prior success parameter",
                                         alpha, "Prior failure parameter", beta);
      T_r_ref r_ref = r;
      T_alpha_ref alpha_ref = alpha;
      T_beta_ref beta_ref = beta;
      stan::math::check_positive_finite(function, "Number of successes parameter", r_ref);
      stan::math::check_positive_finite(function, "Prior success parameter", alpha_ref);
      stan::math::check_positive_finite(function, "Prior failure parameter", beta_ref);
      const auto& p = stan::math::beta_rng(alpha_ref, beta_ref, rng);
      using T_p = std::decay_t<decltype(p)>;
      if constexpr (stan::is_stan_scalar<T_p>::value) {
            //// (alpha and beta numbers, r a container: Stan's odds of its one p, given to neg_binomial_rng as a number)
            const double odds_ratio_of_the_one_p = stan::math::exp(stan::math::log(p) - stan::math::log1m(p));
            return stan::math::neg_binomial_rng(r_ref, odds_ratio_of_the_one_p, rng);
      } else {
      stan::scalar_seq_view<T_p> p_vec(p);
      const std::size_t size_p = stan::math::size(p);
      void* place_of_the_view = nullptr;
      double* const odds_ratio_p = draws_in_storage_made_once<double>(size_p, place_of_the_view);
      for (std::size_t n = 0; n < size_p; ++n) {
            odds_ratio_p[n] = stan::math::exp(stan::math::log(p_vec.val(n)) - stan::math::log1m(p_vec.val(n)));
      }
      return stan::math::neg_binomial_rng(r_ref, view_of_the_draws(odds_ratio_p, size_p, place_of_the_view), rng);
      }

}

}  // namespace chunked_functions
}  // namespace nico
