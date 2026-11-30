#pragma once
//// multinomial_rng, its K counts into the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp):
//// Stan's own body of stan/math/prim/prob/multinomial_rng.hpp (stock 2.37.0 lines 26-47), its checks in its order and
//// its binomial draws in its order from the same generator, written into the storage made once instead of the
//// std::vector<int> result(K, 0) Stan makes, and given as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/prob/binomial_rng.hpp>

namespace nico {
namespace chunked_functions {

template <class T_theta, class RNG>
inline const std::vector<int>& multinomial_rng_into_storage_made_once(const T_theta& theta,
                                                                       const int N,
                                                                       RNG& rng) {

      static constexpr const char* function = "multinomial_rng";
      const auto& theta_ref = stan::math::to_ref(theta);
      stan::math::check_simplex(function, "Probabilities parameter", theta_ref);
      stan::math::check_nonnegative(function, "number of trials variables", N);
      const std::size_t K = static_cast<std::size_t>(theta.size());
      void* place_of_the_view = nullptr;
      int* const result = draws_in_storage_made_once<int>(K, place_of_the_view);
      for (std::size_t k = 0; k < K; ++k) result[k] = 0;
      double mass_left = 1.0;
      int n_left = N;
      for (int k = 0; n_left > 0 && k < theta.size(); ++k) {
            double p = theta_ref.coeff(k) / mass_left;
            if (p > 1.0) {
                  p = 1.0;
            }
            result[k] = stan::math::binomial_rng(n_left, p, rng);
            n_left -= result[k];
            mass_left -= theta_ref(k);
      }
      return view_of_the_draws(result, K, place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
