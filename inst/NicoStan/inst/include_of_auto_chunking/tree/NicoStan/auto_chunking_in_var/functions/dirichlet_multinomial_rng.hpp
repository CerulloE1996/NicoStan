#pragma once
//// dirichlet_multinomial_rng, its K counts as a view in the storage made once: Stan's own body of
//// stan/math/prim/prob/dirichlet_multinomial_rng.hpp, its checks in its order; N = 0 gives K zeros written into the
//// storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp) instead of Stan's std::vector<int>(K, 0);
//// otherwise Stan's dirichlet_rng then multinomial_rng, whose wirings already give their results in the storage made
//// once (functions/dirichlet_rng.hpp, functions/multinomial_rng.hpp).
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/prob/dirichlet_rng.hpp>
#include <stan/math/prim/prob/multinomial_rng.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

template <class RNG>
inline const std::vector<int>& dirichlet_multinomial_rng_into_storage_made_once(
    const Eigen::Matrix<double, -1, 1>& alpha,
    const int N,
    RNG& rng) {

      static const char* function = "dirichlet_multinomial_rng";
      stan::math::check_positive_finite(function, "prior size variable", alpha);
      stan::math::check_nonnegative(function, "number of trials variables", N);

      // special case N = 0
      if (N == 0) {
            const std::size_t K = static_cast<std::size_t>(alpha.size());
            void* place_of_the_view = nullptr;
            int* const zeros = draws_in_storage_made_once<int>(K, place_of_the_view);
            for (std::size_t k = 0; k < K; ++k) zeros[k] = 0;
            return view_of_the_draws(zeros, K, place_of_the_view);
      }

      // sample a simplex theta from the Dirichlet distribution
      auto theta = stan::math::dirichlet_rng(alpha, rng);

      // using the simplex theta, sample from the multinomial distribution
      return stan::math::multinomial_rng(theta, N, rng);

}

}  // namespace chunked_functions
}  // namespace nico
