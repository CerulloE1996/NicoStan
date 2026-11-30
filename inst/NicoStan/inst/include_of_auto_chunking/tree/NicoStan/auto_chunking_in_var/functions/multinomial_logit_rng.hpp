#pragma once
//// multinomial_logit_rng, its K probabilities and its K counts in the storage made once
//// (functions/draws_of_an_rng_in_storage_made_once.hpp): Stan's own body of
//// stan/math/prim/prob/multinomial_logit_rng.hpp (stock 2.37.0 lines 27-52), its checks in its order; theta =
//// softmax(beta) by Stan's own softmax of numbers (stan/math/prim/fun/softmax.hpp lines 47-55: exp(beta - max(beta)),
//// then each divided by their sum) written into the storage made once instead of the K-vector Stan makes; its binomial
//// draws in its order from the same generator into the storage made once instead of std::vector<int> result(K, 0),
//// given as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/prob/binomial_rng.hpp>
#include <algorithm>

namespace nico {
namespace chunked_functions {

template <class RNG, typename T_beta>
inline const std::vector<int>& multinomial_logit_rng_into_storage_made_once(const T_beta& beta,
                                                                             const int N,
                                                                             RNG& rng) {

      static constexpr const char* function = "multinomial_logit_rng";
      const auto& beta_ref = stan::math::to_ref(beta);
      stan::math::check_finite(function, "Log-probabilities parameter", beta_ref);
      stan::math::check_nonnegative(function, "number of trials variables", N);
      const long K = static_cast<long>(beta_ref.size());
      //// (Stan's softmax of numbers, in the storage made once: a vector of size 0 is given back as it is)
      Eigen::Map<Eigen::Matrix<double, -1, 1>> theta(
          ::nico::auto_chunking::numbers_in_storage_made_once(std::max(K, 1L)), K);
      if (K > 0) {
            theta.array() = (beta_ref.array() - beta_ref.maxCoeff()).exp();
            const double sum_of_theta = theta.sum();
            theta.array() = theta.array() / sum_of_theta;
      }
      void* place_of_the_view = nullptr;
      int* const result = draws_in_storage_made_once<int>(static_cast<std::size_t>(K), place_of_the_view);
      for (long k = 0; k < K; ++k) result[k] = 0;
      double mass_left = 1.0;
      int n_left = N;
      for (int k = 0; n_left > 0 && k < theta.size(); ++k) {
            double p = theta.coeff(k) / mass_left;
            if (p > 1.0) {
                  p = 1.0;
            }
            result[k] = stan::math::binomial_rng(n_left, p, rng);
            n_left -= result[k];
            mass_left -= theta.coeff(k);
      }
      return view_of_the_draws(result, static_cast<std::size_t>(K), place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
