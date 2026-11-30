#pragma once
//// hmm_latent_rng, its K x (N + 1) matrices of omegas and alphas, its K numbers of beta and probs and its N + 1 hidden
//// states in the storage made once (functions/draws_of_an_rng_in_storage_made_once.hpp; numbers_in_storage_made_once,
//// as place_of_held_numbers holds a matrix, stan/math/prim/fun/numbers_held_in_the_storage_made_once.hpp:49): Stan's own
//// body of stan/math/prim/prob/hmm_latent_rng.hpp (the tree's own header, its body below the gate), its check, its
//// forward pass and its backward draws in its order from the same generator, the matrices and vectors as maps of the
//// storage made once instead of the Eigen objects and std::vectors Stan makes (boost's discrete_distribution given the
//// same K probabilities as an iterator range); the hidden states given as a view.
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <stan/math/prim/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err/hmm_check.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <boost/random.hpp>
#include <vector>

namespace nico {
namespace chunked_functions {

template <typename T_omega, typename T_Gamma, typename T_rho, class RNG>
inline const std::vector<int>& hmm_latent_rng_into_storage_made_once(const T_omega& log_omegas,
                                                                      const T_Gamma& Gamma,
                                                                      const T_rho& rho,
                                                                      RNG& rng) {

      const int n_states = log_omegas.rows();
      const int n_transitions = log_omegas.cols() - 1;
      const long elements = static_cast<long>(n_states) * static_cast<long>(n_transitions + 1);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> omegas{::nico::auto_chunking::numbers_in_storage_made_once(elements),
                                                       n_states, n_transitions + 1};
      omegas = stan::math::value_of(log_omegas).array().exp().matrix();
      stan::ref_type_t<decltype(stan::math::value_of(rho))> rho_dbl = stan::math::value_of(rho);
      stan::ref_type_t<decltype(stan::math::value_of(Gamma))> Gamma_dbl = stan::math::value_of(Gamma);
      stan::math::hmm_check(log_omegas, Gamma_dbl, rho_dbl, "hmm_latent_rng");

      Eigen::Map<Eigen::Matrix<double, -1, -1>> alphas{::nico::auto_chunking::numbers_in_storage_made_once(elements),
                                                       n_states, n_transitions + 1};
      alphas.col(0) = omegas.col(0).cwiseProduct(rho_dbl);
      alphas.col(0) /= alphas.col(0).maxCoeff();
      for (int n = 0; n < n_transitions; ++n) {
            alphas.col(n + 1) = omegas.col(n + 1).cwiseProduct(Gamma_dbl.transpose() * alphas.col(n));
            alphas.col(n + 1) /= alphas.col(n + 1).maxCoeff();
      }

      Eigen::Map<Eigen::Matrix<double, -1, 1>> beta{::nico::auto_chunking::numbers_in_storage_made_once(n_states),
                                                    n_states};
      beta.setOnes();

      //// (Stan's own: sample the last hidden state)
      void* place_of_the_view = nullptr;
      int* const hidden_states = draws_in_storage_made_once<int>(static_cast<std::size_t>(n_transitions + 1),
                                                                 place_of_the_view);
      double* const probs = ::nico::auto_chunking::numbers_in_storage_made_once(n_states);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> probs_vec{probs, n_states};
      probs_vec = alphas.col(n_transitions) / alphas.col(n_transitions).sum();
      boost::random::discrete_distribution<> cat_last{probs, probs + n_states};
      hidden_states[n_transitions] = cat_last(rng) + stan::error_index::value;

      for (int n = n_transitions; n-- > 0;) {
            //// (Stan's own: sample the nth hidden state conditional on the (n + 1)st; error_index off for C++ index)
            const int last_hs = hidden_states[n + 1] - stan::error_index::value;
            probs_vec = alphas.col(n).cwiseProduct(Gamma_dbl.col(last_hs)) * beta(last_hs) * omegas(last_hs, n + 1);
            probs_vec /= probs_vec.sum();
            boost::random::discrete_distribution<> cat_hidden{probs, probs + n_states};
            hidden_states[n] = cat_hidden(rng) + stan::error_index::value;
            //// (Stan's own: update backwards state)
            beta = Gamma_dbl * (omegas.col(n + 1).cwiseProduct(beta));
            beta /= beta.maxCoeff();
      }

      return view_of_the_draws(hidden_states, static_cast<std::size_t>(n_transitions + 1), place_of_the_view);

}

}  // namespace chunked_functions
}  // namespace nico
