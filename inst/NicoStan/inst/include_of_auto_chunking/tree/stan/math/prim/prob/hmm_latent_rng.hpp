#ifndef STAN_MATH_PRIM_PROB_HMM_LATENT_RNG_HPP
#define STAN_MATH_PRIM_PROB_HMM_LATENT_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err/hmm_check.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/random.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/hmm_latent_rng.hpp>
#endif

namespace stan {
namespace math {

/**
 * For a hidden Markov model with observation y, hidden state x,
 * and parameters theta, generate samples from the posterior distribution
 * of the hidden states, x.
 * In this setting, the hidden states are discrete
 * and takes values over the finite space {1, ..., K}.
 * log_omegas is a matrix of observational densities, where
 * the (i, j)th entry corresponds to the density of the ith observation, y_i,
 * given x_i = j.
 * The transition matrix Gamma is such that the (i, j)th entry is the
 * probability that x_n = j given x_{n - 1} = i. The rows of Gamma are
 * simplexes.
 *
 * @tparam T_omega type of the log likelihood matrix
 * @tparam T_Gamma type of the transition matrix
 * @tparam T_rho type of the initial guess vector
 * @param[in] log_omegas log matrix of observational densities.
 * @param[in] Gamma transition density between hidden states.
 * @param[in] rho initial state
 * @param[in] rng random number generator
 * @return sample from the posterior distribution of the hidden states.
 * @throw `std::invalid_argument` if Gamma is not square, when we have
 *         at least one transition, or if the size of rho is not the
 *         number of rows of log_omegas.
 * @throw `std::domain_error` if rho is not a simplex and of the rows
 *         of Gamma are not a simplex (when there is at least one transition).
 */
template <typename T_omega, typename T_Gamma, typename T_rho, class RNG,
          require_all_eigen_t<T_omega, T_Gamma>* = nullptr,
          require_eigen_col_vector_t<T_rho>* = nullptr>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the hidden states given as a view of them in the storage made once: functions/hmm_latent_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<std::vector<int>> hmm_latent_rng(const T_omega& log_omegas,
#else
inline std::vector<int> hmm_latent_rng(const T_omega& log_omegas,
#endif
                                       const T_Gamma& Gamma, const T_rho& rho,
                                       RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_array_of_draws<std::vector<int>>::value) {
    return ::nico::chunked_functions::hmm_latent_rng_into_storage_made_once(log_omegas, Gamma, rho, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> std::vector<int> {
#endif

  int n_states = log_omegas.rows();
  int n_transitions = log_omegas.cols() - 1;

  Eigen::Matrix<double, -1, -1> omegas = value_of(log_omegas).array().exp();
  ref_type_t<decltype(value_of(rho))> rho_dbl = value_of(rho);
  ref_type_t<decltype(value_of(Gamma))> Gamma_dbl = value_of(Gamma);
  hmm_check(log_omegas, Gamma_dbl, rho_dbl, "hmm_latent_rng");

  Eigen::Matrix<double, -1, -1> alphas(n_states, n_transitions + 1);
  alphas.col(0) = omegas.col(0).cwiseProduct(rho_dbl);
  alphas.col(0) /= alphas.col(0).maxCoeff();

  for (int n = 0; n < n_transitions; ++n) {
    alphas.col(n + 1)
        = omegas.col(n + 1).cwiseProduct(Gamma_dbl.transpose() * alphas.col(n));
    alphas.col(n + 1) /= alphas.col(n + 1).maxCoeff();
  }

  Eigen::Matrix<double, -1, 1> beta = Eigen::Matrix<double, -1, 1>::Ones(n_states);

  // sample the last hidden state
  std::vector<int> hidden_states(n_transitions + 1);
  std::vector<double> probs(n_states);
  Eigen::Map<Eigen::Matrix<double, -1, 1>> probs_vec(probs.data(), n_states);
  probs_vec = alphas.col(n_transitions) / alphas.col(n_transitions).sum();
  boost::random::discrete_distribution<> cat_hidden(probs);
  hidden_states[n_transitions] = cat_hidden(rng) + stan::error_index::value;

  for (int n = n_transitions; n-- > 0;) {
    // Sample the nth hidden state conditional on (n + 1)st hidden state.
    // Subtract error_index in order to use C++ index.
    int last_hs = hidden_states[n + 1] - stan::error_index::value;

    probs_vec = alphas.col(n).cwiseProduct(Gamma_dbl.col(last_hs))
                * beta(last_hs) * omegas(last_hs, n + 1);

    probs_vec /= probs_vec.sum();

    // discrete_distribution produces samples in [0, K), so
    // we need to add 1 to generate over [1, K).
    boost::random::discrete_distribution<> cat_hidden(probs);
    hidden_states[n] = cat_hidden(rng) + stan::error_index::value;

    // update backwards state
    beta = Gamma_dbl * (omegas.col(n + 1).cwiseProduct(beta));
    beta /= beta.maxCoeff();
  }

  return hidden_states;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(log_omegas), decltype(Gamma), decltype(rho), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hmm_latent_rng>(log_omegas, Gamma, rho, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_hmm_latent_rng, false>(
          [](const auto&... nico_a) { return hmm_latent_rng(nico_a...); }, log_omegas, Gamma, rho, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(log_omegas), decltype(Gamma), decltype(rho), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return hmm_latent_rng(nico_a...); }(log_omegas, Gamma, rho, rng));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<T_omega, T_Gamma, T_rho>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("hmm_latent_rng", std::max(std::max(::nico::chunked_functions::elements_of_an_operand(log_omegas), ::nico::chunked_functions::elements_of_an_operand(Gamma)), ::nico::chunked_functions::elements_of_an_operand(rho)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
