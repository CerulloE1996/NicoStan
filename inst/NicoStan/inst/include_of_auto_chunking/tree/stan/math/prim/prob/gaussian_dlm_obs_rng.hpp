#ifndef STAN_MATH_PRIM_PROB_GAUSSIAN_DLM_OBS_RNG_HPP
#define STAN_MATH_PRIM_PROB_GAUSSIAN_DLM_OBS_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gaussian_dlm_obs_rng.hpp>
#endif

namespace stan {
namespace math {
namespace internal {

/** \ingroup multivar_dists
 * Return a multivariate normal random variate with the given location
 * and covariance using the specified random number generator.
 *
 * No error checking or templating, takes the LDLT directly to avoid
 * recomputation. Can sample from semidefinite covariance matrices.
 *
 * @tparam RNG type of pseudo-random number generator
 * @param mu location parameter
 * @param S_ldlt Eigen::LDLT of covariance matrix, semidefinite is okay
 * @param rng random number generator
 *
 */
template <class RNG>
inline Eigen::Matrix<double, -1, 1> multi_normal_semidefinite_rng(
    const Eigen::Matrix<double, -1, 1> &mu, const Eigen::LDLT<Eigen::Matrix<double, -1, -1>> &S_ldlt,
    RNG &rng) {
  using boost::normal_distribution;
  using boost::variate_generator;

  variate_generator<RNG &, normal_distribution<>> std_normal_rng(
      rng, normal_distribution<>(0, 1));

  Eigen::Matrix<double, -1, 1> stddev = S_ldlt.vectorD().array().sqrt().matrix();
  size_t M = S_ldlt.vectorD().size();
  Eigen::Matrix<double, -1, 1> z(M);
  for (int i = 0; i < M; i++) {
    z(i) = stddev(i) * std_normal_rng();
  }

  Eigen::Matrix<double, -1, 1> Y
      = mu + (S_ldlt.transpositionsP().transpose() * (S_ldlt.matrixL() * z));
  // The inner paranthesis matter, transpositionsP() gives a
  // permutation matrix from pivoting and matrixL() gives a lower
  // triangular matrix. The types cannot be directly multiplied.

  return Y;
}

}  // namespace internal

/** \ingroup multivar_dists
 * Simulate random draw from Gaussian dynamic linear model (GDLM).
 * This distribution is equivalent to, for \f$t = 1:T\f$,
 * \f{eqnarray*}{
 * y_t & \sim N(F' \theta_t, V) \\
 * \theta_t & \sim N(G \theta_{t-1}, W) \\
 * \theta_0 & \sim N(m_0, C_0)
 * \f}
 *
 * @tparam RNG Type of pseudo-random number generator.
 * @param F A n x r matrix. The design matrix.
 * @param G A n x n matrix. The transition matrix.
 * @param V A r x r matrix. The observation covariance matrix.
 * @param W A n x n matrix. The state covariance matrix.
 * @param m0 A n x 1 matrix. The mean vector of the distribution
 * of the initial state.
 * @param C0 A n x n matrix. The covariance matrix of the distribution
 * of the initial state.
 * @param T a positive integer, how many timesteps to simulate.
 * @param rng Pseudo-random number generator.
 * @return A r x T matrix of simulated observations. Rows are
 * variables, columns are observations. First column is the state
 * after the first transition. Last column is the state after the last
 * transition. Initial state not returned.
 * @throw std::domain_error if a matrix is not symmetric or not
 * positive semi-definite. Or throw std::invalid_argument if a size is
 * wrong or any input is NaN or non-finite, or if T is not
 * positive. Require C0 in particular to be strictly positive
 * definite. V and W can be semidefinite.
 *
 */
template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the r x T draws given as a read-only Map of their block in the storage made once: functions/gaussian_dlm_obs_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<Eigen::Matrix<double, -1, -1>> gaussian_dlm_obs_rng(const Eigen::Matrix<double, -1, -1> &F,
#else
inline Eigen::Matrix<double, -1, -1> gaussian_dlm_obs_rng(const Eigen::Matrix<double, -1, -1> &F,
#endif
                                            const Eigen::Matrix<double, -1, -1> &G,
                                            const Eigen::Matrix<double, -1, -1> &V,
                                            const Eigen::Matrix<double, -1, -1> &W,
                                            const Eigen::Matrix<double, -1, 1> &m0,
                                            const Eigen::Matrix<double, -1, -1> &C0,
                                            const int T, RNG &rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<Eigen::Matrix<double, -1, -1>>::value) {
    return ::nico::chunked_functions::gaussian_dlm_obs_rng_into_storage_made_once(F, G, V, W, m0, C0, T, rng);
  } else {
  //// (no chunked route took this call: Stan's own whole body never runs on an r x T result bigger than
  ////  min(50, chunk_size) whilst an evaluation runs outside a chunk)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "gaussian_dlm_obs_rng", static_cast<long>(F.cols()) * static_cast<long>(T));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, -1> {
#endif

  static constexpr const char *function = "gaussian_dlm_obs_rng";

  int r = F.cols();  // number of variables
  int n = G.rows();  // number of states

  check_size_match(function, "rows of F", F.rows(), "rows of G", n);
  check_finite(function, "F", F);
  check_square(function, "G", G);
  check_finite(function, "G", G);
  check_size_match(function, "rows of V", V.rows(), "cols of F", r);
  check_finite(function, "V", V);
  check_positive(function, "V rows", V.rows());
  check_symmetric(function, "V", V);
  check_size_match(function, "rows of W", W.rows(), "rows of G", n);
  check_finite(function, "W", W);
  check_positive(function, "W rows", W.rows());
  check_symmetric(function, "W", W);
  check_size_match(function, "rows of W", W.rows(), "rows of G", n);
  check_size_match(function, "size of m0", m0.size(), "rows of G", n);
  check_finite(function, "m0", m0);
  check_size_match(function, "rows of C0", C0.rows(), "rows of G", n);
  check_finite(function, "C0", C0);
  check_positive(function, "C0 rows", C0.rows());
  check_symmetric(function, "C0", C0);
  check_positive(function, "T", T);

  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> V_ldlt = V.ldlt();
  check_pos_semidefinite(function, "V", V_ldlt);
  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> W_ldlt = W.ldlt();
  check_pos_semidefinite(function, "W", W_ldlt);
  Eigen::LDLT<Eigen::Matrix<double, -1, -1>> C0_ldlt = C0.ldlt();
  check_pos_semidefinite(function, "C0", C0_ldlt);

  Eigen::Matrix<double, -1, -1> y(r, T);
  Eigen::Matrix<double, -1, 1> theta_t
      = internal::multi_normal_semidefinite_rng(m0, C0_ldlt, rng);
  for (int t = 0; t < T; ++t) {
    theta_t = internal::multi_normal_semidefinite_rng(
        Eigen::Matrix<double, -1, 1>(G * theta_t), W_ldlt, rng);
    y.col(t) = internal::multi_normal_semidefinite_rng(
        Eigen::Matrix<double, -1, 1>(F.transpose() * theta_t), V_ldlt, rng);
  }
  return y;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(F), decltype(G), decltype(V), decltype(W), decltype(m0), decltype(C0), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gaussian_dlm_obs_rng>(F, G, V, W, m0, C0, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gaussian_dlm_obs_rng, false>(
          [](const auto&... nico_a) { return gaussian_dlm_obs_rng(nico_a...); }, F, G, V, W, m0, C0, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(F), decltype(G), decltype(V), decltype(W), decltype(m0), decltype(C0), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gaussian_dlm_obs_rng(nico_a...); }(F, G, V, W, m0, C0, rng));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (V given as its diagonal: the same read-only Map of the draws, V's diagonal matrix made in its block)
inline ::nico::chunked_functions::result_of_an_rng_t<Eigen::Matrix<double, -1, -1>>
#else
inline Eigen::Matrix<double, -1, -1>
#endif
gaussian_dlm_obs_rng(const Eigen::Matrix<double, -1, -1> &F, const Eigen::Matrix<double, -1, -1> &G,
                     const Eigen::Matrix<double, -1, 1> &V, const Eigen::Matrix<double, -1, -1> &W,
                     const Eigen::Matrix<double, -1, 1> &m0, const Eigen::Matrix<double, -1, -1> &C0,
                     const int T, RNG &rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<Eigen::Matrix<double, -1, -1>>::value) {
    return ::nico::chunked_functions::gaussian_dlm_obs_rng_into_storage_made_once(F, G, V.asDiagonal(), W, m0, C0, T, rng);
  } else {
  //// (the same stop for the overload with V given as its diagonal)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "gaussian_dlm_obs_rng", static_cast<long>(F.cols()) * static_cast<long>(T));
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, -1> {
#endif

  return gaussian_dlm_obs_rng(F, G, Eigen::Matrix<double, -1, -1>(V.asDiagonal()), W, m0, C0,
                              T, rng);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(F), decltype(G), decltype(V), decltype(W), decltype(m0), decltype(C0), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gaussian_dlm_obs_rng>(F, G, V, W, m0, C0, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gaussian_dlm_obs_rng, false>(
          [](const auto&... nico_a) { return gaussian_dlm_obs_rng(nico_a...); }, F, G, V, W, m0, C0, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(F), decltype(G), decltype(V), decltype(W), decltype(m0), decltype(C0), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gaussian_dlm_obs_rng(nico_a...); }(F, G, V, W, m0, C0, rng));
    } else {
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
