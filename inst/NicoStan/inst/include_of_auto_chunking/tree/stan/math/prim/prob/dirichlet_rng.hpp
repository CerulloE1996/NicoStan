#ifndef STAN_MATH_PRIM_PROB_DIRICHLET_RNG_HPP
#define STAN_MATH_PRIM_PROB_DIRICHLET_RNG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/random/gamma_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <boost/random/variate_generator.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/dirichlet_rng.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup multivar_dists
 * Return a draw from a Dirichlet distribution with specified
 * parameters and pseudo-random number generator.
 *
 * For prior counts greater than zero, the usual algorithm that
 * draws gamma variates and normalizes is used.
 *
 * For prior counts less than zero (i.e., parameters with value
 * less than one), a log-scale version of the following algorithm
 * is used to deal with underflow:
 *
 * <blockquote>
 * G. Marsaglia and W. Tsang. A simple method for generating gamma
 * variables. ACM Transactions on Mathematical Software.
 * 26(3):363--372, 2000.
 * </blockquote>
 *
 * @tparam RNG type of pseudo-random number generator
 * @param alpha Prior count (plus 1) parameter for Dirichlet.
 * @param rng Pseudo-random number generator.
 */
template <class RNG>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the K draws given as a view of them in the storage made once: functions/dirichlet_rng.hpp)
inline ::nico::chunked_functions::result_of_an_rng_t<Eigen::Matrix<double, -1, 1>> dirichlet_rng(
#else
inline Eigen::Matrix<double, -1, 1> dirichlet_rng(
#endif
    const Eigen::Matrix<double, -1, 1>& alpha, RNG& rng) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_functions::is_an_eigen_of_draws<Eigen::Matrix<double, -1, 1>>::value) {
    return ::nico::chunked_functions::dirichlet_rng_into_storage_made_once(alpha, rng);
  } else {
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, 1> {
#endif

  using boost::gamma_distribution;
  using boost::variate_generator;
  using boost::random::uniform_real_distribution;
  using std::exp;
  using std::log;

  // separate algorithm if any parameter is less than 1
  if (alpha.minCoeff() < 1) {
    variate_generator<RNG&, uniform_real_distribution<> > uniform_rng(
        rng, uniform_real_distribution<>(0.0, 1.0));
    Eigen::Matrix<double, -1, 1> log_y(alpha.size());
    for (int i = 0; i < alpha.size(); ++i) {
      variate_generator<RNG&, gamma_distribution<> > gamma_rng(
          rng, gamma_distribution<>(alpha(i) + 1, 1));
      double log_u = log(uniform_rng());
      log_y(i) = log(gamma_rng()) + log_u / alpha(i);
    }
    double log_sum_y = log_sum_exp(log_y);
    Eigen::Matrix<double, -1, 1> theta(alpha.size());
    for (int i = 0; i < alpha.size(); ++i) {
      theta(i) = exp(log_y(i) - log_sum_y);
    }
    return theta;
  }

  // standard normalized gamma algorithm
  Eigen::Matrix<double, -1, 1> y(alpha.rows());
  for (int i = 0; i < alpha.rows(); i++) {
    variate_generator<RNG&, gamma_distribution<> > gamma_rng(
        rng, gamma_distribution<>(alpha(i, 0), 1e-7));
    y(i) = gamma_rng();
  }
  return y / y.sum();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(alpha), decltype(rng)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_rng>(alpha, rng)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dirichlet_rng, false>(
          [](const auto&... nico_a) { return dirichlet_rng(nico_a...); }, alpha, rng);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(alpha), decltype(rng)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dirichlet_rng(nico_a...); }(alpha, rng));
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
