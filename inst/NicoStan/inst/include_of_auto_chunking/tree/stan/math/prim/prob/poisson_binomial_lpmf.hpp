#ifndef STAN_MATH_PRIM_PROB_POISSON_BINOMIAL_LPMF_HPP
#define STAN_MATH_PRIM_PROB_POISSON_BINOMIAL_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/poisson_binomial_lpmf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/poisson_binomial_log_probs.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log PMF for the Poisson-binomial distribution evaluated at an
 * specified array of numbers of successes and probabilities of successes.
 *
 * @tparam T_y type of number of successes parameter
 * @tparam T_theta type of chance of success parameters
 * @param y input scalar, vector, or nested vector of numbers of successes
 * @param theta array of chances of success parameters
 * @return sum of log probabilities
 * @throw std::domain_error if y is out of bounds
 * @throw std::domain_error if theta is not a valid vector of probabilities
 * @throw std::invalid_argument If y and theta are different lengths
 */
template <bool propto, typename T_y, typename T_theta>
return_type_t<T_theta> poisson_binomial_lpmf(const T_y& y,
                                             const T_theta& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/poisson_binomial_lpmf.hpp: one column of vars of more than
  ////  min(50, chunk_size) trials; the counts, one int or an array of ints, read in place)
  if constexpr (std::is_same<std::decay_t<T_theta>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                && (std::is_same<std::decay_t<T_y>, int>::value
                    || std::is_same<std::decay_t<T_y>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(theta.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::poisson_binomial_lpmf_by_chunks<propto>(y, theta);
    }
  }
  //// (cut SB6 (2), cdb946f3's 01:0x: the stop inside the body, as gumbel_lpdf's, so a call the every_call route
  ////  below takes is never stopped; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_theta> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_binomial_lpmf",
                                                                static_cast<long>(size_mvt(theta) > 0
                                                                                      ? size_mvt(theta) * vector_seq_view<T_theta>(theta)[0].size()
                                                                                      : 0));
#endif

  static constexpr const char* function = "poisson_binomial_lpmf";

  auto size_theta = size_mvt(theta);
  if (size_theta > 1) {
    check_consistent_sizes(function, "Successes variables", y,
                           "Probability parameters", theta);
  }

  auto max_sz = std::max(stan::math::size(y), size_theta);
  scalar_seq_view<T_y> y_vec(y);
  vector_seq_view<T_theta> theta_vec(theta);

  for (size_t i = 0; i < max_sz; ++i) {
    check_bounded(function, "Successes variable", y_vec[i], 0,
                  theta_vec[i].size());
    check_finite(function, "Probability parameters", theta_vec.val(i));
    check_bounded(function, "Probability parameters", theta_vec.val(i), 0.0,
                  1.0);
  }

  return_type_t<T_theta> log_prob = 0.0;
  for (size_t i = 0; i < max_sz; ++i) {
    auto x = poisson_binomial_log_probs(y_vec[i], theta_vec[i]);
    log_prob += x(y_vec[i]);
  }

  return log_prob;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lpmf>(y, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lpmf, propto>(
          [](const auto&... nico_a) { return poisson_binomial_lpmf<propto>(nico_a...); }, y, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_binomial_lpmf<propto>(nico_a...); }(y, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_theta>
return_type_t<T_theta> poisson_binomial_lpmf(const T_y& y,
                                             const T_theta& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T_theta> {
#endif

  return poisson_binomial_lpmf<false>(y, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lpmf>(y, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lpmf, false>(
          [](const auto&... nico_a) { return poisson_binomial_lpmf(nico_a...); }, y, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_binomial_lpmf(nico_a...); }(y, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
