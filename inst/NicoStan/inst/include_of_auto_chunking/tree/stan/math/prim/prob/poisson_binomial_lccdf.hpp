#ifndef STAN_MATH_PRIM_PROB_POISSON_BINOMIAL_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_POISSON_BINOMIAL_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/poisson_binomial_log_probs.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_2_of_autochunking_2.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Returns the log CCDF for the Poisson-binomial distribution evaluated at the
 * specified number of successes and probabilities of successes.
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
return_type_t<T_theta> poisson_binomial_lccdf(const T_y& y,
                                              const T_theta& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/poisson_binomial_lccdf.hpp: trials or counts more than
  ////  min(50, chunk_size); one vector theta, the counts read in place)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_theta>::value
                && stan::is_eigen_vector<std::decay_t<T_theta>>::value
                && ::nico::chunked_functions::counts_read_in_place<T_y>::value) {
    if (::nico::chunked_functions::runs_by_chunks(
            std::max(static_cast<long>(theta.size()), static_cast<long>(stan::math::size(y))))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::poisson_binomial_lccdf_by_chunks<propto>(y, theta);
    }
  }
  //// (cut SB6 (2), cdb946f3's 01:0x: the stop inside the body, as gumbel_lpdf's, so a call the every_call route
  ////  below takes is never stopped; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_theta> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; agent 095)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_binomial_lccdf",
                                                                std::max(static_cast<long>(theta.size()),
                                                                         static_cast<long>(stan::math::size(y))));
#endif

  static constexpr const char* function = "poisson_binomial_lccdf";

  auto size_theta = size_mvt(theta);
  if (size_theta > 1) {
    check_consistent_sizes(function, "Successes variables", y,
                           "Probability parameters", theta);
  }

  auto max_sz = std::max(stan::math::size(y), size_mvt(theta));
  scalar_seq_view<T_y> y_vec(y);
  vector_seq_view<T_theta> theta_vec(theta);

  for (size_t i = 0; i < max_sz; ++i) {
    check_bounded(function, "Successes variable", y_vec[i], 0,
                  theta_vec[i].size());
    check_finite(function, "Probability parameters", theta_vec.val(i));
    check_bounded(function, "Probability parameters", theta_vec.val(i), 0.0,
                  1.0);
  }

  return_type_t<T_theta> lccdf = 0.0;
  for (size_t i = 0; i < max_sz; ++i) {
    if (stan::math::size(theta_vec[i]) == 1) {
      if (y_vec[i] == 0) {
        lccdf += log(theta_vec[i][0]);
      } else {
        lccdf -= stan::math::INFTY;
      }
    } else {
      auto x = log1m_exp(
          log_sum_exp(poisson_binomial_log_probs(y_vec[i], theta_vec[i])));
      lccdf += x;
    }
  }
  return lccdf;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lccdf>(y, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lccdf, propto>(
          [](const auto&... nico_a) { return poisson_binomial_lccdf<propto>(nico_a...); }, y, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_binomial_lccdf<propto>(nico_a...); }(y, theta));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_theta>
return_type_t<T_theta> poisson_binomial_lccdf(const T_y& y,
                                              const T_theta& theta) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the same entry in the overload stanc calls, before the engine's route can take the call)
  if constexpr (::nico::chunked_functions::takes_plain_operands<T_theta>::value
                && stan::is_eigen_vector<std::decay_t<T_theta>>::value
                && ::nico::chunked_functions::counts_read_in_place<T_y>::value) {
    if (::nico::chunked_functions::runs_by_chunks(
            std::max(static_cast<long>(theta.size()), static_cast<long>(stan::math::size(y))))
        && ::nico::chunked_functions::rows_are_read_by_chunks(theta)) {
      return ::nico::chunked_functions::poisson_binomial_lccdf_by_chunks<false>(y, theta);
    }
  }
  //// (cut SB6 (2), cdb946f3's 01:0x: the stop inside the body, as gumbel_lpdf's, so a call the every_call route
  ////  below takes is never stopped; it stood before the lambda)
  auto nico_body_of_the_call = [&]() -> return_type_t<T_theta> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; agent 095)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("poisson_binomial_lccdf",
                                                                std::max(static_cast<long>(theta.size()),
                                                                         static_cast<long>(stan::math::size(y))));
#endif

  return poisson_binomial_lccdf<false>(y, theta);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(theta)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lccdf>(y, theta)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_poisson_binomial_lccdf, false>(
          [](const auto&... nico_a) { return poisson_binomial_lccdf(nico_a...); }, y, theta);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(theta)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return poisson_binomial_lccdf(nico_a...); }(y, theta));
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
