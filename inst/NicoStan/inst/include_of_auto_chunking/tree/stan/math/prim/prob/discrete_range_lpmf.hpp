#ifndef STAN_MATH_PRIM_PROB_DISCRETE_RANGE_LPMF_HPP
#define STAN_MATH_PRIM_PROB_DISCRETE_RANGE_LPMF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/discrete_range_lpmf_declared.hpp>
#include <vector>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return the log PMF of a discrete range for the given y, lower and upper
 * bound (all integers).
 *
 \f{eqnarray*}{
   y &\sim& \mbox{\sf{discrete\_range}}(lower, upper) \\
     \log(p (y \, |\, lower, upper))
        &=& \log \left( \frac{1}{upper - lower + 1} \right) \\
        &=& -\log (upper - lower + 1)
 \f}
 *
 * `lower` and `upper` can each be a scalar or a one-dimensional container.
 * Any container arguments must be the same size.
 *
 * @tparam T_y type of scalar, either int or std::vector<int>
 * @tparam T_lower type of lower bound, either int or std::vector<int>
 * @tparam T_upper type of upper bound, either int or std::vector<int>
 *
 * @param y integer random variable
 * @param lower integer lower bound
 * @param upper integer upper bound
 * @return Log probability. If containers are supplied, returns the log sum
 * of the probabilities.
 * @throw std::domain_error if upper is smaller than lower.
 * @throw std::invalid_argument if non-scalar arguments are of different
 * sizes.
 */
template <bool propto, typename T_y, typename T_lower, typename T_upper>
double discrete_range_lpmf(const T_y& y, const T_lower& lower,
                           const T_upper& upper) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/discrete_range_lpmf.hpp: rows more than min(50, chunk_size); every
  ////  operand an int or an array of ints, read in place)
  if constexpr ((std::is_same<std::decay_t<T_y>, int>::value || std::is_same<std::decay_t<T_y>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_lower>, int>::value
                    || std::is_same<std::decay_t<T_lower>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_upper>, int>::value
                    || std::is_same<std::decay_t<T_upper>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, lower, upper)))) {
      return ::nico::chunked_functions::discrete_range_lpmf_by_chunks<propto>(y, lower, upper);
    }
  }
  auto nico_body_of_the_call = [&]() -> double {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  //// (cut SB5: only when stock's body makes something, its own include_summand test; under propto an all-data call
  ////  returns 0 and is never stopped)
  if constexpr (include_summand<propto>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("discrete_range_lpmf", static_cast<long>(max_size(y, lower, upper)));
  }
#endif

  using std::log;
  static constexpr const char* function = "discrete_range_lpmf";
  check_not_nan(function, "Random variable", y);
  check_consistent_sizes(function, "Lower bound parameter", lower,
                         "Upper bound parameter", upper);
  check_greater_or_equal(function, "Upper bound parameter", upper, lower);

  if (size_zero(y, lower, upper)) {
    return 0.0;
  }
  if (!include_summand<propto>::value) {
    return 0.0;
  }

  scalar_seq_view<T_y> y_vec(y);
  scalar_seq_view<T_lower> lower_vec(lower);
  scalar_seq_view<T_upper> upper_vec(upper);
  size_t size_lower_upper = max_size(lower, upper);
  size_t N = max_size(y, lower, upper);

  for (size_t n = 0; n < N; ++n) {
    const double y_dbl = y_vec.val(n);
    if (y_dbl < lower_vec.val(n) || y_dbl > upper_vec.val(n)) {
      return LOG_ZERO;
    }
  }

#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    double logp(0.0);
    if (size_lower_upper == 1) {
      logp = -log(upper_vec.val(0) - lower_vec.val(0) + 1.0)
             * static_cast<double>(N);
    } else {
      for (size_t n = 0; n < N; n++) {
        logp -= log(upper_vec.val(n) - lower_vec.val(n) + 1.0);
      }
    }
    return logp;
  }
#endif

  VectorBuilder<true, double, T_lower, T_upper> log_upper_minus_lower(
      size_lower_upper);

  for (size_t i = 0; i < size_lower_upper; i++) {
    const double lower_dbl = lower_vec.val(i);
    const double upper_dbl = upper_vec.val(i);
    log_upper_minus_lower[i] = log(upper_dbl - lower_dbl + 1);
  }

  double logp(0.0);
  for (size_t n = 0; n < N; n++) {
    logp -= log_upper_minus_lower[n];
  }

  return logp;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lower), decltype(upper)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_lpmf>(y, lower, upper)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_lpmf, propto>(
          [](const auto&... nico_a) { return discrete_range_lpmf<propto>(nico_a...); }, y, lower, upper);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lower), decltype(upper)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return discrete_range_lpmf<propto>(nico_a...); }(y, lower, upper));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T_y, typename T_lower, typename T_upper>
inline double discrete_range_lpmf(const T_y& y, const T_lower& lower,
                                  const T_upper& upper) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (operands its own file takes: straight to discrete_range_lpmf<false>, whose entry runs them chunk by chunk)
  if constexpr ((std::is_same<std::decay_t<T_y>, int>::value || std::is_same<std::decay_t<T_y>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_lower>, int>::value
                    || std::is_same<std::decay_t<T_lower>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_upper>, int>::value
                    || std::is_same<std::decay_t<T_upper>, std::vector<int>>::value)) {
    return discrete_range_lpmf<false>(y, lower, upper);
  }
  auto nico_body_of_the_call = [&]() -> double {
#endif

  return discrete_range_lpmf<false>(y, lower, upper);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lower), decltype(upper)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_lpmf>(y, lower, upper)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_lpmf, false>(
          [](const auto&... nico_a) { return discrete_range_lpmf(nico_a...); }, y, lower, upper);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lower), decltype(upper)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return discrete_range_lpmf(nico_a...); }(y, lower, upper));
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
