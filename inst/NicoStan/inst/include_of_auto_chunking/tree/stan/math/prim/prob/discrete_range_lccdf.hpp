#ifndef STAN_MATH_PRIM_PROB_DISCRETE_RANGE_LCCDF_HPP
#define STAN_MATH_PRIM_PROB_DISCRETE_RANGE_LCCDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/discrete_range_lccdf_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/max_size.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_zero.hpp>
#include <cmath>

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return the log CCDF of a discrete range distribution for the given y,
 * lower and upper bounds (all integers).
 *
 * `y`, `lower` and `upper` can each be a scalar or a one-dimensional container.
 * Any container arguments must be the same size.
 *
 * @tparam T_y type of scalar, either int or std::vector<int>
 * @tparam T_lower type of lower bound, either int or std::vector<int>
 * @tparam T_upper type of upper bound, either int or std::vector<int>
 *
 * @param y integer random variable
 * @param lower integer lower bound
 * @param upper integer upper bound
 * @return The log CCDF evaluated at the specified arguments. If containers are
 * supplied, returns the sum of the log CCDFs.
 * @throw std::domain_error if upper is smaller than lower.
 * @throw std::invalid_argument if non-scalar arguments are of different
 * sizes.
 */
template <typename T_y, typename T_lower, typename T_upper>
double discrete_range_lccdf(const T_y& y, const T_lower& lower,
                            const T_upper& upper) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/discrete_range_lccdf.hpp: rows more than min(50, chunk_size);
  ////  every operand is integer data, so there is no var operand to gate on)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, lower, upper)))) {
    return ::nico::chunked_functions::discrete_range_lccdf_by_chunks(y, lower, upper);
  }
  auto nico_body_of_the_call = [&]() -> double {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("discrete_range_lccdf", static_cast<long>(max_size(y, lower, upper)));
#endif

  static constexpr const char* function = "discrete_range_lccdf";
  check_consistent_sizes(function, "Lower bound parameter", lower,
                         "Upper bound parameter", upper);
  check_greater_or_equal(function, "Upper bound parameter", upper, lower);

  if (size_zero(y, lower, upper)) {
    return 0;
  }

  scalar_seq_view<T_y> y_vec(y);
  scalar_seq_view<T_lower> lower_vec(lower);
  scalar_seq_view<T_upper> upper_vec(upper);
  size_t N = max_size(y, lower, upper);

  for (size_t n = 0; n < N; ++n) {
    const int y_dbl = y_vec[n];
    if (y_dbl >= upper_vec[n]) {
      return LOG_ZERO;
    }
  }

  double ccdf(0.0);
#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool bounds_scalar
        = !is_vector<T_lower>::value && !is_vector<T_upper>::value;
    const int lower_s = bounds_scalar ? lower_vec[0] : 0;
    const int upper_s = bounds_scalar ? upper_vec[0] : 0;
    const double log_span_s
        = bounds_scalar ? std::log(upper_s - lower_s + 1) : 0.0;
    for (size_t n = 0; n < N; n++) {
      const int y_dbl = y_vec[n];
      const int lower_dbl = bounds_scalar ? lower_s : lower_vec[n];
      if (y_dbl >= lower_dbl) {
        if constexpr (bounds_scalar) {
          ccdf += std::log(upper_s - y_dbl) - log_span_s;
        } else {
          const int upper_dbl = upper_vec[n];
          ccdf += std::log(upper_dbl - y_dbl)
                  - std::log(upper_dbl - lower_dbl + 1);
        }
      }
    }
    return ccdf;
  }
#endif
  for (size_t n = 0; n < N; n++) {
    const int y_dbl = y_vec[n];
    if (y_dbl >= lower_vec[n]) {
      const int lower_dbl = lower_vec[n];
      const int upper_dbl = upper_vec[n];
      ccdf += log(upper_dbl - y_dbl) - log(upper_dbl - lower_dbl + 1);
    }
  }
  return ccdf;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lower), decltype(upper)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_lccdf>(y, lower, upper)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_lccdf, false>(
          [](const auto&... nico_a) { return discrete_range_lccdf(nico_a...); }, y, lower, upper);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lower), decltype(upper)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return discrete_range_lccdf(nico_a...); }(y, lower, upper));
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
