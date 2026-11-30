#ifndef STAN_MATH_PRIM_PROB_DISCRETE_RANGE_CDF_HPP
#define STAN_MATH_PRIM_PROB_DISCRETE_RANGE_CDF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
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

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/discrete_range_cdf_declared.hpp>
#endif

namespace stan {
namespace math {

/** \ingroup prob_dists
 * Return the CDF of a discrete range distribution for the given y,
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
 * @return The CDF evaluated at the specified arguments. If containers are
 * supplied, returns the product of the CDFs.
 * @throw std::domain_error if upper is smaller than lower.
 * @throw std::invalid_argument if non-scalar arguments are of different
 * sizes.
 */
template <typename T_y, typename T_lower, typename T_upper>
double discrete_range_cdf(const T_y& y, const T_lower& lower,
                          const T_upper& upper) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/discrete_range_cdf.hpp: rows more than min(50, chunk_size); y, lower
  ////  and upper each an int or an array of ints, read in place; no var operand)
  if constexpr ((std::is_same<std::decay_t<T_y>, int>::value
                 || std::is_same<std::decay_t<T_y>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_lower>, int>::value
                    || std::is_same<std::decay_t<T_lower>, std::vector<int>>::value)
                && (std::is_same<std::decay_t<T_upper>, int>::value
                    || std::is_same<std::decay_t<T_upper>, std::vector<int>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(max_size(y, lower, upper)))) {
      return ::nico::chunked_functions::discrete_range_cdf_by_chunks(y, lower, upper);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("discrete_range_cdf",
                                                                static_cast<long>(max_size(y, lower, upper)));
  auto nico_body_of_the_call = [&]() -> double {
#endif

  static constexpr const char* function = "discrete_range_cdf";
  check_consistent_sizes(function, "Lower bound parameter", lower,
                         "Upper bound parameter", upper);
  check_greater_or_equal(function, "Upper bound parameter", upper, lower);

  if (size_zero(y, lower, upper)) {
    return 1;
  }

  scalar_seq_view<T_y> y_vec(y);
  scalar_seq_view<T_lower> lower_vec(lower);
  scalar_seq_view<T_upper> upper_vec(upper);
  size_t N = max_size(y, lower, upper);

  for (size_t n = 0; n < N; ++n) {
    const int y_dbl = y_vec[n];
    if (y_dbl < lower_vec[n]) {
      return 0;
    }
  }

  double cdf(1.0);
#ifdef NICOSTAN_THE_WHOLE_LOOP_BLOCK_OF_BEFORE_THE_ONE_DENSITY_DESIGN
  //// (BL1: the block of before the one density design, left here unused, as normal_lpdf.hpp:86-88; never defined, so
  ////  never compiled, and stock's body runs)
  if (::nico::auto_chunking::buffers_go_on_the_arena()
      && ::nico::auto_chunking::more_than_one_chunk()
      && !::nico::auto_chunking::inside_a_chunk()) {
    constexpr bool bounds_scalar
        = !is_vector<T_lower>::value && !is_vector<T_upper>::value;
    const double lower_s = bounds_scalar ? static_cast<double>(lower_vec[0]) : 0.0;
    const double upper_s = bounds_scalar ? static_cast<double>(upper_vec[0]) : 0.0;
    const double inv_span_s
        = bounds_scalar ? (1.0 / (upper_s - lower_s + 1.0)) : 0.0;
    for (size_t n = 0; n < N; n++) {
      const double y_dbl = y_vec[n];
      const double upper_dbl
          = bounds_scalar ? upper_s : static_cast<double>(upper_vec[n]);
      if (y_dbl <= upper_dbl) {
        if constexpr (bounds_scalar) {
          cdf *= (y_dbl - lower_s + 1.0) * inv_span_s;
        } else {
          const double lower_dbl = static_cast<double>(lower_vec[n]);
          cdf *= (y_dbl - lower_dbl + 1.0) / (upper_dbl - lower_dbl + 1.0);
        }
      }
    }
    return cdf;
  }
#endif
  for (size_t n = 0; n < N; n++) {
    const double y_dbl = y_vec[n];
    if (y_dbl <= upper_vec[n]) {
      const double lower_dbl = lower_vec[n];
      const double upper_dbl = upper_vec[n];
      cdf *= (y_dbl - lower_dbl + 1) / (upper_dbl - lower_dbl + 1);
    }
  }
  return cdf;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(lower), decltype(upper)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_cdf>(y, lower, upper)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_discrete_range_cdf, false>(
          [](const auto&... nico_a) { return discrete_range_cdf(nico_a...); }, y, lower, upper);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(lower), decltype(upper)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return discrete_range_cdf(nico_a...); }(y, lower, upper));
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
