#pragma once
//// discrete_range_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/discrete_range_lpmf.hpp, term for term and in its order, without
//// the VectorBuilder of log(upper - lower + 1) Stan makes (size max_size(lower, upper)). Every operand is integer data
//// (an int or an array of ints), read in place chunk by chunk (an Eigen map of the chunk's ints); the value is a number
//// and there are no partials, so there is no node. Each chunk runs Stan's tests (upper >= lower; y outside [lower,
//// upper] gives LOG_ZERO) and adds -log(upper - lower + 1) of its rows. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_lower, typename T_upper>
double discrete_range_lpmf_by_chunks(const T_y& y,
                                     const T_lower& lower,
                                     const T_upper& upper) {

      using stan::math::include_summand;
      static constexpr const char* function = "discrete_range_lpmf";
      //// (Stan's check_not_nan of y: an int is never nan)
      stan::math::check_consistent_sizes(function, "Lower bound parameter", lower, "Upper bound parameter", upper);
      const long R = static_cast<long>(stan::math::max_size(y, lower, upper));
      constexpr long bytes_of_a_row
          = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_lower>() + bytes_of_a_row_of<T_upper>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the ints of a chunk, as Stan's scalar_seq_view reads them: a scalar its number, an array of ints an Eigen map
      ////  of the chunk's ints, where they are)
      const auto ints_of_the_chunk = [](const auto& x, const long s, const long m) {
            if constexpr (std::is_integral<std::decay_t<decltype(x)>>::value) {
                  return static_cast<int>(x);
            } else {
                  return Eigen::Map<const Eigen::Array<int, -1, 1>>(x.data() + s, m);
            }
      };
      const auto as_numbers = [](const auto& x) {
            if constexpr (std::is_integral<std::decay_t<decltype(x)>>::value) {
                  return static_cast<double>(x);
            } else {
                  return x.template cast<double>();
            }
      };
      bool every_row_checks = true;
      bool a_row_is_outside = false;
      double logp = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            const auto y_c = ints_of_the_chunk(y, s, m);
            const auto lower_c = ints_of_the_chunk(lower, s, m);
            const auto upper_c = ints_of_the_chunk(upper, s, m);
            //// (Stan's check_greater_or_equal(upper, lower), then its test of y in [lower, upper])
            every_row_checks = every_row_checks && every_one_of(upper_c >= lower_c);
            a_row_is_outside = a_row_is_outside || any_one_of((y_c < lower_c) || (y_c > upper_c));
            //// (Stan's logp -= log(upper - lower + 1) for each row)
            logp -= sum_of_the_chunk(log_of(as_numbers(upper_c) - as_numbers(lower_c) + 1.0), m);
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operands throws Stan's message)
            stan::math::check_greater_or_equal(function, "Upper bound parameter", upper, lower);
      }
      if (R == 0) {
            return 0.0;
      }
      if constexpr (!include_summand<propto>::value) {
            return 0.0;
      }
      if (a_row_is_outside) {
            return stan::math::LOG_ZERO;
      }
      return logp;

}

}  // namespace chunked_functions
}  // namespace nico
