#pragma once
//// discrete_range_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/discrete_range_cdf.hpp (its stock body), in its order. Every
//// operand is integer data (an int or an array of ints), read in place and never stored; the value is a number, so
//// there are no partials and no node. One pass over the chunks (the calculator's chunk length): Stan's check that
//// upper >= lower, its first loop (a y below lower returns 0) and its product of (y - lower + 1) / (upper - lower + 1)
//// over the rows with y <= upper. Stan's own check runs on the whole operands only when a row failed, so a bad row
//// throws Stan's message; Stan's return of 0 for a y below lower comes after the check, as in stock. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/discrete_range_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_lower, typename T_upper>
double discrete_range_cdf_by_chunks(const T_y& y,
                                    const T_lower& lower,
                                    const T_upper& upper) {

      static constexpr const char* function = "discrete_range_cdf";
      stan::math::check_consistent_sizes(function, "Lower bound parameter", lower, "Upper bound parameter", upper);
      if (stan::math::size_zero(y, lower, upper)) {
            return 1;
      }
      const long R = static_cast<long>(stan::math::max_size(y, lower, upper));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_lower>()
          + bytes_of_a_row_of<T_upper>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      double cdf(1.0);
      bool every_row_checks = true;
      bool a_y_is_below_lower = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long n = s; n < s + m; n++) {
                  const int y_int = [&]() -> int {
                        if constexpr (std::is_integral<std::decay_t<T_y>>::value) { return y; } else { return y[n]; }
                  }();
                  const int lower_int = [&]() -> int {
                        if constexpr (std::is_integral<std::decay_t<T_lower>>::value) { return lower; } else { return lower[n]; }
                  }();
                  const int upper_int = [&]() -> int {
                        if constexpr (std::is_integral<std::decay_t<T_upper>>::value) { return upper; } else { return upper[n]; }
                  }();
                  //// (Stan's check: upper >= lower. Stan's first loop: a y below lower returns 0)
                  every_row_checks = every_row_checks && upper_int >= lower_int;
                  a_y_is_below_lower = a_y_is_below_lower || y_int < lower_int;
                  //// (Stan's product loop: a row with y <= upper times (y - lower + 1) / (upper - lower + 1))
                  const double y_dbl = y_int;
                  if (y_dbl <= upper_int) {
                        const double lower_dbl = lower_int;
                        const double upper_dbl = upper_int;
                        cdf *= (y_dbl - lower_dbl + 1) / (upper_dbl - lower_dbl + 1);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operands throws Stan's message)
            stan::math::check_greater_or_equal(function, "Upper bound parameter", upper, lower);
      }
      if (a_y_is_below_lower) {
            //// (Stan's explicit return for a y below lower: 0)
            return 0;
      }
      return cdf;

}

}  // namespace chunked_functions
}  // namespace nico
