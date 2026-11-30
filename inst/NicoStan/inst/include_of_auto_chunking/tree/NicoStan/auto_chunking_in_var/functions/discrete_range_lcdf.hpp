#pragma once
//// discrete_range_lcdf, chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of
//// stan/math/prim/prob/discrete_range_lcdf.hpp (its stock body), row for row and in its order, on each chunk of the
//// rows the engine's calculator cuts. Every operand is integer data, read in place through Stan's own scalar_seq_view
//// (a view, nothing stored); the result is a number, so no node and no partials. Per chunk: Stan's check
//// upper >= lower, Stan's test y < lower (its explicit return LOG_ZERO), and the sum of
//// log(y - lower + 1) - log(upper - lower + 1) over the rows with y < upper. Nothing bigger than min(50, chunk_size) is
//// made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/discrete_range_lcdf_declared.hpp>

namespace nico {
namespace chunked_functions {

template <typename T_y, typename T_lower, typename T_upper>
double discrete_range_lcdf_by_chunks(const T_y& y,
                                     const T_lower& lower,
                                     const T_upper& upper) {

      using std::log;
      static constexpr const char* function = "discrete_range_lcdf";
      stan::math::check_consistent_sizes(function, "Lower bound parameter", lower, "Upper bound parameter", upper);
      const long R = static_cast<long>(stan::math::max_size(y, lower, upper));
      constexpr long bytes_of_a_row
          = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_lower>() + bytes_of_a_row_of<T_upper>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (Stan's own views of the integer operands, read in place)
      stan::scalar_seq_view<T_y> y_vec(y);
      stan::scalar_seq_view<T_lower> lower_vec(lower);
      stan::scalar_seq_view<T_upper> upper_vec(upper);
      bool every_row_checks = true;
      bool a_y_below_lower = false;
      double cdf = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long n = s; n < s + m; n++) {
                  const int y_dbl = y_vec[n];
                  const int lower_dbl = lower_vec[n];
                  const int upper_dbl = upper_vec[n];
                  //// (Stan's check: upper >= lower)
                  every_row_checks = every_row_checks && (upper_dbl >= lower_dbl);
                  //// (Stan's test before the sum: y < lower returns LOG_ZERO)
                  if (y_dbl < lower_dbl) {
                        a_y_below_lower = true;
                        continue;
                  }
                  if (y_dbl < upper_dbl) {
                        cdf += log(y_dbl - lower_dbl + 1) - log(upper_dbl - lower_dbl + 1);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own check on the whole operands throws Stan's message)
            stan::math::check_greater_or_equal(function, "Upper bound parameter", upper, lower);
      }
      if (a_y_below_lower) {
            return stan::math::LOG_ZERO;
      }
      return cdf;

}

}  // namespace chunked_functions
}  // namespace nico
