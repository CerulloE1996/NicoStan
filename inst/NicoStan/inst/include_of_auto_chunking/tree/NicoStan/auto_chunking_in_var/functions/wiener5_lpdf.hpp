#pragma once
//// wiener_lpdf of 5 parameters (stan/math/prim/prob/wiener5_lpdf.hpp: y, a, t0, w, v, sv), chunk by chunk (the one
//// density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths for each row, its own
//// lines and order (the log density by internal::estimate_with_err_check of wiener5_density, then the partials by
//// estimate_with_err_check of wiener5_grad_t, _a, _w and by wiener5_grad_v, _sv, at the error bounds Stan sets),
//// written into the store of the evaluation made once instead of Stan's partials. Stan writes each row's partial with
//// "=", so a scalar operand's partial is its last row's, as Stan's; that is kept. Stan's checks, and its error for a y
//// not greater than t0, are Stan's own, thrown after the chunks. The forward runs chunk by chunk, the chunk the
//// calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/prob/wiener5_lpdf.hpp>
#include <cmath>
#include <sstream>
#include <string>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_a, typename T_t0, typename T_w, typename T_v, typename T_sv>
stan::return_type_t<T_y, T_a, T_t0, T_w, T_v, T_sv> wiener5_lpdf_by_chunks(const T_y& y,
                                                                            const T_a& a,
                                                                            const T_t0& t0,
                                                                            const T_w& w,
                                                                            const T_v& v,
                                                                            const T_sv& sv,
                                                                            const double& precision_derivatives) {

      using stan::math::internal::GradientCalc;
      static constexpr const char* function_name = "wiener5_lpdf";
      stan::math::check_consistent_sizes(function_name, "Random variable", y, "Boundary separation", a, "Drift rate",
                                         v, "A-priori bias", w, "Nondecision time", t0,
                                         "Inter-trial variability in drift rate", sv);
      const long R = static_cast<long>(stan::math::max_size(y, a, t0, w, v, sv));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_a>() + bytes_of_a_row_of<T_t0>() + bytes_of_a_row_of<T_w>() + bytes_of_a_row_of<T_v>() + bytes_of_a_row_of<T_sv>());
      //// (operands 0 to 5: y, a, t0, w, v, sv)
      operand_run_by_chunks o[6] = {operand_of(y, R), operand_of(a, R), operand_of(t0, R),
                                    operand_of(w, R), operand_of(v, R), operand_of(sv, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& a_o = o[1];
      operand_run_by_chunks& t0_o = o[2];
      operand_run_by_chunks& w_o = o[3];
      operand_run_by_chunks& v_o = o[4];
      operand_run_by_chunks& sv_o = o[5];
      //// (Stan writes each row's partial with "=": a column's own place, a scalar's one place, its last row's)
      const auto give_the_partial = [](operand_run_by_chunks& op, const long n, const double d) {
            if (op.is_a_column) {
                  op.partials[n] = d;
            } else {
                  op.partial_of_the_scalar = d;
            }
      };
      const double log_error_density = std::log(1e-6);
      const double log_error_derivative = std::log(precision_derivatives);
      const double log_error_absolute_val = std::log(1e-12);
      const double log_error_absolute = log_error_absolute_val;
      static constexpr double LOG_FOUR = stan::math::LOG_TWO + stan::math::LOG_TWO;
      double log_density = 0.0;
      bool every_row_checks = true;
      long first_row_with_y_not_greater_than_t0 = -1;
      //// (stock's body is a loop of one element at a time (scalar_seq_view, Stan's series of each row): the element
      ////  loop is kept, as stock runs it; its terms of no row (the log error bounds) are worked out once, above, as
      ////  stock does, and every other term reads the row)
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(a_o, a, s, m);
            fill_the_rows_of(t0_o, t0, s, m);
            fill_the_rows_of(w_o, w, s, m);
            fill_the_rows_of(v_o, v, s, m);
            fill_the_rows_of(sv_o, sv, s, m);
            for (long i = s; i < s + m; i++) {
                  const double y_value = y_o.value(i);
                  const double a_value = a_o.value(i);
                  const double t0_value = t0_o.value(i);
                  const double w_value = w_o.value(i);
                  const double v_value = v_o.value(i);
                  const double sv_value = sv_o.value(i);
                  //// (Stan's checks: y and a positive finite, v finite, w in (0, 1), t0 and sv nonnegative finite; a
                  ////  row that fails one is not run, and Stan's own checks throw after the chunks)
                  if (!(y_value > 0) || !std::isfinite(y_value) || !(a_value > 0) || !std::isfinite(a_value)
                      || !std::isfinite(v_value) || !(w_value < 1) || !(w_value > 0) || !(t0_value >= 0)
                      || !std::isfinite(t0_value) || !(sv_value >= 0) || !std::isfinite(sv_value)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's error for a y not greater than t0, at the first such row)
                  if (y_value <= t0_value) {
                        if (first_row_with_y_not_greater_than_t0 < 0) first_row_with_y_not_greater_than_t0 = i;
                        continue;
                  }
                  //// (Stan's own lines of the row)
                  const double l_density
                      = stan::math::internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::OFF>(
                          [](auto&&... args) {
                                return stan::math::internal::wiener5_density<GradientCalc::OFF>(args...);
                          },
                          log_error_density - stan::math::LOG_TWO, y_value - t0_value, a_value, v_value, w_value,
                          sv_value, log_error_absolute);

                  log_density += l_density;

                  const double new_est_err = l_density + log_error_derivative - LOG_FOUR;

                  const double deriv_y
                      = stan::math::internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::ON>(
                          [](auto&&... args) {
                                return stan::math::internal::wiener5_grad_t<GradientCalc::OFF>(args...);
                          },
                          new_est_err, y_value - t0_value, a_value, v_value, w_value, sv_value, log_error_absolute);

                  if constexpr (!stan::is_constant_all<T_y>::value) {
                        give_the_partial(y_o, i, deriv_y);
                  }
                  if constexpr (!stan::is_constant_all<T_a>::value) {
                        give_the_partial(
                            a_o, i,
                            stan::math::internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::ON>(
                                [](auto&&... args) {
                                      return stan::math::internal::wiener5_grad_a<GradientCalc::OFF>(args...);
                                },
                                new_est_err, y_value - t0_value, a_value, v_value, w_value, sv_value,
                                log_error_absolute));
                  }
                  if constexpr (!stan::is_constant_all<T_t0>::value) {
                        give_the_partial(t0_o, i, -deriv_y);
                  }
                  if constexpr (!stan::is_constant_all<T_w>::value) {
                        give_the_partial(
                            w_o, i,
                            stan::math::internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::ON>(
                                [](auto&&... args) {
                                      return stan::math::internal::wiener5_grad_w<GradientCalc::OFF>(args...);
                                },
                                new_est_err, y_value - t0_value, a_value, v_value, w_value, sv_value,
                                log_error_absolute));
                  }
                  if constexpr (!stan::is_constant_all<T_v>::value) {
                        give_the_partial(v_o, i,
                                         stan::math::internal::wiener5_grad_v<GradientCalc::OFF>(
                                             y_value - t0_value, a_value, v_value, w_value, sv_value,
                                             log_error_absolute_val));
                  }
                  if constexpr (!stan::is_constant_all<T_sv>::value) {
                        give_the_partial(sv_o, i,
                                         stan::math::internal::wiener5_grad_sv<GradientCalc::OFF>(
                                             y_value - t0_value, a_value, v_value, w_value, sv_value,
                                             log_error_absolute_val));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function_name, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function_name, "Boundary separation", stan::math::value_of(a));
            stan::math::check_finite(function_name, "Drift rate", stan::math::value_of(v));
            stan::math::check_less(function_name, "A-priori bias", stan::math::value_of(w), 1);
            stan::math::check_greater(function_name, "A-priori bias", stan::math::value_of(w), 0);
            stan::math::check_nonnegative(function_name, "Nondecision time", stan::math::value_of(t0));
            stan::math::check_finite(function_name, "Nondecision time", stan::math::value_of(t0));
            stan::math::check_nonnegative(function_name, "Inter-trial variability in drift rate",
                                          stan::math::value_of(sv));
            stan::math::check_finite(function_name, "Inter-trial variability in drift rate", stan::math::value_of(sv));
      }
      if (first_row_with_y_not_greater_than_t0 >= 0) {
            //// (Stan's own error for a y not greater than t0, its message)
            const long i = first_row_with_y_not_greater_than_t0;
            std::stringstream msg;
            msg << ", but must be greater than nondecision time = " << t0_o.value(i);
            std::string msg_str(msg.str());
            stan::math::throw_domain_error(function_name, "Random variable", y_o.value(i), " = ", msg_str.c_str());
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<6>(log_density, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
