#pragma once
//// wiener_full_lpdf (the seven-parameter first-passage density, stan/math/prim/prob/wiener_full_lpdf.hpp), chunk by
//// chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own body, row by
//// row and in its order, the rows chunk by chunk (the calculator's chunk length). A row with sw = 0 and st0 = 0 runs
//// Stan's own body of the six-parameter density it calls (stan/math/prim/prob/wiener5_lpdf.hpp: estimate_with_err_check
//// of wiener5_density, then of wiener5_grad_t, _a, _w, and wiener5_grad_v, _sv), its partials of sw and st0 zero;
//// every other row runs Stan's own wiener7_integrate of wiener5_density and of each gradient, wiener7_grad_sw and the
//// st0 terms, exactly as stock. Each row's partials go into the store of the evaluation made once; the integration
//// bounds xmin and xmax (1 or 2 numbers, the type hcubature takes) are the chain's objects made once
//// (object_made_once, chainablestack.hpp:70). The one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/prob/wiener5_lpdf.hpp>
#include <stan/math/prim/prob/wiener_full_lpdf.hpp>
#include <cmath>
#include <sstream>
#include <string>

namespace nico {
namespace chunked_functions {

//// (the kinds of the chain's four bounds of wiener_full_lpdf's integration, each made once)
struct the_lower_bound_of_one_dimension_of_wiener_full {};
struct the_upper_bound_of_one_dimension_of_wiener_full {};
struct the_lower_bounds_of_two_dimensions_of_wiener_full {};
struct the_upper_bounds_of_two_dimensions_of_wiener_full {};

template <bool propto, typename T_y, typename T_a, typename T_t0, typename T_w, typename T_v, typename T_sv,
          typename T_sw, typename T_st0>
stan::return_type_t<T_y, T_a, T_t0, T_w, T_v, T_sv, T_sw, T_st0> wiener_full_lpdf_by_chunks(
    const T_y& y, const T_a& a, const T_t0& t0, const T_w& w, const T_v& v, const T_sv& sv, const T_sw& sw,
    const T_st0& st0, const double& precision_derivatives) {

      using stan::math::include_summand;
      using stan::math::LOG_TWO;
      using stan::math::internal::GradientCalc;
      namespace internal = stan::math::internal;
      namespace once = ::nico::made_once_per_chain;
      if constexpr (!include_summand<propto, T_y, T_a, T_v, T_w, T_t0, T_sv, T_sw, T_st0>::value) {
            return 0.0;
      }
      static constexpr const char* function_name = "wiener_lpdf";
      stan::math::check_consistent_sizes(function_name, "Random variable", y, "Boundary separation", a, "Drift rate", v,
                                         "A-priori bias", w, "Nondecision time", t0,
                                         "Inter-trial variability in drift rate", sv,
                                         "Inter-trial variability in A-priori bias", sw,
                                         "Inter-trial variability in Nondecision time", st0);
      const long R = static_cast<long>(stan::math::max_size(y, a, v, w, t0, sv, sw, st0));
      if (R == 0) {
            return 0.0;
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_a>() + bytes_of_a_row_of<T_t0>()
                                      + bytes_of_a_row_of<T_w>() + bytes_of_a_row_of<T_v>()
                                      + bytes_of_a_row_of<T_sv>() + bytes_of_a_row_of<T_sw>()
                                      + bytes_of_a_row_of<T_st0>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0 to 7 in Stan's order of its partials: y, a, t0, w, v, sv, sw, st0)
      operand_run_by_chunks o[8] = {operand_of(y, R),  operand_of(a, R),  operand_of(t0, R), operand_of(w, R),
                                    operand_of(v, R),  operand_of(sv, R), operand_of(sw, R), operand_of(st0, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& a_o = o[1];
      operand_run_by_chunks& t0_o = o[2];
      operand_run_by_chunks& w_o = o[3];
      operand_run_by_chunks& v_o = o[4];
      operand_run_by_chunks& sv_o = o[5];
      operand_run_by_chunks& sw_o = o[6];
      operand_run_by_chunks& st0_o = o[7];
      constexpr bool need_y = !stan::is_constant_all<T_y>::value;
      constexpr bool need_a = !stan::is_constant_all<T_a>::value;
      constexpr bool need_t0 = !stan::is_constant_all<T_t0>::value;
      constexpr bool need_w = !stan::is_constant_all<T_w>::value;
      constexpr bool need_v = !stan::is_constant_all<T_v>::value;
      constexpr bool need_sv = !stan::is_constant_all<T_sv>::value;
      constexpr bool need_sw = !stan::is_constant_all<T_sw>::value;
      constexpr bool need_st0 = !stan::is_constant_all<T_st0>::value;
      //// (Stan's constants of the seven-parameter density, and of the six-parameter one it calls)
      const double log_error_density = std::log(1e-6);
      const double error_bound = precision_derivatives;
      const double log_error_derivative = std::log(error_bound);
      const double absolute_error_hcubature = 0.0;
      const double relative_error_hcubature = .9 * error_bound;
      const double log_error_absolute = std::log(1e-12);
      const int maximal_evaluations_hcubature = 6000;
      static constexpr double LOG_FOUR = LOG_TWO + LOG_TWO;
      //// (the integration bounds of 1 and of 2 dimensions: the chain's objects made once, sized at the first call)
      auto& xmin1 = once::object_made_once<Eigen::Matrix<double, -1, 1>, the_lower_bound_of_one_dimension_of_wiener_full>();
      auto& xmax1 = once::object_made_once<Eigen::Matrix<double, -1, 1>, the_upper_bound_of_one_dimension_of_wiener_full>();
      auto& xmin2 = once::object_made_once<Eigen::Matrix<double, -1, 1>, the_lower_bounds_of_two_dimensions_of_wiener_full>();
      auto& xmax2 = once::object_made_once<Eigen::Matrix<double, -1, 1>, the_upper_bounds_of_two_dimensions_of_wiener_full>();
      if (xmin1.size() != 1) xmin1.setZero(1);
      if (xmax1.size() != 1) xmax1.setOnes(1);
      if (xmin2.size() != 2) xmin2.setZero(2);
      if (xmax2.size() != 2) xmax2.setOnes(2);
      //// (cut WF1, cdb946f3's 02:0x: stock's seven-parameter rows assign, partials<k>(ops_partials)[i] = d
      ////  (prim/prob/wiener_full_lpdf.hpp :512-611), so a column keeps row i's value and a scalar keeps the LAST
      ////  seven-parameter row's value; its five-parameter rows are separate calls (:455), which add up. A scalar's last
      ////  seven-parameter value is kept in its own number here and added once after the rows)
      double last_y = 0.0, last_a = 0.0, last_t0 = 0.0, last_w = 0.0;
      double last_v = 0.0, last_sv = 0.0, last_sw = 0.0, last_st0 = 0.0;
      bool wrote_y = false, wrote_a = false, wrote_t0 = false, wrote_w = false;
      bool wrote_v = false, wrote_sv = false, wrote_sw = false, wrote_st0 = false;
      const auto write_as_stock = [](operand_run_by_chunks& op, double& last, bool& wrote, const long i, const double d) {
            if (op.is_a_column) {
                  op.take_the_partial(i, d);
            } else {
                  last = d;
                  wrote = true;
            }
      };
      double result = 0.0;
      double log_density = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(a_o, a, s, m);
            fill_the_rows_of(t0_o, t0, s, m);
            fill_the_rows_of(w_o, w, s, m);
            fill_the_rows_of(v_o, v, s, m);
            fill_the_rows_of(sv_o, sv, s, m);
            fill_the_rows_of(sw_o, sw, s, m);
            fill_the_rows_of(st0_o, st0, s, m);
            for (long i = s; i < s + m; i++) {
                  const double y_value = y_o.value(i);
                  const double a_value = a_o.value(i);
                  const double t0_value = t0_o.value(i);
                  const double w_value = w_o.value(i);
                  const double v_value = v_o.value(i);
                  const double sv_value = sv_o.value(i);
                  const double sw_value = sw_o.value(i);
                  const double st0_value = st0_o.value(i);
                  //// (Stan's checks of the row, in its order; a row out of bounds stops the rows and Stan's own checks
                  ////  on the whole operands below throw Stan's message)
                  every_row_checks = std::isfinite(y_value) && y_value > 0 && std::isfinite(a_value) && a_value > 0
                                     && std::isfinite(v_value) && w_value < 1 && w_value > 0 && t0_value >= 0
                                     && std::isfinite(t0_value) && sv_value >= 0 && std::isfinite(sv_value)
                                     && sw_value >= 0 && sw_value <= 1 && st0_value >= 0 && std::isfinite(st0_value)
                                     && y_value > t0_value && w_value - .5 * sw_value > 0
                                     && w_value + .5 * sw_value < 1;
                  if (!every_row_checks) {
                        break;
                  }
                  if (sw_value == 0 && st0_value == 0) {
                        //// (Stan's six-parameter body for the row, stan/math/prim/prob/wiener5_lpdf.hpp)
                        const double l_density
                            = internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::OFF>(
                                [](auto&&... args) { return internal::wiener5_density<GradientCalc::OFF>(args...); },
                                log_error_density - LOG_TWO, y_value - t0_value, a_value, v_value, w_value, sv_value,
                                log_error_absolute);
                        result += l_density;
                        const double new_est_err = l_density + log_error_derivative - LOG_FOUR;
                        const double deriv_y
                            = internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::ON>(
                                [](auto&&... args) { return internal::wiener5_grad_t<GradientCalc::OFF>(args...); },
                                new_est_err, y_value - t0_value, a_value, v_value, w_value, sv_value,
                                log_error_absolute);
                        if constexpr (need_y) y_o.take_the_partial(i, deriv_y);
                        if constexpr (need_a) {
                              a_o.take_the_partial(
                                  i, internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::ON>(
                                         [](auto&&... args) {
                                               return internal::wiener5_grad_a<GradientCalc::OFF>(args...);
                                         },
                                         new_est_err, y_value - t0_value, a_value, v_value, w_value, sv_value,
                                         log_error_absolute));
                        }
                        if constexpr (need_t0) t0_o.take_the_partial(i, -deriv_y);
                        if constexpr (need_w) {
                              w_o.take_the_partial(
                                  i, internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::ON>(
                                         [](auto&&... args) {
                                               return internal::wiener5_grad_w<GradientCalc::OFF>(args...);
                                         },
                                         new_est_err, y_value - t0_value, a_value, v_value, w_value, sv_value,
                                         log_error_absolute));
                        }
                        if constexpr (need_v) {
                              v_o.take_the_partial(i, internal::wiener5_grad_v<GradientCalc::OFF>(
                                                          y_value - t0_value, a_value, v_value, w_value, sv_value,
                                                          log_error_absolute));
                        }
                        if constexpr (need_sv) {
                              sv_o.take_the_partial(i, internal::wiener5_grad_sv<GradientCalc::OFF>(
                                                           y_value - t0_value, a_value, v_value, w_value, sv_value,
                                                           log_error_absolute));
                        }
                        if constexpr (need_sw) sw_o.take_the_partial(i, 0.0);
                        if constexpr (need_st0) st0_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  //// (Stan's seven-parameter body for the row)
                  const int dim = (sw_value != 0) + (st0_value != 0);
                  auto& xmin = (dim == 1) ? xmin1 : xmin2;
                  auto& xmax = (dim == 1) ? xmax1 : xmax2;
                  xmax.setOnes();
                  if (st0_value != 0) {
                        xmax[dim - 1] = std::fmin(1.0, (y_value - t0_value) / st0_value);
                  }
                  double hcubature_err = log_error_absolute - log_error_density + LOG_TWO + 1;
                  const auto params = std::make_tuple(y_value, a_value, v_value, w_value, t0_value, sv_value, sw_value,
                                                      st0_value, log_error_absolute - LOG_TWO);
                  const double density = internal::wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
                      [](auto&&... args) { return internal::wiener5_density<GradientCalc::ON>(args...); },
                      hcubature_err, params, dim, xmin, xmax, maximal_evaluations_hcubature, absolute_error_hcubature,
                      relative_error_hcubature / 2);
                  log_density += std::log(density);
                  hcubature_err = log_error_absolute - log_error_derivative + std::log(std::fabs(density)) + LOG_TWO + 1;
                  const double deriv_t_7 = internal::wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
                                               [](auto&&... args) {
                                                     return internal::wiener5_grad_t<GradientCalc::ON>(args...);
                                               },
                                               hcubature_err, params, dim, xmin, xmax, maximal_evaluations_hcubature,
                                               absolute_error_hcubature, relative_error_hcubature / 2)
                                           / density;
                  if constexpr (need_y) write_as_stock(y_o, last_y, wrote_y, i, deriv_t_7);
                  if constexpr (need_a) {
                        write_as_stock(a_o, last_a, wrote_a, i, internal::wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
                                                    [](auto&&... args) {
                                                          return internal::wiener5_grad_a<GradientCalc::ON>(args...);
                                                    },
                                                    hcubature_err, params, dim, xmin, xmax,
                                                    maximal_evaluations_hcubature, absolute_error_hcubature,
                                                    relative_error_hcubature / 2)
                                                    / density);
                  }
                  if constexpr (need_t0) write_as_stock(t0_o, last_t0, wrote_t0, i, -deriv_t_7);
                  if constexpr (need_w) {
                        write_as_stock(w_o, last_w, wrote_w, i, internal::wiener7_integrate<GradientCalc::OFF, GradientCalc::ON>(
                                                    [](auto&&... args) {
                                                          return internal::wiener5_grad_w<GradientCalc::ON>(args...);
                                                    },
                                                    hcubature_err, params, dim, xmin, xmax,
                                                    maximal_evaluations_hcubature, absolute_error_hcubature,
                                                    relative_error_hcubature / 2)
                                                    / density);
                  }
                  if constexpr (need_v) {
                        write_as_stock(v_o, last_v, wrote_v, i, internal::wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
                                                    [](auto&&... args) {
                                                          return internal::wiener5_grad_v<GradientCalc::ON>(args...);
                                                    },
                                                    hcubature_err, params, dim, xmin, xmax,
                                                    maximal_evaluations_hcubature, absolute_error_hcubature,
                                                    relative_error_hcubature / 2)
                                                    / density);
                  }
                  if constexpr (need_sv) {
                        write_as_stock(sv_o, last_sv, wrote_sv, i, internal::wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
                                                     [](auto&&... args) {
                                                           return internal::wiener5_grad_sv<GradientCalc::ON>(args...);
                                                     },
                                                     hcubature_err, params, dim, xmin, xmax,
                                                     maximal_evaluations_hcubature, absolute_error_hcubature,
                                                     relative_error_hcubature / 2)
                                                     / density);
                  }
                  if constexpr (need_sw) {
                        if (sw_value == 0) {
                              write_as_stock(sw_o, last_sw, wrote_sw, i, 0.0);
                        } else {
                              double derivative;
                              if (st0_value == 0) {
                                    derivative
                                        = internal::estimate_with_err_check<6, 0, GradientCalc::OFF, GradientCalc::ON>(
                                            [](auto&&... args) { return internal::wiener7_grad_sw(args...); },
                                            hcubature_err, y_value - t0_value, a_value, v_value, w_value, sv_value,
                                            sw_value, log_error_absolute - LOG_TWO);
                              } else {
                                    derivative = internal::wiener7_integrate<GradientCalc::ON, GradientCalc::OFF>(
                                        [](auto&&... args) { return internal::wiener7_grad_sw(args...); },
                                        hcubature_err, params, 1, xmin, xmax, maximal_evaluations_hcubature,
                                        absolute_error_hcubature, relative_error_hcubature / 2);
                              }
                              write_as_stock(sw_o, last_sw, wrote_sw, i, derivative / density - 1.0 / sw_value);
                        }
                  }
                  if constexpr (need_st0) {
                        if (st0_value == 0) {
                              write_as_stock(st0_o, last_st0, wrote_st0, i, 0.0);
                        } else if (y_value - (t0_value + st0_value) <= 0) {
                              write_as_stock(st0_o, last_st0, wrote_st0, i, -1 / st0_value);
                        } else {
                              double f;
                              const double t0_st0 = t0_value + st0_value;
                              if (sw_value == 0) {
                                    f = internal::estimate_with_err_check<5, 0, GradientCalc::OFF, GradientCalc::ON>(
                                        [](auto&&... args) {
                                              return internal::wiener5_density<GradientCalc::ON>(args...);
                                        },
                                        log_error_derivative + std::log(st0_value), y_value - t0_st0, a_value,
                                        v_value, w_value, sv_value, log_error_absolute - LOG_TWO);
                              } else {
                                    const double new_error = log_error_absolute - LOG_TWO;
                                    const auto params_st = std::make_tuple(y_value, a_value, v_value, w_value, t0_st0,
                                                                           sv_value, sw_value, 0.0, new_error);
                                    f = internal::wiener7_integrate<GradientCalc::OFF, GradientCalc::OFF>(
                                        [](auto&&... args) {
                                              return internal::wiener5_density<GradientCalc::ON>(args...);
                                        },
                                        hcubature_err, params_st, 1, xmin, xmax, maximal_evaluations_hcubature,
                                        absolute_error_hcubature, relative_error_hcubature / 2.0);
                              }
                              write_as_stock(st0_o, last_st0, wrote_st0, i, -1 / st0_value + f / st0_value / density);
                        }
                  }
            }
            if (!every_row_checks) {
                  break;
            }
      }
      if (!every_row_checks) {
            //// (Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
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
            stan::math::check_bounded(function_name, "Inter-trial variability in A-priori bias",
                                      stan::math::value_of(sw), 0, 1);
            stan::math::check_nonnegative(function_name, "Inter-trial variability in Nondecision time",
                                          stan::math::value_of(st0));
            stan::math::check_finite(function_name, "Inter-trial variability in Nondecision time",
                                     stan::math::value_of(st0));
            //// (the row checks Stan writes with its own messages: y above t0, then w -/+ sw / 2 inside (0, 1))
            for (long i = 0; i < R; i++) {
                  if (!(y_o.value(i) > t0_o.value(i))) {
                        std::stringstream msg;
                        msg << ", but must be greater than nondecision "
                               "time = "
                            << t0_o.value(i);
                        std::string msg_str(msg.str());
                        stan::math::throw_domain_error(function_name, "Random variable", y_o.value(i), " = ",
                                                       msg_str.c_str());
                  }
            }
            for (long i = 0; i < R; i++) {
                  if (w_o.value(i) - .5 * sw_o.value(i) <= 0) {
                        std::stringstream msg;
                        msg << ", but must be smaller than 2*(A-priori bias) = " << 2 * w_o.value(i);
                        std::string msg_str(msg.str());
                        stan::math::throw_domain_error(function_name, "Inter-trial variability in A-priori bias",
                                                       sw_o.value(i), " = ", msg_str.c_str());
                  }
                  if (w_o.value(i) + .5 * sw_o.value(i) >= 1) {
                        std::stringstream msg;
                        msg << ", but must be smaller than 2*(1-A-priori bias) = " << 2 * (1 - w_o.value(i));
                        std::string msg_str(msg.str());
                        stan::math::throw_domain_error(function_name, "Inter-trial variability in A-priori bias",
                                                       sw_o.value(i), " = ", msg_str.c_str());
                  }
            }
      }
      //// (WF1: each scalar's last seven-parameter value, once, onto the sum of its five-parameter rows)
      if (wrote_y) y_o.take_the_partial(0, last_y);
      if (wrote_a) a_o.take_the_partial(0, last_a);
      if (wrote_t0) t0_o.take_the_partial(0, last_t0);
      if (wrote_w) w_o.take_the_partial(0, last_w);
      if (wrote_v) v_o.take_the_partial(0, last_v);
      if (wrote_sv) sv_o.take_the_partial(0, last_sv);
      if (wrote_sw) sw_o.take_the_partial(0, last_sw);
      if (wrote_st0) st0_o.take_the_partial(0, last_st0);
      return stan::math::var(new node_of_a_function_run_by_chunks<8>(result + log_density, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
