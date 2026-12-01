#pragma once
//// pareto_type_2_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/pareto_type_2_lcdf.hpp, term for term and in its order
//// (temp = 1 + (y - mu) / lambda, p1_pow_alpha = pow(temp, alpha), P = sum(log1m(1 / p1_pow_alpha)), its partials
//// through inv_p1_pow_alpha_minus_one and grad_1_2), written into the store of the evaluation made once instead of the
//// containers Stan makes. Each chunk runs Stan's own Eigen expressions on the chunk's view of the operands
//// (values_of_the_chunk), its to_ref intermediates held in the one workspace of the chunks, taken once and reused for
//// every chunk. The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the
//// adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX54: the streaming node of pareto_type_2_lcdf over two pure-numbers held columns, lambda and alpha, through
////  TH2, mu a number, the EX43 form (beta_lcdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R.
////  Stock's edge<2> = (mu - y) * grad_1_2 / lambda and partials<3> = log(temp) * inv_p1_pow_alpha_minus_one
////  (prim/prob/pareto_type_2_lcdf.hpp), worked out again in the reverse row by row)
class node_of_streamed_pareto_type_2_lcdf final : public stan::math::vari {

public:
      const long lambda_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_;

      node_of_streamed_pareto_type_2_lcdf(const double value,
                                          const long lambda_place,
                                          const long alpha_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const double* const y_ptr,
                                          const double y_scalar,
                                          const double mu)
          : stan::math::vari(value),
            lambda_place_(lambda_place),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_(mu) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double mu_dbl = mu_;
            stream_pure_numbers_two_held_reverse(lambda_place_,
                                                 alpha_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const lambda_vals, double* const lambda_adjs,
                                                     const double* const alpha_vals, double* const alpha_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             const double lambda_dbl = lambda_vals[k];
                                                             const double alpha_dbl = alpha_vals[k];
                                                             const double temp = 1 + (y_dbl - mu_dbl) / lambda_dbl;
                                                             const double inv_p1_pow_alpha_minus_one = stan::math::inv(std::pow(temp, alpha_dbl) - 1);
                                                             const double grad_1_2 = alpha_dbl * inv_p1_pow_alpha_minus_one / (lambda_dbl - mu_dbl + y_dbl);
                                                             lambda_adjs[k] = seed * ((mu_dbl - y_dbl) * grad_1_2 / lambda_dbl);
                                                             alpha_adjs[k] = seed * (std::log(temp) * inv_p1_pow_alpha_minus_one);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lcdf_by_chunks(const T_y& y,
                                                                               const T_loc& mu,
                                                                               const T_scale& lambda,
                                                                               const T_shape& alpha) {

      static constexpr const char* function = "pareto_type_2_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", lambda, "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, lambda, alpha));
      //// (cut EX54: TH2 streaming when lambda and alpha are both pure-numbers held DAGs (two places), mu a number and
      ////  y numbers that persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_loc>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex54_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex54_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long lambda_place = -1;
            long alpha_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(lambda, R, lambda_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place) && lambda_place != alpha_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex54_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex54_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double mu_dbl = static_cast<double>(mu);
                  double P = 0.0;
                  bool a_y_negative = false;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool a_y_below_mu = false;
                  if (stream_pure_numbers_two_held_forward(lambda_place,
                                                           alpha_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const lambda_vals, const double* const alpha_vals) {
                                                                 //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl >= 0.0)) a_y_negative = true;
                                                                       if (!(lambda_vals[k] > 0.0 && std::isfinite(lambda_vals[k])) && !has_bad_lambda) {
                                                                             has_bad_lambda = true;
                                                                             first_bad_lambda = lambda_vals[k];
                                                                       }
                                                                       if (!(alpha_vals[k] > 0.0 && std::isfinite(alpha_vals[k])) && !has_bad_alpha) {
                                                                             has_bad_alpha = true;
                                                                             first_bad_alpha = alpha_vals[k];
                                                                       }
                                                                       if (!(y_dbl >= mu_dbl)) a_y_below_mu = true;
                                                                 }
                                                                 if (a_y_negative || has_bad_lambda || has_bad_alpha || a_y_below_mu) return;
                                                                 //// (stock's P = sum(log1m(1 / p1_pow_alpha)), row by row)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       const double temp = 1 + (y_dbl - mu_dbl) / lambda_vals[k];
                                                                       P += stan::math::log1m(1 / std::pow(temp, alpha_vals[k]));
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, lambda, alpha positive finite, then y >= mu)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_lambda) stan::math::check_positive_finite(function, "Scale parameter", first_bad_lambda);
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        if (a_y_below_mu) stan::math::check_greater_or_equal(function, "Random variable", stan::math::value_of(y), mu_dbl);
                        return stan::math::var(new node_of_streamed_pareto_type_2_lcdf(P, lambda_place, alpha_place, R, stream_chunk, y_ptr, y_sc, mu_dbl));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>()
                                      + bytes_of_a_row_of<T_shape>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>() + number_column_copied_under_kind_3<T_shape>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, lambda, alpha)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(lambda, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& lambda_o = o[2];
      operand_run_by_chunks& alpha_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool lambda_takes_it_here = lambda_has_vars && !(lambda_o.is_a_column && lambda_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      //// (Stan's pow of numbers or of a chunk's arrays: Stan's prim pow of containers is apply_scalar_binary of the
      ////  scalar pow, std::pow, on each element)
      const auto pow_of = [](const auto& a, const auto& b) {
            using A = std::decay_t<decltype(a)>;
            using B = std::decay_t<decltype(b)>;
            if constexpr (std::is_arithmetic<A>::value && std::is_arithmetic<B>::value) {
                  return std::pow(static_cast<double>(a), static_cast<double>(b));
            } else if constexpr (std::is_arithmetic<A>::value) {
                  const double a_number = static_cast<double>(a);
                  return b.unaryExpr([a_number](const double x) { return std::pow(a_number, x); });
            } else if constexpr (std::is_arithmetic<B>::value) {
                  const double b_number = static_cast<double>(b);
                  return a.unaryExpr([b_number](const double x) { return std::pow(x, b_number); });
            } else {
                  return a.binaryExpr(b, [](const double x, const double z) { return std::pow(x, z); });
            }
      };
      double P = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(lambda_has_vars)
                                       + static_cast<int>(alpha_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : (lambda_has_vars ? lambda_o : alpha_o));
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_temp, w_p1_pow_alpha, w_inv_p1_pow_alpha_minus_one, w_grad_1_2;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(lambda_o, lambda, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            //// (Stan's checks: y nonnegative; lambda, alpha positive finite (between the bounds, so not nan); y at
            ////  least mu)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of(y_val >= mu_val);
            const auto temp = w_temp.hold(1.0 + (y_val - mu_val) / lambda_val, n);
            const auto p1_pow_alpha = w_p1_pow_alpha.hold(pow_of(temp, alpha_val), n);
            //// (Stan's log1m(1 / p1_pow_alpha), its value log1p(-1 / p1_pow_alpha), not throwing before Stan's checks
            ////  do)
            //// (cut SQ1: stock's sum(log1m(1 / p1_pow_alpha)) has no packets, one sequential redux through every chunk;
            ////  before, sum_of_the_chunk, kept)
            // P += sum_of_the_chunk(log1p_of(-(1.0 / p1_pow_alpha)), n);
            add_the_sum_of_the_chunk(P, log1p_of(-(1.0 / p1_pow_alpha)), n);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here || lambda_takes_it_here || alpha_takes_it_here) {
                  const auto inv_p1_pow_alpha_minus_one
                      = w_inv_p1_pow_alpha_minus_one.hold(1.0 / (p1_pow_alpha - 1.0), n);
                  if (y_takes_it_here || mu_takes_it_here || lambda_takes_it_here) {
                        const auto grad_1_2
                            = w_grad_1_2.hold(alpha_val * inv_p1_pow_alpha_minus_one / (lambda_val - mu_val + y_val), n);
                        if (mu_takes_it_here) {
                              take_the_partials_of_the_chunk(mu_o, s, n, -grad_1_2);
                        }
                        if (lambda_takes_it_here) {
                              take_the_partials_of_the_chunk(lambda_o, s, n, (mu_val - y_val) * grad_1_2 / lambda_val);
                        }
                        if (y_takes_it_here) {
                              take_the_partials_of_the_chunk(y_o, s, n, grad_1_2);
                        }
                  }
                  if (alpha_takes_it_here) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, log_of(temp) * inv_p1_pow_alpha_minus_one);
                  }
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -grad_1_2 for mu,
            ////  (mu - y) grad_1_2 / lambda for lambda, grad_1_2 for y, log(temp) inv_p1_pow_alpha_minus_one for alpha)
            if (column_added_in_the_forward != nullptr) {
                  const auto inv_p1_pow_alpha_minus_one = w_inv_p1_pow_alpha_minus_one.hold(1.0 / (p1_pow_alpha - 1.0), n);
                  if (column_added_in_the_forward == &alpha_o) {
                        alpha_o.add_the_partials_of_the_rows(s, n, log_of(temp) * inv_p1_pow_alpha_minus_one);
                  } else {
                        const auto grad_1_2 = w_grad_1_2.hold(alpha_val * inv_p1_pow_alpha_minus_one / (lambda_val - mu_val + y_val), n);
                        if (column_added_in_the_forward == &mu_o) {
                              mu_o.add_the_partials_of_the_rows(s, n, -grad_1_2);
                        } else if (column_added_in_the_forward == &lambda_o) {
                              lambda_o.add_the_partials_of_the_rows(s, n, (mu_val - y_val) * grad_1_2 / lambda_val);
                        } else {
                              y_o.add_the_partials_of_the_rows(s, n, grad_1_2);
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(lambda_o, lambda, s, n);
      //       fill_the_rows_of(alpha_o, alpha, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double lambda_i = lambda_o.value(i);
      //             const double alpha_i = alpha_o.value(i);
      //             //// (Stan's checks: y nonnegative; lambda, alpha positive finite; y at least mu)
      //             every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(lambda_i) && lambda_i > 0
      //                 && std::isfinite(alpha_i) && alpha_i > 0 && y_i >= mu_i;
      //             const double temp = 1 + (y_i - mu_i) / lambda_i;
      //             const double p1_pow_alpha = std::pow(temp, alpha_i);
      //             P += std::log1p(-1 / p1_pow_alpha);
      //             const double inv_p1_pow_alpha_minus_one = 1.0 / (p1_pow_alpha - 1);
      //             if constexpr (y_has_vars || mu_has_vars || lambda_has_vars) {
      //                   const double grad_1_2 = alpha_i * inv_p1_pow_alpha_minus_one / (lambda_i - mu_i + y_i);
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, -grad_1_2);
      //                   }
      //                   if constexpr (lambda_has_vars) {
      //                         lambda_o.take_the_partial(i, (mu_i - y_i) * grad_1_2 / lambda_i);
      //                   }
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, grad_1_2);
      //                   }
      //             }
      //             if constexpr (alpha_has_vars) {
      //                   alpha_o.take_the_partial(i, std::log(temp) * inv_p1_pow_alpha_minus_one);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(lambda));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_greater_or_equal(function, "Random variable", stan::math::value_of(y),
                                               stan::math::value_of(mu));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_type_2_lcdf, as the chunk loop above takes them (prim/prob/pareto_type_2_lcdf.hpp
            ////  :58-91): temp = 1 + (y - mu) / lambda, p1_pow_alpha = pow(temp, alpha), inv_p1_pow_alpha_minus_one = 1 /
            ////  (p1_pow_alpha - 1), grad_1_2 = alpha inv_p1_pow_alpha_minus_one / (lambda - mu + y): grad_1_2 for y,
            ////  -grad_1_2 for mu, (mu - y) grad_1_2 / lambda for lambda, log(temp) inv_p1_pow_alpha_minus_one for alpha;
            ////  the operands' values from their own records, nothing captured)
            //// (cut KL1lpt, cdb946f3's KL1: the lines keep stock's pow (pow_of, captureless) and the places of the
            ////  forward's own pieces w_temp and w_p1_pow_alpha, chunk-long rooms of the evaluation's store the forward is
            ////  done with)
            // const auto lines = [](const operand_run_by_chunks* operands,
            const auto lines = [pow_of, room_of_temp = w_temp.place,
                                room_of_p1_pow_alpha = w_p1_pow_alpha.place](const operand_run_by_chunks* operands,
                                                                             const long s,
                                                                             const long m,
                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& lambda_r = operands[2];
                  const operand_run_by_chunks& alpha_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const lambda_room = rooms[2];
                  double* const alpha_room = rooms[3];
                  //// (cut KL1lpt: stock's body on the chunk (prim/prob/pareto_type_2_lcdf :58-90): temp = 1 + (y - mu) /
                  ////  lambda and p1_pow_alpha = pow(temp, alpha) (std::pow each, as apply_scalar_binary) held as stock's
                  ////  to_ref; inv_p1_pow_alpha_minus_one = inv(p1_pow_alpha - 1); grad_1_2 = alpha inv / (lambda - mu + y)
                  ////  into the first room asked for of y, mu, lambda, then mu's -grad_1_2, lambda's (mu - y) grad_1_2 /
                  ////  lambda, that room its own last; alpha's log(temp) inv its own assignment (Eigen's log of the held
                  ////  temp). A one-number operand is its double)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (lambda_r.is_a_column && m > 0) (void)lambda_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!mu_r.is_a_column || mu_r.plain_values != nullptr)
                                                    && (!lambda_r.is_a_column || lambda_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr);
                  const bool temp_is_a_column = y_r.is_a_column || mu_r.is_a_column || lambda_r.is_a_column;
                  const bool every_piece_is_there = (temp_is_a_column == false || room_of_temp != nullptr)
                                                    && room_of_p1_pow_alpha != nullptr;
                  double* const room_of_grad_1_2 = y_room != nullptr ? y_room : (mu_room != nullptr ? mu_room : lambda_room);
                  if (m > 0 && every_value_is_plain && every_piece_is_there) {
                        const auto the_lines_of_the_chunk
                            = [&](const auto& y_val, const auto& mu_val, const auto& lambda_val, const auto& alpha_val) {
                                    const auto temp = [&]() {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(1.0 + (y_val - mu_val) / lambda_val)>>::value) {
                                                return 1.0 + (y_val - mu_val) / lambda_val;
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_temp, m) = 1.0 + (y_val - mu_val) / lambda_val;
                                                return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_temp, m);
                                          }
                                    }();
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(pow_of(temp, alpha_val))>>::value) {
                                          ::nico::auto_chunking::never_run_unchunked("pareto_type_2_lcdf's lines with every operand a number", m);
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>> p1_pow_alpha(room_of_p1_pow_alpha, m);
                                          p1_pow_alpha = pow_of(temp, alpha_val);
                                          const auto inv_p1_pow_alpha_minus_one = (p1_pow_alpha - 1.0).inverse();
                                          if (room_of_grad_1_2 != nullptr) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>> grad_1_2(room_of_grad_1_2, m);
                                                grad_1_2 = alpha_val * inv_p1_pow_alpha_minus_one / (lambda_val - mu_val + y_val);
                                                if (mu_room != nullptr && mu_room != room_of_grad_1_2) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = -grad_1_2;
                                                }
                                                if (lambda_room != nullptr && lambda_room != room_of_grad_1_2) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(lambda_room, m) = (mu_val - y_val) * grad_1_2 / lambda_val;
                                                }
                                                if (room_of_grad_1_2 == mu_room) {
                                                      grad_1_2 = -grad_1_2;
                                                } else if (room_of_grad_1_2 == lambda_room) {
                                                      grad_1_2 = (mu_val - y_val) * grad_1_2 / lambda_val;
                                                }
                                          }
                                          if (alpha_room != nullptr) {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(temp)>>::value) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                                                          = std::log(static_cast<double>(temp)) * inv_p1_pow_alpha_minus_one;
                                                } else {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = temp.log() * inv_p1_pow_alpha_minus_one;
                                                }
                                          }
                                    }
                              };
                        const auto with_alpha = [&](const auto& y_val, const auto& mu_val, const auto& lambda_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, lambda_val,
                                                           Eigen::Map<const Eigen::Array<double, -1, 1>>(alpha_r.plain_values + s, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, lambda_val, alpha_r.value(s));
                              }
                        };
                        const auto with_lambda = [&](const auto& y_val, const auto& mu_val) {
                              if (lambda_r.is_a_column) {
                                    with_alpha(y_val, mu_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(lambda_r.plain_values + s, m));
                              } else {
                                    with_alpha(y_val, mu_val, lambda_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_lambda(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(mu_r.plain_values + s, m));
                              } else {
                                    with_lambda(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  //// (cut KL1lpt b, cdb946f3's 11:4x: with temp a column and alpha's room asked for, each row's temp and
                  ////  p1_pow_alpha go into the forward's pieces, and alpha's line then runs over the chunk with Eigen's log
                  ////  of the held temp, as stock and the Eigen path above; the other lines are arithmetic, row by row)
                  const bool alpha_by_the_pieces = m > 0 && alpha_room != nullptr && temp_is_a_column && room_of_temp != nullptr
                                                   && room_of_p1_pow_alpha != nullptr;
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double mu_val = mu_r.value(n);
                        const double lambda_val = lambda_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double temp = 1.0 + (y_val - mu_val) / lambda_val;
                        const double p1_pow_alpha = std::pow(temp, alpha_val);
                        const double inv_p1_pow_alpha_minus_one = 1.0 / (p1_pow_alpha - 1.0);
                        const double grad_1_2 = alpha_val * inv_p1_pow_alpha_minus_one / (lambda_val - mu_val + y_val);
                        if (y_room != nullptr) y_room[n - s] = grad_1_2;
                        if (mu_room != nullptr) mu_room[n - s] = -grad_1_2;
                        if (lambda_room != nullptr) lambda_room[n - s] = (mu_val - y_val) * grad_1_2 / lambda_val;
                        // if (alpha_room != nullptr) alpha_room[n - s] = std::log(temp) * inv_p1_pow_alpha_minus_one;
                        if (alpha_by_the_pieces) {
                              room_of_temp[n - s] = temp;
                              room_of_p1_pow_alpha[n - s] = p1_pow_alpha;
                        } else if (alpha_room != nullptr) {
                              alpha_room[n - s] = std::log(temp) * inv_p1_pow_alpha_minus_one;
                        }
                  }
                  if (alpha_by_the_pieces) {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                            = Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_temp, m).log()
                              * (Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_p1_pow_alpha, m) - 1.0).inverse();
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
