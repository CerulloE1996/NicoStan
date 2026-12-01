#pragma once
//// pareto_type_2_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/pareto_type_2_lccdf.hpp, term for term and in its order
//// (log_temp = log1p((y - mu) / lambda), P = -sum(alpha log_temp), its partials through
//// rep_deriv = alpha / (y - mu + lambda), alpha's -log_temp), written into the store of the evaluation made once
//// instead of the containers Stan makes. The forward runs the value and each row's partials chunk by chunk; the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX55: the streaming node of pareto_type_2_lccdf over two pure-numbers held columns, lambda and alpha, through
////  TH2, mu a number, EX54's form (pareto_type_2_lcdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R.
////  Stock's edge<2> = rep_deriv * (y - mu) / lambda and partials<3> = -log_temp (prim/prob/pareto_type_2_lccdf.hpp),
////  worked out again in the reverse row by row)
class node_of_streamed_pareto_type_2_lccdf final : public stan::math::vari {

public:
      const long lambda_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_;

      node_of_streamed_pareto_type_2_lccdf(const double value,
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
                                                             const double log_temp = stan::math::log1p((y_dbl - mu_dbl) / lambda_dbl);
                                                             const double rep_deriv = alpha_dbl / (y_dbl - mu_dbl + lambda_dbl);
                                                             lambda_adjs[k] = seed * (rep_deriv * (y_dbl - mu_dbl) / lambda_dbl);
                                                             alpha_adjs[k] = seed * (-log_temp);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lccdf_by_chunks(const T_y& y,
                                                                                const T_loc& mu,
                                                                                const T_scale& lambda,
                                                                                const T_shape& alpha) {

      static constexpr const char* function = "pareto_type_2_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", lambda, "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, lambda, alpha));
      //// (cut EX55: TH2 streaming when lambda and alpha are both pure-numbers held DAGs (two places), mu a number and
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
            constexpr bool ex55_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex55_y_is_a_number) {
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
                        if constexpr (ex55_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex55_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double mu_dbl = static_cast<double>(mu);
                  double sum_alpha_log_temp = 0.0;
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
                                                                 //// (stock's sum(alpha * log_temp), row by row; P is its negative)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       sum_alpha_log_temp += alpha_vals[k] * stan::math::log1p((y_dbl - mu_dbl) / lambda_vals[k]);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, lambda, alpha positive finite, then y >= mu)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_lambda) stan::math::check_positive_finite(function, "Scale parameter", first_bad_lambda);
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        if (a_y_below_mu) stan::math::check_greater_or_equal(function, "Random variable", stan::math::value_of(y), mu_dbl);
                        return stan::math::var(new node_of_streamed_pareto_type_2_lccdf(-sum_alpha_log_temp, lambda_place, alpha_place, R, stream_chunk, y_ptr, y_sc, mu_dbl));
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
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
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
      //// (Stan's own Eigen body of pareto_type_2_lccdf on each chunk, term for term: log_temp = log1p((y - mu) /
      ////  lambda), P = -sum(alpha log_temp), rep_deriv = alpha / (y - mu + lambda), the partials -rep_deriv,
      ////  rep_deriv (y - mu) / lambda, rep_deriv and -log_temp (a scalar alpha its sum, as Stan's broadcast); its
      ////  to_ref intermediates held in the one workspace of the chunks, taken once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_temp, w_rep_deriv;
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
            //// (Stan's checks: y nonnegative; lambda, alpha positive finite; y at least mu)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of(y_val >= mu_val);
            //// (cut SQ1k b, as SQ1j b: the hold only when alpha has vars (stock :59-60, to_ref_if<shape>); else the lazy
            ////  log1p, worked out once a row inside the sum below. Before, the hold always, kept)
            // const auto log_temp = w_log_temp.hold(log1p_of((y_val - mu_val) / lambda_val), n);
            const auto log_temp = [&]() {
                  if constexpr (alpha_has_vars) {
                        return w_log_temp.hold(log1p_of((y_val - mu_val) / lambda_val), n);
                  } else {
                        return log1p_of((y_val - mu_val) / lambda_val);
                  }
            }();
            //// (cut SQ1k: stock holds log_temp only when alpha has vars; else it is log1p's lazy lambda, no packets, so
            ////  -sum(alpha log_temp) (:61) is sequential: each -t_i in turn into P, from 0, its negated sum exactly)
            if constexpr (alpha_has_vars) {
                  P -= sum_of_the_chunk(alpha_val * log_temp, n);
            } else {
                  add_the_sum_of_the_chunk(P, -(alpha_val * log_temp), n);
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here || lambda_takes_it_here) {
                  const auto rep_deriv = w_rep_deriv.hold(alpha_val / (y_val - mu_val + lambda_val), n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv);
                  }
                  if (lambda_takes_it_here) {
                        take_the_partials_of_the_chunk(lambda_o, s, n, rep_deriv * (y_val - mu_val) / lambda_val);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                  }
            }
            if (alpha_takes_it_here) {
                  //// (cut SN1p2c, cdb946f3's 20:0x: a one-number alpha takes stock's broadcast sum(-log_temp * N /
                  ////  max_size(y, mu, lambda)) (:92-94); a column of alpha stock's -log_temp itself)
                  // take_the_partials_of_the_chunk(alpha_o, s, n, -log_temp);
                  if (alpha_o.is_a_column) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, -log_temp);
                  } else {
                        take_the_partials_of_the_chunk(alpha_o, s, n,
                                                       -log_temp * static_cast<double>(R)
                                                           / static_cast<double>(stan::math::max_size(y, mu, lambda)));
                  }
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -rep_deriv for
            ////  y, rep_deriv (y - mu) / lambda for lambda, rep_deriv for mu, -log_temp for alpha)
            if (column_added_in_the_forward == &alpha_o) {
                  alpha_o.add_the_partials_of_the_rows(s, n, -log_temp);
            } else if (column_added_in_the_forward != nullptr) {
                  const auto rep_deriv = w_rep_deriv.hold(alpha_val / (y_val - mu_val + lambda_val), n);
                  if (column_added_in_the_forward == &y_o) {
                        y_o.add_the_partials_of_the_rows(s, n, -rep_deriv);
                  } else if (column_added_in_the_forward == &lambda_o) {
                        lambda_o.add_the_partials_of_the_rows(s, n, rep_deriv * (y_val - mu_val) / lambda_val);
                  } else {
                        mu_o.add_the_partials_of_the_rows(s, n, rep_deriv);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(lambda_o, lambda, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double lambda_i = lambda_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: y nonnegative; lambda, alpha positive finite; y at least mu)
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(lambda_i) && lambda_i > 0
                      && std::isfinite(alpha_i) && alpha_i > 0 && y_i >= mu_i;
                  const double log_temp = std::log1p((y_i - mu_i) / lambda_i);
                  P -= alpha_i * log_temp;
                  //// (Stan's partials)
                  if constexpr (y_has_vars || mu_has_vars || lambda_has_vars) {
                        const double rep_deriv = alpha_i / (y_i - mu_i + lambda_i);
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -rep_deriv);
                        }
                        if constexpr (lambda_has_vars) {
                              lambda_o.take_the_partial(i, rep_deriv * (y_i - mu_i) / lambda_i);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, rep_deriv);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, -log_temp);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(lambda));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_greater_or_equal(function, "Random variable", stan::math::value_of(y),
                                               stan::math::value_of(mu));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_type_2_lccdf, as the chunk loop above takes them
            ////  (prim/prob/pareto_type_2_lccdf.hpp :60-94): log_temp = log1p((y - mu) / lambda), rep_deriv = alpha / (y -
            ////  mu + lambda): -rep_deriv for y, rep_deriv for mu, rep_deriv (y - mu) / lambda for lambda, -log_temp for
            ////  alpha; the operands' values from their own records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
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
                  //// (cut EX5k, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/pareto_type_2_lccdf.hpp :63-95) into the rooms, log1p through
                  ////  log1p_of as apply_scalar_unary. A column with no plain values keeps the loop below)
                  bool the_chunk_is_done = false;
                  const auto view_of = [s, m](const operand_run_by_chunks& r, const auto& f) {
                        if (!r.is_a_column) {
                              f(r.value(s));
                              return;
                        }
                        (void)r.value(s);
                        if (r.plain_values != nullptr) f(Eigen::Map<const Eigen::Array<double, -1, 1>>(r.plain_values + s, m));
                  };
                  if (m > 0) {
                        view_of(y_r, [&](const auto& y_v) {
                              view_of(mu_r, [&](const auto& mu_v) {
                                    view_of(lambda_r, [&](const auto& lambda_v) {
                                          view_of(alpha_r, [&](const auto& alpha_v) {
                                                if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v + mu_v + lambda_v + alpha_v)>>::value)) {
                                                      const auto rep_deriv = alpha_v / (y_v - mu_v + lambda_v);
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -rep_deriv;
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = rep_deriv;
                                                      if (lambda_room != nullptr) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(lambda_room, m) = rep_deriv * (y_v - mu_v) / lambda_v;
                                                      }
                                                      if (alpha_room != nullptr) {
                                                            if constexpr (std::is_arithmetic<std::decay_t<decltype((y_v - mu_v) / lambda_v)>>::value) {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m).setConstant(-log1p_of((y_v - mu_v) / lambda_v));
                                                            } else {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = -log1p_of((y_v - mu_v) / lambda_v);
                                                            }
                                                      }
                                                      the_chunk_is_done = true;
                                                }
                                          });
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double mu_val = mu_r.value(n);
                        const double lambda_val = lambda_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double rep_deriv = alpha_val / (y_val - mu_val + lambda_val);
                        if (y_room != nullptr) y_room[n - s] = -rep_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = rep_deriv;
                        if (lambda_room != nullptr) lambda_room[n - s] = rep_deriv * (y_val - mu_val) / lambda_val;
                        if (alpha_room != nullptr) alpha_room[n - s] = -std::log1p((y_val - mu_val) / lambda_val);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
