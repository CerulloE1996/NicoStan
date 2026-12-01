#pragma once
//// pareto_type_2_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/pareto_type_2_cdf.hpp, term for term and in its order
//// (summed = lambda + y - mu, temp = summed / lambda, p1_pow_alpha = pow(temp, -alpha), P = prod(1 - p1_pow_alpha), its
//// partials through P_div_Pn = P / (1 - p1_pow_alpha) and grad_1_2), written into the store of the evaluation made
//// once instead of the containers Stan makes. Every partial of Stan holds the factor P, the product over all the rows:
//// each row's partial is written without it, P is made up across the chunks, and every partial is multiplied by P
//// once after the last chunk (one pass, no second store). The one node's reverse adds the adjoint times the partials
//// chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (Stan's pow of a chunk, as apply_scalar_binary runs it: std::pow on each pair of elements, a number paired with
////  every element; two numbers take std::pow)
template <typename A, typename B>
inline auto pow_of_pareto_type_2_cdf(const A& a,
                                     const B& b) {

      constexpr bool a_is_a_number = std::is_arithmetic<std::decay_t<A>>::value;
      constexpr bool b_is_a_number = std::is_arithmetic<std::decay_t<B>>::value;
      if constexpr (a_is_a_number && b_is_a_number) {
            return std::pow(static_cast<double>(a), static_cast<double>(b));
      } else if constexpr (b_is_a_number) {
            const double p = static_cast<double>(b);
            return a.unaryExpr([p](const double x) { return std::pow(x, p); });
      } else if constexpr (a_is_a_number) {
            const double base = static_cast<double>(a);
            return b.unaryExpr([base](const double x) { return std::pow(base, x); });
      } else {
            return a.binaryExpr(b, [](const double x, const double p) { return std::pow(x, p); });
      }

}

//// (cut EX56: the streaming node of pareto_type_2_cdf over two pure-numbers held columns, lambda and alpha, through
////  TH2, mu a number, EX54's form as a product (EX45, beta_cdf.hpp): 8 scalar and pointer fields on Stan's arena,
////  nothing of R. Stock's edge<2> = (mu - y) / lambda * grad_1_2 and partials<3> = log(temp) * p1_pow_alpha * P_div_Pn
////  (prim/prob/pareto_type_2_cdf.hpp); P kept from the forward, the rest worked out again in the reverse row by row)
class node_of_streamed_pareto_type_2_cdf final : public stan::math::vari {

public:
      const long lambda_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_;
      const double P_;

      node_of_streamed_pareto_type_2_cdf(const double value,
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
            mu_(mu),
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double mu_dbl = mu_;
            const double P = P_;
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
                                                             const double summed = lambda_dbl + y_dbl - mu_dbl;
                                                             const double temp = summed / lambda_dbl;
                                                             const double p1_pow_alpha = std::pow(temp, -alpha_dbl);
                                                             const double P_div_Pn = P / (1.0 - p1_pow_alpha);
                                                             const double grad_1_2 = p1_pow_alpha / summed * alpha_dbl * P_div_Pn;
                                                             lambda_adjs[k] = seed * ((mu_dbl - y_dbl) / lambda_dbl * grad_1_2);
                                                             alpha_adjs[k] = seed * (std::log(temp) * p1_pow_alpha * P_div_Pn);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_cdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& lambda,
                                                                              const T_shape& alpha) {

      static constexpr const char* function = "pareto_type_2_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", lambda, "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, lambda, alpha));
      //// (cut EX56: TH2 streaming when lambda and alpha are both pure-numbers held DAGs (two places), mu a number and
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
            constexpr bool ex56_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex56_y_is_a_number) {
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
                        if constexpr (ex56_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex56_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double mu_dbl = static_cast<double>(mu);
                  double P = 1.0;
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
                                                                 //// (stock's P = prod(1.0 - p1_pow_alpha), row by row)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       const double temp = (lambda_vals[k] + y_dbl - mu_dbl) / lambda_vals[k];
                                                                       P *= 1.0 - std::pow(temp, -alpha_vals[k]);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, lambda, alpha positive finite, then y >= mu)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_lambda) stan::math::check_positive_finite(function, "Scale parameter", first_bad_lambda);
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        if (a_y_below_mu) stan::math::check_greater_or_equal(function, "Random variable", stan::math::value_of(y), mu_dbl);
                        return stan::math::var(new node_of_streamed_pareto_type_2_cdf(P, lambda_place, alpha_place, R, stream_chunk, y_ptr, y_sc, mu_dbl));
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
      //// (cut CF1pt, cdb946f3's CDF-FACTOR class: every column of parameters is of kind 3, its stock line, P_div_Pn =
      ////  P / (1 - p1_pow_alpha) inside, worked out in the reverse once P is known; the kind chosen before, kept)
      // const int kind_of_the_partials
      //     = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
      //           ? 3 : 0;
      (void)columns_of_numbers;
      (void)bytes_of_a_row;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
      //// (the row's p1_pow_alpha of stock :62-64, kept in the store of the evaluation, R numbers taken once, for the
      ////  second pass and the reverse's lines; none when no operand has parameters)
      double* const p1_pow_alpha_of_the_rows = (stan::is_constant_all<T_y, T_loc, T_scale, T_shape>::value == false)
                                                   ? ::nico::auto_chunking::numbers_of_the_evaluation(R)
                                                   : nullptr;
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
      double P = 1.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of pareto_type_2_cdf on each chunk, term for term: summed = lambda_val + y_val - mu_val,
      ////  temp = summed / lambda_val, p1_pow_alpha = pow(temp, -alpha_val), the chunk's prod(1 - p1_pow_alpha) into P
      ////  (Stan's 1 - p1_pow_alpha itself when every operand is a scalar); the partials without their factor P (P_div_Pn
      ////  / P = 1 / (1 - p1_pow_alpha)): grad_1_2 = p1_pow_alpha / summed alpha_val / (1 - p1_pow_alpha), -grad_1_2,
      ////  (mu_val - y_val) / lambda_val grad_1_2, grad_1_2, log(temp) p1_pow_alpha / (1 - p1_pow_alpha); its to_ref
      ////  intermediates held in the one workspace of the chunks, taken once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_summed, w_temp, w_p1_pow_alpha, w_one_over_Pn, w_grad_1_2;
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
            const auto summed = w_summed.hold(lambda_val + y_val - mu_val, n);
            const auto temp = w_temp.hold(summed / lambda_val, n);
            const auto p1_pow_alpha = w_p1_pow_alpha.hold(pow_of_pareto_type_2_cdf(temp, -alpha_val), n);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(p1_pow_alpha)>>::value) {
                  P *= 1.0 - p1_pow_alpha;
            } else {
                  P *= (1.0 - p1_pow_alpha).prod();
            }
            //// (cut CF1pt: the chunk's p1_pow_alpha into the store, for the second pass and the reverse; no partial here,
            ////  as P is not known yet. The partials taken before, kept, never compiled)
            if (p1_pow_alpha_of_the_rows != nullptr) {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(p1_pow_alpha)>>::value) {
                        for (long i = 0; i < n; i++) p1_pow_alpha_of_the_rows[s + i] = p1_pow_alpha;
                  } else {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(p1_pow_alpha_of_the_rows + s, n) = p1_pow_alpha;
                  }
            }
#if 0
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here || lambda_takes_it_here || alpha_takes_it_here) {
                  const auto one_over_Pn = w_one_over_Pn.hold(1.0 / (1.0 - p1_pow_alpha), n);
                  if (y_takes_it_here || mu_takes_it_here || lambda_takes_it_here) {
                        const auto grad_1_2 = w_grad_1_2.hold(p1_pow_alpha / summed * alpha_val * one_over_Pn, n);
                        if (mu_takes_it_here) {
                              take_the_partials_of_the_chunk(mu_o, s, n, -grad_1_2);
                        }
                        if (lambda_takes_it_here) {
                              take_the_partials_of_the_chunk(lambda_o, s, n, (mu_val - y_val) / lambda_val * grad_1_2);
                        }
                        if (y_takes_it_here) {
                              take_the_partials_of_the_chunk(y_o, s, n, grad_1_2);
                        }
                  }
                  if (alpha_takes_it_here) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, log_of(temp) * p1_pow_alpha * one_over_Pn);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1pt)
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double lambda_i = lambda_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: y nonnegative; lambda, alpha positive finite; y at least mu)
                  every_row_checks = every_row_checks && y_i >= 0 && std::isfinite(lambda_i) && lambda_i > 0
                      && std::isfinite(alpha_i) && alpha_i > 0 && y_i >= mu_i;
                  const double summed = lambda_i + y_i - mu_i;
                  const double temp = summed / lambda_i;
                  const double p1_pow_alpha = std::pow(temp, -alpha_i);
                  P *= 1.0 - p1_pow_alpha;
                  //// (Stan's partials without the factor P: P_div_Pn / P = 1 / (1 - p1_pow_alpha))
                  const double one_over_Pn = 1.0 / (1.0 - p1_pow_alpha);
                  if constexpr (y_has_vars || mu_has_vars || lambda_has_vars) {
                        const double grad_1_2 = p1_pow_alpha / summed * alpha_i * one_over_Pn;
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, -grad_1_2);
                        }
                        if constexpr (lambda_has_vars) {
                              lambda_o.take_the_partial(i, (mu_i - y_i) / lambda_i * grad_1_2);
                        }
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, grad_1_2);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, std::log(temp) * p1_pow_alpha * one_over_Pn);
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
      //// (cut CF1pt: no factor on any partial. A one-number operand with parameters takes stock's lines with P_div_Pn =
      ////  P / (1 - p1_pow_alpha) inside (:69-92), summed as stock's broadcast does, in a second pass of the chunks on
      ////  the forward's own rooms and the store's p1_pow_alpha; every column of parameters is of kind 3, its lines in
      ////  the reverse below)
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool mu_is_one_number = mu_has_vars && !mu_o.is_a_column;
      const bool lambda_is_one_number = lambda_has_vars && !lambda_o.is_a_column;
      const bool alpha_is_one_number = alpha_has_vars && !alpha_o.is_a_column;
      if (y_is_one_number || mu_is_one_number || lambda_is_one_number || alpha_is_one_number) {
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
                  const auto summed = w_summed.hold(lambda_val + y_val - mu_val, n);
                  const auto temp = w_temp.hold(summed / lambda_val, n);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> p1_pow_alpha(p1_pow_alpha_of_the_rows + s, n);
                  const auto P_div_Pn = w_one_over_Pn.hold(P / (1.0 - p1_pow_alpha), n);
                  if (y_is_one_number || mu_is_one_number || lambda_is_one_number) {
                        const auto grad_1_2 = w_grad_1_2.hold(p1_pow_alpha / summed * alpha_val * P_div_Pn, n);
                        if (mu_is_one_number) {
                              mu_o.partial_of_the_scalar += sum_of_the_chunk(-grad_1_2, n);
                        }
                        if (lambda_is_one_number) {
                              lambda_o.partial_of_the_scalar += sum_of_the_chunk((mu_val - y_val) / lambda_val * grad_1_2, n);
                        }
                        if (y_is_one_number) {
                              y_o.partial_of_the_scalar += sum_of_the_chunk(grad_1_2, n);
                        }
                  }
                  if (alpha_is_one_number) {
                        alpha_o.partial_of_the_scalar += sum_of_the_chunk(log_of(temp) * p1_pow_alpha * P_div_Pn, n);
                  }
            }
      }
      //// (the factor P of every partial before cut CF1pt, kept, never compiled)
#if 0
      for (int k = 0; k < 4; k++) {
            operand_run_by_chunks& ok = o[k];
            if (!ok.has_vars) continue;
            if (ok.is_a_column) {
                  //// (now the factor of its partials, applied in the reverse; no second pass over the store)
                  ok.factor_of_the_partials *= P;
                  // for (long s = 0; s < R; s += rows_of_a_chunk) {
                  //       const long e = std::min(R, s + rows_of_a_chunk);
                  //       for (long i = s; i < e; i++) ok.partials[i] *= P;
                  // }
            } else {
                  ok.partial_of_the_scalar *= P;
            }
      }
#endif  //// (end of the factor loop before cut CF1pt)
      if (kind_of_the_partials == 3) {
            //// (cut CF1pt: stock's partials (:69-92) on the chunk, Eigen arrays as stock's: summed = lambda + y - mu,
            ////  temp = summed / lambda, p1_pow_alpha the forward's (the store), P_div_Pn = P / (1 - p1_pow_alpha),
            ////  grad_1_2 = p1_pow_alpha / summed alpha P_div_Pn into the first room asked for of y, mu, lambda, then
            ////  mu's -grad_1_2, lambda's (mu - y) / lambda grad_1_2, y's grad_1_2, that room its own last; alpha's
            ////  log(temp) p1_pow_alpha P_div_Pn its own assignment (Eigen's log). A one-number operand is its double;
            ////  the row loop below for an operand with no plain values; the lines before, kept)
            const auto lines_of_cf1pt = [P, p1_pow_alpha_of_the_rows](const operand_run_by_chunks* operands,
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
                  if (m <= 0) return;
                  if (y_r.is_a_column) (void)y_r.value(s);
                  if (mu_r.is_a_column) (void)mu_r.value(s);
                  if (lambda_r.is_a_column) (void)lambda_r.value(s);
                  if (alpha_r.is_a_column) (void)alpha_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!mu_r.is_a_column || mu_r.plain_values != nullptr)
                                                    && (!lambda_r.is_a_column || lambda_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr);
                  double* const room_of_grad_1_2 = y_room != nullptr ? y_room : (mu_room != nullptr ? mu_room : lambda_room);
                  if (every_value_is_plain) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> p1_pow_alpha(p1_pow_alpha_of_the_rows + s, m);
                        const auto the_lines_of_the_chunk
                            = [&](const auto& y_val, const auto& mu_val, const auto& lambda_val, const auto& alpha_val) {
                                    const auto summed = lambda_val + y_val - mu_val;
                                    const auto temp = summed / lambda_val;
                                    const auto P_div_Pn = P / (1.0 - p1_pow_alpha);
                                    if (room_of_grad_1_2 != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>> grad_1_2(room_of_grad_1_2, m);
                                          grad_1_2 = p1_pow_alpha / summed * alpha_val * P_div_Pn;
                                          if (mu_room != nullptr && mu_room != room_of_grad_1_2) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = -grad_1_2;
                                          }
                                          if (lambda_room != nullptr && lambda_room != room_of_grad_1_2) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(lambda_room, m) = (mu_val - y_val) / lambda_val * grad_1_2;
                                          }
                                          if (room_of_grad_1_2 == mu_room) {
                                                grad_1_2 = -grad_1_2;
                                          } else if (room_of_grad_1_2 == lambda_room) {
                                                grad_1_2 = (mu_val - y_val) / lambda_val * grad_1_2;
                                          }
                                    }
                                    if (alpha_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(temp)>>::value) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                                                    = std::log(static_cast<double>(temp)) * p1_pow_alpha * P_div_Pn;
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = temp.log() * p1_pow_alpha * P_div_Pn;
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
                  const bool temp_is_a_column_here = y_r.is_a_column || mu_r.is_a_column || lambda_r.is_a_column;
                  for (long i = s; i < s + m; i++) {
                        const double y_val = y_r.value(i);
                        const double mu_val = mu_r.value(i);
                        const double lambda_val = lambda_r.value(i);
                        const double alpha_val = alpha_r.value(i);
                        const double summed = lambda_val + y_val - mu_val;
                        const double temp = summed / lambda_val;
                        const double p1_pow_alpha = p1_pow_alpha_of_the_rows[i];
                        const double P_div_Pn = P / (1.0 - p1_pow_alpha);
                        const double grad_1_2 = p1_pow_alpha / summed * alpha_val * P_div_Pn;
                        if (y_room != nullptr) y_room[i - s] = grad_1_2;
                        if (mu_room != nullptr) mu_room[i - s] = -grad_1_2;
                        if (lambda_room != nullptr) lambda_room[i - s] = (mu_val - y_val) / lambda_val * grad_1_2;
                        //// (cut CF1pt b: with temp a column, alpha's line takes Eigen's packet log as stock's: temp here,
                        ////  row by row, then the log over the chunk and the rest of the line below; a one-number temp
                        ////  keeps stock's scalar log; the row's std::log before, kept)
                        // if (alpha_room != nullptr) alpha_room[i - s] = std::log(temp) * p1_pow_alpha * P_div_Pn;
                        if (alpha_room != nullptr) {
                              alpha_room[i - s] = temp_is_a_column_here ? temp : std::log(temp) * p1_pow_alpha * P_div_Pn;
                        }
                  }
                  if (alpha_room != nullptr && temp_is_a_column_here && m > 0) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> log_temp(alpha_room, m);
                        log_temp = log_temp.log();
                        for (long i = s; i < s + m; i++) {
                              const double p1_pow_alpha = p1_pow_alpha_of_the_rows[i];
                              const double P_div_Pn = P / (1.0 - p1_pow_alpha);
                              alpha_room[i - s] = alpha_room[i - s] * p1_pow_alpha * P_div_Pn;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines_of_cf1pt)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines_of_cf1pt)>{lines_of_cf1pt}));
      }
#if 0
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_type_2_cdf before the product (prim/prob/pareto_type_2_cdf.hpp :58-93), as the
            ////  chunk loop above takes them: summed = lambda + y - mu, temp = summed / lambda, p1_pow_alpha = pow(temp,
            ////  -alpha), one_over_Pn = 1 / (1 - p1_pow_alpha), grad_1_2 = p1_pow_alpha / summed alpha one_over_Pn:
            ////  grad_1_2 for y, -grad_1_2 for mu, (mu - y) / lambda grad_1_2 for lambda, log(temp) p1_pow_alpha
            ////  one_over_Pn for alpha; the product P is each column's factor_of_the_partials (above), applied by the
            ////  reverse; the operands' values from their own records, nothing captured)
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
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double mu_val = mu_r.value(n);
                        const double lambda_val = lambda_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double summed = lambda_val + y_val - mu_val;
                        const double temp = summed / lambda_val;
                        const double p1_pow_alpha = std::pow(temp, -alpha_val);
                        const double one_over_Pn = 1.0 / (1.0 - p1_pow_alpha);
                        const double grad_1_2 = p1_pow_alpha / summed * alpha_val * one_over_Pn;
                        if (y_room != nullptr) y_room[n - s] = grad_1_2;
                        if (mu_room != nullptr) mu_room[n - s] = -grad_1_2;
                        if (lambda_room != nullptr) lambda_room[n - s] = (mu_val - y_val) / lambda_val * grad_1_2;
                        if (alpha_room != nullptr) alpha_room[n - s] = std::log(temp) * p1_pow_alpha * one_over_Pn;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(P, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
#endif  //// (end of the lines before cut CF1pt)
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
