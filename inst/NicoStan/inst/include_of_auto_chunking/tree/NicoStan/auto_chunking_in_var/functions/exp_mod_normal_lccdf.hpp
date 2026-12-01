#pragma once
//// exp_mod_normal_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/exp_mod_normal_lccdf.hpp (its stock body), row for row and in its
//// order, written into the store of the evaluation made once instead of the whole arrays Stan makes. The forward runs
//// the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk
//// by chunk; an operand of size 1 takes the sum of its rows, as Stan's broadcast. Stan's return at the first infinite
//// y (-infinity for a y above 0, else 0, gradient 0) is kept. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exp_mod_normal_lccdf_declared.hpp>
#include <stan/math/prim/fun/erf.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut EX10: Task 20b streaming node of exp_mod_normal_lccdf over a pure-numbers held mu, sigma and lambda numbers,
////  the WB1 form (weibull_lccdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Mu's partial, stock's
////  partials<1> = (deriv_1 - deriv_2 + deriv_3) / ccdf_n (prim/prob/exp_mod_normal_lccdf.hpp), worked out again in
////  the reverse chunk by chunk, its terms in the chain's scratch of the forward (tag 2811281662L, the same size, so
////  the same block))
class node_of_streamed_exp_mod_normal_lccdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_value_;
      const double lambda_value_;

      node_of_streamed_exp_mod_normal_lccdf(const double value,
                                            const long mu_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const double* const y_ptr,
                                            const double y_scalar,
                                            const double sigma_value,
                                            const double lambda_value)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_value_(sigma_value),
            lambda_value_(lambda_value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double lambda_dbl = lambda_value_;
            const double inv_sigma = stan::math::inv(sigma_value_);
            const double v = lambda_value_ * sigma_value_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex10_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281662L>>(6 * chunk_cap).data();
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> diff(ex10_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex10_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff_diff(ex10_buf + 2 * chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> erf_calc(ex10_buf + 3 * chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_term(ex10_buf + 4 * chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> ccdf_n(ex10_buf + 5 * chunk_cap, m);
                                                   if (y_ptr_ != nullptr) {
                                                         diff = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m) - mu_val;
                                                   } else {
                                                         diff = y_scalar_ - mu_val;
                                                   }
                                                   scaled_diff = diff * stan::math::INV_SQRT_TWO * inv_sigma;
                                                   scaled_diff_diff = scaled_diff - v * stan::math::INV_SQRT_TWO;
                                                   erf_calc = scaled_diff_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                   erf_calc = 0.5 * (1 + erf_calc);
                                                   exp_term = (0.5 * (v * v) - lambda_dbl * diff).exp();
                                                   ccdf_n = scaled_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                   ccdf_n = 0.5 - 0.5 * ccdf_n + exp_term * erf_calc;
                                                   //// (stock's deriv_1 - deriv_2 + deriv_3, over ccdf_n)
                                                   Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                       = seed * ((lambda_dbl * exp_term * erf_calc - stan::math::INV_SQRT_TWO_PI * exp_term * (-scaled_diff_diff.square()).exp() * inv_sigma + stan::math::INV_SQRT_TWO_PI * (-scaled_diff.square()).exp() * inv_sigma) / ccdf_n);
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
stan::return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lccdf_by_chunks(const T_y& y,
                                                                                     const T_loc& mu,
                                                                                     const T_scale& sigma,
                                                                                     const T_inv_scale& lambda) {

      using stan::math::erf;
      using stan::math::exp;
      using stan::math::inv;
      using stan::math::INV_SQRT_TWO;
      using stan::math::INV_SQRT_TWO_PI;
      using stan::math::log;
      using stan::math::SQRT_TWO;
      using stan::math::square;
      static constexpr const char* function = "exp_mod_normal_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma, "Inv_scale paramter", lambda);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, lambda));
      //// (cut EX10: Task 20b streaming when mu is a pure-numbers held DAG, sigma and lambda numbers in bounds and y numbers
      ////  that persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_scale>>::value && std::is_arithmetic<std::decay_t<T_inv_scale>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex10_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double sigma_dbl = static_cast<double>(sigma);
            const double lambda_dbl = static_cast<double>(lambda);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex10_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(sigma_dbl) && sigma_dbl > 0.0 && std::isfinite(lambda_dbl) && lambda_dbl > 0.0
                && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (six chunks of doubles: diff, scaled_diff, scaled_diff_diff, erf_calc, exp_term, ccdf_n, each held apart as
                  ////  stock's to_ref)
                  double* const ex10_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281662L>>(6 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex10_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex10_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (stock's inv_sigma = inv(sigma_val), v = lambda_val * sigma_val)
                  const double inv_sigma = stan::math::inv(sigma_dbl);
                  const double v = lambda_dbl * sigma_dbl;
                  double ccdf_log = 0.0;
                  bool a_y_of_nan = false;
                  bool an_infinite_y = false;
                  double first_infinite_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_mu && !mu_val.isFinite().all()) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!std::isfinite(vals[k])) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             //// (stock: the first infinite y, in row order, returns its build after the checks)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_dbl)) a_y_of_nan = true;
                                                                   if (std::isinf(y_dbl) && !an_infinite_y) {
                                                                         an_infinite_y = true;
                                                                         first_infinite_y = y_dbl;
                                                                   }
                                                             }
                                                             if (a_y_of_nan || has_bad_mu || an_infinite_y) return;
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> diff(ex10_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex10_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff_diff(ex10_buf + 2 * chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> erf_calc(ex10_buf + 3 * chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_term(ex10_buf + 4 * chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> ccdf_n(ex10_buf + 5 * chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   diff = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, c) - mu_val;
                                                             } else {
                                                                   diff = y_sc - mu_val;
                                                             }
                                                             //// (stock's body: scaled_diff, scaled_diff_diff, erf_calc, exp_term, ccdf_n, sum(log(ccdf_n)))
                                                             scaled_diff = diff * stan::math::INV_SQRT_TWO * inv_sigma;
                                                             scaled_diff_diff = scaled_diff - v * stan::math::INV_SQRT_TWO;
                                                             erf_calc = scaled_diff_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                             erf_calc = 0.5 * (1 + erf_calc);
                                                             exp_term = (0.5 * (v * v) - lambda_dbl * diff).exp();
                                                             ccdf_n = scaled_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                             ccdf_n = 0.5 - 0.5 * ccdf_n + exp_term * erf_calc;
                                                             add_the_sum_of_the_chunk(ccdf_log, ccdf_n.log(), c);
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma and lambda (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        //// (stock: ops_partials.build(y > 0 ? negative_infinity() : 0), every partial 0)
                        if (an_infinite_y) return stan::math::var(first_infinite_y > 0 ? stan::math::NEGATIVE_INFTY : 0.0);
                        return stan::math::var(new node_of_streamed_exp_mod_normal_lccdf(ccdf_log, held_place, R, stream_chunk, y_ptr, y_sc, sigma_dbl,
                                                                                        lambda_dbl));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>() + number_column_copied_under_kind_3<T_inv_scale>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, sigma, lambda)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials), operand_of(lambda, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& lambda_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      const bool lambda_takes_it_here = lambda_has_vars && !(lambda_o.is_a_column && lambda_o.kind_of_the_partial == 3);
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      bool a_y_is_infinite = false;
      double value_of_the_first_infinite_y = 0.0;
      //// (Stan's own Eigen body of exp_mod_normal_lccdf on each chunk, term for term and in its order: inv_sigma, diff,
      ////  v, scaled_diff, scaled_diff_diff, erf_calc, exp_term, ccdf_n, the sum of log(ccdf_n); exp_term_2, deriv_1,
      ////  deriv_2, deriv_3, deriv and the partials; its to_ref intermediates held in the one workspace of the chunks,
      ////  taken once and reused for every chunk. Once a row fails a check or a y is infinite, the result is Stan's
      ////  throw or Stan's constant, so the maths of that chunk and of the chunks after it is not made; the checks
      ////  still read every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_diff, w_v, w_scaled_diff, w_scaled_diff_diff, w_erf_calc, w_exp_term;
      workspace_of_a_chunk w_ccdf_n, w_exp_term_2, w_deriv_1, w_deriv_2, w_deriv_3, w_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            fill_the_rows_of(lambda_o, lambda, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, m);
            //// (Stan's checks: y not NaN; mu finite; sigma and lambda positive finite. Stan's first loop: the first
            ////  infinite y returns -infinity for a y above 0, else 0)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity))
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity));
            if (!a_y_is_infinite && any_one_of((y_val == infinity) || (y_val == -infinity))) {
                  a_y_is_infinite = true;
                  const double first_inf_y = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                              return static_cast<double>(y_val);
                        } else {
                              for (long i = 0; i < static_cast<long>(y_val.size()); i++) {
                                    if (std::isinf(y_val[i])) return y_val[i];
                              }
                              return 0.0;
                        }
                  }();
                  value_of_the_first_infinite_y
                      = first_inf_y > 0 ? stan::math::negative_infinity() : 0;
            }
            if (!(every_row_checks && !a_y_is_infinite)) continue;
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
            const auto diff = w_diff.hold(y_val - mu_val, m);
            const auto v = w_v.hold(lambda_val * sigma_val, m);
            const auto scaled_diff = w_scaled_diff.hold(diff * INV_SQRT_TWO * inv_sigma, m);
            const auto scaled_diff_diff = w_scaled_diff_diff.hold(scaled_diff - v * INV_SQRT_TWO, m);
            const auto erf_calc = w_erf_calc.hold(0.5 * (1.0 + [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff_diff)>>::value) {
                        return stan::math::erf(static_cast<double>(scaled_diff_diff));
                  } else {
                        return scaled_diff_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                  }
            }()), m);
            const auto exp_term = w_exp_term.hold(exp_of(0.5 * (v * v) - lambda_val * diff), m);
            const auto ccdf_n = w_ccdf_n.hold(0.5 - 0.5 * [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff)>>::value) {
                        return stan::math::erf(static_cast<double>(scaled_diff));
                  } else {
                        return scaled_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                  }
            }() + exp_term * erf_calc, m);
            ccdf_log += sum_of_the_chunk(log_of(ccdf_n), m);
            //// (cut KL1emnc: under kind 3 stock's deriv_1 is held, so the lines have its room)
            if (kind_of_the_partials == 3) {
                  (void)w_deriv_1.hold(lambda_val * exp_term * erf_calc, m);
            }
            if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || lambda_takes_it_here) {
                  const auto exp_term_2 = w_exp_term_2.hold(exp_of(-(scaled_diff_diff * scaled_diff_diff)), m);
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                        const auto deriv_1 = w_deriv_1.hold(lambda_val * exp_term * erf_calc, m);
                        const auto deriv_2 = w_deriv_2.hold(INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma, m);
                        const auto deriv_3
                            = w_deriv_3.hold(INV_SQRT_TWO_PI * exp_of(-(scaled_diff * scaled_diff)) * inv_sigma, m);
                        if (y_takes_it_here || mu_takes_it_here) {
                              const auto deriv = w_deriv.hold((deriv_1 - deriv_2 + deriv_3) / ccdf_n, m);
                              if (y_takes_it_here) take_the_partials_of_the_chunk(y_o, s, m, -deriv);
                              if (mu_takes_it_here) take_the_partials_of_the_chunk(mu_o, s, m, deriv);
                        }
                        if (sigma_takes_it_here) {
                              take_the_partials_of_the_chunk(
                                  sigma_o, s, m,
                                  ((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO) / ccdf_n);
                        }
                  }
                  if (lambda_takes_it_here) {
                        take_the_partials_of_the_chunk(lambda_o, s, m,
                                                       exp_term
                                                           * ((v * sigma_val - diff) * erf_calc
                                                              - INV_SQRT_TWO_PI * sigma_val * exp_term_2)
                                                           / ccdf_n);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double mu_val = mu_o.value(n);
                  const double sigma_val = sigma_o.value(n);
                  const double lambda_val = lambda_o.value(n);
                  //// (Stan's checks: y not NaN; mu finite; sigma and lambda positive finite. Stan's first loop: the
                  ////  first infinite y returns -infinity for a y above 0, else 0)
                  every_row_checks = every_row_checks && !std::isnan(y_val) && std::isfinite(mu_val)
                      && std::isfinite(sigma_val) && sigma_val > 0 && std::isfinite(lambda_val) && lambda_val > 0;
                  if (!a_y_is_infinite && std::isinf(y_val)) {
                        a_y_is_infinite = true;
                        value_of_the_first_infinite_y = y_val > 0 ? stan::math::negative_infinity() : 0;
                  }
                  if (!(every_row_checks && !a_y_is_infinite)) continue;
                  const double inv_sigma = inv(sigma_val);
                  const double diff = y_val - mu_val;
                  const double v = lambda_val * sigma_val;
                  const double scaled_diff = diff * INV_SQRT_TWO * inv_sigma;
                  const double scaled_diff_diff = scaled_diff - v * INV_SQRT_TWO;
                  const double erf_calc = 0.5 * (1 + erf(scaled_diff_diff));
                  const double exp_term = exp(0.5 * square(v) - lambda_val * diff);
                  const double ccdf_n = 0.5 - 0.5 * erf(scaled_diff) + exp_term * erf_calc;
                  ccdf_log += log(ccdf_n);
                  const double exp_term_2 = exp(-square(scaled_diff_diff));
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const double deriv_1 = lambda_val * exp_term * erf_calc;
                        const double deriv_2 = INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                        const double sq_scaled_diff = square(scaled_diff);
                        const double exp_m_sq_scaled_diff = exp(-sq_scaled_diff);
                        const double deriv_3 = INV_SQRT_TWO_PI * exp_m_sq_scaled_diff * inv_sigma;
                        if constexpr (y_has_vars || mu_has_vars) {
                              const double deriv = (deriv_1 - deriv_2 + deriv_3) / ccdf_n;
                              if constexpr (y_has_vars) y_o.take_the_partial(n, -deriv);
                              if constexpr (mu_has_vars) mu_o.take_the_partial(n, deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(
                                  n,
                                  ((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO) / ccdf_n);
                        }
                  }
                  if constexpr (lambda_has_vars) {
                        lambda_o.take_the_partial(n,
                                                  exp_term
                                                      * ((v * sigma_val - diff) * erf_calc
                                                         - INV_SQRT_TWO_PI * sigma_val * exp_term_2)
                                                      / ccdf_n);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_positive_finite(function, "Inv_scale parameter", stan::math::value_of(lambda));
      }
      if (a_y_is_infinite) {
            //// (Stan's explicit return for an infinite y, its gradient 0)
            return stan::math::var(value_of_the_first_infinite_y);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exp_mod_normal_lccdf (prim/prob/exp_mod_normal_lccdf.hpp), as the chunk loop above
            ////  takes them: inv_sigma, diff = y - mu, v = lambda sigma, scaled_diff = diff / (sigma sqrt 2),
            ////  scaled_diff_diff = scaled_diff - v / sqrt 2, erf_calc = (1 + erf(scaled_diff_diff)) / 2, exp_term =
            ////  exp(v^2 / 2 - lambda diff), ccdf_n = 1/2 - erf(scaled_diff) / 2 + exp_term erf_calc, exp_term_2 =
            ////  exp(-scaled_diff_diff^2), deriv_1 = lambda exp_term erf_calc, deriv_2 = exp_term exp_term_2 inv_sigma /
            ////  sqrt(2 pi), deriv_3 = exp(-scaled_diff^2) inv_sigma / sqrt(2 pi), deriv = (deriv_1 - deriv_2 +
            ////  deriv_3) / ccdf_n: -deriv for y, deriv for mu, ((deriv_1 - deriv_2) v + (deriv_3 - deriv_2)
            ////  scaled_diff sqrt 2) / ccdf_n for sigma, exp_term ((v sigma - diff) erf_calc - sigma exp_term_2 /
            ////  sqrt(2 pi)) / ccdf_n for lambda; the operands' values from their own records)
            //// (cut KL1emnc: the lines run stock's to_ref sequence into the forward's own pieces, as KL1emnl with the lccdf's
            ////  lines: inv_sigma, diff, v, scaled_diff, scaled_diff_diff, erf_calc (std::erf on each element), exp_term
            ////  (Eigen's exp), ccdf_n, deriv_1; exp_term_2 into scaled_diff_diff's piece (its last read); deriv_2 and
            ////  deriv_3 stock's lazy expressions; then y, mu, lambda and sigma, in that order, each into its own room, a
            ////  held column copied first into its own room. The row loop of std::exp before, kept below, no longer reached)
            const auto lines = [piece_of_inv_sigma = w_inv_sigma, piece_of_diff = w_diff, piece_of_v = w_v, piece_of_scaled_diff = w_scaled_diff, piece_of_scaled_diff_diff = w_scaled_diff_diff, piece_of_erf_calc = w_erf_calc, piece_of_exp_term = w_exp_term, piece_of_ccdf_n = w_ccdf_n, piece_of_deriv_1 = w_deriv_1](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const operand_run_by_chunks& lambda_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  double* const lambda_room = rooms[3];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  if (lambda_r.is_a_column && m > 0) (void)lambda_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool lambda_is_held_here = lambda_r.is_a_column && lambda_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr)
                                                   && (!lambda_is_held_here || lambda_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || sigma_room != nullptr || lambda_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lccdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) mu_room[i] = mu_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) sigma_room[i] = sigma_r.value(s + i);
                        }
                        if (lambda_is_held_here) {
                              for (long i = 0; i < m; i++) lambda_room[i] = lambda_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const double* const values_of_lambda = lambda_is_held_here ? lambda_room : lambda_r.plain_values + (lambda_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lccdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& lambda_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val - mu_val + lambda_val * sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lccdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto diff = into_its_piece(piece_of_diff, y_val - mu_val);
                                    const auto v = into_its_piece(piece_of_v, lambda_val * sigma_val);
                                    const auto scaled_diff = into_its_piece(piece_of_scaled_diff, diff * stan::math::INV_SQRT_TWO * inv_sigma);
                                    const auto scaled_diff_diff = into_its_piece(piece_of_scaled_diff_diff, scaled_diff - v * stan::math::INV_SQRT_TWO);
                                    const auto erf_calc = into_its_piece(piece_of_erf_calc, 0.5 * (1.0 + [&]() {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff_diff)>>::value) {
                                                return stan::math::erf(static_cast<double>(scaled_diff_diff));
                                          } else {
                                                return scaled_diff_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                          }
                                    }()));
                                    const auto exp_term = into_its_piece(piece_of_exp_term, exp_of(0.5 * (v * v) - lambda_val * diff));
                                    const auto ccdf_n = into_its_piece(piece_of_ccdf_n, 0.5 - 0.5 * [&]() {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(scaled_diff)>>::value) {
                                                return stan::math::erf(static_cast<double>(scaled_diff));
                                          } else {
                                                return scaled_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                          }
                                    }() + exp_term * erf_calc);
                                    const auto deriv_1 = into_its_piece(piece_of_deriv_1, lambda_val * exp_term * erf_calc);
                                    const auto exp_term_2 = into_its_piece(piece_of_scaled_diff_diff, exp_of(-(scaled_diff_diff * scaled_diff_diff)));
                                    const auto deriv_2 = stan::math::INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                                    const auto deriv_3 = stan::math::INV_SQRT_TWO_PI * exp_of(-(scaled_diff * scaled_diff)) * inv_sigma;
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = -((deriv_1 - deriv_2 + deriv_3) / ccdf_n);
                                    }
                                    if (mu_room != nullptr) {
                                          partials_of_a_chunk(mu_room, m) = (deriv_1 - deriv_2 + deriv_3) / ccdf_n;
                                    }
                                    if (lambda_room != nullptr) {
                                          partials_of_a_chunk(lambda_room, m) = exp_term * ((v * sigma_val - diff) * erf_calc - stan::math::INV_SQRT_TWO_PI * sigma_val * exp_term_2) / ccdf_n;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = ((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * stan::math::SQRT_TWO) / ccdf_n;
                                    }
                              }
                        };
                        const auto with_lambda = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if (lambda_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, array_of_a_chunk(values_of_lambda, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, lambda_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    with_lambda(y_val, mu_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    with_lambda(y_val, mu_val, sigma_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_sigma(y_val, array_of_a_chunk(values_of_mu, m));
                              } else {
                                    with_sigma(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double sigma_val = sigma_r.value(n);
                        const double lambda_val = lambda_r.value(n);
                        const double inv_sigma = 1.0 / sigma_val;
                        const double diff = y_r.value(n) - mu_r.value(n);
                        const double v = lambda_val * sigma_val;
                        const double scaled_diff = diff * stan::math::INV_SQRT_TWO * inv_sigma;
                        const double scaled_diff_diff = scaled_diff - v * stan::math::INV_SQRT_TWO;
                        const double erf_calc = 0.5 * (1.0 + stan::math::erf(scaled_diff_diff));
                        const double exp_term = std::exp(0.5 * (v * v) - lambda_val * diff);
                        const double ccdf_n = 0.5 - 0.5 * stan::math::erf(scaled_diff) + exp_term * erf_calc;
                        const double exp_term_2 = std::exp(-(scaled_diff_diff * scaled_diff_diff));
                        const double deriv_1 = lambda_val * exp_term * erf_calc;
                        const double deriv_2 = stan::math::INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                        const double deriv_3 = stan::math::INV_SQRT_TWO_PI * std::exp(-(scaled_diff * scaled_diff)) * inv_sigma;
                        const double deriv = (deriv_1 - deriv_2 + deriv_3) / ccdf_n;
                        if (y_room != nullptr) y_room[n - s] = -deriv;
                        if (mu_room != nullptr) mu_room[n - s] = deriv;
                        if (sigma_room != nullptr) {
                              sigma_room[n - s] = ((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * stan::math::SQRT_TWO) / ccdf_n;
                        }
                        if (lambda_room != nullptr) {
                              lambda_room[n - s] = exp_term * ((v * sigma_val - diff) * erf_calc - stan::math::INV_SQRT_TWO_PI * sigma_val * exp_term_2) / ccdf_n;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
