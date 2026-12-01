#pragma once
//// weibull_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/weibull_cdf.hpp, term for term (log(y), log(sigma), their difference,
//// log_pow_n = alpha (log y - log sigma), pow_n = exp(log_pow_n), log_cdf_n = log1m_exp(-pow_n), the log cdf their
//// sum, log_rep_deriv = log_pow_n + log_cdf - log_cdf_n - pow_n, and the partials exp(log_rep_deriv + log alpha -
//// log y), -exp(log_rep_deriv + log alpha - log sigma), exp(log_rep_deriv) (log y - log sigma)), one row at a time:
//// each row's partial is written without its factor exp(log_cdf) (the sum of all the rows, known only after them)
//// into the store of the evaluation made once, and that factor put on in a last pass over the store; Stan's value
//// exp(log_cdf); Stan's 0 when a y is 0. The forward runs chunk by chunk, the chunk the calculator's (chunk_size_of);
//// the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size)
//// is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut EX32: Task 20b streaming node of weibull_cdf over a pure-numbers held sigma, alpha a number, the EX1 form
////  (weibull_lcdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Sigma's partial, stock's
////  partials<2> = -exp(log_rep_deriv + log(alpha_val) - log_sigma), log_rep_deriv = log_pow_n + log_cdf - log_cdf_n -
////  pow_n (prim/prob/weibull_cdf.hpp), log_cdf kept from the forward, the rest worked out again in the reverse chunk by
////  chunk, log_sigma, log_pow_n and pow_n in the chain's scratch (tag 2811281665L, the same size as the forward's, so the
////  same block), log_cdf_n in the helper's adjs room)
class node_of_streamed_weibull_cdf final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_value_;
      const double log_cdf_;

      node_of_streamed_weibull_cdf(const double value,
                                   const long sigma_place,
                                   const long R,
                                   const long rows_of_a_chunk,
                                   const double* const y_ptr,
                                   const double y_scalar,
                                   const double alpha_value,
                                   const double log_cdf)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            alpha_value_(alpha_value),
            log_cdf_(log_cdf) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double alpha = alpha_value_;
            const double log_alpha = std::log(alpha_value_);
            const double log_cdf = log_cdf_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex32_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281665L>>(3 * chunk_cap).data();
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_sigma(ex32_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_pow_n(ex32_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(ex32_buf + 2 * chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_cdf_n_then_adjs(adjs, m);
                                                   log_sigma = sigma_val.log();
                                                   //// (stock's log_pow_n = alpha_val * (log_y - log_sigma), pow_n = exp(log_pow_n))
                                                   if (y_ptr_ != nullptr) {
                                                         log_pow_n = alpha * (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m).log() - log_sigma);
                                                   } else {
                                                         log_pow_n = alpha * (std::log(y_scalar_) - log_sigma);
                                                   }
                                                   pow_n = log_pow_n.exp();
                                                   //// (stock's log_cdf_n = log1m_exp(-pow_n), on each element)
                                                   log_cdf_n_then_adjs = (-pow_n).unaryExpr([](const double x) { return stan::math::log1m_exp(x); });
                                                   //// (stock's log_rep_deriv = log_pow_n + log_cdf - log_cdf_n - pow_n, + log(alpha_val), then
                                                   ////  partials<2> = -exp(... - log_sigma))
                                                   log_cdf_n_then_adjs = seed * (-(((((log_pow_n + log_cdf) - log_cdf_n_then_adjs) - pow_n) + log_alpha) - log_sigma).exp());
                                             });

      }

};

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_cdf_by_chunks(const T_y& y,
                                                                 const T_shape& alpha,
                                                                 const T_scale& sigma) {

      using stan::math::log1m_exp;
      using std::exp;
      using std::log;
      static constexpr const char* function = "weibull_cdf";
      const long R = static_cast<long>(stan::math::max_size(y, alpha, sigma));
      //// (cut EX32: Task 20b streaming when sigma is a pure-numbers held DAG, alpha a number in bounds and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_shape>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex32_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double alpha_dbl = static_cast<double>(alpha);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex32_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(alpha_dbl) && alpha_dbl > 0.0
                && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (three chunks of doubles, the reverse's size: log_y_div_sigma and pow_n here, each held apart as stock's
                  ////  to_ref)
                  double* const ex32_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281665L>>(3 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex32_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex32_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double log_cdf = 0.0;
                  bool a_y_below_0 = false;
                  bool a_y_of_0 = false;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             const bool sigma_ok = (sigma_val > 0.0).all() && sigma_val.isFinite().all();
                                                             if (!sigma_ok && !has_bad_sigma) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] > 0.0 && std::isfinite(vals[k]))) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_y_div_sigma(ex32_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(ex32_buf + chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   //// (stock: any y of 0 gives 0, after the checks)
                                                                   if ((y_val == 0.0).any()) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma || a_y_of_0) return;
                                                                   //// (stock's log_y_div_sigma = log_y - log_sigma)
                                                                   log_y_div_sigma = y_val.log() - sigma_val.log();
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (y_sc == 0.0) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma || a_y_of_0) return;
                                                                   log_y_div_sigma = std::log(y_sc) - sigma_val.log();
                                                             }
                                                             //// (stock's log_pow_n = alpha_val * log_y_div_sigma, pow_n = exp(log_pow_n), log_cdf =
                                                             ////  sum(log1m_exp(-pow_n)), stan::math::log1m_exp on each element as stock's vectorised call)
                                                             pow_n = (alpha_dbl * log_y_div_sigma).exp();
                                                             add_the_sum_of_the_chunk(log_cdf, (-pow_n).unaryExpr([](const double x) { return stan::math::log1m_exp(x); }), c);
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then alpha (already in bounds here), then sigma)
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_sigma) stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                        //// (stock: any y of 0 returns ops_partials.build(0.0), every partial 0)
                        if (a_y_of_0) return stan::math::var(0.0);
                        //// (stock's value exp(log_cdf))
                        return stan::math::var(new node_of_streamed_weibull_cdf(std::exp(log_cdf), held_place, R, stream_chunk, y_ptr, y_sc,
                                                                               alpha_dbl, log_cdf));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_shape>()
                                         + number_column_copied_under_kind_3<T_scale>();
      //// (cut CF1w, cdb946f3's CDF-FACTOR class: every column of vars is of kind 3, its stock line, log_cdf inside,
      ////  worked out in the reverse once log_cdf is known; the kind chosen before, kept)
      // const int kind_of_the_partials
      //     = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
      //           ? 3 : 0;
      (void)columns_of_numbers;
      (void)bytes_of_a_row;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      double log_cdf = 0.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      //// (Stan's own Eigen body of weibull_cdf on each chunk: its to_ref intermediates held in the one workspace of the
      ////  chunks, taken once and reused for every chunk; the factor exp(log_cdf) of every partial put on in the reverse)
      workspace_of_a_chunk w_log_y, w_log_sigma, w_log_y_div_sigma, w_log_pow_n, w_pow_n, w_log_cdf_n, w_log_rep;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            //// (Stan's checks: y nonnegative, alpha and sigma positive finite (above 0 and below infinity, so not NaN))
            constexpr double infinity = std::numeric_limits<double>::infinity();
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            //// (Stan's 0 for a y of 0)
            a_y_is_zero = a_y_is_zero || any_one_of(y_val == 0.0);
            const auto log_y = w_log_y.hold(log_of(y_val), m);
            const auto log_sigma = w_log_sigma.hold(log_of(sigma_val), m);
            const auto log_y_div_sigma = w_log_y_div_sigma.hold(log_y - log_sigma, m);
            const auto log_pow_n = w_log_pow_n.hold(alpha_val * log_y_div_sigma, m);
            const auto pow_n = w_pow_n.hold(exp_of(log_pow_n), m);
            const auto log_cdf_n = w_log_cdf_n.hold(log1m_exp_of(-pow_n), m);
            log_cdf += sum_of_the_chunk(log_cdf_n, m);
            //// (cut CF1w: no partial here, as log_cdf is not known yet; the one-number operands after the chunks, every
            ////  column in the reverse. The partials taken before, kept, never compiled)
#if 0
            if (y_takes_it_here || alpha_takes_it_here || sigma_takes_it_here) {
                  const auto log_rep = w_log_rep.hold(log_pow_n - log_cdf_n - pow_n, m);
                  if (y_takes_it_here || sigma_takes_it_here) {
                        const auto log_deriv_y_sigma = log_rep + log_of(alpha_val);
                        if (y_takes_it_here) {
                              take_the_partials_of_the_chunk(y_o, s, m, exp_of(log_deriv_y_sigma - log_y));
                        }
                        if (sigma_takes_it_here) {
                              take_the_partials_of_the_chunk(sigma_o, s, m, -exp_of(log_deriv_y_sigma - log_sigma));
                        }
                  }
                  if (alpha_takes_it_here) {
                        take_the_partials_of_the_chunk(alpha_o, s, m, exp_of(log_rep) * log_y_div_sigma);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1w)
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double alpha_val = alpha_o.value(n);
                  const double sigma_val = sigma_o.value(n);
                  //// (Stan's checks: y nonnegative, alpha positive finite, sigma positive finite; a row that fails one
                  ////  is not run, and Stan's own checks throw after the chunks)
                  if (!(y_val >= 0) || !(alpha_val > 0) || !std::isfinite(alpha_val) || !(sigma_val > 0)
                      || !std::isfinite(sigma_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's 0 for a y of 0)
                  if (y_val == 0) {
                        a_y_is_zero = true;
                        continue;
                  }
                  const double log_y = log(y_val);
                  const double log_sigma = log(sigma_val);
                  const double log_y_div_sigma = log_y - log_sigma;
                  const double log_pow_n = alpha_val * log_y_div_sigma;
                  const double pow_n = exp(log_pow_n);
                  const double log_cdf_n = log1m_exp(-pow_n);
                  log_cdf += log_cdf_n;
                  //// (log_rep_deriv without its log_cdf: log_pow_n - log_cdf_n - pow_n)
                  const double log_rep_deriv_without_log_cdf = log_pow_n - log_cdf_n - pow_n;
                  if constexpr (y_has_vars || sigma_has_vars) {
                        const double log_deriv_y_sigma = log_rep_deriv_without_log_cdf + log(alpha_val);
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, exp(log_deriv_y_sigma - log_y));
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(n, -exp(log_deriv_y_sigma - log_sigma));
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(n, exp(log_rep_deriv_without_log_cdf) * log_y_div_sigma);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_zero) {
            //// (Stan's explicit result: 0, no gradient)
            return stan::math::var(0.0);
      }
      //// (the factor exp(log_cdf) of every partial, in a last pass over the store)
      const double cdf = exp(log_cdf);
      //// (cut CF1w: no factor on any partial. A one-number operand with vars takes stock's line with log_cdf inside,
      ////  log_rep_deriv = log_pow_n + log_cdf - log_cdf_n - pow_n, summed as stock's broadcast does, in a second pass of
      ////  the chunks on the forward's own rooms; every column of vars is of kind 3, its line in the reverse below. The
      ////  factor put on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool alpha_is_one_number = alpha_has_vars && !alpha_o.is_a_column;
      const bool sigma_is_one_number = sigma_has_vars && !sigma_o.is_a_column;
      if (y_is_one_number || alpha_is_one_number || sigma_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, m);
                  fill_the_rows_of(alpha_o, alpha, s, m);
                  fill_the_rows_of(sigma_o, sigma, s, m);
                  const auto y_val = values_of_the_chunk(y_o, y, s, m);
                  const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
                  const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
                  const auto log_y = w_log_y.hold(log_of(y_val), m);
                  const auto log_sigma = w_log_sigma.hold(log_of(sigma_val), m);
                  const auto log_y_div_sigma = w_log_y_div_sigma.hold(log_y - log_sigma, m);
                  const auto log_pow_n = w_log_pow_n.hold(alpha_val * log_y_div_sigma, m);
                  const auto pow_n = w_pow_n.hold(exp_of(log_pow_n), m);
                  const auto log_cdf_n = w_log_cdf_n.hold(log1m_exp_of(-pow_n), m);
                  const auto log_rep = w_log_rep.hold(log_pow_n + log_cdf - log_cdf_n - pow_n, m);
                  if (y_is_one_number || sigma_is_one_number) {
                        const auto log_deriv_y_sigma = log_rep + log_of(alpha_val);
                        if (y_is_one_number) {
                              y_o.partial_of_the_scalar += sum_of_the_chunk(exp_of(log_deriv_y_sigma - log_y), m);
                        }
                        if (sigma_is_one_number) {
                              sigma_o.partial_of_the_scalar += sum_of_the_chunk(-exp_of(log_deriv_y_sigma - log_sigma), m);
                        }
                  }
                  if (alpha_is_one_number) {
                        alpha_o.partial_of_the_scalar += sum_of_the_chunk(exp_of(log_rep) * log_y_div_sigma, m);
                  }
            }
      }
      // for (int k = 0; k < 3; k++) {
      //       if (!o[k].has_vars) continue;
      //       if (o[k].is_a_column) {
      //             for (long i = 0; i < R; i++) o[k].partials[i] *= cdf;
      //       } else {
      //             o[k].partial_of_the_scalar *= cdf;
      //       }
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of weibull_cdf without the factor cdf (prim/prob/weibull_cdf.hpp :69-91), as the chunk
            ////  loop above takes them: log_y, log_sigma, log_y_div_sigma = log_y - log_sigma, log_pow_n = alpha
            ////  log_y_div_sigma, pow_n = exp(log_pow_n), log_cdf_n = log1m_exp(-pow_n), log_rep = log_pow_n - log_cdf_n -
            ////  pow_n, log_deriv_y_sigma = log_rep + log(alpha): exp(log_deriv_y_sigma - log_y) for y, -exp(log_deriv_y_sigma
            ////  - log_sigma) for sigma, exp(log_rep) log_y_div_sigma for alpha; the factor exp(log_cdf) is each column's
            ////  factor_of_the_partials (above), applied by the reverse; the operands' values from their own records,
            ////  nothing captured)
            //// (cut CF1w: the lines keep log_cdf, one number, and write stock's log_rep_deriv = log_pow_n + log_cdf -
            ////  log_cdf_n - pow_n with it inside, so each column's factor stays 1)
            //// (cut EX1w b, cdb946f3's KL1: the lines also keep the places of the forward's own pieces, chunk-long
            ////  rooms of the evaluation's store that the forward is done with, and run stock's to_ref sequence in them)
            // const auto lines = [log_cdf](const operand_run_by_chunks* operands,
            const auto lines = [log_cdf, room_of_log_y = w_log_y.place, room_of_log_sigma = w_log_sigma.place,
                                room_of_log_y_div_sigma = w_log_y_div_sigma.place, room_of_log_pow_n = w_log_pow_n.place,
                                room_of_pow_n = w_pow_n.place, room_of_log_cdf_n = w_log_cdf_n.place](const operand_run_by_chunks* operands,
                                                                                                       const long s,
                                                                                                       const long m,
                                                                                                       double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut EX4: a scalar y's, sigma's and alpha's log once, as stock's log(y_val), log(sigma_val) and
                  ////  log(alpha_val), sized to their operand, prim/prob/weibull_cdf.hpp :70-82)
                  const double log_y_of_a_scalar = !y_r.is_a_column ? std::log(y_r.value(s)) : 0.0;
                  const double log_sigma_of_a_scalar = !sigma_r.is_a_column ? std::log(sigma_r.value(s)) : 0.0;
                  const double log_alpha_of_a_scalar
                      = ((y_room != nullptr || sigma_room != nullptr) && !alpha_r.is_a_column) ? std::log(alpha_r.value(s)) : 0.0;
                  //// (cut EX1w: stock's array maths on the chunk, Eigen's .log() and .exp() as stock's log(y_val),
                  ////  log(sigma_val), exp(log_pow_n), log(alpha_val), exp(log_deriv_y_sigma - log_y), exp(log_rep), the
                  ////  forward's log_of / exp_of likewise; log1m_exp Stan's scalar each. log_rep goes once into the first
                  ////  room asked for (alpha's, else y's, else sigma's), each other room then takes its line from it, and
                  ////  that room its own last; a one-number operand is its double, stock's scalar log)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr)
                                                    && (!sigma_r.is_a_column || sigma_r.plain_values != nullptr);
                  // double* const room_of_log_rep = alpha_room != nullptr ? alpha_room : (y_room != nullptr ? y_room : sigma_room);
                  //// (cut EX1w b: stock's to_ref sequence (:70-82), each one assignment of its own into the forward's
                  ////  pieces: log(y_val), log(sigma_val), log_y - log_sigma, alpha_val * log_y_div_sigma, exp(log_pow_n),
                  ////  log1m_exp(-pow_n) of the stored pow_n; log_rep_deriv into log_cdf_n's room, log_deriv_y_sigma =
                  ////  log_rep_deriv + log(alpha_val) into pow_n's; then exp(log_deriv_y_sigma - log_y),
                  ////  -exp(log_deriv_y_sigma - log_sigma) and exp(log_rep_deriv) log_y_div_sigma into the rooms asked for
                  ////  (:84-92). A one-number operand is its double, stock's scalar log)
                  const bool every_piece_is_there = (!y_r.is_a_column || room_of_log_y != nullptr)
                                                    && (!sigma_r.is_a_column || room_of_log_sigma != nullptr)
                                                    && ((!y_r.is_a_column && !sigma_r.is_a_column) || room_of_log_y_div_sigma != nullptr)
                                                    && room_of_log_pow_n != nullptr && room_of_pow_n != nullptr
                                                    && room_of_log_cdf_n != nullptr;
                  //// (cut KL1w c: a column with no plain values (read through vars or nodes) takes the same Eigen path, its
                  ////  chunk's values copied first into the room its path consumes: y into log_y's piece and sigma into
                  ////  log_sigma's (each logged there in place), alpha into alpha's own room, which its line writes last,
                  ////  after alpha is read)
                  (void)every_value_is_plain;
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool every_value_can_be_read_on_the_chunk = (y_is_held_here == false || room_of_log_y != nullptr)
                                                                    && (sigma_is_held_here == false || room_of_log_sigma != nullptr)
                                                                    && (alpha_is_held_here == false || alpha_room != nullptr);
                  // if (m > 0 && every_value_is_plain && every_piece_is_there) {
                  if (m > 0 && every_value_can_be_read_on_the_chunk && every_piece_is_there) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_log_y[i] = y_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_log_sigma[i] = sigma_r.value(s + i);
                        }
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? room_of_log_y : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_sigma
                            = sigma_is_held_here ? room_of_log_sigma : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const double* const values_of_alpha
                            = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& sigma_val, const auto& alpha_val) {
                              const auto log_y = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                                          return std::log(static_cast<double>(y_val));
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_y, m) = y_val.log();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_y, m);
                                    }
                              }();
                              const auto log_sigma = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                          return std::log(static_cast<double>(sigma_val));
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_sigma, m) = sigma_val.log();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_sigma, m);
                                    }
                              }();
                              const auto log_y_div_sigma = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(log_y - log_sigma)>>::value) {
                                          return log_y - log_sigma;
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_y_div_sigma, m) = log_y - log_sigma;
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_y_div_sigma, m);
                                    }
                              }();
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val * log_y_div_sigma)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("weibull_cdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> log_pow_n(room_of_log_pow_n, m);
                                    Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(room_of_pow_n, m);
                                    Eigen::Map<Eigen::Array<double, -1, 1>> log_cdf_n(room_of_log_cdf_n, m);
                                    log_pow_n = alpha_val * log_y_div_sigma;
                                    pow_n = log_pow_n.exp();
                                    log_cdf_n = (-pow_n).unaryExpr([](const double x) { return stan::math::log1m_exp(x); });
                                    //// (log_rep_deriv in log_cdf_n's room, read element by element as it is written)
                                    log_cdf_n = log_pow_n + log_cdf - log_cdf_n - pow_n;
                                    const auto& log_rep_deriv = log_cdf_n;
                                    if (y_room != nullptr || sigma_room != nullptr) {
                                          //// (log_deriv_y_sigma in pow_n's room, which log_rep_deriv no longer reads)
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value) {
                                                pow_n = log_rep_deriv + log_alpha_of_a_scalar;
                                          } else {
                                                pow_n = log_rep_deriv + alpha_val.log();
                                          }
                                          const auto& log_deriv_y_sigma = pow_n;
                                          if (y_room != nullptr) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = (log_deriv_y_sigma - log_y).exp();
                                          }
                                          if (sigma_room != nullptr) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = -(log_deriv_y_sigma - log_sigma).exp();
                                          }
                                    }
                                    if (alpha_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = log_rep_deriv.exp() * log_y_div_sigma;
                                    }
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val, const auto& sigma_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, sigma_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_alpha, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, sigma_val, alpha_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val) {
                              if (sigma_r.is_a_column) {
                                    with_alpha(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_sigma, m));
                              } else {
                                    with_alpha(y_val, sigma_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_sigma(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_sigma(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + m; n++) {
                        const double alpha_val = alpha_r.value(n);
                        // const double log_y = std::log(y_r.value(n));
                        // const double log_sigma = std::log(sigma_r.value(n));
                        const double log_y = y_r.is_a_column ? std::log(y_r.value(n)) : log_y_of_a_scalar;
                        const double log_sigma = sigma_r.is_a_column ? std::log(sigma_r.value(n)) : log_sigma_of_a_scalar;
                        const double log_y_div_sigma = log_y - log_sigma;
                        const double log_pow_n = alpha_val * log_y_div_sigma;
                        const double pow_n = std::exp(log_pow_n);
                        const double log_cdf_n = stan::math::log1m_exp(-pow_n);
                        // const double log_rep = log_pow_n - log_cdf_n - pow_n;
                        const double log_rep = log_pow_n + log_cdf - log_cdf_n - pow_n;
                        // const double log_deriv_y_sigma = log_rep + std::log(alpha_val);
                        const double log_deriv_y_sigma
                            = (y_room != nullptr || sigma_room != nullptr)
                                  ? log_rep + (alpha_r.is_a_column ? std::log(alpha_val) : log_alpha_of_a_scalar)
                                  : 0.0;
                        if (y_room != nullptr) y_room[n - s] = std::exp(log_deriv_y_sigma - log_y);
                        if (sigma_room != nullptr) sigma_room[n - s] = -std::exp(log_deriv_y_sigma - log_sigma);
                        if (alpha_room != nullptr) alpha_room[n - s] = std::exp(log_rep) * log_y_div_sigma;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
