#pragma once
//// loglogistic_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/loglogistic_cdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. A cdf is a product over the rows and Stan's
//// partials read it (cdf / prod_all), so the forward runs two passes of the chunks (as dirichlet_lpdf): pass 1 Stan's
//// checks and cdf = prod(prod_all); pass 2 each row's terms again and its partials, Stan's formulas. The one node's
//// reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/loglogistic_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX57: the streaming node of loglogistic_cdf over two pure-numbers held columns, alpha and beta, through TH2,
////  the EX45 product form (beta_cdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  partials<1> = -alpha_div_times_beta / alpha * prod_all_sq * cdf_div_elt and partials<2> =
////  -multiply_log(alpha_div_y_pow_beta, alpha_div_y) * prod_all_sq * cdf_div_elt (prim/prob/loglogistic_cdf.hpp);
////  cdf kept from the forward, the rest worked out again in the reverse row by row)
class node_of_streamed_loglogistic_cdf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double cdf_;

      node_of_streamed_loglogistic_cdf(const double value,
                                       const long alpha_place,
                                       const long beta_place,
                                       const long R,
                                       const long rows_of_a_chunk,
                                       const double* const y_ptr,
                                       const double y_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double cdf = cdf_;
            stream_pure_numbers_two_held_reverse(alpha_place_,
                                                 beta_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const alpha_vals, double* const alpha_adjs,
                                                     const double* const beta_vals, double* const beta_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             const double alpha_dbl = alpha_vals[k];
                                                             const double beta_dbl = beta_vals[k];
                                                             const double alpha_div_y = alpha_dbl / y_dbl;
                                                             const double alpha_div_y_pow_beta = std::pow(alpha_div_y, beta_dbl);
                                                             const double prod_all = 1 / (1 + alpha_div_y_pow_beta);
                                                             const double prod_all_sq = stan::math::square(prod_all);
                                                             const double cdf_div_elt = cdf / prod_all;
                                                             const double alpha_div_times_beta = alpha_div_y_pow_beta * beta_dbl;
                                                             alpha_adjs[k] = seed * ((-alpha_div_times_beta / alpha_dbl * prod_all_sq) * cdf_div_elt);
                                                             beta_adjs[k] = seed * ((-stan::math::multiply_log(alpha_div_y_pow_beta, alpha_div_y) * prod_all_sq) * cdf_div_elt);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> loglogistic_cdf_by_chunks(const T_y& y,
                                                                     const T_scale& alpha,
                                                                     const T_shape& beta) {

      using stan::math::multiply_log;
      using stan::math::square;
      using std::pow;
      static constexpr const char* function = "loglogistic_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", alpha, "Shape parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut EX57: TH2 streaming when alpha and beta are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex57_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex57_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long alpha_place = -1;
            long beta_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(beta, R, beta_place) && alpha_place != beta_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex57_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex57_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf = 1.0;
                  bool a_y_negative = false;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  bool a_y_is_zero = false;
                  if (stream_pure_numbers_two_held_forward(alpha_place,
                                                           beta_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const alpha_vals, const double* const beta_vals) {
                                                                 //// (guard 3: Stan's checks and stock's early return on the chunk; a chunk that meets one is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl >= 0.0)) a_y_negative = true;
                                                                       if (!(alpha_vals[k] > 0.0 && std::isfinite(alpha_vals[k])) && !has_bad_alpha) {
                                                                             has_bad_alpha = true;
                                                                             first_bad_alpha = alpha_vals[k];
                                                                       }
                                                                       if (!(beta_vals[k] > 0.0 && std::isfinite(beta_vals[k])) && !has_bad_beta) {
                                                                             has_bad_beta = true;
                                                                             first_bad_beta = beta_vals[k];
                                                                       }
                                                                       if (y_dbl == 0) a_y_is_zero = true;
                                                                 }
                                                                 if (a_y_negative || has_bad_alpha || has_bad_beta || a_y_is_zero) return;
                                                                 //// (stock's cdf = prod(prod_all), row by row)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       cdf *= 1 / (1 + std::pow(alpha_vals[k] / y_dbl, beta_vals[k]));
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, alpha, then beta positive finite)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Scale parameter", first_bad_alpha);
                        if (has_bad_beta) stan::math::check_positive_finite(function, "Shape parameter", first_bad_beta);
                        //// (stock's early return, every partial 0: any y of 0 -> 0)
                        if (a_y_is_zero) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_loglogistic_cdf(cdf, alpha_place, beta_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>()
          + bytes_of_a_row_of<T_shape>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_scale>()
                                         + number_column_copied_under_kind_3<T_shape>();
      //// (cut CF1ll, as CF1e: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse once
      ////  cdf is known; the test before was columns_of_vars > columns_of_numbers && R sizeof(double) > rows_of_a_chunk
      ////  bytes_of_a_row ? 3 : 0)
      (void)columns_of_numbers;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_shape>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (pass 1, chunk by chunk: Stan's checks and cdf = prod(prod_all), prod_all = 1 / (1 + (alpha / y)^beta))
      double cdf = 1.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      //// (Stan's own Eigen body of loglogistic_cdf on each chunk, term for term: alpha_div_y, alpha_div_y_pow_beta,
      ////  prod_all = 1 / (1 + alpha_div_y_pow_beta) and prod_all_sq held in the one workspace of the chunks (Stan's
      ////  to_ref), cdf the product of prod_all; the partials y_deriv, alpha_deriv and beta_deriv times cdf / prod_all,
      ////  each written as deriv / prod_all and its factor cdf put on in the reverse; a scalar operand's terms are
      ////  numbers)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_alpha_div_y, w_alpha_div_y_pow_beta, w_prod_all, w_prod_all_sq, w_alpha_div_times_beta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y nonnegative; alpha, beta positive finite; then any y == 0 returns 0)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            a_y_is_zero = a_y_is_zero || any_one_of(y_val == 0.0);
            const auto alpha_div_y = w_alpha_div_y.hold(alpha_val / y_val, n);
            const auto alpha_div_y_pow_beta = [&]() {
                  constexpr bool a_sc = std::is_arithmetic<std::decay_t<decltype(alpha_div_y)>>::value;
                  constexpr bool b_sc = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                  if constexpr (a_sc && b_sc) {
                        return w_alpha_div_y_pow_beta.hold(std::pow(static_cast<double>(alpha_div_y), static_cast<double>(beta_val)), n);
                  } else if constexpr (a_sc) {
                        const double a_dbl = alpha_div_y;
                        return w_alpha_div_y_pow_beta.hold(beta_val.unaryExpr([a_dbl](const double x) { return std::pow(a_dbl, x); }), n);
                  } else if constexpr (b_sc) {
                        const double b_dbl = beta_val;
                        return w_alpha_div_y_pow_beta.hold(alpha_div_y.unaryExpr([b_dbl](const double x) { return std::pow(x, b_dbl); }), n);
                  } else {
                        return w_alpha_div_y_pow_beta.hold(alpha_div_y.binaryExpr(beta_val, [](const double x, const double y_v) { return std::pow(x, y_v); }), n);
                  }
            }();
            const auto prod_all = w_prod_all.hold(1.0 / (1.0 + alpha_div_y_pow_beta), n);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(prod_all)>>::value) {
                  cdf *= std::pow(prod_all, static_cast<double>(n));
            } else {
                  cdf *= prod_all.prod();
            }
            //// (cut CF1ll: no partial here, as cdf is not known yet; the one-number operands after the chunks, every column
            ////  in the reverse. The block before, kept, never compiled)
            (void)y_takes_it_here;
            (void)alpha_takes_it_here;
            (void)beta_takes_it_here;
#if 0
            if (y_takes_it_here || alpha_takes_it_here || beta_takes_it_here) {
                  const auto prod_all_sq = w_prod_all_sq.hold(prod_all * prod_all, n);
                  if (y_takes_it_here || alpha_takes_it_here) {
                        const auto alpha_div_times_beta
                            = w_alpha_div_times_beta.hold(alpha_div_y_pow_beta * beta_val, n);
                        if (y_takes_it_here) {
                              take_the_partials_of_the_chunk(y_o, s, n,
                                                             alpha_div_times_beta / y_val * prod_all_sq / prod_all);
                        }
                        if (alpha_takes_it_here) {
                              take_the_partials_of_the_chunk(alpha_o, s, n,
                                                             -alpha_div_times_beta / alpha_val * prod_all_sq / prod_all);
                        }
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, n,
                                                       -binary_of_the_chunk(alpha_div_y_pow_beta, alpha_div_y,
                                                                            multiply_log_of_two)
                                                           * prod_all_sq / prod_all);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1ll)
      }
      //// (the passes of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_val = y_o.value(i);
                  const double alpha_val = alpha_o.value(i);
                  const double beta_val = beta_o.value(i);
                  //// (Stan's checks: y nonnegative; alpha, beta positive finite; then any y == 0 returns 0)
                  const bool row_checks = y_val >= 0 && std::isfinite(alpha_val) && alpha_val > 0
                      && std::isfinite(beta_val) && beta_val > 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_zero = a_y_is_zero || y_val == 0;
                  if (!row_checks || y_val == 0) continue;
                  const double alpha_div_y = alpha_val / y_val;
                  const double alpha_div_y_pow_beta = pow(alpha_div_y, beta_val);
                  const double prod_all = 1 / (1 + alpha_div_y_pow_beta);
                  cdf *= prod_all;
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(beta));
      }
      if (a_y_is_zero) {
            return stan::math::var(0.0);
      }
      //// (the factor cdf of every partial, applied in the reverse: no second pass over the chunks)
      //// (cut CF1ll, as CF1e: no factor on any partial. A one-number operand with vars takes stock's line with cdf inside,
      ////  deriv cdf_div_elt, cdf_div_elt = cdf / prod_all (prim/prob/loglogistic_cdf.hpp :206-243), summed as stock's
      ////  broadcast does, in a second pass of the chunks on the forward's own pieces; every column of vars is of kind 3,
      ////  its line in the reverse below. The factor put on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool alpha_is_one_number = alpha_has_vars && !alpha_o.is_a_column;
      const bool beta_is_one_number = beta_has_vars && !beta_o.is_a_column;
      if (y_is_one_number || alpha_is_one_number || beta_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, n);
                  fill_the_rows_of(alpha_o, alpha, s, n);
                  fill_the_rows_of(beta_o, beta, s, n);
                  const auto y_val = values_of_the_chunk(y_o, y, s, n);
                  const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
                  const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
                  const auto alpha_div_y = w_alpha_div_y.hold(alpha_val / y_val, n);
                  const auto alpha_div_y_pow_beta = [&]() {
                        constexpr bool a_sc = std::is_arithmetic<std::decay_t<decltype(alpha_div_y)>>::value;
                        constexpr bool b_sc = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                        if constexpr (a_sc && b_sc) {
                              return w_alpha_div_y_pow_beta.hold(std::pow(static_cast<double>(alpha_div_y), static_cast<double>(beta_val)), n);
                        } else if constexpr (a_sc) {
                              const double a_dbl = alpha_div_y;
                              return w_alpha_div_y_pow_beta.hold(beta_val.unaryExpr([a_dbl](const double x) { return std::pow(a_dbl, x); }), n);
                        } else if constexpr (b_sc) {
                              const double b_dbl = beta_val;
                              return w_alpha_div_y_pow_beta.hold(alpha_div_y.unaryExpr([b_dbl](const double x) { return std::pow(x, b_dbl); }), n);
                        } else {
                              return w_alpha_div_y_pow_beta.hold(alpha_div_y.binaryExpr(beta_val, [](const double x, const double y_v) { return std::pow(x, y_v); }), n);
                        }
                  }();
                  const auto prod_all = w_prod_all.hold(1.0 / (1.0 + alpha_div_y_pow_beta), n);
                  const auto prod_all_sq = w_prod_all_sq.hold(prod_all * prod_all, n);
                  if (y_is_one_number || alpha_is_one_number) {
                        const auto alpha_div_times_beta
                            = w_alpha_div_times_beta.hold(alpha_div_y_pow_beta * beta_val, n);
                        if (y_is_one_number) {
                              y_o.partial_of_the_scalar
                                  += sum_of_the_chunk(alpha_div_times_beta / y_val * prod_all_sq * (cdf / prod_all), n);
                        }
                        if (alpha_is_one_number) {
                              alpha_o.partial_of_the_scalar
                                  += sum_of_the_chunk(-alpha_div_times_beta / alpha_val * prod_all_sq * (cdf / prod_all), n);
                        }
                  }
                  if (beta_is_one_number) {
                        //// (cut SQ1: stock's broadcast sum of a multiply_log lambda expression has no packets, one
                        ////  sequential redux through every chunk; before, sum_of_the_chunk, kept)
                        constexpr bool p_sc = std::is_arithmetic<std::decay_t<decltype(alpha_div_y_pow_beta)>>::value;
                        constexpr bool a_sc = std::is_arithmetic<std::decay_t<decltype(alpha_div_y)>>::value;
                        if constexpr (p_sc && a_sc) {
                              const double p_dbl = alpha_div_y_pow_beta;
                              const double a_dbl = alpha_div_y;
                              const double ml = (a_dbl == 0.0 && p_dbl == 0.0) ? 0.0 : p_dbl * std::log(a_dbl);
                              add_the_sum_of_the_chunk(beta_o.partial_of_the_scalar, -ml * prod_all_sq * (cdf / prod_all), n);
                        } else if constexpr (p_sc) {
                              const double p_dbl = alpha_div_y_pow_beta;
                              add_the_sum_of_the_chunk(beta_o.partial_of_the_scalar,
                                                       -alpha_div_y.unaryExpr([p_dbl](const double x) { return (x == 0.0 && p_dbl == 0.0) ? 0.0 : p_dbl * std::log(x); }) * prod_all_sq * (cdf / prod_all),
                                                       n);
                        } else if constexpr (a_sc) {
                              const double a_dbl = alpha_div_y;
                              add_the_sum_of_the_chunk(beta_o.partial_of_the_scalar,
                                                       -alpha_div_y_pow_beta.unaryExpr([a_dbl](const double x) { return (a_dbl == 0.0 && x == 0.0) ? 0.0 : x * std::log(a_dbl); }) * prod_all_sq * (cdf / prod_all),
                                                       n);
                        } else {
                              add_the_sum_of_the_chunk(beta_o.partial_of_the_scalar,
                                                       -alpha_div_y_pow_beta.binaryExpr(alpha_div_y, [](const double x, const double y_v) { return (y_v == 0.0 && x == 0.0) ? 0.0 : x * std::log(y_v); }) * prod_all_sq * (cdf / prod_all),
                                                       n);
                        }
                  }
            }
      }
      //// (pass 2, chunk by chunk: each row's terms again and Stan's partials, deriv * (cdf / prod_all); kept, it no
      ////  longer runs)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const double y_val = y_o.value(i);
                  const double alpha_val = alpha_o.value(i);
                  const double beta_val = beta_o.value(i);
                  const double alpha_div_y = alpha_val / y_val;
                  const double alpha_div_y_pow_beta = pow(alpha_div_y, beta_val);
                  const double prod_all = 1 / (1 + alpha_div_y_pow_beta);
                  const double prod_all_sq = square(prod_all);
                  const double cdf_div_elt = cdf / prod_all;
                  if constexpr (y_has_vars || alpha_has_vars) {
                        const double alpha_div_times_beta = alpha_div_y_pow_beta * beta_val;
                        if constexpr (y_has_vars) {
                              const double y_deriv = alpha_div_times_beta / y_val * prod_all_sq;
                              y_o.take_the_partial(i, y_deriv * cdf_div_elt);
                        }
                        if constexpr (alpha_has_vars) {
                              const double alpha_deriv = -alpha_div_times_beta / alpha_val * prod_all_sq;
                              alpha_o.take_the_partial(i, alpha_deriv * cdf_div_elt);
                        }
                  }
                  if constexpr (beta_has_vars) {
                        const double beta_deriv = -multiply_log(alpha_div_y_pow_beta, alpha_div_y) * prod_all_sq;
                        beta_o.take_the_partial(i, beta_deriv * cdf_div_elt);
                  }
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of loglogistic_cdf before the product (prim/prob/loglogistic_cdf.hpp), as the chunk loop
            ////  above takes them: alpha_div_y = alpha / y, alpha_div_y_pow_beta = alpha_div_y^beta, prod_all = 1 / (1 +
            ////  alpha_div_y_pow_beta), prod_all_sq = prod_all^2, alpha_div_times_beta = alpha_div_y_pow_beta beta:
            ////  alpha_div_times_beta / y prod_all_sq for y, -alpha_div_times_beta / alpha prod_all_sq for alpha,
            ////  -multiply_log(alpha_div_y_pow_beta, alpha_div_y) prod_all_sq for beta, each over prod_all; the product
            ////  cdf is each column's factor_of_the_partials (above), applied by the reverse; the operands' values from
            ////  their own records)
            //// (cut CF1ll, KL1ll: the lines keep cdf, one number, and run stock's to_ref sequence (:206-243), each one
            ////  assignment of its own: alpha_div_y = alpha / y, alpha_div_y_pow_beta = pow(alpha_div_y, beta) (Stan's
            ////  std::pow on each element) and prod_all = 1 / (1 + alpha_div_y_pow_beta) into the forward's own pieces;
            ////  then y's (alpha_div_y_pow_beta beta) / y prod_all_sq (cdf / prod_all), alpha's -(alpha_div_y_pow_beta
            ////  beta) / alpha prod_all_sq (cdf / prod_all) and beta's -multiply_log(alpha_div_y_pow_beta, alpha_div_y)
            ////  prod_all_sq (cdf / prod_all), in that order, each into its own room. A held column is copied first into its
            ////  own room: y and alpha are read only by their own lines, beta last by alpha's line, before beta's line
            ////  writes. The row loop of std::pow before, gone)
            const auto lines = [cdf, room_of_alpha_div_y = w_alpha_div_y.place, room_of_alpha_div_y_pow_beta = w_alpha_div_y_pow_beta.place, room_of_prod_all = w_prod_all.place](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const beta_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (beta_r.is_a_column && m > 0) (void)beta_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool beta_is_held_here = beta_r.is_a_column && beta_r.plain_values == nullptr;
                  const bool the_rooms_are_there = room_of_alpha_div_y != nullptr && room_of_alpha_div_y_pow_beta != nullptr
                                                   && room_of_prod_all != nullptr
                                                   && (!y_is_held_here || y_room != nullptr)
                                                   && (!alpha_is_held_here || alpha_room != nullptr)
                                                   && (!beta_is_held_here || beta_room != nullptr);
                  if (m > 0 && the_rooms_are_there && (y_room != nullptr || alpha_room != nullptr || beta_room != nullptr)) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) beta_room[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_alpha = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        const double* const values_of_beta = beta_is_held_here ? beta_room : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val / y_val + beta_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("loglogistic_cdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> alpha_div_y(room_of_alpha_div_y, m);
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val / y_val)>>::value) {
                                          alpha_div_y.setConstant(alpha_val / y_val);
                                    } else {
                                          alpha_div_y = alpha_val / y_val;
                                    }
                                    Eigen::Map<Eigen::Array<double, -1, 1>> alpha_div_y_pow_beta(room_of_alpha_div_y_pow_beta, m);
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value) {
                                          const double b_dbl = beta_val;
                                          alpha_div_y_pow_beta = alpha_div_y.unaryExpr([b_dbl](const double x) { return std::pow(x, b_dbl); });
                                    } else {
                                          alpha_div_y_pow_beta = alpha_div_y.binaryExpr(beta_val, [](const double x, const double y_v) { return std::pow(x, y_v); });
                                    }
                                    Eigen::Map<Eigen::Array<double, -1, 1>> prod_all(room_of_prod_all, m);
                                    prod_all = 1.0 / (1.0 + alpha_div_y_pow_beta);
                                    if (y_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = (alpha_div_y_pow_beta * beta_val) / y_val * (prod_all * prod_all) * (cdf / prod_all);
                                    }
                                    if (alpha_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = -(alpha_div_y_pow_beta * beta_val) / alpha_val * (prod_all * prod_all) * (cdf / prod_all);
                                    }
                                    if (beta_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -alpha_div_y_pow_beta.binaryExpr(alpha_div_y, [](const double x, const double y_v) { return (y_v == 0.0 && x == 0.0) ? 0.0 : x * std::log(y_v); }) * (prod_all * prod_all) * (cdf / prod_all);
                                    }
                              }
                        };
                        const auto with_beta = [&](const auto& y_val, const auto& alpha_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, alpha_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, alpha_val, beta_r.value(s));
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val) {
                              if (alpha_r.is_a_column) {
                                    with_beta(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_alpha, m));
                              } else {
                                    with_beta(y_val, alpha_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_alpha(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_alpha(y_r.value(s));
                        }
                        return;
                  }
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name)
                  if (m > 0 && (y_room != nullptr || alpha_room != nullptr || beta_room != nullptr)) {
                        ::nico::auto_chunking::never_run_unchunked("loglogistic_cdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
