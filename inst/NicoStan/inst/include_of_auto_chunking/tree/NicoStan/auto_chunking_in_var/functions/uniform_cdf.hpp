#pragma once
//// uniform_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/uniform_cdf.hpp, term for term (cdf_n = (y - alpha) / (beta - alpha), the
//// product cdf, rep_deriv = cdf / (beta - alpha), deriv_y = rep_deriv / cdf_n, alpha's (y - beta) deriv_y /
//// (beta - alpha), beta's -rep_deriv), one row at a time, each row's partial written without the factor cdf into the
//// store of the evaluation made once and that factor put on in a last pass over the store, as std_normal_cdf's last
//// pass; Stan's 0 when a y lies outside [alpha, beta]. A scalar's partial is the sum of its rows, which is Stan's
//// max_size / max_size(alpha, beta) factor for a vector y. The forward runs chunk by chunk, the chunk the calculator's
//// (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut EX67: the streaming node of uniform_cdf over two pure-numbers held columns, alpha and beta, through TH2, EX58's
////  form as a product (EX45, beta_cdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  edge<1> = (y - beta) * deriv_y / b_minus_a and partials<2> = -rep_deriv, rep_deriv = cdf / b_minus_a,
////  deriv_y = rep_deriv / cdf_n (prim/prob/uniform_cdf.hpp); cdf kept from the forward, the rest worked out again in
////  the reverse row by row)
class node_of_streamed_uniform_cdf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double cdf_;

      node_of_streamed_uniform_cdf(const double value,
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
                                                             const double b_minus_a = beta_vals[k] - alpha_vals[k];
                                                             const double cdf_n = (y_dbl - alpha_vals[k]) / b_minus_a;
                                                             const double rep_deriv = cdf / b_minus_a;
                                                             const double deriv_y = rep_deriv / cdf_n;
                                                             alpha_adjs[k] = seed * ((y_dbl - beta_vals[k]) * deriv_y / b_minus_a);
                                                             beta_adjs[k] = seed * (-rep_deriv);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_low, typename T_high>
stan::return_type_t<T_y, T_low, T_high> uniform_cdf_by_chunks(const T_y& y,
                                                              const T_low& alpha,
                                                              const T_high& beta) {

      static constexpr const char* function = "uniform_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Lower bound parameter", alpha,
                                         "Upper bound parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut EX67: TH2 streaming when alpha and beta are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_low>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_high>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex67_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex67_y_is_a_number) {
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
                        if constexpr (ex67_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex67_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf = 1.0;
                  bool a_y_is_nan = false;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  bool has_beta_not_above_alpha = false;
                  double first_beta_not_above = 0.0;
                  double its_alpha = 0.0;
                  bool a_y_outside = false;
                  if (stream_pure_numbers_two_held_forward(alpha_place,
                                                           beta_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const alpha_vals, const double* const beta_vals) {
                                                                 //// (guard 3: Stan's checks and stock's early return on the chunk; a chunk that meets one is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (std::isnan(y_dbl)) a_y_is_nan = true;
                                                                       if (!std::isfinite(alpha_vals[k]) && !has_bad_alpha) {
                                                                             has_bad_alpha = true;
                                                                             first_bad_alpha = alpha_vals[k];
                                                                       }
                                                                       if (!std::isfinite(beta_vals[k]) && !has_bad_beta) {
                                                                             has_bad_beta = true;
                                                                             first_bad_beta = beta_vals[k];
                                                                       }
                                                                       if (!(beta_vals[k] > alpha_vals[k]) && !has_beta_not_above_alpha) {
                                                                             has_beta_not_above_alpha = true;
                                                                             first_beta_not_above = beta_vals[k];
                                                                             its_alpha = alpha_vals[k];
                                                                       }
                                                                       if (y_dbl < alpha_vals[k] || beta_vals[k] < y_dbl) a_y_outside = true;
                                                                 }
                                                                 if (a_y_is_nan || has_bad_alpha || has_bad_beta || has_beta_not_above_alpha || a_y_outside) return;
                                                                 //// (stock's cdf = prod(cdf_n), row by row)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       cdf *= (y_dbl - alpha_vals[k]) / (beta_vals[k] - alpha_vals[k]);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y not NaN, alpha, beta finite, then beta > alpha)
                        if (a_y_is_nan) stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_alpha) stan::math::check_finite(function, "Lower bound parameter", first_bad_alpha);
                        if (has_bad_beta) stan::math::check_finite(function, "Upper bound parameter", first_bad_beta);
                        if (has_beta_not_above_alpha) stan::math::check_greater(function, "Upper bound parameter", first_beta_not_above, its_alpha);
                        //// (stock's early return of the number 0: any y below alpha or above beta)
                        if (a_y_outside) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_uniform_cdf(cdf, alpha_place, beta_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_low>() + bytes_of_a_row_of<T_high>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_low>() + bytes_of_a_row_of<T_high>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_low>>::value && !stan::is_constant_all<T_low>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_high>>::value && !stan::is_constant_all<T_high>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_low>()
                                         + number_column_copied_under_kind_3<T_high>();
      //// (cut CF1u, as CF1ll: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse
      ////  once cdf is known; the test before was columns_of_vars > columns_of_numbers && R sizeof(double) >
      ////  rows_of_a_chunk bytes_of_a_row ? 3 : 0)
      (void)columns_of_numbers;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_low>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_high>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      double cdf = 1.0;
      bool every_row_checks = true;
      bool a_y_is_outside = false;
      //// (Stan's own Eigen body of uniform_cdf on each chunk, term for term: b_minus_a = beta_val - alpha_val and cdf_n
      ////  = (y_val - alpha_val) / b_minus_a held in the one workspace of the chunks (Stan's to_ref), cdf the product of
      ////  cdf_n; rep_deriv / cdf = 1 / b_minus_a and deriv_y / cdf = (1 / b_minus_a) / cdf_n, the partials (y_val -
      ////  beta_val) deriv_y / b_minus_a, deriv_y and -rep_deriv each without its factor cdf, put on in the reverse; a
      ////  scalar operand's terms are numbers)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_b_minus_a, w_cdf_n, w_rep_deriv_over_cdf, w_deriv_y_over_cdf;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, m);
            //// (Stan's checks: y not NaN (equal to itself), alpha finite, beta finite, beta greater than alpha)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity))
                               && every_one_of((beta_val > -infinity) && (beta_val < infinity))
                               && every_one_of(beta_val > alpha_val);
            //// (Stan's 0 for a y outside [alpha, beta])
            a_y_is_outside = a_y_is_outside || any_one_of(y_val < alpha_val) || any_one_of(beta_val < y_val);
            const auto b_minus_a = w_b_minus_a.hold(beta_val - alpha_val, m);
            const auto cdf_n = w_cdf_n.hold((y_val - alpha_val) / b_minus_a, m);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(cdf_n)>>::value) {
                  cdf *= std::pow(cdf_n, static_cast<double>(m));
            } else {
                  cdf *= cdf_n.prod();
            }
            //// (cut CF1u: no partial here, as cdf is not known yet; the one-number operands after the chunks, every column
            ////  in the reverse. The block before, kept, never compiled)
            (void)y_takes_it_here;
            (void)alpha_takes_it_here;
            (void)beta_takes_it_here;
            (void)bytes_of_a_row;
#if 0
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || alpha_takes_it_here || beta_takes_it_here) {
                  const auto rep_deriv_over_cdf = w_rep_deriv_over_cdf.hold(1.0 / b_minus_a, m);
                  if (y_takes_it_here || alpha_takes_it_here) {
                        const auto deriv_y_over_cdf = w_deriv_y_over_cdf.hold(rep_deriv_over_cdf / cdf_n, m);
                        if (alpha_takes_it_here) {
                              take_the_partials_of_the_chunk(alpha_o, s, m,
                                                             (y_val - beta_val) * deriv_y_over_cdf / b_minus_a);
                        }
                        if (y_takes_it_here) {
                              take_the_partials_of_the_chunk(y_o, s, m, deriv_y_over_cdf);
                        }
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, m, -rep_deriv_over_cdf);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1u)
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double alpha_val = alpha_o.value(n);
                  const double beta_val = beta_o.value(n);
                  //// (Stan's checks: y not nan, alpha finite, beta finite, beta greater than alpha; a row that fails
                  ////  one is not run, and Stan's own checks throw after the chunks)
                  if (std::isnan(y_val) || !std::isfinite(alpha_val) || !std::isfinite(beta_val)
                      || !(beta_val > alpha_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's 0 for a y outside [alpha, beta])
                  if (y_val < alpha_val || beta_val < y_val) {
                        a_y_is_outside = true;
                  }
                  const double b_minus_a = beta_val - alpha_val;
                  const double cdf_n = (y_val - alpha_val) / b_minus_a;
                  cdf *= cdf_n;
                  //// (the row's partials over cdf: rep_deriv / cdf = 1 / (beta - alpha))
                  const double rep_deriv_over_cdf = 1.0 / b_minus_a;
                  const double deriv_y_over_cdf = rep_deriv_over_cdf / cdf_n;
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(n, (y_val - beta_val) * deriv_y_over_cdf / b_minus_a);
                  }
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(n, deriv_y_over_cdf);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(n, -rep_deriv_over_cdf);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Lower bound parameter", stan::math::value_of(alpha));
            stan::math::check_finite(function, "Upper bound parameter", stan::math::value_of(beta));
            stan::math::check_greater(function, "Upper bound parameter", stan::math::value_of(beta),
                                      stan::math::value_of(alpha));
      }
      if (a_y_is_outside) {
            //// (Stan's explicit result: 0, no gradient)
            return stan::math::var(0.0);
      }
      //// (cut CF1u, as CF1ll: no factor on any partial. A one-number operand with vars takes stock's line with cdf
      ////  inside (prim/prob/uniform_cdf.hpp :61-88), rep_deriv = cdf / b_minus_a, deriv_y = rep_deriv / cdf_n, summed as
      ////  stock's broadcast does (all doubles, packet sums), in a second pass of the chunks on the forward's own pieces;
      ////  beta with y a vector and alpha and beta numbers takes stock's one product -rep_deriv max_size(y, alpha, beta) /
      ////  max_size(alpha, beta) after the chunks; every column of vars is of kind 3, its line in the reverse below. The
      ////  factor pass before, kept, never compiled)
#if 0
      //// (the factor cdf of every partial, in a last pass over the store)
      for (int k = 0; k < 3; k++) {
            if (!o[k].has_vars) continue;
            if (o[k].is_a_column) {
                  //// (now the factor of its partials, applied in the reverse; no second pass over the store)
                  o[k].factor_of_the_partials *= cdf;
                  // for (long i = 0; i < R; i++) o[k].partials[i] *= cdf;
            } else {
                  o[k].partial_of_the_scalar *= cdf;
            }
      }
#endif  //// (end of the factor pass before cut CF1u)
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool alpha_is_one_number = alpha_has_vars && !alpha_o.is_a_column;
      const bool beta_is_one_number = beta_has_vars && !beta_o.is_a_column;
      const bool beta_takes_one_product = beta_is_one_number && y_o.is_a_column && !alpha_o.is_a_column;
      if (y_is_one_number || alpha_is_one_number || (beta_is_one_number && !beta_takes_one_product)) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long n = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, n);
                  fill_the_rows_of(alpha_o, alpha, s, n);
                  fill_the_rows_of(beta_o, beta, s, n);
                  const auto y_val = values_of_the_chunk(y_o, y, s, n);
                  const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
                  const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
                  const auto b_minus_a = w_b_minus_a.hold(beta_val - alpha_val, n);
                  const auto cdf_n = w_cdf_n.hold((y_val - alpha_val) / b_minus_a, n);
                  const auto rep_deriv = w_rep_deriv_over_cdf.hold(cdf / b_minus_a, n);
                  if (y_is_one_number || alpha_is_one_number) {
                        const auto deriv_y = w_deriv_y_over_cdf.hold(rep_deriv / cdf_n, n);
                        if (alpha_is_one_number) {
                              alpha_o.partial_of_the_scalar += sum_of_the_chunk((y_val - beta_val) * deriv_y / b_minus_a, n);
                        }
                        if (y_is_one_number) {
                              y_o.partial_of_the_scalar += sum_of_the_chunk(deriv_y, n);
                        }
                  }
                  if (beta_is_one_number && !beta_takes_one_product) {
                        beta_o.partial_of_the_scalar += sum_of_the_chunk(-rep_deriv, n);
                  }
            }
      }
      if (beta_takes_one_product) {
            const double rep_deriv = cdf / (beta_o.value(0) - alpha_o.value(0));
            beta_o.partial_of_the_scalar += -rep_deriv * static_cast<double>(stan::math::max_size(y, alpha, beta))
                                            / static_cast<double>(stan::math::max_size(alpha, beta));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of uniform_cdf before the product (prim/prob/uniform_cdf.hpp :61-88), as the chunk loop
            ////  above takes them: b_minus_a = beta - alpha, cdf_n = (y - alpha) / b_minus_a, rep_deriv / cdf = 1 /
            ////  b_minus_a, deriv_y / cdf = (1 / b_minus_a) / cdf_n: deriv_y / cdf for y, (y - beta) (deriv_y / cdf) /
            ////  b_minus_a for alpha, -1 / b_minus_a for beta; the product cdf is each column's factor_of_the_partials
            ////  (above), applied by the reverse; the operands' values from their own records, nothing captured)
            //// (cut CF1u: the lines keep cdf, one number, and run stock's lines with it inside (:61-88): rep_deriv = cdf /
            ////  b_minus_a, deriv_y = rep_deriv / cdf_n; y deriv_y, alpha (y - beta) deriv_y / b_minus_a, beta -rep_deriv.
            ////  LG1's form, each operand once a chunk, its number or a Map of its plain values + s; a column with no plain
            ////  values keeps the loop below, the same lines; before, each partial over cdf, its factor put on in the
            ////  reverse)
            const auto lines = [cdf](const operand_run_by_chunks* operands,
                                     const long s,
                                     const long m,
                                     double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const beta_room = rooms[2];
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
                              view_of(alpha_r, [&](const auto& alpha_v) {
                                    view_of(beta_r, [&](const auto& beta_v) {
                                          if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(alpha_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(beta_v)>>::value)) {
                                                const auto b_minus_a = beta_v - alpha_v;
                                                const auto cdf_n = (y_v - alpha_v) / b_minus_a;
                                                const auto rep_deriv = cdf / b_minus_a;
                                                if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = rep_deriv / cdf_n;
                                                if (alpha_room != nullptr) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = (y_v - beta_v) * (rep_deriv / cdf_n) / b_minus_a;
                                                }
                                                if (beta_room != nullptr) {
                                                      if constexpr (std::is_arithmetic<std::decay_t<decltype(rep_deriv)>>::value) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m).setConstant(-rep_deriv);
                                                      } else {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -rep_deriv;
                                                      }
                                                }
                                                the_chunk_is_done = true;
                                          }
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double beta_val = beta_r.value(n);
                        const double b_minus_a = beta_val - alpha_val;
                        const double cdf_n = (y_val - alpha_val) / b_minus_a;
                        const double rep_deriv = cdf / b_minus_a;
                        const double deriv_y = rep_deriv / cdf_n;
                        if (y_room != nullptr) y_room[n - s] = deriv_y;
                        if (alpha_room != nullptr) alpha_room[n - s] = (y_val - beta_val) * deriv_y / b_minus_a;
                        if (beta_room != nullptr) beta_room[n - s] = -rep_deriv;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
