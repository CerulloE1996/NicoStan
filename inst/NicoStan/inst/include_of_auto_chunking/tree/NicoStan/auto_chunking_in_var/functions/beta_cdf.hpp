#pragma once
//// beta_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/beta_cdf.hpp (its stock body), in its order, written into the store of the
//// evaluation made once. A cdf is a product over the rows, P = prod Pn, and Stan's partials are d / Pn times P: two
//// passes of the chunks, as Stan's own loops, (1) the checks, P *= Pn and each row's d * inv(Pn), (2) each partial
//// times P; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/beta_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX45: the streaming node of beta_cdf over two pure-numbers held columns, alpha and beta, through TH2, the EX43
////  form as a product (beta_lcdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  partials<1>[n] += inc_beta_dda(...) * inv_Pn and partials<2>[n] += inc_beta_ddb(...) * inv_Pn, then each *= P
////  after the rows (prim/prob/beta_cdf.hpp); a row with y >= 1 is skipped by stock (continue), its partials 0; P kept
////  from the forward, the rest worked out again in the reverse row by row)
class node_of_streamed_beta_cdf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double P_;

      node_of_streamed_beta_cdf(const double value,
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
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double P = P_;
            stream_pure_numbers_two_held_reverse(alpha_place_,
                                                 beta_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const alpha_vals, double* const alpha_adjs,
                                                     const double* const beta_vals, double* const beta_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             if (y_dbl >= 1.0) {
                                                                   alpha_adjs[k] = 0.0;
                                                                   beta_adjs[k] = 0.0;
                                                                   continue;
                                                             }
                                                             const double alpha_dbl = alpha_vals[k];
                                                             const double beta_dbl = beta_vals[k];
                                                             const double inv_Pn = stan::math::inv(stan::math::inc_beta(alpha_dbl, beta_dbl, y_dbl));
                                                             const double digamma_sum = stan::math::digamma(alpha_dbl + beta_dbl);
                                                             const double d_alpha = stan::math::inc_beta_dda(alpha_dbl, beta_dbl, y_dbl, stan::math::digamma(alpha_dbl), digamma_sum) * inv_Pn;
                                                             const double d_beta = stan::math::inc_beta_ddb(alpha_dbl, beta_dbl, y_dbl, stan::math::digamma(beta_dbl), digamma_sum) * inv_Pn;
                                                             alpha_adjs[k] = seed * (d_alpha * P);
                                                             beta_adjs[k] = seed * (d_beta * P);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_scale_succ, typename T_scale_fail>
stan::return_type_t<T_y, T_scale_succ, T_scale_fail> beta_cdf_by_chunks(const T_y& y,
                                                                        const T_scale_succ& alpha,
                                                                        const T_scale_fail& beta) {

      using stan::math::digamma;
      using stan::math::inc_beta;
      using stan::math::inc_beta_dda;
      using stan::math::inc_beta_ddb;
      using stan::math::inc_beta_ddz;
      using stan::math::inv;
      static constexpr const char* function = "beta_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "First shape parameter", alpha,
                                         "Second shape parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut EX45: TH2 streaming when alpha and beta are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale_succ>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_scale_fail>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex45_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex45_y_is_a_number) {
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
                        if constexpr (ex45_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex45_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double P = 1.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  bool a_y_out_of_0_1 = false;
                  bool a_y_at_or_below_0 = false;
                  if (stream_pure_numbers_two_held_forward(alpha_place,
                                                           beta_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const alpha_vals, const double* const beta_vals) {
                                                                 //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       if (!(alpha_vals[k] > 0.0 && std::isfinite(alpha_vals[k])) && !has_bad_alpha) {
                                                                             has_bad_alpha = true;
                                                                             first_bad_alpha = alpha_vals[k];
                                                                       }
                                                                       if (!(beta_vals[k] > 0.0 && std::isfinite(beta_vals[k])) && !has_bad_beta) {
                                                                             has_bad_beta = true;
                                                                             first_bad_beta = beta_vals[k];
                                                                       }
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl >= 0.0 && y_dbl <= 1.0)) a_y_out_of_0_1 = true;
                                                                       if (y_dbl <= 0) a_y_at_or_below_0 = true;
                                                                 }
                                                                 if (has_bad_alpha || has_bad_beta || a_y_out_of_0_1 || a_y_at_or_below_0) return;
                                                                 //// (stock's loop, row after row in its order: a y of 1 or more skipped, else P *= Pn)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (y_dbl >= 1.0) continue;
                                                                       P *= stan::math::inc_beta(alpha_vals[k], beta_vals[k], y_dbl);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: alpha, then beta, then y in [0, 1])
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "First shape parameter", first_bad_alpha);
                        if (has_bad_beta) stan::math::check_positive_finite(function, "Second shape parameter", first_bad_beta);
                        if (a_y_out_of_0_1) stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0, 1);
                        //// (stock: any y of 0 or less returns ops_partials.build(0.0), every partial 0)
                        if (a_y_at_or_below_0) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_beta_cdf(P, alpha_place, beta_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale_succ>()
          + bytes_of_a_row_of<T_scale_fail>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_scale_succ>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale_fail>::value;
      //// (Stan's digamma_alpha, digamma_beta and digamma_sum: one value when the operands are numbers, one a row
      ////  otherwise)
      const double digamma_alpha_of_the_number
          = (alpha_has_vars && !alpha_o.is_a_column) ? digamma(alpha_o.number) : 0.0;
      const double digamma_beta_of_the_number = (beta_has_vars && !beta_o.is_a_column) ? digamma(beta_o.number) : 0.0;
      const double digamma_sum_of_the_numbers
          = ((alpha_has_vars || beta_has_vars) && !alpha_o.is_a_column && !beta_o.is_a_column)
                ? digamma(alpha_o.number + beta_o.number)
                : 0.0;
      //// (pass 1, chunk by chunk: Stan's checks, alpha and beta positive finite, y in [0, 1]; Stan's explicit return
      ////  for a y <= 0; P *= Pn and each row's partials before the P; a row with y >= 1 is Stan's explicit result for
      ////  extreme values, Pn taken as 1 and its partials 0)
      double P = 1.0;
      bool every_row_checks = true;
      bool a_y_of_0_or_less = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  const double y_dbl = y_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  if (!(std::isfinite(alpha_dbl) && alpha_dbl > 0 && std::isfinite(beta_dbl) && beta_dbl > 0 && y_dbl >= 0
                        && y_dbl <= 1)) {
                        every_row_checks = false;
                  }
                  if (!every_row_checks) continue;
                  if (y_dbl <= 0) {
                        a_y_of_0_or_less = true;
                        continue;
                  }
                  if (y_dbl >= 1.0) {
                        if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, 0.0);
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double Pn = inc_beta(alpha_dbl, beta_dbl, y_dbl);
                  const double inv_Pn = inv(Pn);
                  P *= Pn;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, inc_beta_ddz(alpha_dbl, beta_dbl, y_dbl) * inv_Pn);
                  }
                  if constexpr (alpha_has_vars || beta_has_vars) {
                        const double digamma_sum = (alpha_o.is_a_column || beta_o.is_a_column)
                                                       ? digamma(alpha_dbl + beta_dbl)
                                                       : digamma_sum_of_the_numbers;
                        if constexpr (alpha_has_vars) {
                              const double digamma_alpha
                                  = alpha_o.is_a_column ? digamma(alpha_dbl) : digamma_alpha_of_the_number;
                              alpha_o.take_the_partial(
                                  i, inc_beta_dda(alpha_dbl, beta_dbl, y_dbl, digamma_alpha, digamma_sum) * inv_Pn);
                        }
                        if constexpr (beta_has_vars) {
                              const double digamma_beta = beta_o.is_a_column ? digamma(beta_dbl) : digamma_beta_of_the_number;
                              beta_o.take_the_partial(
                                  i, inc_beta_ddb(alpha_dbl, beta_dbl, y_dbl, digamma_beta, digamma_sum) * inv_Pn);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "First shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Second shape parameter", stan::math::value_of(beta));
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0, 1);
      }
      if (a_y_of_0_or_less) {
            //// (Stan's explicit return for extreme values: 0, its gradients treated as zero)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials *= P)
      if constexpr (y_has_vars) {
            if (!y_o.is_a_column) y_o.partial_of_the_scalar *= P;
      }
      if constexpr (alpha_has_vars) {
            if (!alpha_o.is_a_column) alpha_o.partial_of_the_scalar *= P;
      }
      if constexpr (beta_has_vars) {
            if (!beta_o.is_a_column) beta_o.partial_of_the_scalar *= P;
      }
      //// (a column's: now the factor of its partials, applied in the reverse; no second pass over the store)
      if (y_o.is_a_column) y_o.factor_of_the_partials *= P;
      if (alpha_o.is_a_column) alpha_o.factor_of_the_partials *= P;
      if (beta_o.is_a_column) beta_o.factor_of_the_partials *= P;
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       if constexpr (y_has_vars) {
      //             if (y_o.is_a_column) {
      //                   for (long i = s; i < e; i++) y_o.partials[i] *= P;
      //             }
      //       }
      //       if constexpr (alpha_has_vars) {
      //             if (alpha_o.is_a_column) {
      //                   for (long i = s; i < e; i++) alpha_o.partials[i] *= P;
      //             }
      //       }
      //       if constexpr (beta_has_vars) {
      //             if (beta_o.is_a_column) {
      //                   for (long i = s; i < e; i++) beta_o.partials[i] *= P;
      //             }
      //       }
      // }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
