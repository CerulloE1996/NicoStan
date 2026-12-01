#pragma once
//// neg_binomial_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_lccdf.hpp, term for term and in its order (0 when a
//// count is negative; minus infinity at a count equal to the largest int, the partials of the rows before it kept; per
//// row p = beta / (beta + 1), Pi = 1 - inc_beta(alpha, n + 1, p), log(Pi) summed; the partial of alpha minus g1 / Pi
//// from grad_reg_inc_beta, of beta minus d (1 - p)^n p^(alpha - 1) / (B(n + 1, alpha) Pi)), written into the store of
//// the evaluation made once instead of the VectorBuilders Stan makes. The counts n are read in place as data. The
//// first pass, chunk by chunk, fills the rows and makes Stan's checks and its test for a negative count; the second
//// runs the value and each row's partials chunk by chunk (the calculator's chunk length); the one node's reverse adds
//// the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut EX39: Task 20b streaming node of neg_binomial_lccdf over a pure-numbers held alpha, beta a number, the EX38 form
////  (neg_binomial_lcdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Alpha's partial, stock's
////  partials<0>[i] -= g1 / Pi from grad_reg_inc_beta, Pi = 1.0 - inc_beta (prim/prob/neg_binomial_lccdf.hpp); at the
////  first row with n of INT_MAX stock returns build(negative_infinity()), the rows before it keeping their partial
////  (stop_row_, R when none); worked out again in the reverse row by row)
class node_of_streamed_neg_binomial_lccdf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double beta_value_;
      const long stop_row_;

      node_of_streamed_neg_binomial_lccdf(const double value,
                                          const long alpha_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const int* const n_ptr,
                                          const int n_scalar,
                                          const double beta_value,
                                          const long stop_row)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            beta_value_(beta_value),
            stop_row_(stop_row) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double beta_dbl = beta_value_;
            const double inv_beta_p1 = stan::math::inv(beta_dbl + 1);
            const double p_dbl = beta_dbl * inv_beta_p1;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         if (b + k >= stop_row_) {
                                                               adjs[k] = 0.0;
                                                               continue;
                                                         }
                                                         const double n_dbl = static_cast<double>(n_ptr_ != nullptr ? n_ptr_[b + k] : n_scalar_);
                                                         const double alpha_dbl = vals[k];
                                                         const double Pi = 1.0 - stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
                                                         const double beta_func = stan::math::beta(n_dbl + 1, alpha_dbl);
                                                         double g1 = 0;
                                                         double g2 = 0;
                                                         stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, n_dbl + 1, p_dbl, stan::math::digamma(alpha_dbl), stan::math::digamma(n_dbl + 1), stan::math::digamma(n_dbl + alpha_dbl + 1), beta_func);
                                                         adjs[k] = seed * (-(g1 / Pi));
                                                   }
                                             });

      }

};

template <typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_lccdf_by_chunks(const T_n& n,
                                                                       const T_shape& alpha,
                                                                       const T_inv_scale& beta_param) {

      static constexpr const char* function = "neg_binomial_lccdf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Shape parameter", alpha,
                                         "Inverse scale parameter", beta_param);
      const long R = static_cast<long>(stan::math::max_size(n, alpha, beta_param));
      //// (cut EX39: Task 20b streaming when alpha is a pure-numbers held DAG, beta a number in bounds and n ints that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_inv_scale>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex39_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const double beta_dbl = static_cast<double>(beta_param);
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex39_n_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && std::isfinite(beta_dbl) && beta_dbl > 0.0
                && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (ex39_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex39_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  //// (stock's inv_beta_p1 = inv(beta_dbl + 1), p_dbl = beta_dbl * inv_beta_p1, the one beta)
                  const double inv_beta_p1 = stan::math::inv(beta_dbl + 1);
                  const double p_dbl = beta_dbl * inv_beta_p1;
                  double P = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool an_n_below_0 = false;
                  bool an_n_of_int_max = false;
                  long first_int_max = R;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   if (!(vals[k] > 0.0 && std::isfinite(vals[k])) && !has_bad_alpha) {
                                                                         has_bad_alpha = true;
                                                                         first_bad_alpha = vals[k];
                                                                   }
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   if (n_k < 0) an_n_below_0 = true;
                                                                   if (n_k == std::numeric_limits<int>::max() && !an_n_of_int_max) {
                                                                         an_n_of_int_max = true;
                                                                         first_int_max = b + k;
                                                                   }
                                                             }
                                                             if (has_bad_alpha || an_n_below_0 || an_n_of_int_max) return;
                                                             //// (stock's loop, row after row in its order: P += log(Pi), Pi = 1.0 - inc_beta(alpha, n + 1.0, p))
                                                             for (long k = 0; k < c; k++) {
                                                                   const double n_dbl = static_cast<double>(n_ptr != nullptr ? n_ptr[b + k] : n_sc);
                                                                   P += std::log(1.0 - stan::math::inc_beta(vals[k], n_dbl + 1.0, p_dbl));
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: alpha, then beta (in bounds here))
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        //// (stock: any n below 0 returns ops_partials.build(0.0), every partial 0)
                        if (an_n_below_0) return stan::math::var(0.0);
                        //// (stock: the first row with n of INT_MAX returns ops_partials.build(negative_infinity()), the rows
                        ////  before it keeping their partial)
                        if (an_n_of_int_max) {
                              return stan::math::var(new node_of_streamed_neg_binomial_lccdf(stan::math::NEGATIVE_INFTY, held_place, R, stream_chunk, n_ptr, n_sc, beta_dbl, first_int_max));
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_lccdf(P, held_place, R, stream_chunk, n_ptr, n_sc, beta_dbl, R));
                  }
            }
      }
      //// (was: const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R); now the recipe's calculator call)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the counts, read in place; operands 0, 1: alpha, beta)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(alpha, R), operand_of(beta_param, R)};
      operand_run_by_chunks& alpha_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (the first pass: the rows filled, Stan's checks (alpha and beta positive finite) and its test for a negative
      ////  count over the rows of n)
      bool every_row_checks = true;
      bool a_count_is_negative = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, c);
            fill_the_rows_of(beta_o, beta_param, s, c);
            for (long i = s; i < s + c; i++) {
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  every_row_checks = every_row_checks && std::isfinite(alpha_i) && alpha_i > 0 && std::isfinite(beta_i)
                      && beta_i > 0;
                  if (stan::is_vector<T_n>::value || i == 0) {
                        a_count_is_negative = a_count_is_negative || (n_vec[i] < 0);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stans_check_on_the_rows(function, "Shape parameter", alpha_o, R, stans_check_of_a_row::positive_finite);
            stans_check_on_the_rows(function, "Inverse scale parameter", beta_o, R,
                                    stans_check_of_a_row::positive_finite);
      }
      if (a_count_is_negative) {
            //// (Stan's return of 0, every partial zero; no row is read in the reverse)
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(0.0, o, 0, rows_of_a_chunk));
      }
      //// (the second pass: Stan's rows, the sum of their logs and their partials)
      double P = 0.0;
      //// (cut EX4g: a scalar alpha's digamma once, as stock's digammaAlpha_vec, sized to alpha,
      ////  prim/prob/neg_binomial_lccdf.hpp :70-81)
      double digamma_alpha_of_a_scalar = 0.0;
      if constexpr (alpha_has_vars) {
            if (!alpha_o.is_a_column) digamma_alpha_of_a_scalar = stan::math::digamma(alpha_o.value(0));
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  if (n_vec[i] == std::numeric_limits<int>::max()) {
                        //// (Stan's return of minus infinity, with the partials of the rows before this one as they stand)
                        for (int k = 0; k < 2; k++) {
                              if (!o[k].has_vars || !o[k].is_a_column) continue;
                              for (long j = i; j < R; j++) o[k].partials[j] = 0.0;
                        }
                        return stan::math::var(new node_of_a_function_run_by_chunks<2>(
                            stan::math::negative_infinity(), o, R, rows_of_a_chunk));
                  }
                  const double n_dbl = n_vec[i];
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  const double inv_beta_p1 = stan::math::inv(beta_dbl + 1);
                  const double p_dbl = beta_dbl * inv_beta_p1;
                  const double d_dbl = stan::math::square(inv_beta_p1);
                  const double Pi = 1.0 - stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
                  const double beta_func = stan::math::beta(n_dbl + 1, alpha_dbl);
                  P += std::log(Pi);
                  if constexpr (alpha_has_vars) {
                        double g1 = 0;
                        double g2 = 0;
                        stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, n_dbl + 1, p_dbl,
                                                      // static_cast<double>(stan::math::digamma(alpha_dbl)),
                                                      alpha_o.is_a_column
                                                          ? static_cast<double>(stan::math::digamma(alpha_dbl))
                                                          : digamma_alpha_of_a_scalar,
                                                      static_cast<double>(stan::math::digamma(n_dbl + 1)),
                                                      static_cast<double>(stan::math::digamma(n_dbl + alpha_dbl + 1)),
                                                      beta_func);
                        alpha_o.take_the_partial(i, -(g1 / Pi));
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -(d_dbl * std::pow(1 - p_dbl, n_dbl) * std::pow(p_dbl, alpha_dbl - 1)
                                                     / (beta_func * Pi)));
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
