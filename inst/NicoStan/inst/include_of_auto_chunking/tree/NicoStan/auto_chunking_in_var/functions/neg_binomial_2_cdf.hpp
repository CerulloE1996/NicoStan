#pragma once
//// neg_binomial_2_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_cdf.hpp, term for term and in its order (0 when a
//// count is negative; 1 at a count equal to the largest int; per row p = phi / (mu + phi), P_i = inc_beta(phi, n + 1,
//// p), the product P, the partials through inc_beta_ddz and inc_beta_dda, then every partial times P), written into the
//// store of the evaluation made once instead of the VectorBuilders Stan makes. The counts n are read in place as data.
//// The first pass, chunk by chunk, fills the rows and makes Stan's checks and its test for a negative count (Stan
//// makes them before any row's maths); the second runs the value and each row's partials chunk by chunk (the
//// calculator's chunk length); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta_dda.hpp>
#include <stan/math/prim/fun/inc_beta_ddz.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut EX23: Task 20b streaming node of neg_binomial_2_cdf over a pure-numbers held mu, phi a number, the WB1 form
////  (weibull_lccdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of R. Mu's partial, stock's
////  partials<0>[i] -= inc_beta_ddz_i * phi_dbl, then *= P (prim/prob/neg_binomial_2_cdf.hpp); at a row with n ==
////  INT_MAX stock returns build(1.0) before the *= P loop, so the rows before it keep their partial times 1
////  (factor_) and the rest 0 (stop_row_); worked out again in the reverse row by row)
class node_of_streamed_neg_binomial_2_cdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double phi_value_;
      const long stop_row_;
      const double factor_;

      node_of_streamed_neg_binomial_2_cdf(const double value,
                                          const long mu_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const int* const n_ptr,
                                          const int n_scalar,
                                          const double phi_value,
                                          const long stop_row,
                                          const double factor)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            phi_value_(phi_value),
            stop_row_(stop_row),
            factor_(factor) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double phi_dbl = phi_value_;
            const double factor = factor_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         if (b + k >= stop_row_) {
                                                               adjs[k] = 0.0;
                                                               continue;
                                                         }
                                                         const double n_dbl_p1 = static_cast<double>(n_ptr_ != nullptr ? n_ptr_[b + k] : n_scalar_) + 1;
                                                         const double mu_dbl = vals[k];
                                                         const double inv_mu_plus_phi = stan::math::inv(mu_dbl + phi_dbl);
                                                         const double p_dbl = phi_dbl * inv_mu_plus_phi;
                                                         const double d_dbl = stan::math::square(inv_mu_plus_phi);
                                                         const double P_i = stan::math::inc_beta(phi_dbl, n_dbl_p1, p_dbl);
                                                         const double inc_beta_ddz_i = stan::math::inc_beta_ddz(phi_dbl, n_dbl_p1, p_dbl) * d_dbl / P_i;
                                                         adjs[k] = seed * ((-(inc_beta_ddz_i * phi_dbl)) * factor);
                                                   }
                                             });

      }

};

template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_cdf_by_chunks(const T_n& n,
                                                                          const T_location& mu,
                                                                          const T_precision& phi) {

      static constexpr const char* function = "neg_binomial_2_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Location parameter", mu,
                                         "Precision Parameter", phi);
      const long R = static_cast<long>(stan::math::max_size(n, mu, phi));
      //// (cut EX23: Task 20b streaming when mu is a pure-numbers held DAG, phi a number in bounds and n ints that persist
      ////  (guard 1): a phi with an adjoint needs P before its sum, so it takes the path below, as do any other operands,
      ////  or a stream the helper does not take)
      if constexpr (std::is_same<std::decay_t<T_location>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_precision>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex23_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const double phi_dbl = static_cast<double>(phi);
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex23_n_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && std::isfinite(phi_dbl) && phi_dbl > 0.0
                && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (ex23_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex23_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double P = 1.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool an_n_below_0 = false;
                  bool an_n_of_int_max = false;
                  long first_int_max = R;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   if (!(vals[k] > 0.0 && std::isfinite(vals[k])) && !has_bad_mu) {
                                                                         has_bad_mu = true;
                                                                         first_bad_mu = vals[k];
                                                                   }
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   if (n_k < 0) an_n_below_0 = true;
                                                                   if (n_k == std::numeric_limits<int>::max() && !an_n_of_int_max) {
                                                                         an_n_of_int_max = true;
                                                                         first_int_max = b + k;
                                                                   }
                                                             }
                                                             if (has_bad_mu || an_n_below_0 || an_n_of_int_max) return;
                                                             //// (stock's loop, row after row in its order: P *= P_i)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double n_dbl_p1 = static_cast<double>(n_ptr != nullptr ? n_ptr[b + k] : n_sc) + 1;
                                                                   const double inv_mu_plus_phi = stan::math::inv(vals[k] + phi_dbl);
                                                                   P *= stan::math::inc_beta(phi_dbl, n_dbl_p1, phi_dbl * inv_mu_plus_phi);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: mu, then phi (in bounds here))
                        if (has_bad_mu) stan::math::check_positive_finite(function, "Location parameter", first_bad_mu);
                        //// (stock: any n below 0 returns ops_partials.build(0.0), every partial 0)
                        if (an_n_below_0) return stan::math::var(0.0);
                        //// (stock: the first row with n == INT_MAX returns ops_partials.build(1.0), the rows before it keep
                        ////  their partial, not multiplied by P)
                        if (an_n_of_int_max) {
                              return stan::math::var(new node_of_streamed_neg_binomial_2_cdf(1.0, held_place, R, stream_chunk, n_ptr, n_sc, phi_dbl, first_int_max, 1.0));
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_2_cdf(P, held_place, R, stream_chunk, n_ptr, n_sc, phi_dbl, R, P));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_location>() + bytes_of_a_row_of<T_precision>());
      //// (the counts, read in place; operands 0, 1: mu, phi)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(mu, R), operand_of(phi, R)};
      operand_run_by_chunks& mu_o = o[0];
      operand_run_by_chunks& phi_o = o[1];
      constexpr bool mu_has_vars = !stan::is_constant_all<T_location>::value;
      constexpr bool phi_has_vars = !stan::is_constant_all<T_precision>::value;
      //// (the first pass: the rows filled, Stan's checks (mu and phi positive finite) and its test for a negative count
      ////  over the rows of n)
      bool every_row_checks = true;
      bool a_count_is_negative = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(mu_o, mu, s, c);
            fill_the_rows_of(phi_o, phi, s, c);
            for (long i = s; i < s + c; i++) {
                  const double mu_i = mu_o.value(i);
                  const double phi_i = phi_o.value(i);
                  every_row_checks = every_row_checks && std::isfinite(mu_i) && mu_i > 0 && std::isfinite(phi_i)
                      && phi_i > 0;
                  if (stan::is_vector<T_n>::value || i == 0) {
                        a_count_is_negative = a_count_is_negative || (n_vec[i] < 0);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(phi));
      }
      if (a_count_is_negative) {
            //// (Stan's return of 0, every partial zero; no row is read in the reverse)
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(0.0, o, 0, rows_of_a_chunk));
      }
      //// (Stan's VectorBuilders digamma_phi_vec, as long as phi, and digamma_sum_vec, as long as the longer of n and phi:
      ////  a scalar phi's digamma(phi), and the digamma(n + phi + 1) of a scalar n and a scalar phi, are worked out once,
      ////  here, before the chunks, as stock does; a column's stay one a row, in the row)
      constexpr bool n_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_n>>::value;
      constexpr bool phi_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_precision>>::value;
      const double digamma_phi_of_a_scalar
          = (phi_has_vars && phi_is_a_scalar) ? stan::math::digamma(phi_o.number) : 0.0;
      const double digamma_sum_of_two_scalars
          = (phi_has_vars && n_is_a_scalar && phi_is_a_scalar) ? stan::math::digamma(n_vec[0] + phi_o.number + 1) : 0.0;
      //// (the second pass: Stan's rows, their product and their partials)
      double P = 1.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  if (n_vec[i] == std::numeric_limits<int>::max()) {
                        //// (Stan's return of 1, with the partials of the rows before this one as they stand)
                        for (int k = 0; k < 2; k++) {
                              if (!o[k].has_vars || !o[k].is_a_column) continue;
                              for (long j = i; j < R; j++) o[k].partials[j] = 0.0;
                        }
                        return stan::math::var(new node_of_a_function_run_by_chunks<2>(1.0, o, R, rows_of_a_chunk));
                  }
                  const double n_dbl_p1 = n_vec[i] + 1;
                  const double mu_dbl = mu_o.value(i);
                  const double phi_dbl = phi_o.value(i);
                  const double inv_mu_plus_phi = stan::math::inv(mu_dbl + phi_dbl);
                  const double p_dbl = phi_dbl * inv_mu_plus_phi;
                  const double d_dbl = stan::math::square(inv_mu_plus_phi);
                  const double P_i = stan::math::inc_beta(phi_dbl, n_dbl_p1, p_dbl);
                  const double inc_beta_ddz_i = stan::math::inc_beta_ddz(phi_dbl, n_dbl_p1, p_dbl) * d_dbl / P_i;
                  P *= P_i;
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, -(inc_beta_ddz_i * phi_dbl));
                  }
                  if constexpr (phi_has_vars) {
                        //// (the row's own, kept as a dead copy for a phi or an n that is a column; a scalar's are the
                        ////  numbers made once above)
                        // const double digamma_phi = stan::math::digamma(phi_dbl);
                        // const double digamma_sum = stan::math::digamma(n_vec[i] + phi_dbl + 1);
                        double digamma_phi = digamma_phi_of_a_scalar;
                        double digamma_sum = digamma_sum_of_two_scalars;
                        if constexpr (!phi_is_a_scalar) {
                              digamma_phi = stan::math::digamma(phi_dbl);
                        }
                        if constexpr (!(n_is_a_scalar && phi_is_a_scalar)) {
                              digamma_sum = stan::math::digamma(n_vec[i] + phi_dbl + 1);
                        }
                        phi_o.take_the_partial(i, stan::math::inc_beta_dda(phi_dbl, n_dbl_p1, p_dbl, digamma_phi,
                                                                           digamma_sum)
                                                          / P_i
                                                      + inc_beta_ddz_i * mu_dbl);
                  }
            }
      }
      //// (Stan's last step: every partial of every operand times the product P, chunk by chunk)
      for (int k = 0; k < 2; k++) {
            operand_run_by_chunks& o_k = o[k];
            if (!o_k.has_vars) continue;
            if (!o_k.is_a_column) {
                  o_k.partial_of_the_scalar *= P;
                  continue;
            }
            //// (now the factor of its partials, applied in the reverse; no second pass over the store)
            o_k.factor_of_the_partials *= P;
            // for (long s = 0; s < R; s += rows_of_a_chunk) {
            //       const long e = std::min(R, s + rows_of_a_chunk);
            //       for (long i = s; i < e; i++) o_k.partials[i] *= P;
            // }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
