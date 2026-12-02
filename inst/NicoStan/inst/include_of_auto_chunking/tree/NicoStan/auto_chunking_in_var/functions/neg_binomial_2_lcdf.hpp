#pragma once
//// neg_binomial_2_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_lcdf.hpp, which returns LOG_ZERO when a count is
//// negative, else makes phi_mu = phi / (phi + mu), one var a row, and np1 = n + 1, and calls
//// beta_lcdf(phi_mu, phi, np1): here each row's phi_mu is a number in the chunk, beta_lcdf's own maths runs on it term
//// for term and in its order (Pn = inc_beta(phi, n + 1, phi_mu), log(Pn) summed; the partial of its y
//// (1 - y)^(b - 1) y^(a - 1) / (Pn B(a, b)), of its alpha g1 / Pn from grad_reg_inc_beta), and the partial of phi_mu
//// goes to phi and mu as the reverse of Stan's phi / (phi + mu) sends it (phi takes it over the sum, and the sum's
//// partial, minus it times phi over the sum squared, goes to phi and to mu). Written into the store of the evaluation
//// made once instead of the vars and VectorBuilders Stan makes. The counts n are read in place as data. The first pass,
//// chunk by chunk, fills the rows and makes Stan's checks and its test for a negative count; the second runs the value
//// and each row's partials chunk by chunk (the calculator's chunk length); the one node's reverse adds the adjoint times
//// the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
//// A1 (#2's ruling 21:44, #3's scan 21:4x; the text above is of before it): stock's neg_binomial_2_lcdf has no partials
//// of its own, its gradient is Stan's autodiff through its calls (phi_mu[i] = phi / (phi + mu), np1 = n + 1, then
//// beta_cdf_log(phi_mu, phi, np1)). So each row now runs stock's own neg_binomial_2_lcdf on that row's own vars, in one
//// nested_rev_autodiff through chunked_var::stans_own_body, as the engine runs Stan's own body
//// (operations_piece_09.hpp:2040-2052; agent 022's wiener_lpdf); grad, then each var's adjoint is that row's partial,
//// into the store of the evaluation made once. Stock's whole-call cases stay as stock has them (its checks over every
//// row first; LOG_ZERO when a count is negative). A row's call makes containers of one element only. The hand partials
//// are kept below, never compiled.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lcdf.hpp>
#include <type_traits>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut EX41: Task 20b streaming node of neg_binomial_2_lcdf over a pure-numbers held mu, phi a number: 6 scalar and
////  pointer fields on Stan's arena, nothing of R. Stock makes phi_mu = phi / (phi + mu) as vars and calls
////  beta_lcdf(phi_mu, phi, n + 1) (prim/prob/neg_binomial_2_lcdf.hpp); mu's partial is beta_lcdf's partial of y
////  (beta_lcdf.hpp :69-71) sent back by Stan's own callbacks of the two operators, worked out again in the reverse row by
////  row: operator_division.hpp:106-110 divisor.adj -= vi.adj * dividend / (divisor.val * divisor.val), then
////  operator_addition.hpp:74-80 avi->adj += vi.adj)
class node_of_streamed_neg_binomial_2_lcdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double phi_value_;

      node_of_streamed_neg_binomial_2_lcdf(const double value,
                                           const long mu_place,
                                           const long R,
                                           const long rows_of_a_chunk,
                                           const int* const n_ptr,
                                           const int n_scalar,
                                           const double phi_value)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            phi_value_(phi_value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double phi_dbl = phi_value_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double beta_dbl = static_cast<double>(n_ptr_ != nullptr ? n_ptr_[b + k] : n_scalar_) + 1.0;
                                                         //// (stock's phi + mu, then phi / that)
                                                         const double sum_dbl = vals[k] + phi_dbl;
                                                         const double y_dbl = phi_dbl / sum_dbl;
                                                         //// (beta_lcdf's partials<0>[n] += pow(1 - y, beta - 1) * pow(y, alpha - 1) * inv_Pn / betafunc)
                                                         const double betafunc_dbl = stan::math::beta(phi_dbl, beta_dbl);
                                                         const double Pn = stan::math::inc_beta(phi_dbl, beta_dbl, y_dbl);
                                                         const double inv_Pn = stan::math::inv(Pn);
                                                         const double d_y = std::pow(1 - y_dbl, beta_dbl - 1) * std::pow(y_dbl, phi_dbl - 1) * inv_Pn / betafunc_dbl;
                                                         //// (Stan's callback of the division, then of the addition: mu's adjoint gets -(adj * phi / (s * s)))
                                                         adjs[k] = -(((seed * d_y) * phi_dbl) / (sum_dbl * sum_dbl));
                                                   }
                                             });

      }

};

template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lcdf_by_chunks(const T_n& n,
                                                                           const T_location& mu,
                                                                           const T_precision& phi) {

      static constexpr const char* function = "neg_binomial_2_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Location parameter", mu,
                                         "Precision Parameter", phi);
      const long R = static_cast<long>(stan::math::max_size(n, mu, phi));
      //// (cut EX41: Task 20b streaming when mu is a pure-numbers held DAG, phi a number in bounds and n ints that persist
      ////  (guard 1); a phi with an adjoint, any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_location>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_precision>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool ex41_n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
            const double phi_dbl = static_cast<double>(phi);
            const bool n_persists = [&]() -> bool {
                  if constexpr (ex41_n_is_a_number) {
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
                        if constexpr (ex41_n_is_a_number) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (ex41_n_is_a_number) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double P = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool an_n_below_0 = false;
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
                                                                   if ((n_ptr != nullptr ? n_ptr[b + k] : n_sc) < 0) an_n_below_0 = true;
                                                             }
                                                             if (has_bad_mu || an_n_below_0) return;
                                                             //// (stock's phi_mu = phi / (phi + mu), then beta_lcdf's loop, row after row in its order:
                                                             ////  cdf_log += log(Pn), Pn = inc_beta(phi, n + 1, phi_mu))
                                                             for (long k = 0; k < c; k++) {
                                                                   const double beta_dbl = static_cast<double>(n_ptr != nullptr ? n_ptr[b + k] : n_sc) + 1.0;
                                                                   const double y_dbl = phi_dbl / (vals[k] + phi_dbl);
                                                                   P += std::log(stan::math::inc_beta(phi_dbl, beta_dbl, y_dbl));
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: mu, then phi (in bounds here))
                        if (has_bad_mu) stan::math::check_positive_finite(function, "Location parameter", first_bad_mu);
                        //// (stock: any n below 0 returns LOG_ZERO, no partial)
                        if (an_n_below_0) return stan::math::var(stan::math::LOG_ZERO);
                        return stan::math::var(new node_of_streamed_neg_binomial_2_lcdf(P, held_place, R, stream_chunk, n_ptr, n_sc, phi_dbl));
                  }
            }
      }
      //// (was: const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R); now the recipe's calculator call)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_location>()
          + bytes_of_a_row_of<T_precision>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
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
            stans_check_on_the_rows(function, "Location parameter", mu_o, R, stans_check_of_a_row::positive_finite);
            stans_check_on_the_rows(function, "Precision parameter", phi_o, R, stans_check_of_a_row::positive_finite);
      }
      if (a_count_is_negative) {
            //// (Stan's return of LOG_ZERO, every partial zero; no row is read in the reverse)
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(stan::math::LOG_ZERO, o, 0, rows_of_a_chunk));
      }
      //// (the second pass, chunk by chunk: each row's phi_mu by Stan's own arithmetic on the row's vars, stock beta_lcdf's
      ////  own lines on the row's numbers seeding the adjoints of phi_mu and phi, and ONE grad() a chunk, as below)
      double cdf_log = 0.0;
      //// (cut NB2a, as PR1/OF1/QFD4/GP3/VM1/WI1: Stan's exact rev/core division and addition callbacks on numbers)
      constexpr bool nb2_number_callbacks = true;
      stan::math::var* const mu_vars_of_a_chunk
          = (!nb2_number_callbacks && mu_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      stan::math::var* const phi_vars_of_a_chunk
          = (!nb2_number_callbacks && phi_has_vars)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      stan::math::var* const y_vars_of_a_chunk
          = (!nb2_number_callbacks)
                ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                : nullptr;
      //// (cut NB2L1: stock's beta_lcdf makes digamma_alpha(size(alpha)), digamma_beta(size(beta)) and
      ////  digamma_sum(max_size(alpha, beta)), with alpha = phi and beta = n + 1: so with phi one number its digamma is made
      ////  once, with n one number digamma(n + 1) once, and with both one number digamma(phi + n + 1) once, before its element
      ////  loop; a vector operand's are made per element, as below)
      constexpr bool phi_is_one_number = !stan::is_vector<T_precision>::value;
      constexpr bool n_is_one_number = !stan::is_vector<T_n>::value;
      double digamma_of_the_one_alpha = 0.0;
      double digamma_of_the_one_beta = 0.0;
      double digamma_of_the_one_sum = 0.0;
      if constexpr (phi_has_vars) {
            if (R > 0) {
                  if constexpr (phi_is_one_number) digamma_of_the_one_alpha = stan::math::digamma(phi_o.value(0));
                  if constexpr (n_is_one_number) digamma_of_the_one_beta = stan::math::digamma(n_vec[0] + 1.0);
                  if constexpr (phi_is_one_number && n_is_one_number) {
                        digamma_of_the_one_sum = stan::math::digamma(phi_o.value(0) + (n_vec[0] + 1.0));
                  }
            }
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            if constexpr (nb2_number_callbacks) {
                  for (long i = s; i < e; i++) {
                        const double mu_dbl = mu_o.value(i);
                        const double alpha_dbl = phi_o.value(i);
                        const double sum_dbl = alpha_dbl + mu_dbl;
                        const double y_dbl = alpha_dbl / sum_dbl;
                        const double beta_dbl = n_vec[i] + 1.0;
                        const double betafunc_dbl = stan::math::beta(alpha_dbl, beta_dbl);
                        const double Pn = stan::math::inc_beta(alpha_dbl, beta_dbl, y_dbl);
                        const double inv_Pn = stan::math::inv(Pn);
                        cdf_log += std::log(Pn);
                        const double y_a
                            = std::pow(1.0 - y_dbl, beta_dbl - 1.0) * std::pow(y_dbl, alpha_dbl - 1.0) * inv_Pn / betafunc_dbl;
                        const double sum_a = -(y_a * alpha_dbl) / (sum_dbl * sum_dbl);
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, sum_a);
                        }
                        if constexpr (phi_has_vars) {
                              double g1 = 0.0;
                              double g2 = 0.0;
                              const double digamma_alpha_n
                                  = phi_is_one_number ? digamma_of_the_one_alpha : static_cast<double>(stan::math::digamma(alpha_dbl));
                              const double digamma_beta_n
                                  = n_is_one_number ? digamma_of_the_one_beta : static_cast<double>(stan::math::digamma(beta_dbl));
                              const double digamma_sum_n = (phi_is_one_number && n_is_one_number)
                                                               ? digamma_of_the_one_sum
                                                               : static_cast<double>(stan::math::digamma(alpha_dbl + beta_dbl));
                              stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, beta_dbl, y_dbl, digamma_alpha_n,
                                                            digamma_beta_n, digamma_sum_n, betafunc_dbl);
                              phi_o.take_the_partial(i, g1 * inv_Pn + (y_a / sum_dbl) + sum_a);
                        }
                  }
                  continue;
            }
            //// (ONE nested tape a chunk: each row's phi_mu by Stan's own arithmetic on the row's vars, the only autodiff;
            ////  then stock's own beta_lcdf lines (prim/prob/beta_lcdf.hpp :97-127) on the row's numbers, in its order, with
            ////  alpha = phi and beta = n + 1, adding its partials of y and alpha into the adjoints of phi_mu and phi, as
            ////  stock's partials<0> and partials<1>; then ONE grad() of the chunk's tape, with no adjoint set to 1, so
            ////  Stan's arithmetic sends phi_mu's adjoint into phi and mu as stock's autodiff does)
            //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            ::nico::auto_chunking::inside_stans_own_body scope_of_stans_own_body;
            for (long i = s; i < e; i++) {
                  std::conditional_t<mu_has_vars, stan::math::var, double> mu_v = mu_o.value(i);
                  std::conditional_t<phi_has_vars, stan::math::var, double> phi_v = phi_o.value(i);
                  if constexpr (mu_has_vars) new (&mu_vars_of_a_chunk[i - s]) stan::math::var(mu_v);
                  if constexpr (phi_has_vars) new (&phi_vars_of_a_chunk[i - s]) stan::math::var(phi_v);
                  new (&y_vars_of_a_chunk[i - s]) stan::math::var(phi_v / (phi_v + mu_v));
                  const double y_dbl = y_vars_of_a_chunk[i - s].val();
                  const double alpha_dbl = phi_o.value(i);
                  const double beta_dbl = n_vec[i] + 1.0;
                  const double betafunc_dbl = stan::math::beta(alpha_dbl, beta_dbl);
                  const double Pn = stan::math::inc_beta(alpha_dbl, beta_dbl, y_dbl);
                  const double inv_Pn = stan::math::inv(Pn);
                  cdf_log += std::log(Pn);
                  y_vars_of_a_chunk[i - s].adj() += std::pow(1 - y_dbl, beta_dbl - 1) * std::pow(y_dbl, alpha_dbl - 1) * inv_Pn / betafunc_dbl;
                  if constexpr (phi_has_vars) {
                        double g1 = 0;
                        double g2 = 0;
                        //// (cut NB2L1: stock's digamma_alpha[n], digamma_beta[n], digamma_sum[n], made once for a one-number
                        ////  operand above, a row each for a vector)
                        const double digamma_alpha_n
                            = phi_is_one_number ? digamma_of_the_one_alpha : static_cast<double>(stan::math::digamma(alpha_dbl));
                        const double digamma_beta_n
                            = n_is_one_number ? digamma_of_the_one_beta : static_cast<double>(stan::math::digamma(beta_dbl));
                        const double digamma_sum_n = (phi_is_one_number && n_is_one_number)
                                                         ? digamma_of_the_one_sum
                                                         : static_cast<double>(stan::math::digamma(alpha_dbl + beta_dbl));
                        stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, beta_dbl, y_dbl, digamma_alpha_n, digamma_beta_n,
                                                      digamma_sum_n, betafunc_dbl);
                        phi_vars_of_a_chunk[i - s].adj() += g1 * inv_Pn;
                  }
            }
            stan::math::grad();
            if constexpr (mu_has_vars) {
                  for (long i = s; i < e; i++) mu_o.take_the_partial(i, mu_vars_of_a_chunk[i - s].adj());
            }
            if constexpr (phi_has_vars) {
                  for (long i = s; i < e; i++) phi_o.take_the_partial(i, phi_vars_of_a_chunk[i - s].adj());
            }
      }
#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
      //// (the hand partials of before #2's A1 ruling of 21:44, kept, never compiled)
      double cdf_log = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const double mu_dbl = mu_o.value(i);
                  const double alpha_dbl = phi_o.value(i);
                  const double sum_dbl = alpha_dbl + mu_dbl;
                  const double y_dbl = alpha_dbl / sum_dbl;
                  const double beta_dbl = n_vec[i] + 1.0;
                  const double betafunc_dbl = stan::math::beta(alpha_dbl, beta_dbl);
                  const double Pn = stan::math::inc_beta(alpha_dbl, beta_dbl, y_dbl);
                  const double inv_Pn = stan::math::inv(Pn);
                  cdf_log += std::log(Pn);
                  //// (the partial of y, then the reverse of Stan's phi / (phi + mu))
                  const double d_y
                      = std::pow(1 - y_dbl, beta_dbl - 1) * std::pow(y_dbl, alpha_dbl - 1) * inv_Pn / betafunc_dbl;
                  const double d_sum = -(d_y * alpha_dbl / (sum_dbl * sum_dbl));
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, d_sum);
                  }
                  if constexpr (phi_has_vars) {
                        double g1 = 0;
                        double g2 = 0;
                        stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, beta_dbl, y_dbl,
                                                      static_cast<double>(stan::math::digamma(alpha_dbl)),
                                                      static_cast<double>(stan::math::digamma(beta_dbl)),
                                                      static_cast<double>(stan::math::digamma(alpha_dbl + beta_dbl)),
                                                      betafunc_dbl);
                        phi_o.take_the_partial(i, g1 * inv_Pn + d_y / sum_dbl + d_sum);
                  }
            }
      }
#endif
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
