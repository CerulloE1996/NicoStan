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

template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lcdf_by_chunks(const T_n& n,
                                                                           const T_location& mu,
                                                                           const T_precision& phi) {

      static constexpr const char* function = "neg_binomial_2_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", n, "Location parameter", mu,
                                         "Precision Parameter", phi);
      const long R = static_cast<long>(stan::math::max_size(n, mu, phi));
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
      //// (the chunk's vars of mu and phi, on the nested tape of the chunk: each in one chunk-sized piece of the store of
      ////  the evaluation, taken once before the chunk loop and reused for every chunk, as categorical_logit_lpmf.hpp:134-135
      ////  takes its inputs)
      stan::math::var* const mu_vars_of_a_chunk = mu_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk)) : nullptr;
      stan::math::var* const phi_vars_of_a_chunk = phi_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk)) : nullptr;
      //// (each row's phi_mu = phi / (phi + mu), made by Stan's own + and / on the row's vars, stock
      ////  neg_binomial_2_lcdf.hpp :50-55)
      stan::math::var* const y_vars_of_a_chunk = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
      //// (cut NB2L1: stock's beta_lcdf makes digamma_alpha(size(alpha)), digamma_beta(size(beta)) and
      ////  digamma_sum(max_size(alpha, beta)), with alpha = phi and beta = n + 1: so with phi one number its digamma is made
      ////  once, with n one number digamma(n + 1) once, and with both one number digamma(phi + n + 1) once, before its row
      ////  loop; a vector operand's are made a row each, as below)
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
