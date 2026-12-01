#pragma once
//// neg_binomial_2_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_lccdf.hpp, which makes beta = phi / mu, one var a
//// row, and calls neg_binomial_lccdf(n, phi, beta): here each row's beta is a number in the chunk, neg_binomial_lccdf's
//// own maths runs on it term for term and in its order (0 when a count is negative; minus infinity at a count equal to
//// the largest int; Pi = 1 - inc_beta(phi, n + 1, p), p = beta / (beta + 1); the partial of the shape minus g1 / Pi,
//// of beta minus d (1 - p)^n p^(phi - 1) / (B(n + 1, phi) Pi)), and the partial of beta goes to phi and mu as the
//// reverse of Stan's division phi / mu sends it (phi takes it over mu, mu minus it times phi over mu squared). Written
//// into the store of the evaluation made once instead of the vars and VectorBuilders Stan makes. The counts n are read
//// in place as data. The first pass, chunk by chunk, fills the rows and makes Stan's checks and the test for a
//// negative count; the second runs the value and each row's partials chunk by chunk (the calculator's chunk length);
//// the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size)
//// is made.
//// A1 (#2's ruling 21:44, #3's scan 21:4x; the text above is of before it): stock's neg_binomial_2_lccdf has no partials
//// of its own, its gradient is Stan's autodiff through its calls (beta_vec[i] = phi / mu, then neg_binomial_lccdf(n,
//// phi, beta_vec)). So each row now runs stock's own neg_binomial_2_lccdf on that row's own vars, in one
//// nested_rev_autodiff through chunked_var::stans_own_body, as the engine runs Stan's own body
//// (operations_piece_09.hpp:2040-2052; agent 022's wiener_lpdf); grad, then each var's adjoint is that row's partial,
//// into the store of the evaluation made once. Stock's whole-call cases stay as stock has them (its checks over every
//// row first; 0 when a count is negative; minus infinity at the first count equal to the largest int, the rows before
//// it kept). A row's call makes containers of one element only. The hand partials are kept below, never compiled.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/prob/neg_binomial_2_lccdf.hpp>
#include <type_traits>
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
#include <string>

namespace nico {
namespace chunked_functions {

template <typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lccdf_by_chunks(const T_n& n,
                                                                            const T_location& mu,
                                                                            const T_precision& phi) {

      static constexpr const char* function = "neg_binomial_2_lccdf";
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
      //// (the first pass: the rows filled, Stan's checks (mu and phi positive finite, then neg_binomial_lccdf's beta =
      ////  phi / mu positive finite) and the test for a negative count over the rows of n)
      bool every_row_checks = true;
      long first_row_whose_beta_fails = -1;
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
                  const double beta_i = phi_i / mu_i;
                  if (first_row_whose_beta_fails < 0 && !(std::isfinite(beta_i) && beta_i > 0)) {
                        first_row_whose_beta_fails = i;
                  }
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
      if (first_row_whose_beta_fails >= 0) {
            //// (neg_binomial_lccdf's check of its beta, the vector of Stan's divisions: its row named as Stan names it)
            const long i = first_row_whose_beta_fails;
            const std::string name = stan::math::max_size(mu, phi) > 1
                                         ? "Inverse scale parameter[" + std::to_string(i + 1) + "]"
                                         : std::string("Inverse scale parameter");
            stan::math::check_positive_finite("neg_binomial_lccdf", name.c_str(), phi_o.value(i) / mu_o.value(i));
      }
      if (a_count_is_negative) {
            //// (neg_binomial_lccdf's return of 0, every partial zero; no row is read in the reverse)
            return stan::math::var(new node_of_a_function_run_by_chunks<2>(0.0, o, 0, rows_of_a_chunk));
      }
      //// (the second pass, chunk by chunk: stock's own neg_binomial_2_lccdf on each row's own vars; at the first count
      ////  equal to the largest int, minus infinity as stock's neg_binomial_lccdf returns it, the rows after it zero)
      double P = 0.0;
      //// (the chunk's vars of each operand with vars: one piece of the store, taken once, reused for every chunk, as
      ////  categorical_logit_lpmf.hpp:134-135)
      stan::math::var* const mu_vars_of_a_chunk
          = mu_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                        : nullptr;
      stan::math::var* const phi_vars_of_a_chunk
          = phi_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                         : nullptr;
      //// (each row's beta = phi / mu, made by Stan's own division on the row's vars, stock neg_binomial_2_lccdf.hpp :46-51)
      stan::math::var* const beta_vars_of_a_chunk
          = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
      //// (cut EX4g: a scalar phi's digamma once, as stock's digammaAlpha_vec, sized to alpha = phi,
      ////  prim/prob/neg_binomial_lccdf.hpp :70-81 through neg_binomial_2_lccdf.hpp :45)
      double digamma_phi_of_a_scalar = 0.0;
      if constexpr (phi_has_vars) {
            if (!phi_o.is_a_column) digamma_phi_of_a_scalar = stan::math::digamma(phi_o.value(0));
      }
      //// (cut NB2C1: a one-number n's digamma(n + 1) once, as stock's digammaN_vec sized to n; digamma(n + phi + 1)
      ////  once when phi is one number too, as its digammaSum_vec sized to max_size(n, alpha); prim/prob/
      ////  neg_binomial_lccdf.hpp :56-77)
      constexpr bool n_is_one_number = !stan::is_vector<std::decay_t<T_n>>::value;
      double digamma_n_of_a_scalar = 0.0;
      double digamma_sum_of_scalars = 0.0;
      if constexpr (phi_has_vars && n_is_one_number) {
            const double n_dbl = n_vec[0];
            digamma_n_of_a_scalar = stan::math::digamma(n_dbl + 1);
            if (!phi_o.is_a_column) digamma_sum_of_scalars = stan::math::digamma(n_dbl + phi_o.value(0) + 1);
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            //// (the chunk's first count equal to the largest int, if any: the elements before it run, then minus infinity
            ////  as stock's neg_binomial_lccdf returns it, the rows from it zero)
            long e_run = e;
            for (long i = s; i < e; i++) {
                  if (n_vec[i] == std::numeric_limits<int>::max()) {
                        e_run = i;
                        break;
                  }
            }
            if (e_run > s) {
                  //// (ONE nested tape a chunk: each row's beta = phi / mu by Stan's own division on the row's vars, the only
                  ////  autodiff; then stock's own neg_binomial_lccdf lines (prim/prob/neg_binomial_lccdf.hpp :97-129) on the
                  ////  row's numbers, in its order, adding its two partials into the adjoints of alpha (phi) and beta, as
                  ////  stock's partials<0> and partials<1>; then ONE grad() of the chunk's tape, with no adjoint set to 1, so
                  ////  Stan's division sends beta's adjoint into phi and mu as stock's autodiff does)
                  //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  ::nico::auto_chunking::inside_stans_own_body scope_of_stans_own_body;
                  for (long i = s; i < e_run; i++) {
                        std::conditional_t<mu_has_vars, stan::math::var, double> mu_v = mu_o.value(i);
                        std::conditional_t<phi_has_vars, stan::math::var, double> phi_v = phi_o.value(i);
                        if constexpr (mu_has_vars) new (&mu_vars_of_a_chunk[i - s]) stan::math::var(mu_v);
                        if constexpr (phi_has_vars) new (&phi_vars_of_a_chunk[i - s]) stan::math::var(phi_v);
                        new (&beta_vars_of_a_chunk[i - s]) stan::math::var(phi_v / mu_v);
                        const double n_dbl = n_vec[i];
                        const double alpha_dbl = phi_o.value(i);
                        const double beta_dbl = beta_vars_of_a_chunk[i - s].val();
                        const double inv_beta_p1 = stan::math::inv(beta_dbl + 1);
                        const double p_dbl = beta_dbl * inv_beta_p1;
                        const double d_dbl = stan::math::square(inv_beta_p1);
                        const double Pi = 1.0 - stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
                        const double beta_func = stan::math::beta(n_dbl + 1, alpha_dbl);
                        P += std::log(Pi);
                        if constexpr (phi_has_vars) {
                              double g1 = 0;
                              double g2 = 0;
                              stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, n_dbl + 1, p_dbl,
                                                            // static_cast<double>(stan::math::digamma(alpha_dbl)),
                                                            phi_o.is_a_column
                                                                ? static_cast<double>(stan::math::digamma(alpha_dbl))
                                                                : digamma_phi_of_a_scalar,
                                                            n_is_one_number
                                                                ? digamma_n_of_a_scalar
                                                                : static_cast<double>(stan::math::digamma(n_dbl + 1)),
                                                            n_is_one_number && !phi_o.is_a_column
                                                                ? digamma_sum_of_scalars
                                                                : static_cast<double>(stan::math::digamma(n_dbl + alpha_dbl + 1)),
                                                            beta_func);
                              phi_vars_of_a_chunk[i - s].adj() -= g1 / Pi;
                        }
                        beta_vars_of_a_chunk[i - s].adj() -= d_dbl * std::pow(1 - p_dbl, n_dbl) * std::pow(p_dbl, alpha_dbl - 1)
                                                             / (beta_func * Pi);
                  }
                  stan::math::grad();
                  if constexpr (mu_has_vars) {
                        for (long i = s; i < e_run; i++) mu_o.take_the_partial(i, mu_vars_of_a_chunk[i - s].adj());
                  }
                  if constexpr (phi_has_vars) {
                        for (long i = s; i < e_run; i++) phi_o.take_the_partial(i, phi_vars_of_a_chunk[i - s].adj());
                  }
            }
            if (e_run < e) {
                  for (int k = 0; k < 2; k++) {
                        if (!o[k].has_vars || !o[k].is_a_column) continue;
                        for (long j = e_run; j < R; j++) o[k].partials[j] = 0.0;
                  }
                  return stan::math::var(new node_of_a_function_run_by_chunks<2>(stan::math::negative_infinity(), o, R,
                                                                                 rows_of_a_chunk));
            }
      }
#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
      //// (the hand partials of before #2's A1 ruling of 21:44, kept, never compiled)
      double P = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  if (n_vec[i] == std::numeric_limits<int>::max()) {
                        //// (minus infinity, with the partials of the rows before this one as they stand)
                        for (int k = 0; k < 2; k++) {
                              if (!o[k].has_vars || !o[k].is_a_column) continue;
                              for (long j = i; j < R; j++) o[k].partials[j] = 0.0;
                        }
                        return stan::math::var(new node_of_a_function_run_by_chunks<2>(
                            stan::math::negative_infinity(), o, R, rows_of_a_chunk));
                  }
                  const double n_dbl = n_vec[i];
                  const double mu_dbl = mu_o.value(i);
                  const double alpha_dbl = phi_o.value(i);
                  const double beta_dbl = alpha_dbl / mu_dbl;
                  const double inv_beta_p1 = stan::math::inv(beta_dbl + 1);
                  const double p_dbl = beta_dbl * inv_beta_p1;
                  const double d_dbl = stan::math::square(inv_beta_p1);
                  const double Pi = 1.0 - stan::math::inc_beta(alpha_dbl, n_dbl + 1.0, p_dbl);
                  const double beta_func = stan::math::beta(n_dbl + 1, alpha_dbl);
                  P += std::log(Pi);
                  //// (the partial of beta, then the reverse of Stan's division phi / mu)
                  const double d_beta = -(d_dbl * std::pow(1 - p_dbl, n_dbl) * std::pow(p_dbl, alpha_dbl - 1)
                                          / (beta_func * Pi));
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, -(d_beta * alpha_dbl / (mu_dbl * mu_dbl)));
                  }
                  if constexpr (phi_has_vars) {
                        double g1 = 0;
                        double g2 = 0;
                        stan::math::grad_reg_inc_beta(g1, g2, alpha_dbl, n_dbl + 1, p_dbl,
                                                      static_cast<double>(stan::math::digamma(alpha_dbl)),
                                                      static_cast<double>(stan::math::digamma(n_dbl + 1)),
                                                      static_cast<double>(stan::math::digamma(n_dbl + alpha_dbl + 1)),
                                                      beta_func);
                        phi_o.take_the_partial(i, -(g1 / Pi) + d_beta / mu_dbl);
                  }
            }
      }
#endif
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
