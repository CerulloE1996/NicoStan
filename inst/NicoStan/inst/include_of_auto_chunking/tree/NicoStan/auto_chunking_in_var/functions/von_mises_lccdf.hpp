#pragma once
//// von_mises_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/von_mises_lccdf.hpp, row by row and in its order (x == -pi adds 0, x == pi
//// adds minus infinity; else Stan's cdf_n of von_mises_cdf, made 0 when below 0, and res += log1m(cdf_n)). Each row's
//// cdf_n and its partials come from the one row of von_mises_cdf (functions/von_mises_cdf.hpp,
//// one_row_of_von_mises_cdf, Stan's internal::von_mises_cdf_centered_deriv): one file of each thing. A sum over the
//// rows, so one pass, chunk by chunk: the rows filled, Stan's checks, the value and each row's partial, the partial of
//// cdf_n times log1m's -1 / (1 - cdf_n) (a row Stan made a constant has none). Written into the store of the
//// evaluation made once; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made. Copied from functions/bernoulli_lccdf.hpp (the sum of a log over the rows).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <NicoStan/auto_chunking_in_var/functions/von_mises_cdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/von_mises_lccdf_declared.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/prob/von_mises_lccdf.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <cmath>
#include <type_traits>
//// (A1, #2's ruling 21:44: the text above is of before it; each row now runs stock's own von_mises_lccdf on its own
////  vars in a nested autodiff, see pass 2 below; one_row_of_von_mises_cdf is no longer used)

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_mu, typename T_k>
stan::return_type_t<T_x, T_mu, T_k> von_mises_lccdf_by_chunks(const T_x& x,
                                                             const T_mu& mu,
                                                             const T_k& k) {

      static constexpr const char* function = "von_mises_lccdf";
      const double pi = stan::math::pi();
      stan::math::check_consistent_sizes(function, "Random variable", x, "Location parameter", mu, "Scale parameter",
                                         k);
      const long R = static_cast<long>(stan::math::max_size(x, mu, k));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_x>() + bytes_of_a_row_of<T_mu>() + bytes_of_a_row_of<T_k>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: x, mu, k)
      operand_run_by_chunks o[3] = {operand_of(x, R), operand_of(mu, R), operand_of(k, R)};
      operand_run_by_chunks& x_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& k_o = o[2];
      constexpr bool x_has_vars = !stan::is_constant_all<T_x>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_mu>::value;
      constexpr bool k_has_vars = !stan::is_constant_all<T_k>::value;
      //// (pass 1, chunk by chunk: the rows filled and Stan's checks (x in [-pi, pi], mu finite, k positive) over every
      ////  row before any row is run, as stock checks the whole operands first; a row out of its domain: Stan's own
      ////  checks on the whole operands throw Stan's message, in stock's order)
      bool all_rows_check = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, c);
            fill_the_rows_of(mu_o, mu, s, c);
            fill_the_rows_of(k_o, k, s, c);
            for (long i = s; i < s + c; i++) {
                  const double x_n = x_o.value(i);
                  const double mu_n = mu_o.value(i);
                  const double k_n = k_o.value(i);
                  all_rows_check = all_rows_check && x_n >= -pi && x_n <= pi && std::isfinite(mu_n) && k_n > 0;
            }
      }
      if (!all_rows_check) {
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stans_check_on_the_rows(function, "Location parameter", mu_o, R, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter", k_o, R, stans_check_of_a_row::positive);
      }
      //// (pass 2, chunk by chunk, A1 (#2's ruling 21:44): stock's own von_mises_lccdf on each row's own vars, in one
      ////  nested_rev_autodiff through chunked_var::stans_own_body (operations_piece_09.hpp:2040-2052; agent 022's
      ////  wiener_lpdf); its gradient is Stan's own autodiff through von_mises_cdf_centered, floor, log1m, as in stock;
      ////  each var's adjoint is the row's partial, into the store of the evaluation made once; the rows' values summed
      ////  in stock's order)
      double res = 0.0;
      //// (the chunk's vars of each operand with vars: one piece of the store, taken once, reused for every chunk, as
      ////  categorical_logit_lpmf.hpp:134-135)
      stan::math::var* const x_vars_of_a_chunk
          = x_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                       : nullptr;
      stan::math::var* const mu_vars_of_a_chunk
          = mu_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                        : nullptr;
      stan::math::var* const k_vars_of_a_chunk
          = k_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                       : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            //// (ONE nested scope a chunk, not one an element: each element's vars kept in the chunk's piece of the store,
            ////  its value added in order, the chunk's values summed and ONE grad() a chunk; each element's vars feed only
            ////  its own call, so each adjoint is its own partial)
            //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            stan::math::var lp_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var sum_of_the_chunk = 0.0;
                  for (long i = s; i < e; i++) {
                        std::conditional_t<x_has_vars, stan::math::var, double> x_v = x_o.value(i);
                        std::conditional_t<mu_has_vars, stan::math::var, double> mu_v = mu_o.value(i);
                        std::conditional_t<k_has_vars, stan::math::var, double> k_v = k_o.value(i);
                        if constexpr (x_has_vars) new (&x_vars_of_a_chunk[i - s]) stan::math::var(x_v);
                        if constexpr (mu_has_vars) new (&mu_vars_of_a_chunk[i - s]) stan::math::var(mu_v);
                        if constexpr (k_has_vars) new (&k_vars_of_a_chunk[i - s]) stan::math::var(k_v);
                        const stan::math::var lp_i = stan::math::von_mises_lccdf(x_v, mu_v, k_v);
                        res += lp_i.val();
                        sum_of_the_chunk += lp_i;
                  }
                  return sum_of_the_chunk;
            });
            lp_of_the_chunk.grad();
            if constexpr (x_has_vars) {
                  for (long i = s; i < e; i++) x_o.take_the_partial(i, x_vars_of_a_chunk[i - s].adj());
            }
            if constexpr (mu_has_vars) {
                  for (long i = s; i < e; i++) mu_o.take_the_partial(i, mu_vars_of_a_chunk[i - s].adj());
            }
            if constexpr (k_has_vars) {
                  for (long i = s; i < e; i++) k_o.take_the_partial(i, k_vars_of_a_chunk[i - s].adj());
            }
      }
#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
      //// (the hand partials of before #2's A1 ruling of 21:44, kept, never compiled)
      bool every_row_checks = true;
      double res = 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, c);
            fill_the_rows_of(mu_o, mu, s, c);
            fill_the_rows_of(k_o, k, s, c);
            for (long i = s; i < s + c; i++) {
                  const double x_n = x_o.value(i);
                  const double mu_n = mu_o.value(i);
                  const double k_n = k_o.value(i);
                  const bool row_checks = x_n >= -pi && x_n <= pi && std::isfinite(mu_n) && k_n > 0;
                  every_row_checks = every_row_checks && row_checks;
                  double cdf_n = 0.0;
                  double d_x = 0.0;
                  double d_mu = 0.0;
                  double d_k = 0.0;
                  bool is_a_constant = true;
                  double d_of_log1m = 0.0;
                  if (row_checks) {
                        if (x_n == -pi) {
                              res += 0.0;
                        } else if (x_n == pi) {
                              res += stan::math::NEGATIVE_INFTY;
                        } else {
                              one_row_of_von_mises_cdf(x_n, mu_n, k_n, cdf_n, d_x, d_mu, d_k, is_a_constant);
                              res += stan::math::log1m(cdf_n);
                              if (!is_a_constant) d_of_log1m = -1.0 / (1.0 - cdf_n);
                        }
                  }
                  if constexpr (x_has_vars) x_o.take_the_partial(i, d_x * d_of_log1m);
                  if constexpr (mu_has_vars) mu_o.take_the_partial(i, d_mu * d_of_log1m);
                  if constexpr (k_has_vars) k_o.take_the_partial(i, d_k * d_of_log1m);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stans_check_on_the_rows(function, "Location parameter", mu_o, R, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter", k_o, R, stans_check_of_a_row::positive);
      }
#endif
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(res, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
