#pragma once
//// von_mises_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/von_mises_lcdf.hpp (its stock body, one element at a time, in its order),
//// written into the store of the evaluation made once. A sum over the rows: the forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Each row's
//// von_mises_cdf_centered and its derivatives come from Stan's own series / normal approximation, the tree's
//// stan::math::internal::von_mises_cdf_centered_deriv (stan/math/prim/prob/von_mises_cdf.hpp, reused, not a copy).
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/von_mises_lcdf_declared.hpp>
#include <stan/math/prim/prob/von_mises_cdf.hpp>
#include <stan/math/prim/prob/von_mises_lcdf.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <cmath>
#include <type_traits>
//// (A1, #2's ruling 21:44: the text above is of before it; each row now runs stock's own von_mises_lcdf on its own
////  vars in a nested autodiff, see pass 2 below; von_mises_cdf_centered_deriv is no longer used)

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_mu, typename T_k>
stan::return_type_t<T_x, T_mu, T_k> von_mises_lcdf_by_chunks(const T_x& x,
                                                             const T_mu& mu,
                                                             const T_k& k) {

      using stan::math::TWO_PI;
      static constexpr const char* function = "von_mises_lcdf";
      const double pi = stan::math::pi();
      stan::math::check_consistent_sizes(function, "Random variable", x, "Location parameter", mu, "Scale parameter", k);
      const long R = static_cast<long>(stan::math::max_size(x, mu, k));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_x>() + bytes_of_a_row_of<T_mu>() + bytes_of_a_row_of<T_k>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: x, mu, k, as stock's make_partials_propagator(x_ref, mu_ref, k_ref) orders them)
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
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(k_o, k, s, m);
            for (long n = s; n < s + m; n++) {
                  const double x_n = x_o.value(n);
                  const double mu_n = mu_o.value(n);
                  const double k_n = k_o.value(n);
                  all_rows_check = all_rows_check && (x_n >= -pi && x_n <= pi) && std::isfinite(mu_n) && (k_n > 0.0);
            }
      }
      if (!all_rows_check) {
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(k));
      }
      //// (pass 2, chunk by chunk, A1 (#2's ruling 21:44): stock's own von_mises_lcdf on each row's own vars, in one
      ////  nested_rev_autodiff through chunked_var::stans_own_body (operations_piece_09.hpp:2040-2052; agent 022's
      ////  wiener_lpdf); its gradient is Stan's own autodiff through von_mises_cdf_centered, floor, log, as in stock;
      ////  each var's adjoint is the row's partial, into the store of the evaluation made once; the rows' values summed
      ////  in stock's order)
      double value = 0.0;
      //// (the chunk's vars of each operand with vars, on the nested tape of the chunk: each in one chunk-sized piece of the
      ////  store of the evaluation, taken once before the chunk loop and reused for every chunk, as
      ////  categorical_logit_lpmf.hpp:134-135 takes its inputs)
      stan::math::var* const x_vars_of_a_chunk = x_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk)) : nullptr;
      stan::math::var* const mu_vars_of_a_chunk = mu_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk)) : nullptr;
      stan::math::var* const k_vars_of_a_chunk = k_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk)) : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            //// (ONE nested scope a chunk, not one an element: each element's vars kept in the chunk's vars above, its value
            ////  added in order, the chunk's values summed and ONE grad() a chunk; each element's vars feed only its own
            ////  call, so each adjoint is its own partial)
            //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            stan::math::var lp_of_the_chunk = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var sum_of_the_chunk = 0.0;
                  for (long n = s; n < e; n++) {
                        std::conditional_t<x_has_vars, stan::math::var, double> x_v = x_o.value(n);
                        std::conditional_t<mu_has_vars, stan::math::var, double> mu_v = mu_o.value(n);
                        std::conditional_t<k_has_vars, stan::math::var, double> k_v = k_o.value(n);
                        if constexpr (x_has_vars) new (&x_vars_of_a_chunk[n - s]) stan::math::var(x_v);
                        if constexpr (mu_has_vars) new (&mu_vars_of_a_chunk[n - s]) stan::math::var(mu_v);
                        if constexpr (k_has_vars) new (&k_vars_of_a_chunk[n - s]) stan::math::var(k_v);
                        const stan::math::var lp_n = stan::math::von_mises_lcdf(x_v, mu_v, k_v);
                        value += lp_n.val();
                        sum_of_the_chunk += lp_n;
                  }
                  return sum_of_the_chunk;
            });
            lp_of_the_chunk.grad();
            if constexpr (x_has_vars) {
                  for (long n = s; n < e; n++) x_o.take_the_partial(n, x_vars_of_a_chunk[n - s].adj());
            }
            if constexpr (mu_has_vars) {
                  for (long n = s; n < e; n++) mu_o.take_the_partial(n, mu_vars_of_a_chunk[n - s].adj());
            }
            if constexpr (k_has_vars) {
                  for (long n = s; n < e; n++) k_o.take_the_partial(n, k_vars_of_a_chunk[n - s].adj());
            }
      }
#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
      //// (the hand partials of before #2's A1 ruling of 21:44, kept, never compiled)
      double value = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(x_o, x, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(k_o, k, s, m);
            for (long n = s; n < s + m; n++) {
                  const double x_n = x_o.value(n);
                  const double mu_n = mu_o.value(n);
                  const double k_n = k_o.value(n);
                  //// (Stan's checks: x in [-pi, pi], mu finite, k positive)
                  if (!(x_n >= -pi && x_n <= pi) || !std::isfinite(mu_n) || !(k_n > 0.0)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (a row whose cdf is a constant in stock (x == -pi, x == pi, or cdf_n < 0 set to 0.0): partials 0)
                  double d_x = 0.0;
                  double d_mu = 0.0;
                  double d_k = 0.0;
                  if (x_n == -pi) {
                        value += stan::math::NEGATIVE_INFTY;
                  } else if (x_n == pi) {
                        value += 0.0;
                  } else {
                        //// (shift x so that mean is 0; x2 moved to (-pi, pi))
                        double x2 = x_n - mu_n;
                        x2 += pi;
                        const double x_floor = std::floor(x2 / TWO_PI);
                        const double x_modded = x2 - x_floor * TWO_PI;
                        x2 = x_modded - pi;
                        //// (mu moved to (-pi, pi))
                        double mu2 = mu_n + pi;
                        const double mu_floor = std::floor(mu2 / TWO_PI);
                        const double mu_modded = mu2 - mu_floor * TWO_PI;
                        mu2 = mu_modded - pi;
                        //// (find cut)
                        double cut = 0.0;
                        double bound_val = 0.0;
                        if (mu2 < 0) {
                              cut = mu2 + pi;
                              bound_val = -pi - mu2;
                        }
                        if (mu2 >= 0) {
                              cut = mu2 - pi;
                              bound_val = pi - mu2;
                        }
                        double f_bound_val = 0.0;
                        double dfb_dx = 0.0;
                        double dfb_dk = 0.0;
                        stan::math::internal::von_mises_cdf_centered_deriv(bound_val, k_n, f_bound_val, dfb_dx, dfb_dk);
                        double fx = 0.0;
                        double dfx_dx = 0.0;
                        double dfx_dk = 0.0;
                        stan::math::internal::von_mises_cdf_centered_deriv(x2, k_n, fx, dfx_dx, dfx_dk);
                        double cdf_n;
                        if (x_n <= cut) {
                              cdf_n = fx - f_bound_val;
                        } else {
                              cdf_n = fx + 1 - f_bound_val;
                        }
                        if (cdf_n < 0.0) {
                              cdf_n = 0.0;
                              value += std::log(cdf_n);
                        } else {
                              value += std::log(cdf_n);
                              //// (d log(cdf_n): dx2/dx = 1, dx2/dmu = -1, dbound_val/dmu = -1)
                              const double inv_cdf = 1.0 / cdf_n;
                              d_x = dfx_dx * inv_cdf;
                              d_mu = (-dfx_dx + dfb_dx) * inv_cdf;
                              d_k = (dfx_dk - dfb_dk) * inv_cdf;
                        }
                  }
                  if constexpr (x_has_vars) x_o.take_the_partial(n, d_x);
                  if constexpr (mu_has_vars) mu_o.take_the_partial(n, d_mu);
                  if constexpr (k_has_vars) k_o.take_the_partial(n, d_k);
            }
      }
      if (!every_row_checks) {
            //// (a row out of its domain: Stan's own checks on the whole operands throw Stan's message, in stock's order)
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(k));
      }
#endif
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
