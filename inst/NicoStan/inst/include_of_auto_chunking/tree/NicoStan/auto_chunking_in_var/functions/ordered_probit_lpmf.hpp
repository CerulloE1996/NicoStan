#pragma once
//// ordered_probit_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/ordered_probit_lpmf.hpp, term for term (per row, category 1:
//// std_normal_lcdf(c_0 - lambda); category K: std_normal_lcdf(lambda - c_(K-2)); else log_diff_exp of
//// std_normal_lcdf(c_(y-1) - lambda) and std_normal_lcdf(c_(y-2) - lambda)), on numbers, with the partials the reverse of
//// those calls gives: std_normal_lcdf's derivative exp(std_normal_lpdf(x) - std_normal_lcdf(x)), log_diff_exp's
//// -1 / expm1(b - a) and -1 / expm1(a - b), each sent to lambda and to its cutpoint by the sign of its argument. Written
//// into the store of the evaluation made once instead of the vars Stan makes for every row. Its rows are the N
//// locations; the cutpoints are one vector of K - 1 or an array of N of them, held as in ordered_logistic_lpmf (an
//// operand of C_l (K - 1) rows). The categories y are read in place as data. The forward runs the value and each row's
//// partials chunk by chunk (the calculator's chunk length); the reverse adds the adjoint times the partials chunk by
//// chunk. Stan's own std_normal_lcdf, std_normal_lpdf, log_diff_exp and expm1 on numbers, no other maths. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/ordered_logistic_lpmf.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/expm1.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <stan/math/prim/fun/size_mvt.hpp>
#include <stan/math/prim/fun/vector_seq_view.hpp>
#include <stan/math/prim/prob/ordered_probit_lpmf.hpp>
#include <stan/math/prim/prob/std_normal_lcdf.hpp>
#include <stan/math/prim/prob/std_normal_lpdf.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (std_normal_lcdf at x and its derivative, both by Stan's own maths of stan/math/prim/prob/std_normal_lcdf.hpp: the
////  value and the piecewise derivative Stan's reverse gives, as the header's internal function writes them)
//// (both helpers below, derivatives written by hand, are commented out since the rows run Stan's own autodiff,
////  #2's A1 ruling and Enzo 22:0x; kept)
// inline double std_normal_lcdf_and_its_derivative(const double x,
//                                                  double& derivative) {
//
//       double lcdf = 0.0;
//       stan::math::internal::ordered_probit_std_normal_lcdf_vg<true>(x, lcdf, derivative);
//       return lcdf;
//
// }
// #ifdef NICOSTAN_THE_FIRST_DERIVATIVE_OF_STD_NORMAL_LCDF_OF_BEFORE
// //// (the first derivative written here, exp(std_normal_lpdf(x) - std_normal_lcdf(x)): exact, so it differs from
// ////  Stan's piecewise derivative by about 6e-4 relative in the gradient at n = 10000; never defined, never compiled)
// inline double derivative_of_std_normal_lcdf(const double x,
//                                             const double lcdf_of_x) {
//
//       return std::exp(stan::math::std_normal_lpdf(x) - lcdf_of_x);
//
// }
// #endif

template <bool propto, typename T_y, typename T_loc, typename T_cut>
stan::return_type_t<T_loc, T_cut> ordered_probit_lpmf_by_chunks(const T_y& y,
                                                                const T_loc& lambda,
                                                                const T_cut& c) {

      static constexpr const char* function = "ordered_probit";
      stan::math::check_nonzero_size(function, "Cut-points", c);
      const long N = static_cast<long>(stan::math::size(lambda));
      const long C_l = static_cast<long>(stan::math::size_mvt(c));
      stan::vector_seq_view<T_cut> c_vec(c);
      const long K = static_cast<long>(c_vec[0].size()) + 1;
      stan::math::check_consistent_sizes(function, "Integers", y, "Locations", lambda);
      if (C_l > 1) {
            stan::math::check_size_match(function, "Length of location variables ", N, "Number of cutpoint vectors ",
                                         C_l);
      }
      stan::math::check_bounded(function, "Random variable", y, 1, K);
      stan::scalar_seq_view<T_y> y_vec(y);
      stan::math::check_nonzero_size(function, "First cutpoint set", c_vec[0]);
      for (long j = 0; j < C_l; j++) {
            stan::math::check_size_match(function, "One cutpoint set", K - 1, "First cutpoint set", c_vec[j].size());
      }
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool cut_has_vars = !stan::is_constant_all<T_cut>::value;
      //// (operand 1: the cutpoints, C_l (K - 1) rows)
      operand_run_by_chunks cut_o = operand_of_the_cutpoints(c, C_l, K);
      auto cut_of = [&](const long j, const long k) -> double {
            if constexpr (cut_has_vars) {
                  return cut_o.value(j * (K - 1) + k);
            } else {
                  return static_cast<double>(c_vec[j].coeff(k));
            }
      };
      //// (Stan's checks of each cutpoint set: ordered, the last and the first finite; its own check throws its message)
      for (long j = 0; j < C_l; j++) {
            bool this_set_checks = true;
            for (long k = 1; k < K - 1; k++) this_set_checks = this_set_checks && cut_of(j, k) > cut_of(j, k - 1);
            if (K > 2) this_set_checks = this_set_checks && std::isfinite(cut_of(j, K - 2));
            this_set_checks = this_set_checks && std::isfinite(cut_of(j, 0));
            if (!this_set_checks) {
                  stan::math::check_ordered(function, "Cut-points", stan::math::value_of(c_vec[j]));
                  if (K > 2) stan::math::check_finite(function, "Final cut point", cut_of(j, K - 2));
                  stan::math::check_finite(function, "First cut point", cut_of(j, 0));
            }
      }
      const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(N);
      //// (operand 0: lambda, N rows; the first pass fills its rows and makes Stan's check of them, finite)
      operand_run_by_chunks lambda_o = operand_of(lambda, N);
      bool every_row_checks = true;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long n = std::min(N - s, rows_of_a_chunk);
            fill_the_rows_of(lambda_o, lambda, s, n);
            for (long i = s; i < s + n; i++) every_row_checks = every_row_checks && std::isfinite(lambda_o.value(i));
      }
      if (!every_row_checks) {
            stans_check_on_the_rows(function, "Location parameter", lambda_o, N, stans_check_of_a_row::finite);
      }
      //// (the second pass: Stan's rows; each partial of lambda and of the cutpoints by the sign of its argument)
      double logp_n = 0.0;
      //// (the chunk's vars of each operand with vars: one piece of the store, taken once, reused for every chunk, as
      ////  categorical_logit_lpmf.hpp:134-135)
      stan::math::var* const lambda_vars_of_a_chunk
          = lambda_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                            : nullptr;
      stan::math::var* const c_a_vars_of_a_chunk
          = cut_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                         : nullptr;
      stan::math::var* const c_b_vars_of_a_chunk
          = cut_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk))
                         : nullptr;
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            //// (ONE nested scope a chunk, not one an element: each element's lambda and cutpoints kept in the chunk's pieces
            ////  of the store, its value added in order, the chunk's values summed and ONE grad() a chunk, below the element
            ////  loop; each element's vars feed only its own call, so each adjoint is its own partial)
            //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            stan::math::var sum_of_the_chunk = 0.0;
            for (long i = s; i < e; i++) {
                  const long y_i = y_vec[i];
                  const long j = C_l > 1 ? i : 0;
                  const double lambda_i = lambda_o.value(i);
                  //// (Stan's own row, by Stan's own autodiff (#2's A1 ruling, 21:4x: stock's file has no partials of its
                  ////  own): stock's calls of the row, std_normal_lcdf and log_diff_exp, on the row's lambda and its one or
                  ////  two cutpoints as the row's own vars, in one nested autodiff as the engine runs Stan's own body
                  ////  (operations_piece_09.hpp:2040-2052); each partial is the adjoint of its own var)
                  {
                        using stan::math::log_diff_exp;
                        using stan::math::std_normal_lcdf;
                        //// (the element's own vars, on the chunk's one nested tape above, kept in the chunk's pieces)
                        std::conditional_t<lambda_has_vars, stan::math::var, double> lambda_v = lambda_i;
                        const long k_a = (y_i == 1) ? 0 : ((y_i == K) ? K - 2 : y_i - 1);
                        const long k_b = (y_i == 1 || y_i == K) ? k_a : y_i - 2;
                        std::conditional_t<cut_has_vars, stan::math::var, double> c_a = cut_of(j, k_a);
                        std::conditional_t<cut_has_vars, stan::math::var, double> c_b = cut_of(j, k_b);
                        if constexpr (lambda_has_vars) new (&lambda_vars_of_a_chunk[i - s]) stan::math::var(lambda_v);
                        if constexpr (cut_has_vars) {
                              new (&c_a_vars_of_a_chunk[i - s]) stan::math::var(c_a);
                              new (&c_b_vars_of_a_chunk[i - s]) stan::math::var(c_b);
                        }
                        stan::math::var logp_i = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              if (y_i == 1) {
                                    return std_normal_lcdf(c_a - lambda_v);
                              } else if (y_i == K) {
                                    return std_normal_lcdf(lambda_v - c_a);
                              } else {
                                    return log_diff_exp(std_normal_lcdf(c_a - lambda_v),
                                                        std_normal_lcdf(c_b - lambda_v));
                              }
                        });
                        logp_n += logp_i.val();
                        sum_of_the_chunk += logp_i;
                  }
                  /* (the derived partials this replaces, kept)
                  double d_lambda = 0.0;
                  if (y_i == 1) {
                        const double x = cut_of(j, 0) - lambda_i;
                        double g = 0.0;
                        const double a = std_normal_lcdf_and_its_derivative(x, g);
                        logp_n += a;
                        d_lambda = -g;
                        if constexpr (cut_has_vars) cut_o.partials[j * (K - 1)] += g;
                  } else if (y_i == K) {
                        const double x = lambda_i - cut_of(j, K - 2);
                        double g = 0.0;
                        const double a = std_normal_lcdf_and_its_derivative(x, g);
                        logp_n += a;
                        d_lambda = g;
                        if constexpr (cut_has_vars) cut_o.partials[j * (K - 1) + K - 2] -= g;
                  } else {
                        const double x_a = cut_of(j, y_i - 1) - lambda_i;
                        const double x_b = cut_of(j, y_i - 2) - lambda_i;
                        double g_of_a = 0.0;
                        double g_of_b = 0.0;
                        const double a = std_normal_lcdf_and_its_derivative(x_a, g_of_a);
                        const double b = std_normal_lcdf_and_its_derivative(x_b, g_of_b);
                        logp_n += stan::math::log_diff_exp(a, b);
                        //// (the reverse of log_diff_exp(a, b), then of each std_normal_lcdf)
                        const double d_a = -1.0 / stan::math::expm1(b - a);
                        const double d_b = -1.0 / stan::math::expm1(a - b);
                        const double g_a = d_a * g_of_a;
                        const double g_b = d_b * g_of_b;
                        d_lambda = -g_a - g_b;
                        if constexpr (cut_has_vars) {
                              cut_o.partials[j * (K - 1) + y_i - 1] += g_a;
                              cut_o.partials[j * (K - 1) + y_i - 2] += g_b;
                        }
                  }
                  if constexpr (lambda_has_vars) {
                        lambda_o.take_the_partial(i, d_lambda);
                  }
                  */
            }
            //// (ONE grad() a chunk; each element's adjoints into the operands' stores, in element order)
            sum_of_the_chunk.grad();
            for (long i = s; i < e; i++) {
                  const long y_i = y_vec[i];
                  const long j = C_l > 1 ? i : 0;
                  const long k_a = (y_i == 1) ? 0 : ((y_i == K) ? K - 2 : y_i - 1);
                  const long k_b = (y_i == 1 || y_i == K) ? k_a : y_i - 2;
                  if constexpr (lambda_has_vars) lambda_o.take_the_partial(i, lambda_vars_of_a_chunk[i - s].adj());
                  if constexpr (cut_has_vars) {
                        cut_o.partials[j * (K - 1) + k_a] += c_a_vars_of_a_chunk[i - s].adj();
                        if (k_b != k_a) cut_o.partials[j * (K - 1) + k_b] += c_b_vars_of_a_chunk[i - s].adj();
                  }
            }
      }
      return one_value_of_two_lengths(logp_n, lambda_o, N, cut_o, C_l * (K - 1));

}

}  // namespace chunked_functions
}  // namespace nico
