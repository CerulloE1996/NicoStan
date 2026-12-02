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
      //// (the chunk's nodes of each operand with nodes: one piece of the store, taken once, reused for every chunk, as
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
      //// (cut VM1b, as PR1/OF1/QFD4/GP3: one 320-double workspace slice made once for Stan's p <= 52 series intermediates)
      double* const vm_series_buf = ::nico::auto_chunking::numbers_of_the_evaluation(5L * 64L);
      double* const sn_prev_buf = vm_series_buf;
      double* const cn_prev_buf = vm_series_buf + 64L;
      double* const denom_buf = vm_series_buf + 128L;
      double* const R_buf = vm_series_buf + 192L;
      double* const V_in_buf = vm_series_buf + 256L;
      const double sqrt_2_over_pi = std::sqrt(2.0 / pi);
      const double TWO_PI = stan::math::TWO_PI;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            bool chunk_uses_callbacks = true;
            for (long i = s; i < e; i++) {
                  const double k_n = k_o.value(i);
                  if (k_n < 50.0) {
                        const double k_ser = (k_n < 49.0) ? k_n : 49.0;
                        const int p_chk = static_cast<int>(28.0 + 0.5 * k_ser - 100.0 / (k_ser + 5.0) + 1.0);
                        if (p_chk > 64) {
                              chunk_uses_callbacks = false;
                              break;
                        }
                  }
            }
            if (chunk_uses_callbacks) {
                  //// (cut VM1b: Stan's exact prim/prob/von_mises_cdf.hpp:22-93 forward ops and rev/core + rev/fun
                  ////  chain callbacks on numbers in exact reverse order, zero nested nodes per element)
                  for (long i = s; i < e; i++) {
                        const double x_n = x_o.value(i);
                        const double mu_n = mu_o.value(i);
                        const double k_n = k_o.value(i);
                        double d_x = 0.0;
                        double d_mu = 0.0;
                        double d_k = 0.0;
                        if (x_n == -pi) {
                              res += 0.0;
                        } else if (x_n == pi) {
                              res += stan::math::NEGATIVE_INFTY;
                        } else {
                              double x2 = x_n - mu_n;
                              x2 += pi;
                              const double x_floor = std::floor(x2 / TWO_PI);
                              const double x_modded = x2 - x_floor * TWO_PI;
                              x2 = x_modded - pi;
                              double mu2 = mu_n + pi;
                              const double mu_floor = std::floor(mu2 / TWO_PI);
                              const double mu_modded = mu2 - mu_floor * TWO_PI;
                              mu2 = mu_modded - pi;
                              double cut = 0.0;
                              double bound_val = 0.0;
                              if (mu2 < 0.0) {
                                    cut = mu2 + pi;
                                    bound_val = -pi - mu2;
                              }
                              if (mu2 >= 0.0) {
                                    cut = mu2 - pi;
                                    bound_val = pi - mu2;
                              }
                              double f_bound_val = 0.0;
                              double dfb_dx = 0.0;
                              double dfb_dk = 0.0;
                              double f_x2 = 0.0;
                              double dfx_dx = 0.0;
                              double dfx_dk = 0.0;
                              for (int side = 0; side < 2; side++) {
                                    const double arg_x = (side == 0) ? bound_val : x2;
                                    double f_val = 0.0;
                                    double df_dx = 0.0;
                                    double df_dk = 0.0;
                                    if (k_n < 49.0) {
                                          const int p = static_cast<int>(28.0 + 0.5 * k_n - 100.0 / (k_n + 5.0) + 1.0);
                                          const double s_x = std::sin(arg_x);
                                          const double c_x = std::cos(arg_x);
                                          const double px = static_cast<double>(p) * arg_x;
                                          double sn = std::sin(px);
                                          double cn = std::cos(px);
                                          const double sn0 = sn;
                                          const double cn0 = cn;
                                          double R_val = 0.0;
                                          double V_val = 0.0;
                                          for (int j = 1; j < p; j++) {
                                                sn_prev_buf[j] = sn;
                                                cn_prev_buf[j] = cn;
                                                const double sn_tmp = sn * c_x - cn * s_x;
                                                cn = cn * c_x + sn * s_x;
                                                sn = sn_tmp;
                                                const double pmj = static_cast<double>(p - j);
                                                const double denom = (2.0 * pmj) / k_n + R_val;
                                                denom_buf[j] = denom;
                                                R_val = 1.0 / denom;
                                                R_buf[j] = R_val;
                                                const double V_in = sn / pmj + V_val;
                                                V_in_buf[j] = V_in;
                                                V_val = R_val * V_in;
                                          }
                                          f_val = 0.5 + arg_x / TWO_PI + V_val / pi;
                                          if (f_val < 0.0) {
                                                f_val = 0.0;
                                                df_dx = 0.0;
                                                df_dk = 0.0;
                                          } else if (f_val > 1.0) {
                                                f_val = 1.0;
                                                df_dx = 0.0;
                                                df_dk = 0.0;
                                          } else {
                                                double x_a = 1.0 / TWO_PI;
                                                double k_a = 0.0;
                                                double V_a = 1.0 / pi;
                                                double R_a = 0.0;
                                                double sn_a = 0.0;
                                                double cn_a = 0.0;
                                                double s_a = 0.0;
                                                double c_a = 0.0;
                                                for (int j = p - 1; j >= 1; j--) {
                                                      const double pmj = static_cast<double>(p - j);
                                                      const double R_cur = R_buf[j];
                                                      const double V_in = V_in_buf[j];
                                                      const double denom = denom_buf[j];
                                                      const double sn_prev = sn_prev_buf[j];
                                                      const double cn_prev = cn_prev_buf[j];
                                                      R_a += V_a * V_in;
                                                      const double V_in_a = V_a * R_cur;
                                                      sn_a += V_in_a / pmj;
                                                      V_a = V_in_a;
                                                      const double denom_a = -R_a / (denom * denom);
                                                      k_a -= denom_a * (2.0 * pmj) / (k_n * k_n);
                                                      R_a = denom_a;
                                                      const double sn_prev_a = sn_a * c_x + cn_a * s_x;
                                                      const double cn_prev_a = cn_a * c_x - sn_a * s_x;
                                                      c_a += sn_a * sn_prev + cn_a * cn_prev;
                                                      s_a += cn_a * sn_prev - sn_a * cn_prev;
                                                      sn_a = sn_prev_a;
                                                      cn_a = cn_prev_a;
                                                }
                                                x_a += (-cn_a * sn0 + sn_a * cn0) * static_cast<double>(p);
                                                x_a += -c_a * s_x + s_a * c_x;
                                                df_dx = x_a;
                                                df_dk = k_a;
                                          }
                                    } else if (k_n < 50.0) {
                                          const double k_ser = 49.0;
                                          const int p = static_cast<int>(28.0 + 0.5 * k_ser - 100.0 / (k_ser + 5.0) + 1.0);
                                          const double s_x = std::sin(arg_x);
                                          const double c_x = std::cos(arg_x);
                                          const double px = static_cast<double>(p) * arg_x;
                                          double sn = std::sin(px);
                                          double cn = std::cos(px);
                                          const double sn0 = sn;
                                          const double cn0 = cn;
                                          double R_val = 0.0;
                                          double V_val = 0.0;
                                          for (int j = 1; j < p; j++) {
                                                sn_prev_buf[j] = sn;
                                                cn_prev_buf[j] = cn;
                                                const double sn_tmp = sn * c_x - cn * s_x;
                                                cn = cn * c_x + sn * s_x;
                                                sn = sn_tmp;
                                                const double pmj = static_cast<double>(p - j);
                                                const double denom = (2.0 * pmj) / k_ser + R_val;
                                                R_val = 1.0 / denom;
                                                R_buf[j] = R_val;
                                                const double V_in = sn / pmj + V_val;
                                                V_val = R_val * V_in;
                                          }
                                          const double f1 = 0.5 + arg_x / TWO_PI + V_val / pi;
                                          double x1_a = 1.0 / TWO_PI;
                                          double V1_a = 1.0 / pi;
                                          double sn1_a = 0.0;
                                          double cn1_a = 0.0;
                                          double s1_a = 0.0;
                                          double c1_a = 0.0;
                                          for (int j = p - 1; j >= 1; j--) {
                                                const double pmj = static_cast<double>(p - j);
                                                const double R_cur = R_buf[j];
                                                const double sn_prev = sn_prev_buf[j];
                                                const double cn_prev = cn_prev_buf[j];
                                                const double V_in_a = V1_a * R_cur;
                                                sn1_a += V_in_a / pmj;
                                                V1_a = V_in_a;
                                                const double sn_prev_a = sn1_a * c_x + cn1_a * s_x;
                                                const double cn_prev_a = cn1_a * c_x - sn1_a * s_x;
                                                c1_a += sn1_a * sn_prev + cn1_a * cn_prev;
                                                s1_a += cn1_a * sn_prev - sn1_a * cn_prev;
                                                sn1_a = sn_prev_a;
                                                cn1_a = cn_prev_a;
                                          }
                                          x1_a += (-cn1_a * sn0 + sn1_a * cn0) * static_cast<double>(p);
                                          x1_a += -c1_a * s_x + s1_a * c_x;
                                          const double k_norm = 50.0;
                                          const double b2 = sqrt_2_over_pi * std::exp(k_norm) / stan::math::modified_bessel_first_kind(0, k_norm);
                                          const double half_x = arg_x / 2.0;
                                          const double z2 = b2 * std::sin(half_x);
                                          const double sd2 = z2 / stan::math::SQRT_TWO;
                                          double f2 = 0.0;
                                          if (sd2 < -37.5 * stan::math::INV_SQRT_TWO) {
                                                f2 = 0.0;
                                          } else if (sd2 < -5.0 * stan::math::INV_SQRT_TWO) {
                                                f2 = 0.5 * std::erfc(-sd2);
                                          } else if (sd2 > 8.25 * stan::math::INV_SQRT_TWO) {
                                                f2 = 1.0;
                                          } else {
                                                f2 = 0.5 * (1.0 + std::erf(sd2));
                                          }
                                          const double z2_a = (sd2 < -37.5 * stan::math::INV_SQRT_TWO)
                                                                  ? 0.0
                                                                  : (stan::math::INV_SQRT_TWO_PI * std::exp(-sd2 * sd2));
                                          const double x2_a = z2_a * b2 * std::cos(half_x) / 2.0;
                                          f_val = (50.0 - k_n) * f1 + (k_n - 49.0) * f2;
                                          df_dx = (50.0 - k_n) * x1_a + (k_n - 49.0) * x2_a;
                                          df_dk = -f1 + f2;
                                    } else {
                                          const double exp_k = std::exp(k_n);
                                          const double i0_k = stan::math::modified_bessel_first_kind(0, k_n);
                                          const double num = sqrt_2_over_pi * exp_k;
                                          const double b = num / i0_k;
                                          const double half_x = arg_x / 2.0;
                                          const double sin_half_x = std::sin(half_x);
                                          const double z = b * sin_half_x;
                                          const double scaled_diff = z / stan::math::SQRT_TWO;
                                          if (scaled_diff < -37.5 * stan::math::INV_SQRT_TWO) {
                                                f_val = 0.0;
                                          } else if (scaled_diff < -5.0 * stan::math::INV_SQRT_TWO) {
                                                f_val = 0.5 * std::erfc(-scaled_diff);
                                          } else if (scaled_diff > 8.25 * stan::math::INV_SQRT_TWO) {
                                                f_val = 1.0;
                                          } else {
                                                f_val = 0.5 * (1.0 + std::erf(scaled_diff));
                                          }
                                          const double z_a = (scaled_diff < -37.5 * stan::math::INV_SQRT_TWO)
                                                                 ? 0.0
                                                                 : (stan::math::INV_SQRT_TWO_PI * std::exp(-scaled_diff * scaled_diff));
                                          const double b_a = z_a * sin_half_x;
                                          df_dx = z_a * b * std::cos(half_x) / 2.0;
                                          const double num_a = b_a / i0_k;
                                          const double i0_a = -b_a * num / (i0_k * i0_k);
                                          df_dk = num_a * sqrt_2_over_pi * exp_k + i0_a * stan::math::modified_bessel_first_kind(-1, k_n);
                                    }
                                    if (side == 0) {
                                          f_bound_val = f_val;
                                          dfb_dx = df_dx;
                                          dfb_dk = df_dk;
                                    } else {
                                          f_x2 = f_val;
                                          dfx_dx = df_dx;
                                          dfx_dk = df_dk;
                                    }
                              }
                              double cdf_n = (x_n <= cut) ? (f_x2 - f_bound_val) : (f_x2 + 1.0 - f_bound_val);
                              if (cdf_n < 0.0) {
                                    cdf_n = 0.0;
                                    res += stan::math::log1m(cdf_n);
                              } else {
                                    res += stan::math::log1m(cdf_n);
                                    const double cdf_a = 1.0 / (cdf_n - 1.0);
                                    d_x = cdf_a * dfx_dx;
                                    d_mu = cdf_a * (-dfx_dx + dfb_dx);
                                    d_k = cdf_a * (dfx_dk - dfb_dk);
                              }
                        }
                        if constexpr (x_has_vars) x_o.take_the_partial(i, d_x);
                        if constexpr (mu_has_vars) mu_o.take_the_partial(i, d_mu);
                        if constexpr (k_has_vars) k_o.take_the_partial(i, d_k);
                  }
            } else {
                  //// (ONE nested scope a chunk, not one an element: each element's nodes kept in the chunk's piece of the store,
                  ////  its value added in order, the chunk's values summed and ONE grad() a chunk; each element's nodes feed only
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
