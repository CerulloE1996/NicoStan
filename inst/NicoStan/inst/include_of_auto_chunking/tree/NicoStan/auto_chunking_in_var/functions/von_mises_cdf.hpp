#pragma once
//// von_mises_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/von_mises_cdf.hpp, row by row and in its order (x == -pi gives 0, x == pi
//// gives 1; else x2 = x - mu moved to (-pi, pi), mu2 = mu moved to (-pi, pi), the cut and the bound from mu2,
//// cdf_n = F(x2, k) - F(bound, k), plus 1 above the cut, made 0 when below 0; the result the product of the rows),
//// with F and its two derivatives from Stan's own internal::von_mises_cdf_centered_deriv (the same file, its series
//// below k = 49, its blend from 49 to 50, its normal approximation above). A cdf is a product, so each row's partial
//// needs the product of the other rows: the first pass, chunk by chunk, fills the rows, makes Stan's checks and forms
//// the product (and the product of the rows that are not 0, with their count); the second pass, chunk by chunk, takes
//// each row's partial times the product of the other rows (the reverse of Stan's res *= cdf_n: a row Stan made a
//// constant, x == -pi, x == pi or cdf_n below 0, has no partial). Written into the store of the evaluation made once;
//// the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size)
//// is made. Copied from functions/bernoulli_cdf.hpp (the product of a cdf over the rows, two passes).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stans_checks_on_the_rows_of_an_operand.hpp>
#include <NicoStan/auto_chunking_in_var/functions/von_mises_cdf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <stan/math/prim/prob/von_mises_cdf.hpp>
#include <algorithm>
#include <cmath>
#include <new>
//// A1 (#2's ruling 21:44, #3's scan 21:4x; the text above is of before it, kept below never compiled). Stock's
//// von_mises_cdf has no partials of its own: its value is res = 1, then res *= cdf_n row by row, and its gradient is
//// Stan's own autodiff through that product, von_mises_cdf_centered, floor and the shifts. Here, with the one
//// checkpoint per chunk of #2's 21:5x design (the same as poisson_binomial_log_probs):
//// - forward, chunk by chunk: stock's own von_mises_cdf on each row's numbers (Stan's own body on doubles; on one row
////   it is 1.0 * cdf_n, exactly cdf_n), and stock's res *= cdf_n in stock's order; only res at the start of each chunk
////   is kept, one number a chunk, in the store of the evaluation made once;
//// - reverse, chunk by chunk from the last: under one nested_rev_autodiff, res at the start of the chunk as a var of
////   its kept number, each row's own vars, stock's own von_mises_cdf on them and Stan's own res = res * cdf_n
////   (operator*(var, var)), as stock runs it; the chunk's last res seeded with the adjoint from the chunk after it (the
////   node's adjoint for the last chunk), Stan's grad on the nested tape, each row var's adjoint added into its operand,
////   and the adjoint of the chunk's first res passed to the chunk before it. Stan's own tape makes every derivative.
//// The chunk's vars sit in the store of the evaluation (one chunk of each operand, taken once in the forward); the
//// varis of a chunk live on the nested tape and are given back at the end of each chunk. Nothing bigger than
//// min(50, chunk_size) is made outside the store.

namespace nico {
namespace chunked_functions {

template <typename T_x, typename T_mu, typename T_k>
class node_of_von_mises_cdf_run_by_chunks final : public stan::math::vari {

public:
      operand_run_by_chunks* o_[3];
      const double* res_at_the_start_of_each_chunk_;
      stan::math::var* vars_of_a_chunk_[3];
      const long R_;
      const long rows_of_a_chunk_;
      //// (cut NT4: the forward calculator call's site, reopened in chain() so the reverse nested scopes charge it)
      const std::uintptr_t forward_nt1_site_;
      //// (cut VM1c: workspace slice made once in forward for series intermediates and chunk product-chain buffers)
      double* const vm_scratch_;

      node_of_von_mises_cdf_run_by_chunks(const double value,
                                          const operand_run_by_chunks (&o)[3],
                                          const double* res_at_the_start_of_each_chunk,
                                          stan::math::var* const (&vars_of_a_chunk)[3],
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const std::uintptr_t forward_nt1_site,
                                          double* const vm_scratch)
          : stan::math::vari(value),
            res_at_the_start_of_each_chunk_(res_at_the_start_of_each_chunk),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            forward_nt1_site_(forward_nt1_site),
            vm_scratch_(vm_scratch) {

            for (int k = 0; k < 3; k++) {
                  o_[k] = &a_record_in_the_store_of_the_evaluation(o[k]);
                  vars_of_a_chunk_[k] = vars_of_a_chunk[k];
            }

      }

      void chain() final {

            constexpr bool x_has_vars = !stan::is_constant_all<T_x>::value;
            constexpr bool mu_has_vars = !stan::is_constant_all<T_mu>::value;
            constexpr bool k_has_vars = !stan::is_constant_all<T_k>::value;
            const double pi = stan::math::pi();
            const double TWO_PI = stan::math::TWO_PI;
            const double sqrt_2_over_pi = std::sqrt(2.0 / pi);
            double* const sn_prev_buf = vm_scratch_;
            double* const cn_prev_buf = vm_scratch_ + 64L;
            double* const denom_buf = vm_scratch_ + 128L;
            double* const R_buf = vm_scratch_ + 192L;
            double* const V_in_buf = vm_scratch_ + 256L;
            double* const res_before_chunk = vm_scratch_ + 320L;
            double* const cdf_chunk = res_before_chunk + rows_of_a_chunk_;
            double* const dx_chunk = cdf_chunk + rows_of_a_chunk_;
            double* const dmu_chunk = dx_chunk + rows_of_a_chunk_;
            double* const dk_chunk = dmu_chunk + rows_of_a_chunk_;
            double adjoint_of_the_chunks_last_res = adj_;
            const long chunks = (R_ + rows_of_a_chunk_ - 1) / rows_of_a_chunk_;
            //// (cut NT4: reopen the forward calculator slot for the reverse nested chunks, putting the caller's back on exit)
            const the_callers_open_calculator_slot_kept nt4_slot(forward_nt1_site_, rows_of_a_chunk_);
            for (long c = chunks - 1; c >= 0; c--) {
                  const long s = c * rows_of_a_chunk_;
                  const long m = std::min(R_ - s, rows_of_a_chunk_);
                  bool chunk_uses_callbacks = true;
                  for (long r = 0; r < m; r++) {
                        const double k_n = o_[2]->value(s + r);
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
                        //// (cut VM1c: Stan's exact prim/prob/von_mises_cdf.hpp forward ops and rev/core + rev/fun
                        ////  chain callbacks on numbers in exact reverse order, zero nested nodes per element)
                        double res_cur = res_at_the_start_of_each_chunk_[c];
                        for (long r = 0; r < m; r++) {
                              const long i = s + r;
                              res_before_chunk[r] = res_cur;
                              const double x_n = o_[0]->value(i);
                              const double mu_n = o_[1]->value(i);
                              const double k_n = o_[2]->value(i);
                              double cdf_n = 0.0;
                              double d_x = 0.0;
                              double d_mu = 0.0;
                              double d_k = 0.0;
                              if (x_n == -pi) {
                                    cdf_n = 0.0;
                              } else if (x_n == pi) {
                                    cdf_n = 1.0;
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
                                    cdf_n = (x_n <= cut) ? (f_x2 - f_bound_val) : (f_x2 + 1.0 - f_bound_val);
                                    if (cdf_n < 0.0) {
                                          cdf_n = 0.0;
                                    } else {
                                          d_x = dfx_dx;
                                          d_mu = -dfx_dx + dfb_dx;
                                          d_k = dfx_dk - dfb_dk;
                                    }
                              }
                              cdf_chunk[r] = cdf_n;
                              dx_chunk[r] = d_x;
                              dmu_chunk[r] = d_mu;
                              dk_chunk[r] = d_k;
                              res_cur *= cdf_n;
                        }
                        double res_a = adjoint_of_the_chunks_last_res;
                        for (long r = m - 1; r >= 0; r--) {
                              const long i = s + r;
                              const double cdf_a = res_a * res_before_chunk[r];
                              res_a = res_a * cdf_chunk[r];
                              if constexpr (x_has_vars) {
                                    if (o_[0]->is_a_column) {
                                          o_[0]->add_to_the_adjoint(i, cdf_a * dx_chunk[r]);
                                    } else {
                                          o_[0]->node->adj_ += cdf_a * dx_chunk[r];
                                    }
                              }
                              if constexpr (mu_has_vars) {
                                    if (o_[1]->is_a_column) {
                                          o_[1]->add_to_the_adjoint(i, cdf_a * dmu_chunk[r]);
                                    } else {
                                          o_[1]->node->adj_ += cdf_a * dmu_chunk[r];
                                    }
                              }
                              if constexpr (k_has_vars) {
                                    if (o_[2]->is_a_column) {
                                          o_[2]->add_to_the_adjoint(i, cdf_a * dk_chunk[r]);
                                    } else {
                                          o_[2]->node->adj_ += cdf_a * dk_chunk[r];
                                    }
                              }
                        }
                        adjoint_of_the_chunks_last_res = res_a;
                  } else {
                        //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        stan::math::var res_at_the_start = res_at_the_start_of_each_chunk_[c];
                        stan::math::var res = res_at_the_start;
                        for (long r = 0; r < m; r++) {
                              const long i = s + r;
                              std::conditional_t<x_has_vars, stan::math::var, double> x_v = o_[0]->value(i);
                              std::conditional_t<mu_has_vars, stan::math::var, double> mu_v = o_[1]->value(i);
                              std::conditional_t<k_has_vars, stan::math::var, double> k_v = o_[2]->value(i);
                              if constexpr (x_has_vars) new (&vars_of_a_chunk_[0][r]) stan::math::var(x_v);
                              if constexpr (mu_has_vars) new (&vars_of_a_chunk_[1][r]) stan::math::var(mu_v);
                              if constexpr (k_has_vars) new (&vars_of_a_chunk_[2][r]) stan::math::var(k_v);
                              const stan::math::var cdf_n = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                                    return stan::math::von_mises_cdf(x_v, mu_v, k_v);
                              });
                              res = res * cdf_n;
                        }
                        res.vi_->adj_ = adjoint_of_the_chunks_last_res;
                        stan::math::grad();
                        for (long r = 0; r < m; r++) {
                              const long i = s + r;
                              if constexpr (x_has_vars) {
                                    if (o_[0]->is_a_column) {
                                          o_[0]->add_to_the_adjoint(i, vars_of_a_chunk_[0][r].adj());
                                    } else {
                                          o_[0]->node->adj_ += vars_of_a_chunk_[0][r].adj();
                                    }
                              }
                              if constexpr (mu_has_vars) {
                                    if (o_[1]->is_a_column) {
                                          o_[1]->add_to_the_adjoint(i, vars_of_a_chunk_[1][r].adj());
                                    } else {
                                          o_[1]->node->adj_ += vars_of_a_chunk_[1][r].adj();
                                    }
                              }
                              if constexpr (k_has_vars) {
                                    if (o_[2]->is_a_column) {
                                          o_[2]->add_to_the_adjoint(i, vars_of_a_chunk_[2][r].adj());
                                    } else {
                                          o_[2]->node->adj_ += vars_of_a_chunk_[2][r].adj();
                                    }
                              }
                        }
                        adjoint_of_the_chunks_last_res = res_at_the_start.adj();
                  }
            }

      }

};

template <typename T_x, typename T_mu, typename T_k>
stan::return_type_t<T_x, T_mu, T_k> von_mises_cdf_by_chunks(const T_x& x,
                                                           const T_mu& mu,
                                                           const T_k& k) {

      static constexpr const char* function = "von_mises_cdf";
      const double pi = stan::math::pi();
      stan::math::check_consistent_sizes(function, "Random variable", x, "Location parameter", mu, "Scale parameter",
                                         k);
      const long R = static_cast<long>(stan::math::max_size(x, mu, k));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_x>() + bytes_of_a_row_of<T_mu>() + bytes_of_a_row_of<T_k>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (cut NT4: keep this forward calculator site so chain()'s nested scopes charge it before the seal)
      std::uintptr_t forward_nt1_site = 0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (!chain.is_sealed && chain.nt1_table != nullptr && chain.nt1_open_call >= 0
                && chain.nt1_open_call < chain.nt1_capacity) {
                  forward_nt1_site = chain.nt1_table[3 * chain.nt1_open_call];
            }
      }
      //// (operands 0, 1, 2: x, mu, k)
      operand_run_by_chunks o[3] = {operand_of(x, R), operand_of(mu, R), operand_of(k, R)};
      //// (pass 1, chunk by chunk: the rows filled and Stan's checks (x in [-pi, pi], mu finite, k positive) over every
      ////  row first, as stock checks the whole operands first; a row out of its domain: Stan's own checks throw)
      bool all_rows_check = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(o[0], x, s, c);
            fill_the_rows_of(o[1], mu, s, c);
            fill_the_rows_of(o[2], k, s, c);
            for (long i = s; i < s + c; i++) {
                  const double x_n = o[0].value(i);
                  all_rows_check = all_rows_check && x_n >= -pi && x_n <= pi && std::isfinite(o[1].value(i))
                                   && o[2].value(i) > 0;
            }
      }
      if (!all_rows_check) {
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stans_check_on_the_rows(function, "Location parameter", o[1], R, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter", o[2], R, stans_check_of_a_row::positive);
      }
      //// (pass 2, chunk by chunk: stock's own von_mises_cdf on each row's numbers and stock's res *= cdf_n, res at the
      ////  start of each chunk kept, one number a chunk)
      const long chunks = (R + rows_of_a_chunk - 1) / rows_of_a_chunk;
      double* const res_at_the_start_of_each_chunk = ::nico::auto_chunking::numbers_of_the_evaluation(chunks);
      double res = 1.0;
      for (long c = 0; c < chunks; c++) {
            res_at_the_start_of_each_chunk[c] = res;
            //// (inside the chunk: the engine's guard, operations_piece_00.hpp:2271-2288, #2 22:0x)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const long s = c * rows_of_a_chunk;
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  res *= stan::math::von_mises_cdf(o[0].value(i), o[1].value(i), o[2].value(i));
            }
      }
      //// (one chunk of vars of each operand with vars, in the store of the evaluation, for the reverse)
      stan::math::var* vars_of_a_chunk[3] = {nullptr, nullptr, nullptr};
      for (int k_o = 0; k_o < 3; k_o++) {
            if (o[k_o].has_vars) {
                  vars_of_a_chunk[k_o]
                      = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_a_chunk));
            }
      }
      double* const vm_scratch = ::nico::auto_chunking::numbers_of_the_evaluation(5L * 64L + 5L * rows_of_a_chunk);
      // return stan::math::var(new node_of_von_mises_cdf_run_by_chunks<T_x, T_mu, T_k>(
      //     res, o, res_at_the_start_of_each_chunk, vars_of_a_chunk, R, rows_of_a_chunk));
      return stan::math::var(new node_of_von_mises_cdf_run_by_chunks<T_x, T_mu, T_k>(res, o, res_at_the_start_of_each_chunk,
                                                                                     vars_of_a_chunk, R, rows_of_a_chunk,
                                                                                     forward_nt1_site, vm_scratch));

}

#ifdef NICOSTAN_THE_HAND_PARTIALS_OF_BEFORE_THE_A1_RULING_OF_21_44
//// (the hand partials of before #2's A1 ruling of 21:44, kept, never compiled)

//// (one row of Stan's von_mises_cdf on numbers: cdf_n and its three partials, d/dx, d/dmu, d/dk; is_a_constant is true
////  when Stan's row is a constant (x == -pi, x == pi, or cdf_n below 0 made 0), whose partials are 0)
inline void one_row_of_von_mises_cdf(const double x_n,
                                     const double mu_n,
                                     const double k_n,
                                     double& cdf_n,
                                     double& d_x,
                                     double& d_mu,
                                     double& d_k,
                                     bool& is_a_constant) {

      const double pi = stan::math::pi();
      const double TWO_PI = stan::math::TWO_PI;
      d_x = 0.0;
      d_mu = 0.0;
      d_k = 0.0;
      is_a_constant = true;
      if (x_n == -pi) {
            cdf_n = 0.0;
            return;
      }
      if (x_n == pi) {
            cdf_n = 1.0;
            return;
      }
      //// (Stan: x2 = x_n - mu_n; x2 += pi; x2 = x2 - floor(x2 / TWO_PI) * TWO_PI - pi)
      double x2 = x_n - mu_n;
      x2 += pi;
      const double x_floor = std::floor(x2 / TWO_PI);
      x2 = x2 - x_floor * TWO_PI - pi;
      //// (Stan: mu2 = mu_n + pi; mu2 = mu2 - floor(mu2 / TWO_PI) * TWO_PI - pi)
      double mu2 = mu_n + pi;
      const double mu_floor = std::floor(mu2 / TWO_PI);
      mu2 = mu2 - mu_floor * TWO_PI - pi;
      //// (Stan's cut and bound)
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
      double f_x2 = 0.0;
      double dfx_dx = 0.0;
      double dfx_dk = 0.0;
      stan::math::internal::von_mises_cdf_centered_deriv(x2, k_n, f_x2, dfx_dx, dfx_dk);
      if (x_n <= cut) {
            cdf_n = f_x2 - f_bound_val;
      } else {
            cdf_n = f_x2 + 1 - f_bound_val;
      }
      if (cdf_n < 0.0) {
            cdf_n = 0.0;
            return;
      }
      is_a_constant = false;
      //// (the reverse of Stan's row: x2 = x - mu + ..., bound_val = +-pi - mu2, the floors constant)
      d_x = dfx_dx;
      d_mu = -dfx_dx + dfb_dx;
      d_k = dfx_dk - dfb_dk;

}

template <typename T_x, typename T_mu, typename T_k>
stan::return_type_t<T_x, T_mu, T_k> von_mises_cdf_by_chunks(const T_x& x,
                                                           const T_mu& mu,
                                                           const T_k& k) {

      static constexpr const char* function = "von_mises_cdf";
      const double pi = stan::math::pi();
      stan::math::check_consistent_sizes(function, "Random variable", x, "Location parameter", mu, "Scale parameter",
                                         k);
      const long R = static_cast<long>(stan::math::max_size(x, mu, k));
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_x>() + bytes_of_a_row_of<T_mu>() + bytes_of_a_row_of<T_k>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (cut NT4: keep this forward calculator site so chain()'s nested scopes charge it before the seal)
      std::uintptr_t forward_nt1_site = 0;
      if (::nico::made_once_per_chain::this_thread_has_a_chain()) {
            const ::nico::made_once_per_chain::state_of_a_chain& chain = ::nico::made_once_per_chain::state_of_this_chain();
            if (!chain.is_sealed && chain.nt1_table != nullptr && chain.nt1_open_call >= 0
                && chain.nt1_open_call < chain.nt1_capacity) {
                  forward_nt1_site = chain.nt1_table[3 * chain.nt1_open_call];
            }
      }
      //// (operands 0, 1, 2: x, mu, k)
      operand_run_by_chunks o[3] = {operand_of(x, R), operand_of(mu, R), operand_of(k, R)};
      operand_run_by_chunks& x_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& k_o = o[2];
      constexpr bool x_has_vars = !stan::is_constant_all<T_x>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_mu>::value;
      constexpr bool k_has_vars = !stan::is_constant_all<T_k>::value;
      //// (pass 1, chunk by chunk: the rows filled; Stan's checks (x in [-pi, pi], mu finite, k positive); the product
      ////  of the rows, and the product and count of the rows that are 0)
      bool every_row_checks = true;
      double product_of_every_row = 1.0;
      double product_of_the_rows_not_0 = 1.0;
      long rows_that_are_0 = 0;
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
                  if (!row_checks) continue;
                  double cdf_n = 0.0;
                  double d_x = 0.0;
                  double d_mu = 0.0;
                  double d_k = 0.0;
                  bool is_a_constant = true;
                  one_row_of_von_mises_cdf(x_n, mu_n, k_n, cdf_n, d_x, d_mu, d_k, is_a_constant);
                  product_of_every_row *= cdf_n;
                  if (cdf_n == 0.0) {
                        rows_that_are_0++;
                  } else {
                        product_of_the_rows_not_0 *= cdf_n;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(x), -pi, pi);
            stans_check_on_the_rows(function, "Location parameter", mu_o, R, stans_check_of_a_row::finite);
            stans_check_on_the_rows(function, "Scale parameter", k_o, R, stans_check_of_a_row::positive);
      }
      //// (pass 2, chunk by chunk: each row's partial times the product of the other rows; with two rows or more at 0
      ////  every partial is 0; with one, only that row's partial, times the product of the rest)
      if constexpr (x_has_vars || mu_has_vars || k_has_vars) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long e = std::min(R, s + rows_of_a_chunk);
                  for (long i = s; i < e; i++) {
                        double cdf_n = 0.0;
                        double d_x = 0.0;
                        double d_mu = 0.0;
                        double d_k = 0.0;
                        bool is_a_constant = true;
                        double product_of_the_other_rows = 0.0;
                        if (rows_that_are_0 <= 1) {
                              one_row_of_von_mises_cdf(x_o.value(i), mu_o.value(i), k_o.value(i), cdf_n, d_x, d_mu,
                                                       d_k, is_a_constant);
                              if (!is_a_constant) {
                                    if (rows_that_are_0 == 0) {
                                          product_of_the_other_rows = product_of_every_row / cdf_n;
                                    } else if (cdf_n == 0.0) {
                                          product_of_the_other_rows = product_of_the_rows_not_0;
                                    }
                              }
                        }
                        if constexpr (x_has_vars) x_o.take_the_partial(i, d_x * product_of_the_other_rows);
                        if constexpr (mu_has_vars) mu_o.take_the_partial(i, d_mu * product_of_the_other_rows);
                        if constexpr (k_has_vars) k_o.take_the_partial(i, d_k * product_of_the_other_rows);
                  }
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(product_of_every_row, o, R, rows_of_a_chunk));

}
#endif

}  // namespace chunked_functions
}  // namespace nico
