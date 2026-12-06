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

//// (cut OP1: streaming vari node for ordered_probit_lpmf(y_const, lambda_held, c) over a pure-numbers held lambda DAG,
////  Task 20b: zero chain scratch, zero nested tape, zero O(N) stores; cutpoint partials applied before c09_seeded_pass)
class node_of_streamed_ordered_probit_lpmf final : public stan::math::vari {

public:
      const long lambda_place_;
      const long N_;
      const long rows_of_a_chunk_;
      const int* const y_ptr_;
      const int y_scalar_;
      const long K_;
      const double* const cut_vals_;
      const operand_run_by_chunks cut_o_;
      const bool cut_has_vars_;

      node_of_streamed_ordered_probit_lpmf(const double value,
                                           const long lambda_place,
                                           const long N,
                                           const long rows_of_a_chunk,
                                           const int* const y_ptr,
                                           const int y_scalar,
                                           const long K,
                                           const double* const cut_vals,
                                           const operand_run_by_chunks& cut_o,
                                           const bool cut_has_vars)
          : stan::math::vari(value),
            lambda_place_(lambda_place),
            N_(N),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            K_(K),
            cut_vals_(cut_vals),
            cut_o_(cut_o),
            cut_has_vars_(cut_has_vars) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (cut_has_vars_) {
                  if (cut_o_.reads_the_block
                      && __builtin_expect(ac::off_tls_aux().c09_probe_pass_of_the_evaluation == th.evaluations, 0)) {
                        ac::off_tls_aux().c09_probe_reached_an_unmirrored_site = true;
                  }
                  for (long k = 0; k < K_ - 1; k++) {
                        cut_o_.add_to_the_adjoint(k, seed * cut_o_.partials[k]);
                  }
            }
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const int y_sc = y_scalar_;
            const long K_v = K_;
            const double* const cv = cut_vals_;
            stream_pure_numbers_held_reverse(lambda_place_,
                                             N_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   static const double log_max_dbl = std::log(std::numeric_limits<double>::max());
                                                   for (long k = 0; k < m; k++) {
                                                         const long y_i = y_ptr_ != nullptr ? static_cast<long>(y_ptr_[b + k]) : static_cast<long>(y_sc);
                                                         const double lam_i = vals[k];
                                                         const double x0 = (y_i == 1) ? (cv[0] - lam_i) : ((y_i == K_v) ? (lam_i - cv[K_v - 2]) : (cv[y_i - 1] - lam_i));
                                                         const double x1 = (y_i == 1 || y_i == K_v) ? 0.0 : (cv[y_i - 2] - lam_i);
                                                         const int n_args = (y_i == 1 || y_i == K_v) ? 1 : 2;
                                                         double a = 0.0;
                                                         double b_val = 0.0;
                                                         double g_a = 0.0;
                                                         double g_b = 0.0;
                                                         for (int t_idx = 0; t_idx < n_args; t_idx++) {
                                                               const double scaled_y = ((t_idx == 0) ? x0 : x1) * stan::math::INV_SQRT_TWO;
                                                               const double x2 = scaled_y * scaled_y;
                                                               double lcdf_cur = 0.0;
                                                               if (scaled_y > 0.0) {
                                                                     lcdf_cur = stan::math::log1p(-0.5 * stan::math::erfc(scaled_y));
                                                                     if (std::isnan(lcdf_cur)) lcdf_cur = 0.0;
                                                               } else if (scaled_y > -20.0) {
                                                                     lcdf_cur = std::log(stan::math::erfc(-scaled_y)) + stan::math::LOG_HALF;
                                                               } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
                                                                     const double x4 = std::pow(scaled_y, 4);
                                                                     const double x6 = std::pow(scaled_y, 6);
                                                                     const double x8 = std::pow(scaled_y, 8);
                                                                     const double x10 = std::pow(scaled_y, 10);
                                                                     const double temp_p = 0.000658749161529837803157 + 0.0160837851487422766278 / x2
                                                                                           + 0.125781726111229246204 / x4 + 0.360344899949804439429 / x6
                                                                                           + 0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
                                                                     const double temp_q = -0.00233520497626869185443 - 0.0605183413124413191178 / x2
                                                                                           - 0.527905102951428412248 / x4 - 1.87295284992346047209 / x6
                                                                                           - 2.56852019228982242072 / x8 - 1.0 / x10;
                                                                     lcdf_cur = stan::math::LOG_HALF + std::log(stan::math::INV_SQRT_PI + (temp_p / temp_q) / x2)
                                                                                - std::log(-scaled_y) - x2;
                                                               } else {
                                                                     lcdf_cur = stan::math::negative_infinity();
                                                               }
                                                               double dnlcdf = 0.0;
                                                               if (scaled_y > 2.9) {
                                                                     const double t = 1.0 / (1.0 + 0.3275911 * scaled_y);
                                                                     const double t2 = t * t;
                                                                     const double t4 = std::pow(t, 4);
                                                                     dnlcdf = stan::math::INV_SQRT_PI
                                                                              / (std::exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                                                                                 + 1.453152027 * t2 * t - 1.061405429 * t4);
                                                               } else if (scaled_y > 2.5) {
                                                                     const double t = scaled_y - 2.7;
                                                                     const double t2 = t * t;
                                                                     const double t4 = std::pow(t, 4);
                                                                     dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                                                                              - 0.008029540137 * t2 * t + 0.008232190507 * t4
                                                                              - 0.005692364250 * t4 * t + 0.002399496363 * std::pow(t, 6);
                                                               } else if (scaled_y > 2.1) {
                                                                     const double t = scaled_y - 2.3;
                                                                     const double t2 = t * t;
                                                                     const double t4 = std::pow(t, 4);
                                                                     dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                                                                              - 0.03326906904 * t2 * t + 0.02482478940 * t4
                                                                              - 0.009883071924 * t4 * t - 0.0002771362254 * std::pow(t, 6);
                                                               } else if (scaled_y > 1.5) {
                                                                     const double t = scaled_y - 1.85;
                                                                     const double t2 = t * t;
                                                                     const double t4 = std::pow(t, 4);
                                                                     dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                                                                              - 0.09274533184 * t2 * t + 0.03543327418 * t4
                                                                              + 0.005644855518 * t4 * t - 0.01111434424 * std::pow(t, 6);
                                                               } else if (scaled_y > 0.8) {
                                                                     const double t = scaled_y - 1.15;
                                                                     const double t2 = t * t;
                                                                     const double t4 = std::pow(t, 4);
                                                                     dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                                                                              - 0.09748053605 * t2 * t - 0.04347986191 * t4
                                                                              + 0.02182506378 * t4 * t + 0.01074751427 * std::pow(t, 6);
                                                               } else if (scaled_y > 0.1) {
                                                                     const double t = scaled_y - 0.45;
                                                                     const double t2 = t * t;
                                                                     const double t4 = std::pow(t, 4);
                                                                     dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                                                                              + 0.04700850676 * t2 * t - 0.03478651979 * t4
                                                                              - 0.01772675404 * t4 * t + 0.0006577254811 * std::pow(t, 6);
                                                               } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
                                                                     const double t = 1.0 / (1.0 - 0.3275911 * scaled_y);
                                                                     const double t2 = t * t;
                                                                     const double t4 = std::pow(t, 4);
                                                                     dnlcdf = 2.0 * stan::math::INV_SQRT_PI
                                                                              / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                                                                                 - 1.453152027 * t4 + 1.061405429 * t4 * t);
                                                                     if (scaled_y < -29.0) {
                                                                           dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y - 4.2919418242931700;
                                                                     } else if (scaled_y < -17.0) {
                                                                           dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2
                                                                                     - 0.0860505264736028 * scaled_y - 1.252783383752970;
                                                                     } else if (scaled_y < -7.0) {
                                                                           dnlcdf += 0.000471585349920831 * x2 * scaled_y + 0.0296839305424034 * x2
                                                                                     + 0.207402143352332 * scaled_y + 0.425316974683324;
                                                                     } else if (scaled_y < -3.9) {
                                                                           dnlcdf += -0.0006972280656443 * x2 * scaled_y + 0.0068218494628567 * x2
                                                                                     + 0.0585761964460277 * scaled_y + 0.1034397670201370;
                                                                     } else if (scaled_y < -2.1) {
                                                                           dnlcdf += -0.0018742199480885 * x2 * scaled_y - 0.0097119598291202 * x2
                                                                                     - 0.0170137970924080 * scaled_y - 0.0100428567412041;
                                                                     }
                                                               } else {
                                                                     dnlcdf = stan::math::positive_infinity();
                                                               }
                                                               const double deriv_cur = dnlcdf * stan::math::INV_SQRT_TWO;
                                                               if (t_idx == 0) {
                                                                     a = lcdf_cur;
                                                                     g_a = deriv_cur;
                                                               } else {
                                                                     b_val = lcdf_cur;
                                                                     g_b = deriv_cur;
                                                               }
                                                         }
                                                         if (y_i == 1) {
                                                               adjs[k] = seed * (-g_a);
                                                         } else if (y_i == K_v) {
                                                               adjs[k] = seed * g_a;
                                                         } else {
                                                               const double d_a = -1.0 / stan::math::expm1(b_val - a);
                                                               const double d_b = -1.0 / stan::math::expm1(a - b_val);
                                                               adjs[k] = seed * (-d_a * g_a - d_b * g_b);
                                                         }
                                                   }
                                             });

      }

};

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
      //// (cut MW2-4: size the chunk loop via the calculator so bytes_of_one_chunk governs it uniformly)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(N, bytes_of_a_row_of<T_loc>() + 8L);
      //// (cut OP1: Task 20b O(chunk_size) zero-scratch zero-nested-tape streaming path for ordered_probit_lpmf(y_const,
      ////  lambda_held, c) when C_l == 1 and y persists; c and y already passed all Stock checks above)
      if constexpr (lambda_has_vars) {
            namespace ac = ::nico::auto_chunking;
            const bool y_persists = [&]() -> bool {
                  if constexpr (std::is_integral<std::decay_t<T_y>>::value) {
                        return true;
                  } else if constexpr (std::is_same<std::decay_t<T_y>, std::vector<int>>::value) {
                        return static_cast<long>(y.size()) == N
                               && !ac::is_on_the_stack(&y)
                               && !ac::is_on_the_stack(y.data());
                  } else {
                        return false;
                  }
            }();
            long lambda_place = -1;
            if (N > 0 && C_l == 1 && y_persists && can_stream_pure_numbers_held_operand(lambda, N, lambda_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(N, 0);
                  double* const cut_vals = ac::numbers_of_the_evaluation(K - 1);
                  for (long k = 0; k < K - 1; k++) {
                        cut_vals[k] = cut_of(0, k);
                  }
                  if constexpr (cut_has_vars) {
                        for (long k = 0; k < K - 1; k++) {
                              cut_o.partials[k] = 0.0;
                        }
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (ac::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if (cut_o.vars != nullptr) {
                                    for (long k = 0; k < K - 1; k++) {
                                          note_outer_ptr_if_chunk_open(st, cut_o.vars[k].vi_);
                                    }
                              } else if (cut_o.nodes != nullptr) {
                                    for (long k = 0; k < K - 1; k++) {
                                          note_outer_ptr_if_chunk_open(st, cut_o.nodes[k]);
                                    }
                              }
                        }
                  }
                  const int* const y_ptr = [&]() -> const int* {
                        if constexpr (std::is_integral<std::decay_t<T_y>>::value) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const int y_sc = [&]() -> int {
                        if constexpr (std::is_integral<std::decay_t<T_y>>::value) {
                              return static_cast<int>(y);
                        } else {
                              return 0;
                        }
                  }();
                  double logp_stream = 0.0;
                  bool lambda_ok = true;
                  double first_bad_lambda = 0.0;
                  if (stream_pure_numbers_held_forward(lambda_place,
                                                       N,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   if (!std::isfinite(vals[k])) {
                                                                         chunk_ok = false;
                                                                         if (lambda_ok) {
                                                                               lambda_ok = false;
                                                                               first_bad_lambda = vals[k];
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok || !lambda_ok) return;
                                                             static const double log_max_dbl = std::log(std::numeric_limits<double>::max());
                                                             double chunk_lp = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const long y_i = y_ptr != nullptr ? static_cast<long>(y_ptr[b + k]) : static_cast<long>(y_sc);
                                                                   const double lam_i = vals[k];
                                                                   const double x0 = (y_i == 1) ? (cut_vals[0] - lam_i) : ((y_i == K) ? (lam_i - cut_vals[K - 2]) : (cut_vals[y_i - 1] - lam_i));
                                                                   const double x1 = (y_i == 1 || y_i == K) ? 0.0 : (cut_vals[y_i - 2] - lam_i);
                                                                   const int n_args = (y_i == 1 || y_i == K) ? 1 : 2;
                                                                   double a = 0.0;
                                                                   double b_val = 0.0;
                                                                   double g_a = 0.0;
                                                                   double g_b = 0.0;
                                                                   for (int t_idx = 0; t_idx < n_args; t_idx++) {
                                                                         const double scaled_y = ((t_idx == 0) ? x0 : x1) * stan::math::INV_SQRT_TWO;
                                                                         const double x2 = scaled_y * scaled_y;
                                                                         double lcdf_cur = 0.0;
                                                                         if (scaled_y > 0.0) {
                                                                               lcdf_cur = stan::math::log1p(-0.5 * stan::math::erfc(scaled_y));
                                                                               if (std::isnan(lcdf_cur)) lcdf_cur = 0.0;
                                                                         } else if (scaled_y > -20.0) {
                                                                               lcdf_cur = std::log(stan::math::erfc(-scaled_y)) + stan::math::LOG_HALF;
                                                                         } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
                                                                               const double x4 = std::pow(scaled_y, 4);
                                                                               const double x6 = std::pow(scaled_y, 6);
                                                                               const double x8 = std::pow(scaled_y, 8);
                                                                               const double x10 = std::pow(scaled_y, 10);
                                                                               const double temp_p = 0.000658749161529837803157 + 0.0160837851487422766278 / x2
                                                                                                     + 0.125781726111229246204 / x4 + 0.360344899949804439429 / x6
                                                                                                     + 0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
                                                                               const double temp_q = -0.00233520497626869185443 - 0.0605183413124413191178 / x2
                                                                                                     - 0.527905102951428412248 / x4 - 1.87295284992346047209 / x6
                                                                                                     - 2.56852019228982242072 / x8 - 1.0 / x10;
                                                                               lcdf_cur = stan::math::LOG_HALF + std::log(stan::math::INV_SQRT_PI + (temp_p / temp_q) / x2)
                                                                                          - std::log(-scaled_y) - x2;
                                                                         } else {
                                                                               lcdf_cur = stan::math::negative_infinity();
                                                                         }
                                                                         double deriv_cur = 0.0;
                                                                         if constexpr (cut_has_vars) {
                                                                               double dnlcdf = 0.0;
                                                                               if (scaled_y > 2.9) {
                                                                                     const double t = 1.0 / (1.0 + 0.3275911 * scaled_y);
                                                                                     const double t2 = t * t;
                                                                                     const double t4 = std::pow(t, 4);
                                                                                     dnlcdf = stan::math::INV_SQRT_PI
                                                                                              / (std::exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                                                                                                 + 1.453152027 * t2 * t - 1.061405429 * t4);
                                                                               } else if (scaled_y > 2.5) {
                                                                                     const double t = scaled_y - 2.7;
                                                                                     const double t2 = t * t;
                                                                                     const double t4 = std::pow(t, 4);
                                                                                     dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                                                                                              - 0.008029540137 * t2 * t + 0.008232190507 * t4
                                                                                              - 0.005692364250 * t4 * t + 0.002399496363 * std::pow(t, 6);
                                                                               } else if (scaled_y > 2.1) {
                                                                                     const double t = scaled_y - 2.3;
                                                                                     const double t2 = t * t;
                                                                                     const double t4 = std::pow(t, 4);
                                                                                     dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                                                                                              - 0.03326906904 * t2 * t + 0.02482478940 * t4
                                                                                              - 0.009883071924 * t4 * t - 0.0002771362254 * std::pow(t, 6);
                                                                               } else if (scaled_y > 1.5) {
                                                                                     const double t = scaled_y - 1.85;
                                                                                     const double t2 = t * t;
                                                                                     const double t4 = std::pow(t, 4);
                                                                                     dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                                                                                              - 0.09274533184 * t2 * t + 0.03543327418 * t4
                                                                                              + 0.005644855518 * t4 * t - 0.01111434424 * std::pow(t, 6);
                                                                               } else if (scaled_y > 0.8) {
                                                                                     const double t = scaled_y - 1.15;
                                                                                     const double t2 = t * t;
                                                                                     const double t4 = std::pow(t, 4);
                                                                                     dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                                                                                              - 0.09748053605 * t2 * t - 0.04347986191 * t4
                                                                                              + 0.02182506378 * t4 * t + 0.01074751427 * std::pow(t, 6);
                                                                               } else if (scaled_y > 0.1) {
                                                                                     const double t = scaled_y - 0.45;
                                                                                     const double t2 = t * t;
                                                                                     const double t4 = std::pow(t, 4);
                                                                                     dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                                                                                              + 0.04700850676 * t2 * t - 0.03478651979 * t4
                                                                                              - 0.01772675404 * t4 * t + 0.0006577254811 * std::pow(t, 6);
                                                                               } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
                                                                                     const double t = 1.0 / (1.0 - 0.3275911 * scaled_y);
                                                                                     const double t2 = t * t;
                                                                                     const double t4 = std::pow(t, 4);
                                                                                     dnlcdf = 2.0 * stan::math::INV_SQRT_PI
                                                                                              / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                                                                                                 - 1.453152027 * t4 + 1.061405429 * t4 * t);
                                                                                     if (scaled_y < -29.0) {
                                                                                           dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y - 4.2919418242931700;
                                                                                     } else if (scaled_y < -17.0) {
                                                                                           dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2
                                                                                                     - 0.0860505264736028 * scaled_y - 1.252783383752970;
                                                                                     } else if (scaled_y < -7.0) {
                                                                                           dnlcdf += 0.000471585349920831 * x2 * scaled_y + 0.0296839305424034 * x2
                                                                                                     + 0.207402143352332 * scaled_y + 0.425316974683324;
                                                                                     } else if (scaled_y < -3.9) {
                                                                                           dnlcdf += -0.0006972280656443 * x2 * scaled_y + 0.0068218494628567 * x2
                                                                                                     + 0.0585761964460277 * scaled_y + 0.1034397670201370;
                                                                                     } else if (scaled_y < -2.1) {
                                                                                           dnlcdf += -0.0018742199480885 * x2 * scaled_y - 0.0097119598291202 * x2
                                                                                                     - 0.0170137970924080 * scaled_y - 0.0100428567412041;
                                                                                     }
                                                                               } else {
                                                                                     dnlcdf = stan::math::positive_infinity();
                                                                               }
                                                                               deriv_cur = dnlcdf * stan::math::INV_SQRT_TWO;
                                                                         }
                                                                         if (t_idx == 0) {
                                                                               a = lcdf_cur;
                                                                               g_a = deriv_cur;
                                                                         } else {
                                                                               b_val = lcdf_cur;
                                                                               g_b = deriv_cur;
                                                                         }
                                                                   }
                                                                   if (y_i == 1) {
                                                                         chunk_lp += a;
                                                                         if constexpr (cut_has_vars) cut_o.partials[0] += g_a;
                                                                   } else if (y_i == K) {
                                                                         chunk_lp += a;
                                                                         if constexpr (cut_has_vars) cut_o.partials[K - 2] -= g_a;
                                                                   } else {
                                                                         chunk_lp += stan::math::log_diff_exp(a, b_val);
                                                                         if constexpr (cut_has_vars) {
                                                                               const double d_a = -1.0 / stan::math::expm1(b_val - a);
                                                                               const double d_b = -1.0 / stan::math::expm1(a - b_val);
                                                                               cut_o.partials[y_i - 1] += d_a * g_a;
                                                                               cut_o.partials[y_i - 2] += d_b * g_b;
                                                                         }
                                                                   }
                                                             }
                                                             logp_stream += chunk_lp;
                                                       })) {
                        if (!lambda_ok) {
                              stan::math::check_finite(function, "Location parameter", first_bad_lambda);
                        }
                        return stan::math::var(new node_of_streamed_ordered_probit_lpmf(logp_stream,
                                                                                        lambda_place,
                                                                                        N,
                                                                                        stream_chunk,
                                                                                        y_ptr,
                                                                                        y_sc,
                                                                                        K,
                                                                                        cut_vals,
                                                                                        cut_o,
                                                                                        cut_has_vars));
                  }
            }
      }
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
      //// (cut OP2 / SD23: pure-double chunk loop using exact Stock std_normal_lcdf + log_diff_exp callbacks, zero
      ////  nested tape and zero per-chunk variable-node room carves; old nested-tape loop kept below under #if 0)
      constexpr bool op2_need_deriv = lambda_has_vars || cut_has_vars;
      static const double log_max_dbl = std::log(std::numeric_limits<double>::max());
      for (long s = 0; s < N; s += rows_of_a_chunk) {
            const long e = std::min(N, s + rows_of_a_chunk);
            for (long i = s; i < e; i++) {
                  const long y_i = y_vec[i];
                  const long j = C_l > 1 ? i : 0;
                  const double lambda_i = lambda_o.value(i);
                  const double x0 = (y_i == 1) ? (cut_of(j, 0) - lambda_i) : ((y_i == K) ? (lambda_i - cut_of(j, K - 2)) : (cut_of(j, y_i - 1) - lambda_i));
                  const double x1 = (y_i == 1 || y_i == K) ? 0.0 : (cut_of(j, y_i - 2) - lambda_i);
                  const int n_args = (y_i == 1 || y_i == K) ? 1 : 2;
                  double a = 0.0;
                  double b_val = 0.0;
                  double g_a = 0.0;
                  double g_b = 0.0;
                  for (int t_idx = 0; t_idx < n_args; t_idx++) {
                        const double scaled_y = ((t_idx == 0) ? x0 : x1) * stan::math::INV_SQRT_TWO;
                        const double x2 = scaled_y * scaled_y;
                        double lcdf_cur = 0.0;
                        if (scaled_y > 0.0) {
                              lcdf_cur = stan::math::log1p(-0.5 * stan::math::erfc(scaled_y));
                              if (std::isnan(lcdf_cur)) lcdf_cur = 0.0;
                        } else if (scaled_y > -20.0) {
                              lcdf_cur = std::log(stan::math::erfc(-scaled_y)) + stan::math::LOG_HALF;
                        } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
                              const double x4 = std::pow(scaled_y, 4);
                              const double x6 = std::pow(scaled_y, 6);
                              const double x8 = std::pow(scaled_y, 8);
                              const double x10 = std::pow(scaled_y, 10);
                              const double temp_p = 0.000658749161529837803157 + 0.0160837851487422766278 / x2
                                                    + 0.125781726111229246204 / x4 + 0.360344899949804439429 / x6
                                                    + 0.305326634961232344035 / x8 + 0.0163153871373020978498 / x10;
                              const double temp_q = -0.00233520497626869185443 - 0.0605183413124413191178 / x2
                                                    - 0.527905102951428412248 / x4 - 1.87295284992346047209 / x6
                                                    - 2.56852019228982242072 / x8 - 1.0 / x10;
                              lcdf_cur = stan::math::LOG_HALF + std::log(stan::math::INV_SQRT_PI + (temp_p / temp_q) / x2)
                                         - std::log(-scaled_y) - x2;
                        } else {
                              lcdf_cur = stan::math::negative_infinity();
                        }
                        double deriv_cur = 0.0;
                        if constexpr (op2_need_deriv) {
                              double dnlcdf = 0.0;
                              if (scaled_y > 2.9) {
                                    const double t = 1.0 / (1.0 + 0.3275911 * scaled_y);
                                    const double t2 = t * t;
                                    const double t4 = std::pow(t, 4);
                                    dnlcdf = stan::math::INV_SQRT_PI
                                             / (std::exp(x2) - 0.254829592 + 0.284496736 * t - 1.421413741 * t2
                                                + 1.453152027 * t2 * t - 1.061405429 * t4);
                              } else if (scaled_y > 2.5) {
                                    const double t = scaled_y - 2.7;
                                    const double t2 = t * t;
                                    const double t4 = std::pow(t, 4);
                                    dnlcdf = 0.0003849882382 - 0.002079084702 * t + 0.005229340880 * t2
                                             - 0.008029540137 * t2 * t + 0.008232190507 * t4
                                             - 0.005692364250 * t4 * t + 0.002399496363 * std::pow(t, 6);
                              } else if (scaled_y > 2.1) {
                                    const double t = scaled_y - 2.3;
                                    const double t2 = t * t;
                                    const double t4 = std::pow(t, 4);
                                    dnlcdf = 0.002846135439 - 0.01310032351 * t + 0.02732189391 * t2
                                             - 0.03326906904 * t2 * t + 0.02482478940 * t4
                                             - 0.009883071924 * t4 * t - 0.0002771362254 * std::pow(t, 6);
                              } else if (scaled_y > 1.5) {
                                    const double t = scaled_y - 1.85;
                                    const double t2 = t * t;
                                    const double t4 = std::pow(t, 4);
                                    dnlcdf = 0.01849212058 - 0.06876280470 * t + 0.1099906382 * t2
                                             - 0.09274533184 * t2 * t + 0.03543327418 * t4
                                             + 0.005644855518 * t4 * t - 0.01111434424 * std::pow(t, 6);
                              } else if (scaled_y > 0.8) {
                                    const double t = scaled_y - 1.15;
                                    const double t2 = t * t;
                                    const double t4 = std::pow(t, 4);
                                    dnlcdf = 0.1585747034 - 0.3898677543 * t + 0.3515963775 * t2
                                             - 0.09748053605 * t2 * t - 0.04347986191 * t4
                                             + 0.02182506378 * t4 * t + 0.01074751427 * std::pow(t, 6);
                              } else if (scaled_y > 0.1) {
                                    const double t = scaled_y - 0.45;
                                    const double t2 = t * t;
                                    const double t4 = std::pow(t, 4);
                                    dnlcdf = 0.6245634904 - 0.9521866949 * t + 0.3986215682 * t2
                                             + 0.04700850676 * t2 * t - 0.03478651979 * t4
                                             - 0.01772675404 * t4 * t + 0.0006577254811 * std::pow(t, 6);
                              } else if (10.0 * std::log(std::fabs(scaled_y)) < log_max_dbl) {
                                    const double t = 1.0 / (1.0 - 0.3275911 * scaled_y);
                                    const double t2 = t * t;
                                    const double t4 = std::pow(t, 4);
                                    dnlcdf = 2.0 * stan::math::INV_SQRT_PI
                                             / (0.254829592 * t - 0.284496736 * t2 + 1.421413741 * t2 * t
                                                - 1.453152027 * t4 + 1.061405429 * t4 * t);
                                    if (scaled_y < -29.0) {
                                          dnlcdf += 0.0015065154280332 * x2 - 0.3993154819705530 * scaled_y - 4.2919418242931700;
                                    } else if (scaled_y < -17.0) {
                                          dnlcdf += 0.0001263257217272 * x2 * scaled_y + 0.0123586859488623 * x2
                                                    - 0.0860505264736028 * scaled_y - 1.252783383752970;
                                    } else if (scaled_y < -7.0) {
                                          dnlcdf += 0.000471585349920831 * x2 * scaled_y + 0.0296839305424034 * x2
                                                    + 0.207402143352332 * scaled_y + 0.425316974683324;
                                    } else if (scaled_y < -3.9) {
                                          dnlcdf += -0.0006972280656443 * x2 * scaled_y + 0.0068218494628567 * x2
                                                    + 0.0585761964460277 * scaled_y + 0.1034397670201370;
                                    } else if (scaled_y < -2.1) {
                                          dnlcdf += -0.0018742199480885 * x2 * scaled_y - 0.0097119598291202 * x2
                                                    - 0.0170137970924080 * scaled_y - 0.0100428567412041;
                                    }
                              } else {
                                    dnlcdf = stan::math::positive_infinity();
                              }
                              deriv_cur = dnlcdf * stan::math::INV_SQRT_TWO;
                        }
                        if (t_idx == 0) {
                              a = lcdf_cur;
                              g_a = deriv_cur;
                        } else {
                              b_val = lcdf_cur;
                              g_b = deriv_cur;
                        }
                  }
                  if (y_i == 1) {
                        logp_n += a;
                        if constexpr (lambda_has_vars) lambda_o.take_the_partial(i, -g_a);
                        if constexpr (cut_has_vars) cut_o.partials[j * (K - 1)] += g_a;
                  } else if (y_i == K) {
                        logp_n += a;
                        if constexpr (lambda_has_vars) lambda_o.take_the_partial(i, g_a);
                        if constexpr (cut_has_vars) cut_o.partials[j * (K - 1) + K - 2] -= g_a;
                  } else {
                        logp_n += stan::math::log_diff_exp(a, b_val);
                        if constexpr (op2_need_deriv) {
                              const double d_a = -1.0 / stan::math::expm1(b_val - a);
                              const double d_b = -1.0 / stan::math::expm1(a - b_val);
                              const double p_a = d_a * g_a;
                              const double p_b = d_b * g_b;
                              if constexpr (lambda_has_vars) lambda_o.take_the_partial(i, -p_a - p_b);
                              if constexpr (cut_has_vars) {
                                    cut_o.partials[j * (K - 1) + y_i - 1] += p_a;
                                    cut_o.partials[j * (K - 1) + y_i - 2] += p_b;
                              }
                        }
                  }
            }
      }
#if 0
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
#endif
      return one_value_of_two_lengths(logp_n, lambda_o, N, cut_o, C_l * (K - 1));

}

}  // namespace chunked_functions
}  // namespace nico
