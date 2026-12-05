#pragma once
//// loglogistic_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/loglogistic_lpdf.hpp, term for term and in its order, written into the
//// store of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/loglogistic_lpdf_declared.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut SD9: streaming vari node for loglogistic_lpdf(y_const, alpha_held, beta_scalar) over a pure-numbers held alpha
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281642L same size in forward &
////  reverse, zero O(R) stores)
class node_of_streamed_loglogistic_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double beta_val_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_loglogistic_lpdf_alpha(const double value,
                                              const long alpha_place,
                                              const long R,
                                              const long rows_of_a_chunk,
                                              const double* const y_ptr,
                                              const double y_scalar,
                                              const double beta_val,
                                              stan::math::vari* const beta_vi,
                                              const double d_beta)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            beta_val_(beta_val),
            beta_vi_(beta_vi),
            d_beta_(d_beta) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (beta_vi_ != nullptr) {
                  beta_vi_->adj_ += seed * d_beta_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const work
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281642L>>(3 * chunk_cap).data();
            double* const u_buf = work;
            double* const e_buf = work + chunk_cap;
            const double beta_v = beta_val_;
            const double seed_beta = seed * beta_v;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> u_arr(u_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   const auto inv_alpha = alpha_v.inverse();
                                                   if (y_ptr_ != nullptr) {
                                                         u_arr = beta_v * (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m) * inv_alpha).log();
                                                   } else {
                                                         u_arr = beta_v * (y_sc * inv_alpha).log();
                                                   }
                                                   e_arr = (-u_arr.abs()).exp();
                                                   out = seed_beta * inv_alpha * (((u_arr > 0.0).select(1.0 - e_arr, e_arr - 1.0)) / (1.0 + e_arr));
                                             });

      }

};

//// (cut SD16: streaming vari node for loglogistic_lpdf(y_const, alpha_scalar, beta_held) over a pure-numbers held beta
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_loglogistic_lpdf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_loglogistic_lpdf_beta(const double value,
                                             const long beta_place,
                                             const long R,
                                             const long rows_of_a_chunk,
                                             const double* const y_ptr,
                                             const double y_scalar,
                                             const double alpha_val,
                                             stan::math::vari* const alpha_vi,
                                             const double d_alpha)
          : stan::math::vari(value),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            alpha_val_(alpha_val),
            alpha_vi_(alpha_vi),
            d_alpha_(d_alpha) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (alpha_vi_ != nullptr) {
                  alpha_vi_->adj_ += seed * d_alpha_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double inv_alpha = 1.0 / alpha_val_;
            const double log_alpha = std::log(alpha_val_);
            const double log_r_sc = y_ptr_ == nullptr ? (std::log(y_scalar_) - log_alpha) : 0.0;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const work
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281642L>>(3 * chunk_cap).data();
            double* const log_r_buf = work;
            double* const u_buf = work + chunk_cap;
            double* const e_buf = work + 2 * chunk_cap;
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> u_arr(u_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   if (y_ptr_ != nullptr) {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>> log_r_arr(log_r_buf, m);
                                                         log_r_arr = (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m) * inv_alpha).log();
                                                         u_arr = beta_v * log_r_arr;
                                                         e_arr = (-u_arr.abs()).exp();
                                                         const auto t_arr = ((u_arr > 0.0).select(1.0 - e_arr, e_arr - 1.0)) / (1.0 + e_arr);
                                                         out = seed * (beta_v.inverse() - log_r_arr * t_arr);
                                                   } else {
                                                         u_arr = beta_v * log_r_sc;
                                                         e_arr = (-u_arr.abs()).exp();
                                                         const auto t_arr = ((u_arr > 0.0).select(1.0 - e_arr, e_arr - 1.0)) / (1.0 + e_arr);
                                                         out = seed * (beta_v.inverse() - log_r_sc * t_arr);
                                                   }
                                             });

      }

};

//// (cut SD30: TH2 streaming vari node for loglogistic_lpdf(y_const, alpha_held, beta_held) over two pure-numbers held
////  DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_loglogistic_lpdf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_loglogistic_lpdf_alpha_beta(const double value,
                                                   const long alpha_place,
                                                   const long beta_place,
                                                   const long R,
                                                   const long rows_of_a_chunk,
                                                   const double* const y_ptr,
                                                   const double y_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const work
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281642L>>(3 * chunk_cap).data();
            double* const log_r_buf = work;
            double* const u_buf = work + chunk_cap;
            double* const e_buf = work + 2 * chunk_cap;
            const auto on_chunk = [seed, y_ptr, y_sc, log_r_buf, u_buf, e_buf](const long b,
                                                                               const long m,
                                                                               const double* const alpha_vals,
                                                                               double* const alpha_adjs,
                                                                               const double* const beta_vals,
                                                                               double* const beta_adjs) {
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(alpha_vals, m);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(beta_vals, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> log_r_arr(log_r_buf, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> u_arr(u_buf, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                  const auto inv_a = alpha_v.inverse();
                  if (y_ptr != nullptr) {
                        log_r_arr = (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, m) * inv_a).log();
                  } else {
                        log_r_arr = (y_sc * inv_a).log();
                  }
                  u_arr = beta_v * log_r_arr;
                  e_arr = (-u_arr.abs()).exp();
                  const auto t_arr = ((u_arr > 0.0).select(1.0 - e_arr, e_arr - 1.0)) / (1.0 + e_arr);
                  Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_adjs, m) = seed * (beta_v * inv_a) * t_arr;
                  Eigen::Map<Eigen::Array<double, -1, 1>>(beta_adjs, m) = seed * (beta_v.inverse() - log_r_arr * t_arr);
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> loglogistic_lpdf_by_chunks(const T_y& y,
                                                                      const T_scale& alpha,
                                                                      const T_shape& beta) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::pow;
      static constexpr const char* function = "loglogistic_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", alpha, "Shape parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut SD9: Task 20b O(chunk_size) streaming path for loglogistic_lpdf(y_const, alpha_held, beta_scalar))
      constexpr bool sd9_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd9_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                    && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                    && stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const work
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281642L>>(3 * chunk_cap).data();
                  double* const y_div_alpha_buf = work;
                  double* const pow_buf = work + chunk_cap;
                  double* const log_alpha_buf = work + 2 * chunk_cap;
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd9_beta_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd9_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd9_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                        }
                  }
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  const double beta_m1 = beta_val - 1.0;
                  const double log_beta = beta_ok ? std::log(beta_val) : 0.0;
                  const double inv_beta = beta_ok ? (1.0 / beta_val) : 0.0;
                  const double log_y_scalar = (sd9_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  constexpr bool sd9_alpha_beta_summand = include_summand<propto, T_scale, T_shape>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_body = 0.0;
                  double sum_alpha_beta = 0.0;
                  double d_beta = 0.0;
                  bool every_row_checks = beta_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(vals, m);
                                                             const bool alpha_ok = ((alpha_v > 0.0) && (alpha_v < inf)).all();
                                                             if (!alpha_ok && !has_bad_alpha) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && vals[k] < inf)) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd9_y_is_scalar) {
                                                                   y_ok = (y_sc > 0.0 && y_sc < inf);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v > 0.0) && (y_v < inf)).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] > 0.0 && y_ptr[b + k] < inf)) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             if (!y_ok || !alpha_ok || !beta_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_r_arr(y_div_alpha_buf, m);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(pow_buf, m);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_alpha_arr(log_alpha_buf, m);
                                                             log_alpha_arr = alpha_v.log();
                                                             if constexpr (sd9_y_is_scalar) {
                                                                   log_r_arr = log_y_scalar - log_alpha_arr;
                                                                   const auto u = beta_val * log_r_arr;
                                                                   e_arr = (-u.abs()).exp();
                                                                   sum_body += (beta_m1 * log_y_scalar - 2.0 * (u.cwiseMax(0.0) + e_arr.log1p())).sum();
                                                                   if constexpr (sd9_alpha_beta_summand) {
                                                                         sum_alpha_beta += (log_beta - beta_val * log_alpha_arr).sum();
                                                                   }
                                                                   if constexpr (sd9_beta_has_vars) {
                                                                         const auto t_arr = ((u > 0.0).select(1.0 - e_arr, e_arr - 1.0)) / (1.0 + e_arr);
                                                                         d_beta += (inv_beta - log_r_arr * t_arr).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   log_r_arr = y_v.log() - log_alpha_arr;
                                                                   const auto u = beta_val * log_r_arr;
                                                                   e_arr = (-u.abs()).exp();
                                                                   sum_body += (beta_m1 * (log_r_arr + log_alpha_arr) - 2.0 * (u.cwiseMax(0.0) + e_arr.log1p())).sum();
                                                                   if constexpr (sd9_alpha_beta_summand) {
                                                                         sum_alpha_beta += (log_beta - beta_val * log_alpha_arr).sum();
                                                                   }
                                                                   if constexpr (sd9_beta_has_vars) {
                                                                         const auto t_arr = ((u > 0.0).select(1.0 - e_arr, e_arr - 1.0)) / (1.0 + e_arr);
                                                                         d_beta += (inv_beta - log_r_arr * t_arr).sum();
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_positive_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_alpha);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Shape parameter", beta_val);
                              }
                        }
                        double logp = sum_body;
                        if constexpr (sd9_alpha_beta_summand) {
                              logp += sum_alpha_beta;
                        }
                        return stan::math::var(new node_of_streamed_loglogistic_lpdf_alpha(logp,
                                                                                           held_place,
                                                                                           R,
                                                                                           stream_chunk,
                                                                                           y_ptr,
                                                                                           y_sc,
                                                                                           beta_val,
                                                                                           beta_vi,
                                                                                           d_beta));
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(beta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd16_alpha_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd16_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd16_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double inv_alpha = alpha_ok ? (1.0 / alpha_val) : 0.0;
                  const double log_alpha = alpha_ok ? std::log(alpha_val) : 0.0;
                  const double log_y_scalar = (sd9_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  constexpr bool sd16_alpha_beta_summand = include_summand<propto, T_scale, T_shape>::value;
                  double sum_body = 0.0;
                  double sum_alpha_beta = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const work
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281642L>>(3 * chunk_cap).data();
                  double* const log_y_buf = work;
                  double* const u_buf = work + chunk_cap;
                  double* const e_buf = work + 2 * chunk_cap;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0L; k < m; k += 1L) {
                                                                   const double beta_k = vals[k];
                                                                   if ((beta_k > 0.0 && std::isfinite(beta_k)) == false) {
                                                                         chunk_ok = false;
                                                                         if (has_bad_beta == false) {
                                                                               has_bad_beta = true;
                                                                               first_bad_beta = beta_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if ((y_k > 0.0 && std::isfinite(y_k)) == false) {
                                                                         chunk_ok = false;
                                                                         if (has_bad_y == false) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                             }
                                                             if ((chunk_ok == false) || (alpha_ok == false)) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> u_arr(u_buf, m);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                                                             if constexpr (sd9_y_is_scalar) {
                                                                   u_arr = beta_v * (log_y_scalar - log_alpha);
                                                                   e_arr = (-u_arr.abs()).exp();
                                                                   sum_body += ((beta_v - 1.0) * log_y_scalar - 2.0 * (u_arr.cwiseMax(0.0) + e_arr.log1p())).sum();
                                                             } else {
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_y_arr(log_y_buf, m);
                                                                   log_y_arr = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, m).log();
                                                                   u_arr = beta_v * (log_y_arr - log_alpha);
                                                                   e_arr = (-u_arr.abs()).exp();
                                                                   sum_body += ((beta_v - 1.0) * log_y_arr - 2.0 * (u_arr.cwiseMax(0.0) + e_arr.log1p())).sum();
                                                             }
                                                             if constexpr (sd16_alpha_beta_summand) {
                                                                   sum_alpha_beta += (beta_v.log() - beta_v * log_alpha).sum();
                                                             }
                                                             if constexpr (sd16_alpha_has_vars) {
                                                                   const auto t_arr = ((u_arr > 0.0).select(1.0 - e_arr, e_arr - 1.0)) / (1.0 + e_arr);
                                                                   d_alpha += (beta_v * inv_alpha * t_arr).sum();
                                                             }
                                                       })) {
                        if (every_row_checks == false) {
                              if (has_bad_y) {
                                    stan::math::check_positive_finite(function, "Random variable", first_bad_y);
                              }
                              if (alpha_ok == false) {
                                    stan::math::check_positive_finite(function, "Scale parameter", alpha_val);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_beta);
                              }
                        }
                        if constexpr (include_summand<propto, T_y, T_scale, T_shape>::value == false) {
                              return 0.0;
                        }
                        double logp = sum_body;
                        if constexpr (sd16_alpha_beta_summand) {
                              logp += sum_alpha_beta;
                        }
                        return stan::math::var(new node_of_streamed_loglogistic_lpdf_beta(logp, held_place, R, stream_chunk, y_ptr, y_sc, alpha_val, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && (stan::is_constant_all<T_scale>::value == false) && (stan::is_stan_scalar<std::decay_t<T_scale>>::value == false)
                           && (stan::is_constant_all<T_shape>::value == false) && (stan::is_stan_scalar<std::decay_t<T_shape>>::value == false)) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && (::nico::auto_chunking::is_on_the_stack(&y) == false)
                               && (::nico::auto_chunking::is_on_the_stack(y.data()) == false);
                  }
            }();
            long alpha_place = -1;
            long beta_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(beta, R, beta_place)
                && alpha_place != beta_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const work
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281642L>>(3 * chunk_cap).data();
                  double* const log_a_buf = work;
                  double* const u_buf = work + chunk_cap;
                  double* const e_buf = work + 2 * chunk_cap;
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double log_y_scalar = (sd9_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  constexpr bool sd30_alpha_beta_summand = include_summand<propto, T_scale, T_shape>::value;
                  double sum_body = 0.0;
                  double sum_alpha_beta = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const alpha_vals,
                                            const double* const beta_vals) {
                        bool chunk_ok = true;
                        for (long k = 0L; k < m; k += 1L) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if ((y_k > 0.0 && std::isfinite(y_k)) == false) {
                                    chunk_ok = false;
                                    if (has_bad_y == false) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              }
                              if ((a_k > 0.0 && std::isfinite(a_k)) == false) {
                                    chunk_ok = false;
                                    if (has_bad_alpha == false) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                              if ((b_k > 0.0 && std::isfinite(b_k)) == false) {
                                    chunk_ok = false;
                                    if (has_bad_beta == false) {
                                          has_bad_beta = true;
                                          first_bad_beta = b_k;
                                    }
                              }
                        }
                        if (chunk_ok == false) {
                              every_row_checks = false;
                              return;
                        }
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(alpha_vals, m);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(beta_vals, m);
                        Eigen::Map<Eigen::Array<double, -1, 1>> log_a_arr(log_a_buf, m);
                        Eigen::Map<Eigen::Array<double, -1, 1>> u_arr(u_buf, m);
                        Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                        log_a_arr = alpha_v.log();
                        if constexpr (sd9_y_is_scalar) {
                              u_arr = beta_v * (log_y_scalar - log_a_arr);
                              e_arr = (-u_arr.abs()).exp();
                              sum_body += ((beta_v - 1.0) * log_y_scalar - 2.0 * (u_arr.cwiseMax(0.0) + e_arr.log1p())).sum();
                        } else {
                              const auto log_y_expr = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, m).log();
                              e_arr = log_y_expr;
                              u_arr = beta_v * (e_arr - log_a_arr);
                              sum_body += ((beta_v - 1.0) * e_arr).sum();
                              e_arr = (-u_arr.abs()).exp();
                              sum_body -= 2.0 * (u_arr.cwiseMax(0.0) + e_arr.log1p()).sum();
                        }
                        if constexpr (sd30_alpha_beta_summand) {
                              sum_alpha_beta += (beta_v.log() - beta_v * log_a_arr).sum();
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_positive_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_alpha);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_scale, T_shape>::value) {
                              return 0.0;
                        }
                        double logp = sum_body;
                        if constexpr (sd30_alpha_beta_summand) {
                              logp += sum_alpha_beta;
                        }
                        return stan::math::var(new node_of_streamed_loglogistic_lpdf_alpha_beta(logp,
                                                                                                alpha_place,
                                                                                                beta_place,
                                                                                                R,
                                                                                                stream_chunk,
                                                                                                y_ptr,
                                                                                                y_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>()
          + bytes_of_a_row_of<T_shape>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value);
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_shape>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; the alpha, beta summand of scalars
      ////  only is Stan's one value N * (...) / N_alpha_beta)
      constexpr bool alpha_beta_summand = include_summand<propto, T_scale, T_shape>::value;
      const double N = static_cast<double>(R);
      const double N_alpha_beta = static_cast<double>(stan::math::max_size(alpha, beta));
      double sum_beta_minus_one_log_y_minus_two_log_log1_arg = 0.0;
      double sum_alpha_beta = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of loglogistic_lpdf on each chunk, term for term and in its order: inv_alpha,
      ////  y_div_alpha, y_div_alpha_pow_beta, log1_arg, log_y, log_alpha, beta_minus_one; the sum of beta_minus_one
      ////  log_y - 2 log(log1_arg); the alpha, beta summand of a column; two_inv_log1_arg, y_pow_beta,
      ////  inv_alpha_pow_beta and the partials; its to_ref intermediates held in the one workspace of the chunks, taken
      ////  once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      constexpr bool alpha_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr bool beta_is_a_column = !stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      workspace_of_a_chunk w_inv_alpha, w_y_div_alpha, w_y_div_alpha_pow_beta, w_log1_arg, w_log_y, w_log_alpha;
      workspace_of_a_chunk w_beta_minus_one, w_two_inv_log1_arg, w_y_pow_beta, w_inv_alpha_pow_beta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y, alpha, beta positive finite)
            every_row_checks = every_row_checks && every_one_of((y_val > 0.0) && (y_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            const auto inv_alpha = w_inv_alpha.hold(1.0 / alpha_val, n);
            const auto y_div_alpha = w_y_div_alpha.hold(y_val * inv_alpha, n);
            const auto y_div_alpha_pow_beta = w_y_div_alpha_pow_beta.hold([&]() {
                  constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(y_div_alpha)>>::value;
                  constexpr bool b_num = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                  if constexpr (a_num && b_num) {
                        return std::pow(static_cast<double>(y_div_alpha), static_cast<double>(beta_val));
                  } else if constexpr (b_num) {
                        const double p = static_cast<double>(beta_val);
                        return y_div_alpha.unaryExpr([p](const double x) { return std::pow(x, p); });
                  } else if constexpr (a_num) {
                        const double base = static_cast<double>(y_div_alpha);
                        return beta_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                  } else {
                        return y_div_alpha.binaryExpr(beta_val, [](const double x, const double p) { return std::pow(x, p); });
                  }
            }(), n);
            const auto log1_arg = w_log1_arg.hold(1.0 + y_div_alpha_pow_beta, n);
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            const auto log_alpha = w_log_alpha.hold(log_of(alpha_val), n);
            const auto beta_minus_one = w_beta_minus_one.hold(beta_val - 1.0, n);
            sum_beta_minus_one_log_y_minus_two_log_log1_arg
                += sum_of_the_chunk(beta_minus_one * log_y - 2.0 * log_of(log1_arg), n);
            if constexpr (alpha_beta_summand && (alpha_is_a_column || beta_is_a_column)) {
                  sum_alpha_beta += sum_of_the_chunk(
                      N * (log_of(beta_val) - log_alpha - beta_minus_one * log_alpha) / N_alpha_beta, n);
            }
            if constexpr (y_has_vars || alpha_has_vars || beta_has_vars) {
                  if (y_takes_it_here || alpha_takes_it_here || beta_takes_it_here) {
                        const auto two_inv_log1_arg = w_two_inv_log1_arg.hold(2.0 * (1.0 / log1_arg), n);
                        if constexpr (y_has_vars || alpha_has_vars) {
                              if (y_takes_it_here || alpha_takes_it_here) {
                                    const auto y_pow_beta = w_y_pow_beta.hold([&]() {
                                          constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(y_val)>>::value;
                                          constexpr bool b_num = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                                          if constexpr (a_num && b_num) {
                                                return std::pow(static_cast<double>(y_val), static_cast<double>(beta_val));
                                          } else if constexpr (b_num) {
                                                const double p = static_cast<double>(beta_val);
                                                return y_val.unaryExpr([p](const double x) { return std::pow(x, p); });
                                          } else if constexpr (a_num) {
                                                const double base = static_cast<double>(y_val);
                                                return beta_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                                          } else {
                                                return y_val.binaryExpr(beta_val, [](const double x, const double p) { return std::pow(x, p); });
                                          }
                                    }(), n);
                                    //// (cut SQ1p: stock's to_ref_if (:113-115), the hold only when y and alpha have vars,
                                    ////  else pow's lazy lambda (no packets: a one-number y's or alpha's sum is sequential).
                                    ////  Before, the hold always, kept)
                                    // const auto inv_alpha_pow_beta
                                    //     = w_inv_alpha_pow_beta.hold(pow_of_loglogistic_lpdf(inv_alpha, beta_val), n);
                                    const auto inv_alpha_pow_beta = [&]() {
                                          constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(inv_alpha)>>::value;
                                          constexpr bool b_num = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                                          if constexpr (a_num && b_num) {
                                                return std::pow(static_cast<double>(inv_alpha), static_cast<double>(beta_val));
                                          } else if constexpr (b_num) {
                                                const double p = static_cast<double>(beta_val);
                                                if constexpr (y_has_vars && alpha_has_vars) {
                                                      return w_inv_alpha_pow_beta.hold(inv_alpha.unaryExpr([p](const double x) { return std::pow(x, p); }), n);
                                                } else {
                                                      return inv_alpha.unaryExpr([p](const double x) { return std::pow(x, p); });
                                                }
                                          } else if constexpr (a_num) {
                                                const double base = static_cast<double>(inv_alpha);
                                                if constexpr (y_has_vars && alpha_has_vars) {
                                                      return w_inv_alpha_pow_beta.hold(beta_val.unaryExpr([base](const double x) { return std::pow(base, x); }), n);
                                                } else {
                                                      return beta_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                                                }
                                          } else {
                                                if constexpr (y_has_vars && alpha_has_vars) {
                                                      return w_inv_alpha_pow_beta.hold(inv_alpha.binaryExpr(beta_val, [](const double x, const double p) { return std::pow(x, p); }), n);
                                                } else {
                                                      return inv_alpha.binaryExpr(beta_val, [](const double x, const double p) { return std::pow(x, p); });
                                                }
                                          }
                                    }();
                                    if constexpr (y_has_vars) {
                                          take_the_partials_of_the_chunk(y_o, s, n,
                                                                         beta_minus_one * (1.0 / y_val)
                                                                             - two_inv_log1_arg * (beta_val * inv_alpha_pow_beta)
                                                                                   * y_pow_beta * (1.0 / y_val));
                                    }
                                    if constexpr (alpha_has_vars) {
                                          take_the_partials_of_the_chunk(alpha_o, s, n,
                                                                         -beta_val * inv_alpha
                                                                             - two_inv_log1_arg * y_pow_beta * (-beta_val)
                                                                                   * inv_alpha_pow_beta * inv_alpha);
                                    }
                              }
                        }
                        if constexpr (beta_has_vars) {
                              take_the_partials_of_the_chunk(beta_o, s, n,
                                                             (1.0 * (1.0 / beta_val)) + log_y - log_alpha
                                                                 - two_inv_log1_arg * y_div_alpha_pow_beta
                                                                       * log_of(y_div_alpha));
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y, alpha, beta positive finite)
                  every_row_checks = every_row_checks && std::isfinite(y_i) && y_i > 0 && std::isfinite(alpha_i)
                      && alpha_i > 0 && std::isfinite(beta_i) && beta_i > 0;
                  const double inv_alpha_i = inv(alpha_i);
                  const double y_div_alpha_i = y_i * inv_alpha_i;
                  const double y_div_alpha_pow_beta_i = pow(y_div_alpha_i, beta_i);
                  const double log1_arg_i = 1 + y_div_alpha_pow_beta_i;
                  const double log_y_i = std::log(y_i);
                  const double log_alpha_i = std::log(alpha_i);
                  const double beta_minus_one_i = beta_i - 1.0;
                  //// (Stan: logp = sum(beta_minus_one * log_y - 2.0 * log(log1_arg)))
                  sum_beta_minus_one_log_y_minus_two_log_log1_arg
                      += beta_minus_one_i * log_y_i - 2.0 * std::log(log1_arg_i);
                  //// (Stan: logp += sum(N * (log(beta) - log_alpha - beta_minus_one * log_alpha) / N_alpha_beta))
                  if constexpr (alpha_beta_summand) {
                        if (alpha_o.is_a_column || beta_o.is_a_column) {
                              sum_alpha_beta += N * (std::log(beta_i) - log_alpha_i - beta_minus_one_i * log_alpha_i)
                                  / N_alpha_beta;
                        }
                  }
                  //// (Stan's partials: two_inv_log1_arg = 2.0 * inv(log1_arg); d/dy = beta_minus_one * inv_y
                  ////  - two_inv_log1_arg * (beta * inv_alpha_pow_beta) * y_pow_beta * inv_y; d/dalpha = -beta * inv_alpha
                  ////  - two_inv_log1_arg * y_pow_beta * (-beta) * inv_alpha_pow_beta * inv_alpha; d/dbeta = (1.0 * inv(beta))
                  ////  + log_y - log_alpha - two_inv_log1_arg * y_div_alpha_pow_beta * log(y_div_alpha))
                  if constexpr (y_has_vars || alpha_has_vars || beta_has_vars) {
                        const double two_inv_log1_arg_i = 2.0 * inv(log1_arg_i);
                        if constexpr (y_has_vars || alpha_has_vars) {
                              const double y_pow_beta_i = pow(y_i, beta_i);
                              const double inv_alpha_pow_beta_i = pow(inv_alpha_i, beta_i);
                              if constexpr (y_has_vars) {
                                    const double inv_y_i = inv(y_i);
                                    y_o.take_the_partial(i, beta_minus_one_i * inv_y_i
                                                                - two_inv_log1_arg_i * (beta_i * inv_alpha_pow_beta_i)
                                                                      * y_pow_beta_i * inv_y_i);
                              }
                              if constexpr (alpha_has_vars) {
                                    alpha_o.take_the_partial(i, -beta_i * inv_alpha_i
                                                                    - two_inv_log1_arg_i * y_pow_beta_i * (-beta_i)
                                                                          * inv_alpha_pow_beta_i * inv_alpha_i);
                              }
                        }
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i, (1.0 * inv(beta_i)) + log_y_i - log_alpha_i
                                                             - two_inv_log1_arg_i * y_div_alpha_pow_beta_i
                                                                   * std::log(y_div_alpha_i));
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(beta));
      }
      if constexpr (alpha_beta_summand) {
            if (!alpha_o.is_a_column && !beta_o.is_a_column) {
                  const double log_alpha = std::log(alpha_o.number);
                  sum_alpha_beta = N * (std::log(beta_o.number) - log_alpha - (beta_o.number - 1.0) * log_alpha)
                      / N_alpha_beta;
            }
      }
      double logp = sum_beta_minus_one_log_y_minus_two_log_log1_arg;
      if constexpr (alpha_beta_summand) logp += sum_alpha_beta;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of loglogistic_lpdf, as the chunk loop above takes them (prim/prob/loglogistic_lpdf.hpp
            ////  :116-137): two_inv_log1_arg = 2 / (1 + (y / alpha)^beta); (beta - 1) / y - two_inv_log1_arg beta
            ////  alpha^-beta y^beta / y for y, -beta / alpha + two_inv_log1_arg y^beta beta alpha^-beta / alpha for
            ////  alpha, 1 / beta + log y - log alpha - two_inv_log1_arg (y / alpha)^beta log(y / alpha) for beta; the
            ////  operands' values from their own records, nothing captured)
            //// (cut KL1llp: the lines run stock's to_ref sequence (:230-291) into the forward's own pieces, as CF1emn:
            ////  inv_alpha, y_div_alpha, y_div_alpha_pow_beta (Stan's std::pow on each element), log1_arg, beta_minus_one,
            ////  log_y and log_alpha (Eigen's log); two_inv_log1_arg = 2.0 * (1.0 / log1_arg), y_pow_beta and
            ////  inv_alpha_pow_beta stock's lazy expressions; y's line with stock's inv_y = 1.0 / y, beta's with Eigen's
            ////  log(y_div_alpha); y, alpha, beta in that order, each into its own room, a held column copied first into its
            ////  own room. The row loop of std::log before, kept below, no longer reached)
            const auto lines = [piece_of_inv_alpha = w_inv_alpha, piece_of_y_div_alpha = w_y_div_alpha, piece_of_y_div_alpha_pow_beta = w_y_div_alpha_pow_beta, piece_of_log1_arg = w_log1_arg, piece_of_log_y = w_log_y, piece_of_log_alpha = w_log_alpha, piece_of_beta_minus_one = w_beta_minus_one](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const beta_room = rooms[2];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (beta_r.is_a_column && m > 0) (void)beta_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool beta_is_held_here = beta_r.is_a_column && beta_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!alpha_is_held_here || alpha_room != nullptr)
                                                   && (!beta_is_held_here || beta_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || alpha_room != nullptr || beta_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("loglogistic_lpdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        if (beta_is_held_here) {
                              for (long i = 0; i < m; i++) beta_room[i] = beta_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_alpha = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        const double* const values_of_beta = beta_is_held_here ? beta_room : beta_r.plain_values + (beta_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("loglogistic_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& beta_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val * alpha_val + beta_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("loglogistic_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_alpha = into_its_piece(piece_of_inv_alpha, 1.0 / alpha_val);
                                    const auto y_div_alpha = into_its_piece(piece_of_y_div_alpha, y_val * inv_alpha);
                                    const auto y_div_alpha_pow_beta = into_its_piece(piece_of_y_div_alpha_pow_beta, [&]() {
                                          constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(y_div_alpha)>>::value;
                                          constexpr bool b_num = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                                          if constexpr (a_num && b_num) {
                                                return std::pow(static_cast<double>(y_div_alpha), static_cast<double>(beta_val));
                                          } else if constexpr (b_num) {
                                                const double p = static_cast<double>(beta_val);
                                                return y_div_alpha.unaryExpr([p](const double x) { return std::pow(x, p); });
                                          } else if constexpr (a_num) {
                                                const double base = static_cast<double>(y_div_alpha);
                                                return beta_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                                          } else {
                                                return y_div_alpha.binaryExpr(beta_val, [](const double x, const double p) { return std::pow(x, p); });
                                          }
                                    }());
                                    const auto log1_arg = into_its_piece(piece_of_log1_arg, 1.0 + y_div_alpha_pow_beta);
                                    const auto two_inv_log1_arg = 2.0 * (1.0 / log1_arg);
                                    //// (cut KL1llp b: log_y and log_alpha held before any room is written, as a held y or
                                    ////  alpha is read from its own room)
                                    const bool beta_takes_its_line = beta_room != nullptr;
                                    //// (stock's to_ref_if, taken at run time as hold_if: written into its piece only when
                                    ////  beta's line is asked; a number stays a number)
                                    const auto into_its_piece_if = [&](const bool take, const workspace_of_a_chunk& piece, const auto& e) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                                return static_cast<double>(e);
                                          } else {
                                                if (take) return into_its_piece(piece, e);
                                                return array_of_a_chunk(piece.place, m);
                                          }
                                    };
                                    const auto log_y = into_its_piece_if(beta_takes_its_line, piece_of_log_y, log_of(y_val));
                                    const auto log_alpha = into_its_piece_if(beta_takes_its_line, piece_of_log_alpha, log_of(alpha_val));
                                    if (y_room != nullptr || alpha_room != nullptr) {
                                          const auto y_pow_beta = [&]() {
                                                constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(y_val)>>::value;
                                                constexpr bool b_num = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                                                if constexpr (a_num && b_num) {
                                                      return std::pow(static_cast<double>(y_val), static_cast<double>(beta_val));
                                                } else if constexpr (b_num) {
                                                      const double p = static_cast<double>(beta_val);
                                                      return y_val.unaryExpr([p](const double x) { return std::pow(x, p); });
                                                } else if constexpr (a_num) {
                                                      const double base = static_cast<double>(y_val);
                                                      return beta_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                                                } else {
                                                      return y_val.binaryExpr(beta_val, [](const double x, const double p) { return std::pow(x, p); });
                                                }
                                          }();
                                          const auto inv_alpha_pow_beta = [&]() {
                                                constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(inv_alpha)>>::value;
                                                constexpr bool b_num = std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value;
                                                if constexpr (a_num && b_num) {
                                                      return std::pow(static_cast<double>(inv_alpha), static_cast<double>(beta_val));
                                                } else if constexpr (b_num) {
                                                      const double p = static_cast<double>(beta_val);
                                                      return inv_alpha.unaryExpr([p](const double x) { return std::pow(x, p); });
                                                } else if constexpr (a_num) {
                                                      const double base = static_cast<double>(inv_alpha);
                                                      return beta_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                                                } else {
                                                      return inv_alpha.binaryExpr(beta_val, [](const double x, const double p) { return std::pow(x, p); });
                                                }
                                          }();
                                          //// (cut KL1llp c: alpha's line first, as it reads y_pow_beta of y, which a held y has
                                          ////  in its own room until y's line writes it)
                                          if (alpha_room != nullptr) {
                                                partials_of_a_chunk(alpha_room, m) = -beta_val * inv_alpha - two_inv_log1_arg * y_pow_beta * (-beta_val) * inv_alpha_pow_beta * inv_alpha;
                                          }
                                          if (y_room != nullptr) {
                                                const auto beta_minus_one = into_its_piece(piece_of_beta_minus_one, beta_val - 1.0);
                                                partials_of_a_chunk(y_room, m) = beta_minus_one * (1.0 / y_val) - two_inv_log1_arg * (beta_val * inv_alpha_pow_beta) * y_pow_beta * (1.0 / y_val);
                                          }
                                    }
                                    if (beta_takes_its_line) {
                                          partials_of_a_chunk(beta_room, m) = (1.0 * (1.0 / beta_val)) + log_y - log_alpha - two_inv_log1_arg * y_div_alpha_pow_beta * log_of(y_div_alpha);
                                    }
                              }
                        };
                        const auto with_beta = [&](const auto& y_val, const auto& alpha_val) {
                              if (beta_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, alpha_val, array_of_a_chunk(values_of_beta, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, alpha_val, beta_r.value(s));
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val) {
                              if (alpha_r.is_a_column) {
                                    with_beta(y_val, array_of_a_chunk(values_of_alpha, m));
                              } else {
                                    with_beta(y_val, alpha_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_alpha(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_alpha(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double y_dbl = y_r.value(n);
                        const double alpha_dbl = alpha_r.value(n);
                        const double beta_dbl = beta_r.value(n);
                        const double inv_alpha = 1.0 / alpha_dbl;
                        const double y_div_alpha = y_dbl * inv_alpha;
                        const double y_div_alpha_pow_beta = std::pow(y_div_alpha, beta_dbl);
                        const double two_inv_log1_arg = 2.0 / (1.0 + y_div_alpha_pow_beta);
                        const double y_pow_beta = std::pow(y_dbl, beta_dbl);
                        const double inv_alpha_pow_beta = std::pow(inv_alpha, beta_dbl);
                        if (y_room != nullptr) y_room[n - s] = (beta_dbl - 1.0) / y_dbl - two_inv_log1_arg * (beta_dbl * inv_alpha_pow_beta) * y_pow_beta / y_dbl;
                        if (alpha_room != nullptr) alpha_room[n - s] = -beta_dbl * inv_alpha - two_inv_log1_arg * y_pow_beta * (-beta_dbl) * inv_alpha_pow_beta * inv_alpha;
                        if (beta_room != nullptr) beta_room[n - s] = 1.0 / beta_dbl + std::log(y_dbl) - std::log(alpha_dbl) - two_inv_log1_arg * y_div_alpha_pow_beta * std::log(y_div_alpha);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
