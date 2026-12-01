#pragma once
//// beta_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/beta_lpdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut SD11: streaming vari node for beta_lpdf(y_const, alpha_held, beta_scalar) over a pure-numbers held alpha DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double beta_val_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_beta_lpdf_alpha(const double value,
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
            const double beta_v = beta_val_;
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(vals, m);
                                                   const auto digamma_ab
                                                       = (alpha_v + beta_v).unaryExpr([](const double x) { return stan::math::digamma(x); });
                                                   const auto digamma_a
                                                       = alpha_v.unaryExpr([](const double x) { return stan::math::digamma(x); });
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (y_v.log() + digamma_ab - digamma_a);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (log_y_sc + digamma_ab - digamma_a);
                                                   }
                                             });

      }

};

//// (cut SD13: streaming vari node for beta_lpdf(y_const, alpha_scalar, beta_held) over a pure-numbers held beta DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_lpdf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_beta_lpdf_beta(const double value,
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
            const double alpha_v = alpha_val_;
            const double log1m_y_sc = y_ptr_ == nullptr ? stan::math::log1m(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                   const auto digamma_ab
                                                       = (alpha_v + beta_v).unaryExpr([](const double x) { return stan::math::digamma(x); });
                                                   const auto digamma_b
                                                       = beta_v.unaryExpr([](const double x) { return stan::math::digamma(x); });
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         const auto log1m_y = (-y_v).unaryExpr([](const double x) { return std::log1p(x); });
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (log1m_y + digamma_ab - digamma_b);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (log1m_y_sc + digamma_ab - digamma_b);
                                                   }
                                             });

      }

};

//// (cut SD24: TH2 streaming vari node for beta_lpdf(y_const, alpha_held, beta_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_lpdf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_beta_lpdf_alpha_beta(const double value,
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
            const double log_y_sc = y_ptr == nullptr ? std::log(y_sc) : 0.0;
            const double log1m_y_sc = y_ptr == nullptr ? stan::math::log1m(y_sc) : 0.0;
            const auto on_chunk = [seed, y_ptr, y_sc, log_y_sc, log1m_y_sc](const long b,
                                                                            const long m,
                                                                            const double* const alpha_vals,
                                                                            double* const alpha_adjs,
                                                                            const double* const beta_vals,
                                                                            double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double a_k = alpha_vals[k];
                        const double b_k = beta_vals[k];
                        const double dig_ab = stan::math::digamma(a_k + b_k);
                        const double log_y_k = y_ptr != nullptr ? std::log(y_k) : log_y_sc;
                        const double log1m_y_k = y_ptr != nullptr ? std::log1p(-y_k) : log1m_y_sc;
                        alpha_adjs[k] = seed * (log_y_k + dig_ab - stan::math::digamma(a_k));
                        beta_adjs[k] = seed * (log1m_y_k + dig_ab - stan::math::digamma(b_k));
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_scale_succ, typename T_scale_fail>
stan::return_type_t<T_y, T_scale_succ, T_scale_fail> beta_lpdf_by_chunks(const T_y& y,
                                                                         const T_scale_succ& alpha,
                                                                         const T_scale_fail& beta) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lgamma;
      using stan::math::log1m;
      static constexpr const char* function = "beta_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "First shape parameter", alpha,
                                         "Second shape parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut SD11: Task 20b O(chunk_size) streaming path for beta_lpdf(y_const, alpha_held, beta_scalar))
      constexpr bool sd11_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd11_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd11_y_is_scalar || sd11_y_is_contig_double)
                    && !stan::is_constant_all<T_scale_succ>::value && !stan::is_stan_scalar<std::decay_t<T_scale_succ>>::value
                    && stan::is_stan_scalar<std::decay_t<T_scale_fail>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd11_y_is_scalar) {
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
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd11_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd11_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd11_beta_has_vars = !stan::is_constant_all<T_scale_fail>::value;
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd11_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd11_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                        }
                  }
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  constexpr bool sd11_alpha_summand = include_summand<propto, T_scale_succ>::value;
                  constexpr bool sd11_beta_summand = include_summand<propto, T_scale_fail>::value;
                  constexpr bool sd11_y_alpha_summand = include_summand<propto, T_y, T_scale_succ>::value;
                  constexpr bool sd11_y_beta_summand = include_summand<propto, T_y, T_scale_fail>::value;
                  constexpr bool sd11_alpha_beta_summand = include_summand<propto, T_scale_succ, T_scale_fail>::value;
                  const double lgamma_beta = (sd11_beta_summand && beta_ok) ? lgamma(beta_val) : 0.0;
                  const double digamma_beta = (sd11_beta_has_vars && beta_ok) ? digamma(beta_val) : 0.0;
                  const double log_y_scalar = (sd11_y_is_scalar && y_sc >= 0.0 && y_sc <= 1.0) ? std::log(y_sc) : 0.0;
                  const double log1m_y_scalar
                      = (sd11_y_is_scalar && (sd11_y_beta_summand || sd11_beta_has_vars) && y_sc >= 0.0 && y_sc <= 1.0) ? log1m(y_sc) : 0.0;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_lgamma_alpha = 0.0;
                  double sum_alpha_log_y = 0.0;
                  double sum_log1m_y = 0.0;
                  double sum_lgamma_alpha_beta = 0.0;
                  double sum_digamma_alpha_beta = 0.0;
                  bool every_row_checks = beta_ok;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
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
                                                             if constexpr (sd11_y_is_scalar) {
                                                                   y_ok = (y_sc >= 0.0 && y_sc <= 1.0);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v >= 0.0) && (y_v <= 1.0)).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] >= 0.0 && y_ptr[b + k] <= 1.0)) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             if (!alpha_ok || !beta_ok || !y_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if constexpr (sd11_alpha_summand) {
                                                                   add_the_sum_of_the_chunk(sum_lgamma_alpha,
                                                                                            alpha_v.unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                                                            m);
                                                             }
                                                             if constexpr (sd11_y_is_scalar) {
                                                                   if constexpr (sd11_y_alpha_summand) {
                                                                         sum_alpha_log_y += ((alpha_v - 1.0) * log_y_scalar).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   if constexpr (sd11_y_alpha_summand) {
                                                                         sum_alpha_log_y += ((alpha_v - 1.0) * y_v.log()).sum();
                                                                   }
                                                                   if constexpr (sd11_y_beta_summand || sd11_beta_has_vars) {
                                                                         sum_log1m_y += (-y_v).unaryExpr([](const double x) { return std::log1p(x); }).sum();
                                                                   }
                                                             }
                                                             if constexpr (sd11_alpha_beta_summand) {
                                                                   add_the_sum_of_the_chunk(sum_lgamma_alpha_beta,
                                                                                            (alpha_v + beta_val).unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                                                            m);
                                                             }
                                                             if constexpr (sd11_beta_has_vars) {
                                                                   add_the_sum_of_the_chunk(sum_digamma_alpha_beta,
                                                                                            (alpha_v + beta_val).unaryExpr([](const double x) { return stan::math::digamma(x); }),
                                                                                            m);
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "First shape parameter", first_bad_alpha);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Second shape parameter", beta_val);
                              }
                              if (has_bad_y) {
                                    stan::math::check_bounded(function, "Random variable", first_bad_y, 0, 1);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        const double total_log1m_y = sd11_y_is_scalar ? (log1m_y_scalar * N_rows) : sum_log1m_y;
                        double logp = 0.0;
                        if constexpr (sd11_alpha_summand) {
                              logp -= sum_lgamma_alpha;
                        }
                        if constexpr (sd11_beta_summand) {
                              logp -= lgamma_beta * N_rows;
                        }
                        if constexpr (sd11_y_alpha_summand) {
                              logp += sum_alpha_log_y;
                        }
                        if constexpr (sd11_y_beta_summand) {
                              logp += (beta_val - 1.0) * total_log1m_y;
                        }
                        if constexpr (sd11_alpha_beta_summand) {
                              logp += sum_lgamma_alpha_beta;
                        }
                        double d_beta = 0.0;
                        if constexpr (sd11_beta_has_vars) {
                              d_beta = total_log1m_y + sum_digamma_alpha_beta - digamma_beta * N_rows;
                        }
                        return stan::math::var(new node_of_streamed_beta_lpdf_alpha(logp,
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
      } else if constexpr ((sd11_y_is_scalar || sd11_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_scale_succ>>::value
                           && !stan::is_constant_all<T_scale_fail>::value && !stan::is_stan_scalar<std::decay_t<T_scale_fail>>::value) {
            //// (cut SD13: Task 20b O(chunk_size) streaming path for beta_lpdf(y_const, alpha_scalar, beta_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd11_y_is_scalar) {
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
                        if constexpr (sd11_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd11_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd13_alpha_has_vars = !stan::is_constant_all<T_scale_succ>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd13_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd13_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  constexpr bool sd13_alpha_summand = include_summand<propto, T_scale_succ>::value;
                  constexpr bool sd13_beta_summand = include_summand<propto, T_scale_fail>::value;
                  constexpr bool sd13_y_alpha_summand = include_summand<propto, T_y, T_scale_succ>::value;
                  constexpr bool sd13_y_beta_summand = include_summand<propto, T_y, T_scale_fail>::value;
                  constexpr bool sd13_alpha_beta_summand = include_summand<propto, T_scale_succ, T_scale_fail>::value;
                  const double lgamma_alpha = (sd13_alpha_summand && alpha_ok) ? lgamma(alpha_val) : 0.0;
                  const double digamma_alpha = (sd13_alpha_has_vars && alpha_ok) ? digamma(alpha_val) : 0.0;
                  const double log_y_scalar
                      = (sd11_y_is_scalar && (sd13_y_alpha_summand || sd13_alpha_has_vars) && y_sc >= 0.0 && y_sc <= 1.0) ? std::log(y_sc) : 0.0;
                  const double log1m_y_scalar = (sd11_y_is_scalar && y_sc >= 0.0 && y_sc <= 1.0) ? log1m(y_sc) : 0.0;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_lgamma_beta = 0.0;
                  double sum_log_y = 0.0;
                  double sum_beta_log1m_y = 0.0;
                  double sum_lgamma_alpha_beta = 0.0;
                  double sum_digamma_alpha_beta = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                             const bool beta_ok = ((beta_v > 0.0) && (beta_v < inf)).all();
                                                             if (!beta_ok && !has_bad_beta) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && vals[k] < inf)) {
                                                                               has_bad_beta = true;
                                                                               first_bad_beta = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd11_y_is_scalar) {
                                                                   y_ok = (y_sc >= 0.0 && y_sc <= 1.0);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v >= 0.0) && (y_v <= 1.0)).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] >= 0.0 && y_ptr[b + k] <= 1.0)) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             if (!alpha_ok || !beta_ok || !y_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if constexpr (sd13_beta_summand) {
                                                                   add_the_sum_of_the_chunk(sum_lgamma_beta,
                                                                                            beta_v.unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                                                            m);
                                                             }
                                                             if constexpr (sd11_y_is_scalar) {
                                                                   if constexpr (sd13_y_beta_summand) {
                                                                         sum_beta_log1m_y += ((beta_v - 1.0) * log1m_y_scalar).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   if constexpr (sd13_y_alpha_summand || sd13_alpha_has_vars) {
                                                                         sum_log_y += y_v.log().sum();
                                                                   }
                                                                   if constexpr (sd13_y_beta_summand) {
                                                                         const auto log1m_y = (-y_v).unaryExpr([](const double x) { return std::log1p(x); });
                                                                         sum_beta_log1m_y += ((beta_v - 1.0) * log1m_y).sum();
                                                                   }
                                                             }
                                                             if constexpr (sd13_alpha_beta_summand) {
                                                                   add_the_sum_of_the_chunk(sum_lgamma_alpha_beta,
                                                                                            (alpha_val + beta_v).unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                                                            m);
                                                             }
                                                             if constexpr (sd13_alpha_has_vars) {
                                                                   add_the_sum_of_the_chunk(sum_digamma_alpha_beta,
                                                                                            (alpha_val + beta_v).unaryExpr([](const double x) { return stan::math::digamma(x); }),
                                                                                            m);
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "First shape parameter", alpha_val);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Second shape parameter", first_bad_beta);
                              }
                              if (has_bad_y) {
                                    stan::math::check_bounded(function, "Random variable", first_bad_y, 0, 1);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        const double total_log_y = sd11_y_is_scalar ? (log_y_scalar * N_rows) : sum_log_y;
                        double logp = 0.0;
                        if constexpr (sd13_alpha_summand) {
                              logp -= lgamma_alpha * N_rows;
                        }
                        if constexpr (sd13_beta_summand) {
                              logp -= sum_lgamma_beta;
                        }
                        if constexpr (sd13_y_alpha_summand) {
                              logp += (alpha_val - 1.0) * total_log_y;
                        }
                        if constexpr (sd13_y_beta_summand) {
                              logp += sum_beta_log1m_y;
                        }
                        if constexpr (sd13_alpha_beta_summand) {
                              logp += sum_lgamma_alpha_beta;
                        }
                        double d_alpha = 0.0;
                        if constexpr (sd13_alpha_has_vars) {
                              d_alpha = total_log_y + sum_digamma_alpha_beta - digamma_alpha * N_rows;
                        }
                        return stan::math::var(new node_of_streamed_beta_lpdf_beta(logp,
                                                                                   held_place,
                                                                                   R,
                                                                                   stream_chunk,
                                                                                   y_ptr,
                                                                                   y_sc,
                                                                                   alpha_val,
                                                                                   alpha_vi,
                                                                                   d_alpha));
                  }
            }
      } else if constexpr ((sd11_y_is_scalar || sd11_y_is_contig_double)
                           && !stan::is_constant_all<T_scale_succ>::value && !stan::is_stan_scalar<std::decay_t<T_scale_succ>>::value
                           && !stan::is_constant_all<T_scale_fail>::value && !stan::is_stan_scalar<std::decay_t<T_scale_fail>>::value) {
            //// (cut SD24: TH2 O(chunk_size) zero-scratch streaming path for beta_lpdf(y_const, alpha_held, beta_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd11_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long alpha_place = -1;
            long beta_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(beta, R, beta_place)
                && alpha_place != beta_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd11_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd11_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double log_y_scalar = (sd11_y_is_scalar && y_sc > 0.0 && y_sc < 1.0) ? std::log(y_sc) : 0.0;
                  const double log1m_y_scalar = (sd11_y_is_scalar && y_sc > 0.0 && y_sc < 1.0) ? log1m(y_sc) : 0.0;
                  constexpr bool sd24_alpha_summand = include_summand<propto, T_scale_succ>::value;
                  constexpr bool sd24_beta_summand = include_summand<propto, T_scale_fail>::value;
                  constexpr bool sd24_y_alpha_summand = include_summand<propto, T_y, T_scale_succ>::value;
                  constexpr bool sd24_y_beta_summand = include_summand<propto, T_y, T_scale_fail>::value;
                  constexpr bool sd24_alpha_beta_summand = include_summand<propto, T_scale_succ, T_scale_fail>::value;
                  double sum_lgamma_alpha = 0.0;
                  double sum_lgamma_beta = 0.0;
                  double sum_alpha_log_y = 0.0;
                  double sum_beta_log1m_y = 0.0;
                  double sum_lgamma_alpha_beta = 0.0;
                  bool every_row_checks = true;
                  bool has_boundary_y = false;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const alpha_vals,
                                            const double* const beta_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd11_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if (!(a_k > 0.0 && std::isfinite(a_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                              if (!(b_k > 0.0 && std::isfinite(b_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_beta) {
                                          has_bad_beta = true;
                                          first_bad_beta = b_k;
                                    }
                              }
                              if (!(y_k >= 0.0 && y_k <= 1.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (y_k == 0.0 || y_k == 1.0) {
                                    chunk_ok = false;
                                    has_boundary_y = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_alpha || has_bad_beta || has_bad_y) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd11_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if constexpr (sd24_alpha_summand) {
                                    sum_lgamma_alpha += lgamma(a_k);
                              }
                              if constexpr (sd24_beta_summand) {
                                    sum_lgamma_beta += lgamma(b_k);
                              }
                              if constexpr (sd24_y_alpha_summand) {
                                    const double log_y_k = sd11_y_is_scalar ? log_y_scalar : std::log(y_k);
                                    sum_alpha_log_y += (a_k - 1.0) * log_y_k;
                              }
                              if constexpr (sd24_y_beta_summand) {
                                    const double log1m_y_k = sd11_y_is_scalar ? log1m_y_scalar : std::log1p(-y_k);
                                    sum_beta_log1m_y += (b_k - 1.0) * log1m_y_k;
                              }
                              if constexpr (sd24_alpha_beta_summand) {
                                    sum_lgamma_alpha_beta += lgamma(a_k + b_k);
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "First shape parameter", first_bad_alpha);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Second shape parameter", first_bad_beta);
                              }
                              if (has_bad_y) {
                                    stan::math::check_bounded(function, "Random variable", first_bad_y, 0, 1);
                              }
                        }
                        if (!has_boundary_y) {
                              if constexpr (!include_summand<propto, T_y, T_scale_succ, T_scale_fail>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd24_alpha_summand) logp -= sum_lgamma_alpha;
                              if constexpr (sd24_beta_summand) logp -= sum_lgamma_beta;
                              if constexpr (sd24_y_alpha_summand) logp += sum_alpha_log_y;
                              if constexpr (sd24_y_beta_summand) logp += sum_beta_log1m_y;
                              if constexpr (sd24_alpha_beta_summand) logp += sum_lgamma_alpha_beta;
                              return stan::math::var(new node_of_streamed_beta_lpdf_alpha_beta(logp,
                                                                                               alpha_place,
                                                                                               beta_place,
                                                                                               R,
                                                                                               stream_chunk,
                                                                                               y_ptr,
                                                                                               y_sc));
                        }
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale_succ>()
          + bytes_of_a_row_of<T_scale_fail>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale_succ>>::value && !stan::is_constant_all<T_scale_succ>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale_fail>>::value && !stan::is_constant_all<T_scale_fail>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_scale_succ>()
                                         + number_column_copied_under_kind_3<T_scale_fail>();
      //// (kind 0 when columns_of_vars is at most 2: forward already has log_y and log1m_y hot in L1 per chunk, so
      ////  writing at most 16*R partials avoids re-reading 24*R (y, alpha, beta) and recomputing log, log1p and digamma
      ////  in reverse; keep kind 3 when all three columns are vars)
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
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_scale_succ>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale_fail>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / max_size(...))
      constexpr bool alpha_summand = include_summand<propto, T_scale_succ>::value;
      constexpr bool beta_summand = include_summand<propto, T_scale_fail>::value;
      constexpr bool y_alpha_summand = include_summand<propto, T_y, T_scale_succ>::value;
      constexpr bool y_beta_summand = include_summand<propto, T_y, T_scale_fail>::value;
      constexpr bool alpha_beta_summand = include_summand<propto, T_scale_succ, T_scale_fail>::value;
      double sum_lgamma_alpha = 0.0;
      double sum_lgamma_beta = 0.0;
      double sum_alpha_log_y = 0.0;
      double sum_beta_log1m_y = 0.0;
      double sum_lgamma_alpha_beta = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars, kind 3, read from the block at stride 1, on the block's
      ////  own main tape and in no open loop chunk: its partials go into the block's gradient in the forward, chunk by
      ////  chunk, its rows zeroed where first written as every writer's are, then added; its multiple 1, so at adjoint 1
      ////  the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : beta_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of beta_lpdf on each chunk, term for term: log_y = log(y), log1m_y = log1m(y) (its
      ////  value log1p(-y), not throwing before Stan's checks do), the column sums of lgamma(alpha), lgamma(beta),
      ////  (alpha - 1) log_y, (beta - 1) log1m_y and lgamma(alpha + beta), the partials (alpha - 1) / y + (beta - 1) /
      ////  (y - 1), log_y + digamma(alpha + beta) - digamma(alpha), log1m_y + digamma(alpha + beta) - digamma(beta);
      ////  its to_ref intermediates held in the one workspace of the chunks, taken once and reused for every chunk; a
      ////  summand of scalars only is worked out once after the chunks, as Stan's sum(...) * N / max_size(...))
      constexpr double infinity = std::numeric_limits<double>::infinity();
      constexpr bool y_is_a_column = !stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool alpha_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale_succ>>::value;
      constexpr bool beta_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale_fail>>::value;
      workspace_of_a_chunk w_log_y, w_log1m_y, w_digamma_alpha_beta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: alpha, beta positive finite; y in [0, 1])
            every_row_checks = every_row_checks && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity))
                               && every_one_of((y_val >= 0.0) && (y_val <= 1.0));
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            const auto log1m_y = w_log1m_y.hold(log1p_of(-y_val), n);
            //// (cut SQ1: stock's sum(lgamma(alpha)) and sum(lgamma(beta)) have no packets, each one sequential redux
            ////  through every chunk; before, sum_of_the_chunk, kept)
            if constexpr (alpha_summand && alpha_is_a_column) {
                  // sum_lgamma_alpha += sum_of_the_chunk(lgamma_of_beta_lpdf(alpha_val), n);
                  add_the_sum_of_the_chunk(sum_lgamma_alpha, alpha_val.unaryExpr([](const double x) { return stan::math::lgamma(x); }), n);
            }
            if constexpr (beta_summand && beta_is_a_column) {
                  // sum_lgamma_beta += sum_of_the_chunk(lgamma_of_beta_lpdf(beta_val), n);
                  add_the_sum_of_the_chunk(sum_lgamma_beta, beta_val.unaryExpr([](const double x) { return stan::math::lgamma(x); }), n);
            }
            if constexpr (y_alpha_summand && (y_is_a_column || alpha_is_a_column)) {
                  sum_alpha_log_y += sum_of_the_chunk((alpha_val - 1.0) * log_y, n);
            }
            if constexpr (y_beta_summand && (y_is_a_column || beta_is_a_column)) {
                  sum_beta_log1m_y += sum_of_the_chunk((beta_val - 1.0) * log1m_y, n);
            }
            if (y_takes_it_here) {
                  //// (cut IL1k: stock's int 1s (:96-97), so a one-number y's sum has stock's flags)
                  take_the_partials_of_the_chunk(y_o, s, n,
                                                 (alpha_val - 1) / y_val + (beta_val - 1) / (y_val - 1));
            }
            if constexpr (alpha_beta_summand) {
                  if constexpr (alpha_is_a_column || beta_is_a_column) {
                        //// (cut SQ1: stock's sum(lgamma(alpha_beta)) has no packets, one sequential redux through every
                        ////  chunk; before, sum_of_the_chunk, kept)
                        // sum_lgamma_alpha_beta += sum_of_the_chunk(lgamma_of_beta_lpdf(alpha_val + beta_val), n);
                        add_the_sum_of_the_chunk(sum_lgamma_alpha_beta, (alpha_val + beta_val).unaryExpr([](const double x) { return stan::math::lgamma(x); }), n);
                  }
                  if (alpha_takes_it_here || beta_takes_it_here) {
                        const auto digamma_alpha_beta = [&]() {
                              if constexpr (alpha_is_a_column || beta_is_a_column) {
                                    return w_digamma_alpha_beta.hold((alpha_val + beta_val).unaryExpr([](const double x) { return stan::math::digamma(x); }), n);
                              } else {
                                    return stan::math::digamma(static_cast<double>(alpha_val + beta_val));
                              }
                        }();
                        if (alpha_takes_it_here) {
                              if constexpr (alpha_is_a_column) {
                                    take_the_partials_of_the_chunk(alpha_o, s, n,
                                                                   log_y + digamma_alpha_beta
                                                                       - alpha_val.unaryExpr([](const double x) { return stan::math::digamma(x); }));
                              } else {
                                    take_the_partials_of_the_chunk(alpha_o, s, n,
                                                                   log_y + digamma_alpha_beta
                                                                       - stan::math::digamma(static_cast<double>(alpha_val)));
                              }
                        }
                        if (beta_takes_it_here) {
                              if constexpr (beta_is_a_column) {
                                    take_the_partials_of_the_chunk(beta_o, s, n,
                                                                   log1m_y + digamma_alpha_beta
                                                                       - beta_val.unaryExpr([](const double x) { return stan::math::digamma(x); }));
                              } else {
                                    take_the_partials_of_the_chunk(beta_o, s, n,
                                                                   log1m_y + digamma_alpha_beta
                                                                       - stan::math::digamma(static_cast<double>(beta_val)));
                              }
                        }
                  }
            }
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, Stan's (alpha - 1) / y +
            ////  (beta - 1) / (y - 1) for y; for alpha or beta digamma(alpha + beta) held once, then log_y + it -
            ////  digamma(alpha) for alpha, log1m_y + it - digamma(beta) for beta)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, (alpha_val - 1.0) / y_val + (beta_val - 1.0) / (y_val - 1.0));
                  } else {
                        const auto digamma_alpha_beta = [&]() {
                              if constexpr (alpha_is_a_column || beta_is_a_column) {
                                    return w_digamma_alpha_beta.hold((alpha_val + beta_val).unaryExpr([](const double x) { return stan::math::digamma(x); }), n);
                              } else {
                                    return stan::math::digamma(static_cast<double>(alpha_val + beta_val));
                              }
                        }();
                        if (&c == &alpha_o) {
                              if constexpr (alpha_is_a_column) {
                                    c.add_the_partials_of_the_rows(s, n, log_y + digamma_alpha_beta - alpha_val.unaryExpr([](const double x) { return stan::math::digamma(x); }));
                              } else {
                                    c.add_the_partials_of_the_rows(s, n, log_y + digamma_alpha_beta - stan::math::digamma(static_cast<double>(alpha_val)));
                              }
                        } else {
                              if constexpr (beta_is_a_column) {
                                    c.add_the_partials_of_the_rows(s, n, log1m_y + digamma_alpha_beta - beta_val.unaryExpr([](const double x) { return stan::math::digamma(x); }));
                              } else {
                                    c.add_the_partials_of_the_rows(s, n, log1m_y + digamma_alpha_beta - stan::math::digamma(static_cast<double>(beta_val)));
                              }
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
                  //// (Stan's checks: alpha, beta positive finite; y in [0, 1])
                  every_row_checks = every_row_checks && std::isfinite(alpha_i) && alpha_i > 0
                      && std::isfinite(beta_i) && beta_i > 0 && y_i >= 0 && y_i <= 1;
                  const double log_y_i = std::log(y_i);
                  const double log1m_y_i = log1m(y_i);
                  if constexpr (alpha_summand) {
                        if (alpha_o.is_a_column) sum_lgamma_alpha += lgamma(alpha_i);
                  }
                  if constexpr (beta_summand) {
                        if (beta_o.is_a_column) sum_lgamma_beta += lgamma(beta_i);
                  }
                  if constexpr (y_alpha_summand) {
                        if (y_o.is_a_column || alpha_o.is_a_column) sum_alpha_log_y += (alpha_i - 1.0) * log_y_i;
                  }
                  if constexpr (y_beta_summand) {
                        if (y_o.is_a_column || beta_o.is_a_column) sum_beta_log1m_y += (beta_i - 1.0) * log1m_y_i;
                  }
                  //// (Stan's partials: d/dy = (alpha - 1) / y + (beta - 1) / (y - 1); with the alpha, beta summand,
                  ////  d/dalpha = log(y) + digamma(alpha + beta) - digamma(alpha), d/dbeta = log1m(y)
                  ////  + digamma(alpha + beta) - digamma(beta))
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, (alpha_i - 1) / y_i + (beta_i - 1) / (y_i - 1));
                  }
                  if constexpr (alpha_beta_summand) {
                        if (alpha_o.is_a_column || beta_o.is_a_column) sum_lgamma_alpha_beta += lgamma(alpha_i + beta_i);
                        if constexpr (alpha_has_vars || beta_has_vars) {
                              const double digamma_alpha_beta = digamma(alpha_i + beta_i);
                              if constexpr (alpha_has_vars) {
                                    alpha_o.take_the_partial(i, log_y_i + digamma_alpha_beta - digamma(alpha_i));
                              }
                              if constexpr (beta_has_vars) {
                                    beta_o.take_the_partial(i, log1m_y_i + digamma_alpha_beta - digamma(beta_i));
                              }
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "First shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Second shape parameter", stan::math::value_of(beta));
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0, 1);
      }
      const double N = static_cast<double>(R);
      if constexpr (alpha_summand) {
            if (!alpha_o.is_a_column) sum_lgamma_alpha = lgamma(alpha_o.number) * N;
      }
      if constexpr (beta_summand) {
            if (!beta_o.is_a_column) sum_lgamma_beta = lgamma(beta_o.number) * N;
      }
      if constexpr (y_alpha_summand) {
            if (!y_o.is_a_column && !alpha_o.is_a_column) {
                  sum_alpha_log_y = (alpha_o.number - 1.0) * std::log(y_o.number) * N;
            }
      }
      if constexpr (y_beta_summand) {
            if (!y_o.is_a_column && !beta_o.is_a_column) {
                  sum_beta_log1m_y = (beta_o.number - 1.0) * log1m(y_o.number) * N;
            }
      }
      if constexpr (alpha_beta_summand) {
            if (!alpha_o.is_a_column && !beta_o.is_a_column) {
                  sum_lgamma_alpha_beta = lgamma(alpha_o.number + beta_o.number) * N;
            }
      }
      //// (cut SN1b, cdb946f3's 18:2x: stock's terms left to right (:79-104), sum(term) * N / max_size; a column arm's
      ////  carried sum takes its * N / max_size here, a one-number arm is already stock's one term * N / 1)
      if constexpr (alpha_summand) {
            if (alpha_o.is_a_column) sum_lgamma_alpha = sum_lgamma_alpha * N / static_cast<double>(stan::math::max_size(alpha));
      }
      if constexpr (beta_summand) {
            if (beta_o.is_a_column) sum_lgamma_beta = sum_lgamma_beta * N / static_cast<double>(stan::math::max_size(beta));
      }
      if constexpr (y_alpha_summand) {
            if (y_o.is_a_column || alpha_o.is_a_column) {
                  sum_alpha_log_y = sum_alpha_log_y * N / static_cast<double>(stan::math::max_size(y, alpha));
            }
      }
      if constexpr (y_beta_summand) {
            if (y_o.is_a_column || beta_o.is_a_column) {
                  sum_beta_log1m_y = sum_beta_log1m_y * N / static_cast<double>(stan::math::max_size(y, beta));
            }
      }
      if constexpr (alpha_beta_summand) {
            if (alpha_o.is_a_column || beta_o.is_a_column) {
                  sum_lgamma_alpha_beta = sum_lgamma_alpha_beta * N / static_cast<double>(stan::math::max_size(alpha, beta));
            }
      }
      double logp = 0.0;
      if constexpr (alpha_summand) logp -= sum_lgamma_alpha;
      if constexpr (beta_summand) logp -= sum_lgamma_beta;
      if constexpr (y_alpha_summand) logp += sum_alpha_log_y;
      if constexpr (y_beta_summand) logp += sum_beta_log1m_y;
      if constexpr (alpha_beta_summand) logp += sum_lgamma_alpha_beta;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of beta_lpdf (prim/prob/beta_lpdf.hpp), as the chunk loop above takes them: (alpha - 1) /
            ////  y + (beta - 1) / (y - 1) for y; log(y) + digamma(alpha + beta) - digamma(alpha) for alpha, log1m(y) +
            ////  digamma(alpha + beta) - digamma(beta) for beta (the alpha, beta summand is always in when either has
            ////  vars); log1m(y) as the loop above takes it, log1p(-y); the operands' values from their own records)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const beta_room = rooms[2];
                  //// (cut EX4d: a scalar operand's digamma / log once, as stock's log_y, digamma(alpha_beta),
                  ////  digamma(alpha_val) and digamma(beta_val), each sized to its operand, prim/prob/beta_lpdf.hpp :76,
                  ////  :106-115; alpha + beta one value when both are)
                  const bool either_room = alpha_room != nullptr || beta_room != nullptr;
                  const bool alpha_beta_is_one_value = !alpha_r.is_a_column && !beta_r.is_a_column;
                  const double digamma_alpha_beta_of_scalars
                      = (either_room && alpha_beta_is_one_value) ? stan::math::digamma(alpha_r.value(s) + beta_r.value(s)) : 0.0;
                  const double digamma_alpha_of_a_scalar
                      = (alpha_room != nullptr && !alpha_r.is_a_column) ? stan::math::digamma(alpha_r.value(s)) : 0.0;
                  const double digamma_beta_of_a_scalar
                      = (beta_room != nullptr && !beta_r.is_a_column) ? stan::math::digamma(beta_r.value(s)) : 0.0;
                  const double log_y_of_a_scalar
                      = (alpha_room != nullptr && !y_r.is_a_column) ? std::log(y_r.value(s)) : 0.0;
                  const double log1p_minus_y_of_a_scalar
                      = (beta_room != nullptr && !y_r.is_a_column) ? std::log1p(-y_r.value(s)) : 0.0;
                  //// (cut LN1c, LN1's form: a column y's log and log1p(-y) of the chunk are Stan's own log_y = log(y) and
                  ////  log1m_y = log1m(y), Eigen's array log and log1p of the chunk's values, as the forward (log_of,
                  ////  log1p_of, :115-116) and stock's body take them, written into alpha's and beta's rooms; each row
                  ////  reads them back before its own partials are written over them. A y with no plain values (a function
                  ////  of an operand) keeps the row's std::log / std::log1p below)
                  if (either_room && y_r.is_a_column && m > 0) (void)y_r.value(s);
                  const bool logs_of_y_of_the_chunk_at_once
                      = either_room && y_r.is_a_column && m > 0 && y_r.plain_values != nullptr;
                  if (logs_of_y_of_the_chunk_at_once) {
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> y_of_the_chunk(y_r.plain_values + s, m);
                        if (alpha_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = y_of_the_chunk.log();
                        //// (cut LP1e: stock's log1m(y) is apply_scalar_unary, std::log1p(-y) each element, as log1p_of;
                        ////  before, Eigen's packet log1p, kept)
                        // if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = (-y_of_the_chunk).log1p();
                        if (beta_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = log1p_of(-y_of_the_chunk);
                  }
                  for (long i = s; i < s + m; i++) {
                        const double y_val = y_r.value(i);
                        const double alpha_val = alpha_r.value(i);
                        const double beta_val = beta_r.value(i);
                        if (y_room != nullptr) y_room[i - s] = (alpha_val - 1.0) / y_val + (beta_val - 1.0) / (y_val - 1.0);
                        if (alpha_room != nullptr || beta_room != nullptr) {
                              // const double digamma_alpha_beta = stan::math::digamma(alpha_val + beta_val);
                              const double digamma_alpha_beta = alpha_beta_is_one_value
                                                                    ? digamma_alpha_beta_of_scalars
                                                                    : stan::math::digamma(alpha_val + beta_val);
                              if (alpha_room != nullptr) {
                                    // alpha_room[i - s] = std::log(y_val) + digamma_alpha_beta - stan::math::digamma(alpha_val);
                                    // alpha_room[i - s] = (y_r.is_a_column ? std::log(y_val) : log_y_of_a_scalar) + digamma_alpha_beta
                                    //                     - (alpha_r.is_a_column ? stan::math::digamma(alpha_val) : digamma_alpha_of_a_scalar);
                                    const double log_y = logs_of_y_of_the_chunk_at_once ? alpha_room[i - s]
                                                         : (y_r.is_a_column ? std::log(y_val) : log_y_of_a_scalar);
                                    alpha_room[i - s] = log_y + digamma_alpha_beta
                                                        - (alpha_r.is_a_column ? stan::math::digamma(alpha_val) : digamma_alpha_of_a_scalar);
                              }
                              if (beta_room != nullptr) {
                                    // beta_room[i - s] = std::log1p(-y_val) + digamma_alpha_beta - stan::math::digamma(beta_val);
                                    // beta_room[i - s] = (y_r.is_a_column ? std::log1p(-y_val) : log1p_minus_y_of_a_scalar) + digamma_alpha_beta
                                    //                    - (beta_r.is_a_column ? stan::math::digamma(beta_val) : digamma_beta_of_a_scalar);
                                    const double log1m_y = logs_of_y_of_the_chunk_at_once ? beta_room[i - s]
                                                           : (y_r.is_a_column ? std::log1p(-y_val) : log1p_minus_y_of_a_scalar);
                                    beta_room[i - s] = log1m_y + digamma_alpha_beta
                                                       - (beta_r.is_a_column ? stan::math::digamma(beta_val) : digamma_beta_of_a_scalar);
                              }
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
