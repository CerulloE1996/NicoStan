#pragma once
//// inv_gamma_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/inv_gamma_lpdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger
//// than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_gamma_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD7: streaming vari node for inv_gamma_lpdf(y_const, alpha_scalar, beta_held) over a pure-numbers held beta
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281639L, zero O(R) stores)
class node_of_streamed_inv_gamma_lpdf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_inv_gamma_lpdf_beta(const double value,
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
            const double inv_y_sc = y_ptr_ == nullptr ? (1.0 / y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (alpha_v / beta_v - y_v.inverse());
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (alpha_v / beta_v - inv_y_sc);
                                                   }
                                             });

      }

};

//// (cut SD14: streaming vari node for inv_gamma_lpdf(y_const, alpha_held, beta_scalar) over a pure-numbers held alpha
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_inv_gamma_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double beta_val_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_inv_gamma_lpdf_alpha(const double value,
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
            const double log_beta = std::log(beta_val_);
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double log_y_k = y_ptr_ != nullptr ? std::log(y_ptr_[b + k]) : log_y_sc;
                                                         adjs[k] = seed * (log_beta - stan::math::digamma(vals[k]) - log_y_k);
                                                   }
                                             });

      }

};

//// (cut SD25: TH2 streaming vari node for inv_gamma_lpdf(y_const, alpha_held, beta_held) over two pure-numbers held
////  DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_inv_gamma_lpdf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_inv_gamma_lpdf_alpha_beta(const double value,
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
            const double inv_y_sc = y_ptr == nullptr ? (1.0 / y_sc) : 0.0;
            const auto on_chunk = [seed, y_ptr, log_y_sc, inv_y_sc](const long b,
                                                                    const long m,
                                                                    const double* const alpha_vals,
                                                                    double* const alpha_adjs,
                                                                    const double* const beta_vals,
                                                                    double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double a_k = alpha_vals[k];
                        const double b_k = beta_vals[k];
                        const double log_y_k = y_ptr != nullptr ? std::log(y_ptr[b + k]) : log_y_sc;
                        const double inv_y_k = y_ptr != nullptr ? (1.0 / y_ptr[b + k]) : inv_y_sc;
                        alpha_adjs[k] = seed * (std::log(b_k) - stan::math::digamma(a_k) - log_y_k);
                        beta_adjs[k] = seed * (a_k / b_k - inv_y_k);
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> inv_gamma_lpdf_by_chunks(const T_y& y,
                                                                    const T_shape& alpha,
                                                                    const T_scale& beta) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::lgamma;
      static constexpr const char* function = "inv_gamma_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut SD7: Task 20b O(chunk_size) streaming path for inv_gamma_lpdf(y_const, alpha_scalar, beta_held))
      constexpr bool sd7_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd7_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                    && stan::is_stan_scalar<std::decay_t<T_shape>>::value
                    && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd7_y_is_scalar) {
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
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const work = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281639L>>(2 * chunk_cap).data();
                  double* const log_y_buf = work;
                  double* const log_beta_buf = work + chunk_cap;
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd7_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd7_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd7_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd7_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd7_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double log_y_scalar = (sd7_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  const double inv_y_scalar = (sd7_y_is_scalar && y_sc > 0.0) ? (1.0 / y_sc) : 0.0;
                  const double digamma_alpha = (sd7_alpha_has_vars && alpha_ok) ? digamma(alpha_val) : 0.0;
                  constexpr bool sd7_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd7_alpha_beta_summand = include_summand<propto, T_shape, T_scale>::value;
                  constexpr bool sd7_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd7_y_beta_summand = include_summand<propto, T_y, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_alpha_log_beta = 0.0;
                  double sum_alpha_plus_one_log_y = 0.0;
                  double sum_beta_inv_y = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = true;
                  bool a_y_is_not_positive = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                             const bool beta_ok = ((beta_v > 0.0) && (beta_v < inf)).all();
                                                             if (!beta_ok && !has_bad_beta) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && std::isfinite(vals[k]))) {
                                                                               has_bad_beta = true;
                                                                               first_bad_beta = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             bool chunk_y_le0 = false;
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   chunk_y_le0 = (y_sc <= 0.0);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v == y_v).all();
                                                                   chunk_y_le0 = (y_v <= 0.0).any();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (std::isnan(y_ptr[b + k])) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && y_ok && beta_ok;
                                                             a_y_is_not_positive = a_y_is_not_positive || chunk_y_le0;
                                                             if (!alpha_ok || !y_ok || !beta_ok || chunk_y_le0) return;
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   if constexpr (sd7_alpha_beta_summand) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> log_beta(log_beta_buf, m);
                                                                         log_beta = beta_v.log();
                                                                         sum_alpha_log_beta += sum_of_the_chunk(alpha_val * log_beta, m);
                                                                         if constexpr (sd7_alpha_has_vars) {
                                                                               d_alpha += sum_of_the_chunk(log_beta - digamma_alpha - log_y_scalar, m);
                                                                         }
                                                                   }
                                                                   if constexpr (sd7_y_beta_summand) {
                                                                         sum_beta_inv_y += sum_of_the_chunk(beta_v * inv_y_scalar, m);
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_y(log_y_buf, m);
                                                                   if constexpr (sd7_y_alpha_summand || (sd7_alpha_beta_summand && sd7_alpha_has_vars)) {
                                                                         log_y = y_v.log();
                                                                   }
                                                                   if constexpr (sd7_alpha_beta_summand) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> log_beta(log_beta_buf, m);
                                                                         log_beta = beta_v.log();
                                                                         sum_alpha_log_beta += sum_of_the_chunk(alpha_val * log_beta, m);
                                                                         if constexpr (sd7_alpha_has_vars) {
                                                                               d_alpha += sum_of_the_chunk(log_beta - digamma_alpha - log_y, m);
                                                                         }
                                                                   }
                                                                   if constexpr (sd7_y_alpha_summand) {
                                                                         sum_alpha_plus_one_log_y += sum_of_the_chunk((alpha_val + 1.0) * log_y, m);
                                                                   }
                                                                   if constexpr (sd7_y_beta_summand) {
                                                                         sum_beta_inv_y += sum_of_the_chunk(beta_v * y_v.inverse(), m);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !alpha_ok) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
                              return 0.0;
                        }
                        if (a_y_is_not_positive) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        const double N = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd7_alpha_summand) {
                              logp -= lgamma(alpha_val) * N;
                        }
                        if constexpr (sd7_alpha_beta_summand) {
                              logp += sum_alpha_log_beta * N / static_cast<double>(stan::math::max_size(alpha, beta));
                        }
                        if constexpr (sd7_y_alpha_summand) {
                              if constexpr (sd7_y_is_scalar) {
                                    logp -= (alpha_val + 1.0) * log_y_scalar * N;
                              } else {
                                    logp -= sum_alpha_plus_one_log_y * N / static_cast<double>(stan::math::max_size(y, alpha));
                              }
                        }
                        if constexpr (sd7_y_beta_summand) {
                              logp -= sum_beta_inv_y * N / static_cast<double>(stan::math::max_size(y, beta));
                        }
                        return stan::math::var(new node_of_streamed_inv_gamma_lpdf_beta(logp, held_place, R, stream_chunk, y_ptr, y_sc, alpha_val, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd7_y_is_scalar) {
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
                        if constexpr (sd7_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd7_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd14_beta_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd14_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd14_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                        }
                  }
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  const double log_beta = beta_ok ? std::log(beta_val) : 0.0;
                  const double log_y_scalar = (sd7_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  const double inv_y_scalar = (sd7_y_is_scalar && y_sc > 0.0) ? (1.0 / y_sc) : 0.0;
                  constexpr bool sd14_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd14_alpha_beta_summand = include_summand<propto, T_shape, T_scale>::value;
                  constexpr bool sd14_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd14_y_beta_summand = include_summand<propto, T_y, T_scale>::value;
                  double sum_lgamma_alpha = 0.0;
                  double sum_alpha_log_beta = 0.0;
                  double sum_alpha_plus_one_log_y = 0.0;
                  double sum_beta_inv_y = 0.0;
                  double d_beta = 0.0;
                  bool every_row_checks = true;
                  bool a_y_is_not_positive = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             bool chunk_y_le0 = false;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double alpha_k = vals[k];
                                                                   if (!(alpha_k > 0.0 && std::isfinite(alpha_k))) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_alpha) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = alpha_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   } else if (y_k <= 0.0) {
                                                                         chunk_y_le0 = true;
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             a_y_is_not_positive = a_y_is_not_positive || chunk_y_le0;
                                                             if (!beta_ok || !chunk_ok || chunk_y_le0) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double alpha_k = vals[k];
                                                                   const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if constexpr (sd14_alpha_summand) {
                                                                         sum_lgamma_alpha += lgamma(alpha_k);
                                                                   }
                                                                   if constexpr (sd14_alpha_beta_summand) {
                                                                         sum_alpha_log_beta += alpha_k * log_beta;
                                                                   }
                                                                   if constexpr (sd14_y_alpha_summand) {
                                                                         sum_alpha_plus_one_log_y += (alpha_k + 1.0) * (sd7_y_is_scalar ? log_y_scalar : std::log(y_k));
                                                                   }
                                                                   if constexpr (sd14_y_beta_summand) {
                                                                         const double inv_y_k = sd7_y_is_scalar ? inv_y_scalar : (1.0 / y_k);
                                                                         sum_beta_inv_y += beta_val * inv_y_k;
                                                                         if constexpr (sd14_beta_has_vars) {
                                                                               d_beta += alpha_k / beta_val - inv_y_k;
                                                                         }
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !beta_ok) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              stan::math::check_positive_finite(function, "Scale parameter", beta_val);
                        }
                        if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
                              return 0.0;
                        }
                        if (a_y_is_not_positive) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        double logp = 0.0;
                        if constexpr (sd14_alpha_summand) {
                              logp -= sum_lgamma_alpha;
                        }
                        if constexpr (sd14_alpha_beta_summand) {
                              logp += sum_alpha_log_beta;
                        }
                        if constexpr (sd14_y_alpha_summand) {
                              logp -= sum_alpha_plus_one_log_y;
                        }
                        if constexpr (sd14_y_beta_summand) {
                              logp -= sum_beta_inv_y;
                        }
                        return stan::math::var(new node_of_streamed_inv_gamma_lpdf_alpha(logp, held_place, R, stream_chunk, y_ptr, y_sc, beta_val, beta_vi, d_beta));
                  }
            }
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD25: TH2 O(chunk_size) zero-scratch streaming path for inv_gamma_lpdf(y_const, alpha_held, beta_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd7_y_is_scalar) {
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
                        if constexpr (sd7_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd7_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double log_y_scalar = (sd7_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  const double inv_y_scalar = (sd7_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? (1.0 / y_sc) : 0.0;
                  constexpr bool sd25_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd25_alpha_beta_summand = include_summand<propto, T_shape, T_scale>::value;
                  constexpr bool sd25_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd25_y_beta_summand = include_summand<propto, T_y, T_scale>::value;
                  double sum_lgamma_alpha = 0.0;
                  double sum_alpha_log_beta = 0.0;
                  double sum_alpha_plus_one_log_y = 0.0;
                  double sum_beta_inv_y = 0.0;
                  bool every_row_checks = true;
                  bool has_edge_y = false;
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
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (y_k <= 0.0 || !std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_edge_y = true;
                              }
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
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_alpha || has_bad_beta) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if constexpr (sd25_alpha_summand) {
                                    sum_lgamma_alpha += lgamma(a_k);
                              }
                              if constexpr (sd25_alpha_beta_summand) {
                                    sum_alpha_log_beta += a_k * std::log(b_k);
                              }
                              if constexpr (sd25_y_alpha_summand) {
                                    const double log_y_k = sd7_y_is_scalar ? log_y_scalar : std::log(y_k);
                                    sum_alpha_plus_one_log_y += (a_k + 1.0) * log_y_k;
                              }
                              if constexpr (sd25_y_beta_summand) {
                                    const double inv_y_k = sd7_y_is_scalar ? inv_y_scalar : (1.0 / y_k);
                                    sum_beta_inv_y += b_k * inv_y_k;
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_beta);
                              }
                        }
                        if (!has_edge_y) {
                              if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd25_alpha_summand) logp -= sum_lgamma_alpha;
                              if constexpr (sd25_alpha_beta_summand) logp += sum_alpha_log_beta;
                              if constexpr (sd25_y_alpha_summand) logp -= sum_alpha_plus_one_log_y;
                              if constexpr (sd25_y_beta_summand) logp -= sum_beta_inv_y;
                              return stan::math::var(new node_of_streamed_inv_gamma_lpdf_alpha_beta(logp,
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
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (the partials of a column kept in the store of the evaluation (kind 0) while one operand's R of them fit in one
      ////  chunk's bytes, the calculator's measure of a thread's cache share; past it, worked out again by the reverse
      ////  chunk by chunk from Stan's own partial lines below (kind 3), so they never leave the chunk)
      //// (kind 3 only when it saves a store: under kind 3 a column of numbers is copied into the store of the
      ////  evaluation for the reverse (operand_of), so its columns of vars must outnumber its columns of numbers)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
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
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / max_size(...))
      constexpr bool alpha_summand = include_summand<propto, T_shape>::value;
      constexpr bool alpha_beta_summand = include_summand<propto, T_shape, T_scale>::value;
      constexpr bool y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
      constexpr bool y_beta_summand = include_summand<propto, T_y, T_scale>::value;
      double sum_lgamma_alpha = 0.0;
      double sum_alpha_log_beta = 0.0;
      double sum_alpha_plus_one_log_y = 0.0;
      double sum_beta_inv_y = 0.0;
      bool every_row_checks = true;
      bool a_y_is_not_positive = false;
      //// (Stan's own Eigen body of inv_gamma_lpdf on each chunk, term for term: log_y = log(y), the sums of
      ////  lgamma(alpha), alpha log_beta, (alpha + 1) log_y and beta inv_y, and the partials log_beta - digamma(alpha) -
      ////  log_y, (beta inv_y - alpha - 1) inv_y, alpha / beta - inv_y; its to_ref intermediates held in the one
      ////  workspace of the chunks, taken once and reused for every chunk. Stan's lgamma and digamma are its scalar
      ////  functions on each element, as apply_scalar_unary runs them. A chunk that fails Stan's checks takes no maths,
      ////  as Stan's checks throw first)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_log_beta, w_inv_y;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y not NaN; alpha, beta positive finite; then any y <= 0 gives LOG_ZERO)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            if (!every_row_checks) break;
            a_y_is_not_positive = a_y_is_not_positive || any_one_of(y_val <= 0.0);
            const auto log_y = w_log_y.hold(log_of(y_val), n);
            if constexpr (alpha_summand) {
                  //// (cut SQ1: stock's sum(lgamma(alpha)) has no packets, one sequential redux through every chunk; before,
                  ////  sum_of_the_chunk, kept)
                  // if (alpha_o.is_a_column) sum_lgamma_alpha += sum_of_the_chunk(lgamma_of(alpha_val), n);
                  if (alpha_o.is_a_column) {
                        add_the_sum_of_the_chunk(sum_lgamma_alpha, [&]() {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value) {
                                    return stan::math::lgamma(static_cast<double>(alpha_val));
                              } else {
                                    return alpha_val.unaryExpr([](const double x) { return stan::math::lgamma(x); });
                              }
                        }(), n);
                  }
            }
            if constexpr (alpha_beta_summand) {
                  const auto log_beta = w_log_beta.hold(log_of(beta_val), n);
                  if (alpha_o.is_a_column || beta_o.is_a_column) {
                        sum_alpha_log_beta += sum_of_the_chunk(alpha_val * log_beta, n);
                  }
                  if constexpr (alpha_has_vars) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, log_beta - [&]() {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value) {
                                    return stan::math::digamma(static_cast<double>(alpha_val));
                              } else {
                                    return alpha_val.unaryExpr([](const double x) { return stan::math::digamma(x); });
                              }
                        }() - log_y);
                  }
            }
            if constexpr (y_alpha_summand) {
                  if (y_o.is_a_column || alpha_o.is_a_column) {
                        sum_alpha_plus_one_log_y += sum_of_the_chunk((alpha_val + 1.0) * log_y, n);
                  }
            }
            if constexpr (y_beta_summand) {
                  const auto inv_y = w_inv_y.hold(1.0 / y_val, n);
                  if (y_o.is_a_column || beta_o.is_a_column) sum_beta_inv_y += sum_of_the_chunk(beta_val * inv_y, n);
                  if constexpr (y_has_vars) {
                        //// (cut IL1g: stock's int 1, so a one-number y's sum has stock's flags)
                        take_the_partials_of_the_chunk(y_o, s, n, (beta_val * inv_y - alpha_val - 1) * inv_y);
                  }
                  if constexpr (beta_has_vars) {
                        take_the_partials_of_the_chunk(beta_o, s, n, alpha_val / beta_val - inv_y);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y not NaN; alpha, beta positive finite; then any y <= 0 gives LOG_ZERO)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(alpha_i) && alpha_i > 0
                      && std::isfinite(beta_i) && beta_i > 0;
                  a_y_is_not_positive = a_y_is_not_positive || y_i <= 0;
                  const double log_y_i = std::log(y_i);
                  if constexpr (alpha_summand) {
                        if (alpha_o.is_a_column) sum_lgamma_alpha += lgamma(alpha_i);
                  }
                  //// (Stan's partials: with the alpha, beta summand d/dalpha = log_beta - digamma(alpha) - log_y;
                  ////  with the y, beta summand d/dy = (beta * inv_y - alpha - 1) * inv_y, d/dbeta = alpha / beta - inv_y)
                  if constexpr (alpha_beta_summand) {
                        const double log_beta_i = std::log(beta_i);
                        if (alpha_o.is_a_column || beta_o.is_a_column) sum_alpha_log_beta += alpha_i * log_beta_i;
                        if constexpr (alpha_has_vars) {
                              alpha_o.take_the_partial(i, log_beta_i - digamma(alpha_i) - log_y_i);
                        }
                  }
                  if constexpr (y_alpha_summand) {
                        if (y_o.is_a_column || alpha_o.is_a_column) sum_alpha_plus_one_log_y += (alpha_i + 1.0) * log_y_i;
                  }
                  if constexpr (y_beta_summand) {
                        const double inv_y_i = inv(y_i);
                        if (y_o.is_a_column || beta_o.is_a_column) sum_beta_inv_y += beta_i * inv_y_i;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, (beta_i * inv_y_i - alpha_i - 1) * inv_y_i);
                        }
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i, alpha_i / beta_i - inv_y_i);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(beta));
      }
      //// (Stan's own order: no summand kept gives 0 before the test of y <= 0; inv_gamma_lpdf.hpp:
      ////  if (!include_summand<propto, T_y, T_shape, T_scale>::value) return 0)
      if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
            return 0.0;
      }
      if (a_y_is_not_positive) {
            return stan::math::var(stan::math::LOG_ZERO);
      }
      const double N = static_cast<double>(R);
      if constexpr (alpha_summand) {
            if (!alpha_o.is_a_column) sum_lgamma_alpha = lgamma(alpha_o.number) * N;
      }
      if constexpr (alpha_beta_summand) {
            if (!alpha_o.is_a_column && !beta_o.is_a_column) {
                  sum_alpha_log_beta = alpha_o.number * std::log(beta_o.number) * N;
            }
      }
      if constexpr (y_alpha_summand) {
            if (!y_o.is_a_column && !alpha_o.is_a_column) {
                  sum_alpha_plus_one_log_y = (alpha_o.number + 1.0) * std::log(y_o.number) * N;
            }
      }
      if constexpr (y_beta_summand) {
            if (!y_o.is_a_column && !beta_o.is_a_column) {
                  sum_beta_inv_y = beta_o.number * inv(y_o.number) * N;
            }
      }
      double logp = 0.0;
      //// (cut SN1ig: stock's sum(...) * N / size or max_size of the term's own operands (:85, :90, :96, :102), left to
      ////  right, when a column is in the term; a term of one-number operands is already its value times N, stock's
      ////  * N / 1. The four lines before, kept)
      // if constexpr (alpha_summand) logp -= sum_lgamma_alpha;
      // if constexpr (alpha_beta_summand) logp += sum_alpha_log_beta;
      // if constexpr (y_alpha_summand) logp -= sum_alpha_plus_one_log_y;
      // if constexpr (y_beta_summand) logp -= sum_beta_inv_y;
      if constexpr (alpha_summand) {
            logp -= alpha_o.is_a_column ? sum_lgamma_alpha * N / static_cast<double>(stan::math::size(alpha)) : sum_lgamma_alpha;
      }
      if constexpr (alpha_beta_summand) {
            logp += (alpha_o.is_a_column || beta_o.is_a_column)
                        ? sum_alpha_log_beta * N / static_cast<double>(stan::math::max_size(alpha, beta))
                        : sum_alpha_log_beta;
      }
      if constexpr (y_alpha_summand) {
            logp -= (y_o.is_a_column || alpha_o.is_a_column)
                        ? sum_alpha_plus_one_log_y * N / static_cast<double>(stan::math::max_size(y, alpha))
                        : sum_alpha_plus_one_log_y;
      }
      if constexpr (y_beta_summand) {
            logp -= (y_o.is_a_column || beta_o.is_a_column)
                        ? sum_beta_inv_y * N / static_cast<double>(stan::math::max_size(y, beta))
                        : sum_beta_inv_y;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of inv_gamma_lpdf, as the kept element loop above takes them: d/dy = (beta * inv_y -
            ////  alpha - 1) * inv_y, d/dalpha = log_beta - digamma(alpha) - log_y, d/dbeta = alpha / beta - inv_y; the
            ////  operands' values read from their own records in the store, nothing captured)
            const auto partials_of_a_chunk = [](const operand_run_by_chunks* operands,
                                                const int k,
                                                const long s,
                                                const long n,
                                                double* partials) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  if (k == 0) {
                        for (long i = s; i < s + n; i++) {
                              const double inv_y_i = stan::math::inv(y_r.value(i));
                              partials[i - s] = (beta_r.value(i) * inv_y_i - alpha_r.value(i) - 1) * inv_y_i;
                        }
                  } else if (k == 1) {
                        for (long i = s; i < s + n; i++) {
                              const double log_y_i = std::log(y_r.value(i));
                              const double log_beta_i = std::log(beta_r.value(i));
                              partials[i - s] = log_beta_i - stan::math::digamma(alpha_r.value(i)) - log_y_i;
                        }
                  } else {
                        for (long i = s; i < s + n; i++) {
                              const double inv_y_i = stan::math::inv(y_r.value(i));
                              partials[i - s] = alpha_r.value(i) / beta_r.value(i) - inv_y_i;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, decltype(partials_of_a_chunk)>(logp,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
