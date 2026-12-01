#pragma once
//// gamma_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gamma_lpdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD4: streaming vari node for gamma_lpdf(y_const, alpha_scalar, beta_held) over a pure-numbers held beta DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281635L, zero O(R) stores)
class node_of_streamed_gamma_lpdf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_gamma_lpdf_beta(const double value,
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
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (alpha_v / beta_v - y_v);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (alpha_v / beta_v - y_scalar_);
                                                   }
                                             });

      }

};

//// (cut SD12: streaming vari node for gamma_lpdf(y_const, alpha_held, beta_scalar) over a pure-numbers held alpha DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_gamma_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double log_beta_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_gamma_lpdf_alpha(const double value,
                                        const long alpha_place,
                                        const long R,
                                        const long rows_of_a_chunk,
                                        const double* const y_ptr,
                                        const double y_scalar,
                                        const double log_beta,
                                        stan::math::vari* const beta_vi,
                                        const double d_beta)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            log_beta_(log_beta),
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
            const double log_b = log_beta_;
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(vals, m);
                                                   const auto digamma_a
                                                       = alpha_v.unaryExpr([](const double x) { return stan::math::digamma(x); });
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (log_b + y_v.log() - digamma_a);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (log_b + log_y_sc - digamma_a);
                                                   }
                                             });

      }

};

//// (cut SD24: TH2 streaming vari node for gamma_lpdf(y_const, alpha_held, beta_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_gamma_lpdf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_gamma_lpdf_alpha_beta(const double value,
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
            const auto on_chunk = [seed, y_ptr, y_sc, log_y_sc](const long b,
                                                                const long m,
                                                                const double* const alpha_vals,
                                                                double* const alpha_adjs,
                                                                const double* const beta_vals,
                                                                double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double a_k = alpha_vals[k];
                        const double b_k = beta_vals[k];
                        const double log_y_k = y_ptr != nullptr ? std::log(y_k) : log_y_sc;
                        alpha_adjs[k] = seed * (std::log(b_k) + log_y_k - stan::math::digamma(a_k));
                        beta_adjs[k] = seed * (a_k / b_k - y_k);
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_y, T_shape, T_inv_scale> gamma_lpdf_by_chunks(const T_y& y,
                                                                    const T_shape& alpha,
                                                                    const T_inv_scale& beta) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lgamma;
      static constexpr const char* function = "gamma_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha,
                                         "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut SD4: Task 20b O(chunk_size) streaming path for gamma_lpdf(y_const, alpha_scalar, beta_held))
      constexpr bool sd4_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd4_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd4_y_is_scalar || sd4_y_is_contig_double)
                    && stan::is_stan_scalar<std::decay_t<T_shape>>::value
                    && !stan::is_constant_all<T_inv_scale>::value && !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd4_y_is_scalar) {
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
                  double* const work = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281635L>>(2 * chunk_cap).data();
                  double* const log_y_buf = work;
                  double* const log_beta_buf = work + chunk_cap;
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd4_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd4_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd4_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd4_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd4_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double log_y_scalar = (sd4_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  const double digamma_alpha = (sd4_alpha_has_vars && alpha_ok) ? digamma(alpha_val) : 0.0;
                  constexpr bool sd4_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd4_alpha_beta_summand = include_summand<propto, T_shape, T_inv_scale>::value;
                  constexpr bool sd4_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd4_y_beta_summand = include_summand<propto, T_y, T_inv_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_alpha_log_beta = 0.0;
                  double sum_alpha_log_y = 0.0;
                  double sum_beta_y = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = true;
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
                                                             if constexpr (sd4_y_is_scalar) {
                                                                   y_ok = (y_sc > 0.0 && std::isfinite(y_sc));
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v > 0.0) && (y_v < inf)).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] > 0.0 && std::isfinite(y_ptr[b + k]))) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && y_ok && beta_ok;
                                                             if (!alpha_ok || !y_ok || !beta_ok) return;
                                                             if constexpr (sd4_y_is_scalar) {
                                                                   if constexpr (sd4_alpha_beta_summand) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> log_beta(log_beta_buf, m);
                                                                         log_beta = beta_v.log();
                                                                         sum_alpha_log_beta += sum_of_the_chunk(alpha_val * log_beta, m);
                                                                         if constexpr (sd4_alpha_has_vars) {
                                                                               d_alpha += sum_of_the_chunk(log_beta + log_y_scalar - digamma_alpha, m);
                                                                         }
                                                                   }
                                                                   if constexpr (sd4_y_beta_summand) {
                                                                         sum_beta_y += sum_of_the_chunk(beta_v * y_sc, m);
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_y(log_y_buf, m);
                                                                   if constexpr (sd4_y_alpha_summand || (sd4_alpha_beta_summand && sd4_alpha_has_vars)) {
                                                                         log_y = y_v.log();
                                                                   }
                                                                   if constexpr (sd4_alpha_beta_summand) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> log_beta(log_beta_buf, m);
                                                                         log_beta = beta_v.log();
                                                                         sum_alpha_log_beta += sum_of_the_chunk(alpha_val * log_beta, m);
                                                                         if constexpr (sd4_alpha_has_vars) {
                                                                               d_alpha += sum_of_the_chunk(log_beta + log_y - digamma_alpha, m);
                                                                         }
                                                                   }
                                                                   if constexpr (sd4_y_alpha_summand) {
                                                                         sum_alpha_log_y += sum_of_the_chunk((alpha_val - 1.0) * log_y, m);
                                                                   }
                                                                   if constexpr (sd4_y_beta_summand) {
                                                                         sum_beta_y += sum_of_the_chunk(beta_v * y_v, m);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !alpha_ok) {
                              if (has_bad_y) {
                                    stan::math::check_positive_finite(function, "Random variable", first_bad_y);
                              }
                              stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Inverse scale parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_shape, T_inv_scale>::value) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd4_alpha_summand) {
                              logp = -lgamma(alpha_val) * N;
                        }
                        if constexpr (sd4_alpha_beta_summand) {
                              logp += sum_alpha_log_beta * N / static_cast<double>(stan::math::max_size(alpha, beta));
                        }
                        if constexpr (sd4_y_alpha_summand) {
                              if constexpr (sd4_y_is_scalar) {
                                    logp += (alpha_val - 1.0) * log_y_scalar * N;
                              } else {
                                    logp += sum_alpha_log_y * N / static_cast<double>(stan::math::max_size(alpha, y));
                              }
                        }
                        if constexpr (sd4_y_beta_summand) {
                              logp -= sum_beta_y * N / static_cast<double>(stan::math::max_size(beta, y));
                        }
                        return stan::math::var(new node_of_streamed_gamma_lpdf_beta(logp, held_place, R, stream_chunk, y_ptr, y_sc, alpha_val, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd4_y_is_scalar || sd4_y_is_contig_double)
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            //// (cut SD12: Task 20b O(chunk_size) streaming path for gamma_lpdf(y_const, alpha_held, beta_scalar))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd4_y_is_scalar) {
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
                        if constexpr (sd4_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd4_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd12_beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd12_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd12_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                        }
                  }
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  const double log_beta = beta_ok ? std::log(beta_val) : 0.0;
                  const double inv_beta = beta_ok ? (1.0 / beta_val) : 0.0;
                  const double log_y_scalar = (sd4_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  constexpr bool sd12_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd12_alpha_beta_summand = include_summand<propto, T_shape, T_inv_scale>::value;
                  constexpr bool sd12_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd12_y_beta_summand = include_summand<propto, T_y, T_inv_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_lgamma_alpha = 0.0;
                  double sum_alpha = 0.0;
                  double sum_alpha_m1_log_y = 0.0;
                  double sum_y = 0.0;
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
                                                             if constexpr (sd4_y_is_scalar) {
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
                                                             if constexpr (sd12_alpha_summand) {
                                                                   add_the_sum_of_the_chunk(sum_lgamma_alpha,
                                                                                            alpha_v.unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                                                            m);
                                                             }
                                                             if constexpr (sd12_alpha_beta_summand || sd12_beta_has_vars) {
                                                                   sum_alpha += alpha_v.sum();
                                                             }
                                                             if constexpr (sd4_y_is_scalar) {
                                                                   if constexpr (sd12_y_alpha_summand) {
                                                                         sum_alpha_m1_log_y += ((alpha_v - 1.0) * log_y_scalar).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   if constexpr (sd12_y_alpha_summand) {
                                                                         sum_alpha_m1_log_y += ((alpha_v - 1.0) * y_v.log()).sum();
                                                                   }
                                                                   if constexpr (sd12_y_beta_summand || sd12_beta_has_vars) {
                                                                         sum_y += y_v.sum();
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_positive_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Inverse scale parameter", beta_val);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        const double total_y = sd4_y_is_scalar ? (y_sc * N_rows) : sum_y;
                        double logp = 0.0;
                        if constexpr (sd12_alpha_summand) {
                              logp = -sum_lgamma_alpha;
                        }
                        if constexpr (sd12_alpha_beta_summand) {
                              logp += sum_alpha * log_beta;
                        }
                        if constexpr (sd12_y_alpha_summand) {
                              logp += sum_alpha_m1_log_y;
                        }
                        if constexpr (sd12_y_beta_summand) {
                              logp -= beta_val * total_y;
                        }
                        double d_beta = 0.0;
                        if constexpr (sd12_beta_has_vars) {
                              d_beta = sum_alpha * inv_beta - total_y;
                        }
                        return stan::math::var(new node_of_streamed_gamma_lpdf_alpha(logp,
                                                                                     held_place,
                                                                                     R,
                                                                                     stream_chunk,
                                                                                     y_ptr,
                                                                                     y_sc,
                                                                                     log_beta,
                                                                                     beta_vi,
                                                                                     d_beta));
                  }
            }
      } else if constexpr ((sd4_y_is_scalar || sd4_y_is_contig_double)
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && !stan::is_constant_all<T_inv_scale>::value && !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            //// (cut SD24: TH2 O(chunk_size) zero-scratch streaming path for gamma_lpdf(y_const, alpha_held, beta_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd4_y_is_scalar) {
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
                        if constexpr (sd4_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd4_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double log_y_scalar = (sd4_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  constexpr bool sd24_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd24_alpha_beta_summand = include_summand<propto, T_shape, T_inv_scale>::value;
                  constexpr bool sd24_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd24_y_beta_summand = include_summand<propto, T_y, T_inv_scale>::value;
                  double sum_lgamma_alpha = 0.0;
                  double sum_alpha_log_beta = 0.0;
                  double sum_alpha_m1_log_y = 0.0;
                  double sum_beta_y = 0.0;
                  bool every_row_checks = true;
                  bool has_zero_y = false;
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
                              const double y_k = sd4_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if (y_k == 0.0) {
                                    chunk_ok = false;
                                    has_zero_y = true;
                              } else if (!(y_k > 0.0 && std::isfinite(y_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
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
                              const double y_k = sd4_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if constexpr (sd24_alpha_summand) {
                                    sum_lgamma_alpha += lgamma(a_k);
                              }
                              if constexpr (sd24_alpha_beta_summand) {
                                    sum_alpha_log_beta += a_k * std::log(b_k);
                              }
                              if constexpr (sd24_y_alpha_summand) {
                                    const double log_y_k = sd4_y_is_scalar ? log_y_scalar : std::log(y_k);
                                    sum_alpha_m1_log_y += (a_k - 1.0) * log_y_k;
                              }
                              if constexpr (sd24_y_beta_summand) {
                                    sum_beta_y += b_k * y_k;
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!has_zero_y) {
                              if (!every_row_checks) {
                                    if (has_bad_y) {
                                          stan::math::check_positive_finite(function, "Random variable", first_bad_y);
                                    }
                                    if (has_bad_alpha) {
                                          stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                                    }
                                    if (has_bad_beta) {
                                          stan::math::check_positive_finite(function, "Inverse scale parameter", first_bad_beta);
                                    }
                              }
                              if constexpr (!include_summand<propto, T_y, T_shape, T_inv_scale>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd24_alpha_summand) {
                                    logp = -sum_lgamma_alpha;
                              }
                              if constexpr (sd24_alpha_beta_summand) {
                                    logp += sum_alpha_log_beta;
                              }
                              if constexpr (sd24_y_alpha_summand) {
                                    logp += sum_alpha_m1_log_y;
                              }
                              if constexpr (sd24_y_beta_summand) {
                                    logp -= sum_beta_y;
                              }
                              return stan::math::var(new node_of_streamed_gamma_lpdf_alpha_beta(logp,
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
          + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_shape>()
                                         + number_column_copied_under_kind_3<T_inv_scale>();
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
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / max_size(...))
      constexpr bool alpha_summand = include_summand<propto, T_shape>::value;
      constexpr bool alpha_beta_summand = include_summand<propto, T_shape, T_inv_scale>::value;
      constexpr bool y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
      constexpr bool y_beta_summand = include_summand<propto, T_y, T_inv_scale>::value;
      //// (a scalar operand: its log or digamma once, as Stan's log(y_val), log(beta_val), digamma(alpha_val) of a
      ////  scalar)
      const double log_y_of_a_scalar = y_o.is_a_column ? 0.0 : std::log(y_o.number);
      const double log_beta_of_a_scalar = beta_o.is_a_column ? 0.0 : std::log(beta_o.number);
      const double digamma_alpha_of_a_scalar = (alpha_has_vars && !alpha_o.is_a_column) ? digamma(alpha_o.number) : 0.0;
      double sum_lgamma_alpha = 0.0;
      double sum_alpha_log_beta = 0.0;
      double sum_alpha_log_y = 0.0;
      double sum_beta_y = 0.0;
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
      //// (Stan's own Eigen body of gamma_lpdf on each chunk, term for term: log_y = log(y_val) and log_beta =
      ////  log(beta_val) held in the one workspace of the chunks (Stan's to_ref; of a scalar, the one number above),
      ////  sum(lgamma(alpha_val)) of a column alpha, sum(alpha_val log_beta), the partials log_beta + log_y -
      ////  digamma(alpha_val), sum((alpha_val - 1) log_y), sum(beta_val y_val), the partials (alpha_val - 1) / y_val -
      ////  beta_val and alpha_val / beta_val - y_val; lgamma and digamma Stan's scalar functions on each element, as
      ////  apply_scalar_unary runs them; a sum of scalars only is worked out once after the chunks, as before)
      constexpr bool y_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr bool beta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_log_beta;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y, alpha, beta positive finite (above 0 and below infinity, so not NaN))
            every_row_checks = every_row_checks && every_one_of((y_val > 0.0) && (y_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((beta_val > 0.0) && (beta_val < infinity));
            const auto log_y = [&]() {
                  if constexpr (y_is_a_scalar) {
                        return log_y_of_a_scalar;
                  } else {
                        return w_log_y.hold(log_of(y_val), n);
                  }
            }();
            (void)log_y;
            if constexpr (alpha_summand && !alpha_is_a_scalar) {
                  //// (cut SQ1: stock's sum(lgamma(alpha)) has no packets, one sequential redux through every chunk; before,
                  ////  each chunk's .sum() added, kept)
                  // sum_lgamma_alpha += alpha_val.unaryExpr([](const double x) { return stan::math::lgamma(x); }).sum();
                  add_the_sum_of_the_chunk(sum_lgamma_alpha, alpha_val.unaryExpr([](const double x) { return stan::math::lgamma(x); }), n);
            }
            if constexpr (alpha_beta_summand) {
                  const auto log_beta = [&]() {
                        if constexpr (beta_is_a_scalar) {
                              return log_beta_of_a_scalar;
                        } else {
                              return w_log_beta.hold(log_of(beta_val), n);
                        }
                  }();
                  if constexpr (!(alpha_is_a_scalar && beta_is_a_scalar)) {
                        sum_alpha_log_beta += sum_of_the_chunk(alpha_val * log_beta, n);
                  }
                  if constexpr (alpha_has_vars) {
                        if constexpr (alpha_is_a_scalar) {
                              take_the_partials_of_the_chunk(alpha_o, s, n,
                                                             log_beta + log_y - digamma_alpha_of_a_scalar);
                        } else {
                              //// (cut KL1gm: stock's log_y is not held when alpha has vars (to_ref_if<is_constant_all<T_shape>>),
                              ////  so in this expression, which holds digamma's lambda, it is log(y) for each element; before,
                              ////  the held log_y, kept)
                              // take_the_partials_of_the_chunk(
                              //     alpha_o, s, n,
                              //     log_beta + log_y
                              //         - alpha_val.unaryExpr([](const double x) { return stan::math::digamma(x); }));
                              take_the_partials_of_the_chunk(
                                  alpha_o, s, n,
                                  log_beta + log_of(y_val)
                                      - alpha_val.unaryExpr([](const double x) { return stan::math::digamma(x); }));
                              //// (cut FWP1: alpha the one column, its partials of the chunk into the block's gradient)
                              if (column_added_in_the_forward == &alpha_o) {
                                    //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                                    alpha_o.add_the_partials_of_the_rows(s, n, log_beta + log_of(y_val)
                                                                               - alpha_val.unaryExpr([](const double x) { return stan::math::digamma(x); }));
                              }
                        }
                  }
            }
            if constexpr (y_alpha_summand && !(y_is_a_scalar && alpha_is_a_scalar)) {
                  sum_alpha_log_y += sum_of_the_chunk((alpha_val - 1.0) * log_y, n);
            }
            if constexpr (y_beta_summand && !(y_is_a_scalar && beta_is_a_scalar)) {
                  sum_beta_y += sum_of_the_chunk(beta_val * y_val, n);
            }
            if constexpr (y_has_vars) {
                  //// (cut IL1f: stock's int 1 (:113), so a one-number y's sum has stock's flags)
                  take_the_partials_of_the_chunk(y_o, s, n, (alpha_val - 1) / y_val - beta_val);
            }
            if constexpr (beta_has_vars) {
                  take_the_partials_of_the_chunk(beta_o, s, n, alpha_val / beta_val - y_val);
            }
            //// (cut FWP1: y or beta the one column, its partials of the chunk into the block's gradient, Stan's (alpha -
            ////  1) / y - beta for y and alpha / beta - y for beta)
            if (column_added_in_the_forward == &y_o || column_added_in_the_forward == &beta_o) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, (alpha_val - 1.0) / y_val - beta_val);
                  } else {
                        c.add_the_partials_of_the_rows(s, n, alpha_val / beta_val - y_val);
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
                  //// (Stan's checks: y, alpha, beta positive finite; Stan's pass returning LOG_ZERO for a y below 0
                  ////  never returns once y is positive)
                  every_row_checks = every_row_checks && std::isfinite(y_i) && y_i > 0 && std::isfinite(alpha_i)
                      && alpha_i > 0 && std::isfinite(beta_i) && beta_i > 0;
                  const double log_y_i = y_o.is_a_column ? std::log(y_i) : log_y_of_a_scalar;
                  if constexpr (alpha_summand) {
                        if (alpha_o.is_a_column) sum_lgamma_alpha += lgamma(alpha_i);
                  }
                  //// (Stan's partials: with the alpha, beta summand, d/dalpha = log(beta) + log(y) - digamma(alpha);
                  ////  d/dy = (alpha - 1) / y - beta; d/dbeta = alpha / beta - y)
                  if constexpr (alpha_beta_summand) {
                        const double log_beta_i = beta_o.is_a_column ? std::log(beta_i) : log_beta_of_a_scalar;
                        if (alpha_o.is_a_column || beta_o.is_a_column) sum_alpha_log_beta += alpha_i * log_beta_i;
                        if constexpr (alpha_has_vars) {
                              const double digamma_alpha_i
                                  = alpha_o.is_a_column ? digamma(alpha_i) : digamma_alpha_of_a_scalar;
                              alpha_o.take_the_partial(i, log_beta_i + log_y_i - digamma_alpha_i);
                        }
                  }
                  if constexpr (y_alpha_summand) {
                        if (y_o.is_a_column || alpha_o.is_a_column) sum_alpha_log_y += (alpha_i - 1.0) * log_y_i;
                  }
                  if constexpr (y_beta_summand) {
                        if (y_o.is_a_column || beta_o.is_a_column) sum_beta_y += beta_i * y_i;
                  }
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, (alpha_i - 1) / y_i - beta_i);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, alpha_i / beta_i - y_i);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
      }
      const double N = static_cast<double>(R);
      if constexpr (alpha_summand) {
            if (!alpha_o.is_a_column) sum_lgamma_alpha = lgamma(alpha_o.number) * N;
      }
      if constexpr (alpha_beta_summand) {
            if (!alpha_o.is_a_column && !beta_o.is_a_column) {
                  sum_alpha_log_beta = alpha_o.number * log_beta_of_a_scalar * N;
            }
      }
      if constexpr (y_alpha_summand) {
            if (!y_o.is_a_column && !alpha_o.is_a_column) {
                  sum_alpha_log_y = (alpha_o.number - 1.0) * log_y_of_a_scalar * N;
            }
      }
      if constexpr (y_beta_summand) {
            if (!y_o.is_a_column && !beta_o.is_a_column) sum_beta_y = beta_o.number * y_o.number * N;
      }
      //// (cut SN1g, cdb946f3's 18:2x: stock's terms left to right (:93-108), sum(term) * N / size; a column arm's
      ////  carried sum takes its * N / size here, a one-number arm is already stock's one term * N / 1)
      if constexpr (alpha_beta_summand) {
            if (alpha_o.is_a_column || beta_o.is_a_column) {
                  sum_alpha_log_beta = sum_alpha_log_beta * N / static_cast<double>(stan::math::max_size(alpha, beta));
            }
      }
      if constexpr (y_alpha_summand) {
            if (y_o.is_a_column || alpha_o.is_a_column) {
                  sum_alpha_log_y = sum_alpha_log_y * N / static_cast<double>(stan::math::max_size(alpha, y));
            }
      }
      if constexpr (y_beta_summand) {
            if (y_o.is_a_column || beta_o.is_a_column) {
                  sum_beta_y = sum_beta_y * N / static_cast<double>(stan::math::max_size(beta, y));
            }
      }
      double logp = 0.0;
      // if constexpr (alpha_summand) logp = -sum_lgamma_alpha;
      if constexpr (alpha_summand) {
            logp = alpha_o.is_a_column ? -sum_lgamma_alpha * N / static_cast<double>(stan::math::size(alpha)) : -sum_lgamma_alpha;
      }
      if constexpr (alpha_beta_summand) logp += sum_alpha_log_beta;
      if constexpr (y_alpha_summand) logp += sum_alpha_log_y;
      if constexpr (y_beta_summand) logp -= sum_beta_y;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of gamma_lpdf, as the chunk loop above takes them: (alpha - 1) / y - beta for y,
            ////  log beta + log y - digamma(alpha) for alpha, alpha / beta - y for beta (prim/prob/gamma_lpdf.hpp :95-115);
            ////  a scalar alpha's digamma once a chunk, a column's once an element, as chi_square_lpdf's nu; the
            ////  operands' values read from their own records in the store, nothing captured)
            //// (cut KL1gm: the lines as stock's body: log_beta held (Eigen's log), alpha's line log_beta + log(y) -
            ////  digamma(alpha) as one expression (coefficient-wise, as stock's, whose log_y is not held when alpha has vars),
            ////  y's (alpha - 1) / y - beta and beta's alpha / beta - y. A held column copied first into its own room; with y
            ////  a column, alpha's line into log_beta's piece in place (log_y's piece when beta is one number) and beta's into
            ////  log_y's piece, then y's into its room, then the two copied into their rooms; with y one number, beta's then
            ////  alpha's, each into its own room. The LN1 path and the row loop after it, kept, no longer reached for a room
            ////  asked)
            const auto lines = [piece_of_log_y = w_log_y, piece_of_log_beta = w_log_beta](const operand_run_by_chunks* operands,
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
                        ::nico::auto_chunking::never_run_unchunked("gamma_lpdf's lines with a held column and no room for its values", m);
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
                        //// (a piece of the forward of at least m numbers, else a stop by name)
                        const auto place_of_the_piece = [m](const workspace_of_a_chunk& piece) -> double* {
                              if (piece.place == nullptr || piece.room < m) {
                                    ::nico::auto_chunking::never_run_unchunked("gamma_lpdf's lines with no piece of the forward for an intermediate", m);
                              }
                              return piece.place;
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& beta_val) {
                              //// (Stan's digamma of alpha, apply_scalar_unary: its scalar digamma on each element; a number
                              ////  its digamma)
                              const auto digamma_of_alpha = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value) {
                                          return stan::math::digamma(static_cast<double>(alpha_val));
                                    } else {
                                          return alpha_val.unaryExpr([](const double x) { return stan::math::digamma(x); });
                                    }
                              }();
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val * alpha_val + beta_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("gamma_lpdf's lines with every operand a number", m);
                              } else if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                                    //// (y one number. beta one number (it has no room): beta's line none, alpha's into its room.
                                    ////  beta a column (cut KL1gm b): alpha's line first into log_beta's piece, while alpha and beta
                                    ////  are both whole, then beta's line into its room, then the piece copied into alpha's room)
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value) {
                                          if (beta_room != nullptr) partials_of_a_chunk(beta_room, m) = alpha_val / beta_val - y_val;
                                          if (alpha_room != nullptr) {
                                                partials_of_a_chunk(alpha_room, m) = std::log(static_cast<double>(beta_val)) + std::log(static_cast<double>(y_val)) - digamma_of_alpha;
                                          }
                                    } else {
                                          double* place_of_alpha_line = nullptr;
                                          if (alpha_room != nullptr) {
                                                place_of_alpha_line = place_of_the_piece(piece_of_log_beta);
                                                partials_of_a_chunk log_beta(place_of_alpha_line, m);
                                                log_beta = log_of(beta_val);
                                                log_beta = log_beta + std::log(static_cast<double>(y_val)) - digamma_of_alpha;
                                          }
                                          if (beta_room != nullptr) partials_of_a_chunk(beta_room, m) = alpha_val / beta_val - y_val;
                                          if (alpha_room != nullptr) partials_of_a_chunk(alpha_room, m) = array_of_a_chunk(place_of_alpha_line, m);
                                    }
                              } else {
                                    //// (y a column: alpha's and beta's lines into the forward's pieces first, y's into its room, then
                                    ////  the two copied into their rooms)
                                    double* place_of_alpha_line = nullptr;
                                    if (alpha_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(beta_val)>>::value) {
                                                place_of_alpha_line = place_of_the_piece(piece_of_log_y);
                                                partials_of_a_chunk(place_of_alpha_line, m) = std::log(static_cast<double>(beta_val)) + log_of(y_val) - digamma_of_alpha;
                                          } else {
                                                place_of_alpha_line = place_of_the_piece(piece_of_log_beta);
                                                partials_of_a_chunk log_beta(place_of_alpha_line, m);
                                                log_beta = log_of(beta_val);
                                                log_beta = log_beta + log_of(y_val) - digamma_of_alpha;
                                          }
                                    }
                                    double* place_of_beta_line = nullptr;
                                    if (beta_room != nullptr) {
                                          place_of_beta_line = place_of_the_piece(piece_of_log_y);
                                          partials_of_a_chunk(place_of_beta_line, m) = alpha_val / beta_val - y_val;
                                    }
                                    if (y_room != nullptr) partials_of_a_chunk(y_room, m) = (alpha_val - 1.0) / y_val - beta_val;
                                    if (beta_room != nullptr) partials_of_a_chunk(beta_room, m) = array_of_a_chunk(place_of_beta_line, m);
                                    if (alpha_room != nullptr) partials_of_a_chunk(alpha_room, m) = array_of_a_chunk(place_of_alpha_line, m);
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
                  const double digamma_alpha_of_a_scalar
                      = (alpha_room != nullptr && !alpha_r.is_a_column) ? stan::math::digamma(alpha_r.value(s)) : 0.0;
                  //// (cut EX4: a scalar beta's and a scalar y's log once, as stock's log(beta_val) and log(y_val), sized
                  ////  to their operand, prim/prob/gamma_lpdf.hpp :95-98)
                  const double log_beta_of_a_scalar
                      = (alpha_room != nullptr && !beta_r.is_a_column) ? std::log(beta_r.value(s)) : 0.0;
                  const double log_y_of_a_scalar
                      = (alpha_room != nullptr && !y_r.is_a_column) ? std::log(y_r.value(s)) : 0.0;
                  //// (cut LN1b, LN1's form: a column y's log of the chunk is Stan's own log(y_val), Eigen's array log of
                  ////  the chunk's values, as the forward (log_of, :90) and stock's body take it, written into alpha's
                  ////  room; each row reads it back before its own alpha partial is written over it. A y with no plain
                  ////  values (a function of an operand) keeps the row's std::log below)
                  if (alpha_room != nullptr && y_r.is_a_column && m > 0) (void)y_r.value(s);
                  const bool log_y_of_the_chunk_at_once
                      = alpha_room != nullptr && y_r.is_a_column && m > 0 && y_r.plain_values != nullptr;
                  if (log_y_of_the_chunk_at_once) {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                            = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m).log();
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double y_dbl = y_r.value(n);
                        const double alpha_dbl = alpha_r.value(n);
                        const double beta_dbl = beta_r.value(n);
                        if (y_room != nullptr) y_room[n - s] = (alpha_dbl - 1.0) / y_dbl - beta_dbl;
                        if (alpha_room != nullptr) {
                              const double digamma_alpha
                                  = alpha_r.is_a_column ? stan::math::digamma(alpha_dbl) : digamma_alpha_of_a_scalar;
                              // alpha_room[n - s] = std::log(beta_dbl) + std::log(y_dbl) - digamma_alpha;
                              // alpha_room[n - s] = (beta_r.is_a_column ? std::log(beta_dbl) : log_beta_of_a_scalar)
                              //                     + (y_r.is_a_column ? std::log(y_dbl) : log_y_of_a_scalar) - digamma_alpha;
                              const double log_y = log_y_of_the_chunk_at_once ? alpha_room[n - s]
                                                   : (y_r.is_a_column ? std::log(y_dbl) : log_y_of_a_scalar);
                              alpha_room[n - s] = (beta_r.is_a_column ? std::log(beta_dbl) : log_beta_of_a_scalar)
                                                  + log_y - digamma_alpha;
                        }
                        if (beta_room != nullptr) beta_room[n - s] = alpha_dbl / beta_dbl - y_dbl;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
