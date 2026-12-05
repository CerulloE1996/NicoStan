#pragma once
//// weibull_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/weibull_lpdf.hpp, term for term and in its order (log(y), log(sigma),
//// 1 / sigma, (y / sigma)^alpha, the summands of the log density and the partials), written into the store of the
//// evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions on the
//// chunk's view of the operands (values_of_the_chunk), pow Stan's scalar pow on each element as apply_scalar_binary
//// runs it, its to_ref intermediates held in the one workspace of the chunks, taken once and reused for every chunk; a
//// scalar operand is a number in them, its terms one number a chunk, never one a row, and a summand of scalars only is
//// Stan's one value times N, as Stan's sum(...) * N / size(...); Stan's LOG_ZERO when a y is negative. The forward runs
//// chunk by chunk, the chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut SD4: streaming vari node for weibull_lpdf(y_const, alpha_scalar, sigma_held) over a pure-numbers held sigma
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281633L, zero O(R) stores)
class node_of_streamed_weibull_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_weibull_lpdf_sigma(const double value,
                                          const long sigma_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const double* const y_ptr,
                                          const double y_scalar,
                                          const double alpha_val,
                                          stan::math::vari* const alpha_vi,
                                          const double d_alpha)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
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
            const double seed_alpha = seed * alpha_v;
            const bool use_seed_alpha = std::isfinite(seed_alpha) && (seed_alpha != 0.0);
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   if (y_ptr_ != nullptr) {
                                                         const double* const y_b = y_ptr_ + b;
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double inv_s = 1.0 / vals[k];
                                                               const double pow_k = std::pow(y_b[k] * inv_s, alpha_v);
                                                               adjs[k] = use_seed_alpha ? (seed_alpha * inv_s * (pow_k - 1.0))
                                                                                        : (seed * (alpha_v * inv_s * (pow_k - 1.0)));
                                                         }
                                                   } else {
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double inv_s = 1.0 / vals[k];
                                                               const double pow_k = std::pow(y_scalar_ * inv_s, alpha_v);
                                                               adjs[k] = use_seed_alpha ? (seed_alpha * inv_s * (pow_k - 1.0))
                                                                                        : (seed * (alpha_v * inv_s * (pow_k - 1.0)));
                                                         }
                                                   }
                                             });

      }

};

//// (cut SD14: streaming vari node for weibull_lpdf(y_const, alpha_held, sigma_scalar) over a pure-numbers held alpha
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_weibull_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_weibull_lpdf_alpha(const double value,
                                          const long alpha_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const double* const y_ptr,
                                          const double y_scalar,
                                          const double sigma_val,
                                          stan::math::vari* const sigma_vi,
                                          const double d_sigma)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_val_(sigma_val),
            sigma_vi_(sigma_vi),
            d_sigma_(d_sigma) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (sigma_vi_ != nullptr) {
                  sigma_vi_->adj_ += seed * d_sigma_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double inv_sigma = 1.0 / sigma_val_;
            const double log_sigma = std::log(sigma_val_);
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double alpha_k = vals[k];
                                                         const double y_k = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         const double log_y_k = y_ptr_ != nullptr ? std::log(y_k) : log_y_sc;
                                                         const double pow_k = std::pow(y_k * inv_sigma, alpha_k);
                                                         adjs[k] = seed * (1.0 / alpha_k + (1.0 - pow_k) * (log_y_k - log_sigma));
                                                   }
                                             });

      }

};

//// (cut SD25: TH2 streaming vari node for weibull_lpdf(y_const, alpha_held, sigma_held) over two pure-numbers held
////  DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_weibull_lpdf_alpha_sigma final : public stan::math::vari {

public:
      const long alpha_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_weibull_lpdf_alpha_sigma(const double value,
                                                const long alpha_place,
                                                const long sigma_place,
                                                const long R,
                                                const long rows_of_a_chunk,
                                                const double* const y_ptr,
                                                const double y_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            sigma_place_(sigma_place),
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
                                                                const double* const sigma_vals,
                                                                double* const sigma_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double log_y_k = y_ptr != nullptr ? std::log(y_k) : log_y_sc;
                        const double alpha_k = alpha_vals[k];
                        const double sigma_k = sigma_vals[k];
                        const double inv_sigma = 1.0 / sigma_k;
                        const double log_sigma = std::log(sigma_k);
                        const double pow_k = std::pow(y_k * inv_sigma, alpha_k);
                        alpha_adjs[k] = seed * (1.0 / alpha_k + (1.0 - pow_k) * (log_y_k - log_sigma));
                        sigma_adjs[k] = seed * (alpha_k * inv_sigma * (pow_k - 1.0));
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_lpdf_by_chunks(const T_y& y,
                                                                  const T_shape& alpha,
                                                                  const T_scale& sigma) {

      using stan::math::include_summand;
      using std::pow;
      static constexpr const char* function = "weibull_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, sigma));
      //// (cut SD4: Task 20b O(chunk_size) streaming path for weibull_lpdf(y_const, alpha_scalar, sigma_held))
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
                    && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const work = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281633L>>(2 * chunk_cap).data();
                  double* const log_y_buf = work;
                  double* const log_sigma_buf = work + chunk_cap;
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
                  const double inv_alpha = alpha_ok ? (1.0 / alpha_val) : 0.0;
                  const double log_y_scalar = (sd4_y_is_scalar && y_sc >= 0.0) ? std::log(y_sc) : 0.0;
                  constexpr bool sd4_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd4_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd4_alpha_sigma_summand = include_summand<propto, T_shape, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_pow = 0.0;
                  double sum_log_y = 0.0;
                  double sum_log_sigma = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = true;
                  bool a_y_is_negative = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(vals, m);
                                                             const bool sigma_ok = ((sigma_v > 0.0) && (sigma_v < inf)).all();
                                                             if ((sigma_ok == false) && (has_bad_sigma == false)) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if ((vals[k] > 0.0 && std::isfinite(vals[k])) == false) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             bool chunk_y_neg = false;
                                                             if constexpr (sd4_y_is_scalar) {
                                                                   y_ok = std::isfinite(y_sc);
                                                                   chunk_y_neg = y_sc < 0.0;
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v > -inf) && (y_v < inf)).all();
                                                                   chunk_y_neg = (y_v < 0.0).any();
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (std::isfinite(y_ptr[b + k]) == false) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && y_ok && sigma_ok;
                                                             a_y_is_negative = a_y_is_negative || chunk_y_neg;
                                                             if ((alpha_ok == false) || (y_ok == false) || (sigma_ok == false) || chunk_y_neg) return;
                                                             if constexpr (sd4_alpha_sigma_summand || sd4_alpha_has_vars) {
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_sigma(log_sigma_buf, m);
                                                                   log_sigma = sigma_v.log();
                                                                   if constexpr (sd4_alpha_sigma_summand) {
                                                                         sum_log_sigma += log_sigma.sum();
                                                                   }
                                                             }
                                                             if constexpr (sd4_y_is_scalar) {
                                                                   double chunk_pow = 0.0;
                                                                   double chunk_d_alpha = 0.0;
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         const double pow_k = std::pow(y_sc / vals[k], alpha_val);
                                                                         chunk_pow += pow_k;
                                                                         if constexpr (sd4_alpha_has_vars) {
                                                                               chunk_d_alpha += (1.0 - pow_k) * (log_y_scalar - log_sigma_buf[k]);
                                                                         }
                                                                   }
                                                                   sum_pow += chunk_pow;
                                                                   if constexpr (sd4_alpha_has_vars) {
                                                                         d_alpha += static_cast<double>(m) * inv_alpha + chunk_d_alpha;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   if constexpr (sd4_y_alpha_summand || sd4_alpha_has_vars) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> log_y(log_y_buf, m);
                                                                         log_y = y_v.log();
                                                                         if constexpr (sd4_y_alpha_summand) {
                                                                               sum_log_y += log_y.sum();
                                                                         }
                                                                   }
                                                                   const double* const y_b = y_ptr + b;
                                                                   double chunk_pow = 0.0;
                                                                   double chunk_d_alpha = 0.0;
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         const double pow_k = std::pow(y_b[k] / vals[k], alpha_val);
                                                                         chunk_pow += pow_k;
                                                                         if constexpr (sd4_alpha_has_vars) {
                                                                               chunk_d_alpha += (1.0 - pow_k) * (log_y_buf[k] - log_sigma_buf[k]);
                                                                         }
                                                                   }
                                                                   sum_pow += chunk_pow;
                                                                   if constexpr (sd4_alpha_has_vars) {
                                                                         d_alpha += static_cast<double>(m) * inv_alpha + chunk_d_alpha;
                                                                   }
                                                             }
                                                       })) {
                        if ((every_row_checks == false) || (alpha_ok == false)) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (a_y_is_negative) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        if constexpr (include_summand<propto, T_y, T_shape, T_scale>::value == false) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        double logp = -sum_pow;
                        if constexpr (sd4_alpha_summand) {
                              logp += std::log(alpha_val) * N;
                        }
                        if constexpr (sd4_y_alpha_summand) {
                              if constexpr (sd4_y_is_scalar) {
                                    logp += (alpha_val - 1.0) * log_y_scalar * N;
                              } else {
                                    logp += ((alpha_val - 1.0) * sum_log_y) * N / static_cast<double>(stan::math::max_size(alpha, y));
                              }
                        }
                        if constexpr (sd4_alpha_sigma_summand) {
                              logp -= (alpha_val * sum_log_sigma) * N / static_cast<double>(stan::math::max_size(alpha, sigma));
                        }
                        return stan::math::var(new node_of_streamed_weibull_lpdf_sigma(logp, held_place, R, stream_chunk, y_ptr, y_sc, alpha_val, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd4_y_is_scalar || sd4_y_is_contig_double)
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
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
                  constexpr bool sd14_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd14_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd14_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  const double log_y_scalar = (sd4_y_is_scalar && y_sc >= 0.0) ? std::log(y_sc) : 0.0;
                  constexpr bool sd14_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd14_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd14_alpha_sigma_summand = include_summand<propto, T_shape, T_scale>::value;
                  double sum_pow = 0.0;
                  double sum_log_alpha = 0.0;
                  double sum_alpha_minus_1_log_y = 0.0;
                  double sum_alpha_log_sigma = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = true;
                  bool a_y_is_negative = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             bool chunk_y_neg = false;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double alpha_k = vals[k];
                                                                   if (!(alpha_k > 0.0 && std::isfinite(alpha_k))) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_alpha) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = alpha_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd4_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (!std::isfinite(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   } else if (y_k < 0.0) {
                                                                         chunk_y_neg = true;
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             a_y_is_negative = a_y_is_negative || chunk_y_neg;
                                                             if (!sigma_ok || !chunk_ok || chunk_y_neg) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double alpha_k = vals[k];
                                                                   const double y_k = sd4_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   const double log_y_k = sd4_y_is_scalar ? log_y_scalar : std::log(y_k);
                                                                   const double pow_k = std::pow(y_k * inv_sigma, alpha_k);
                                                                   sum_pow += pow_k;
                                                                   if constexpr (sd14_alpha_summand) {
                                                                         sum_log_alpha += std::log(alpha_k);
                                                                   }
                                                                   if constexpr (sd14_y_alpha_summand) {
                                                                         sum_alpha_minus_1_log_y += (alpha_k - 1.0) * log_y_k;
                                                                   }
                                                                   if constexpr (sd14_alpha_sigma_summand) {
                                                                         sum_alpha_log_sigma += alpha_k * log_sigma;
                                                                   }
                                                                   if constexpr (sd14_sigma_has_vars) {
                                                                         d_sigma += alpha_k * inv_sigma * (pow_k - 1.0);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !sigma_ok) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                        }
                        if (a_y_is_negative) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
                              return 0.0;
                        }
                        double logp = -sum_pow;
                        if constexpr (sd14_alpha_summand) {
                              logp += sum_log_alpha;
                        }
                        if constexpr (sd14_y_alpha_summand) {
                              logp += sum_alpha_minus_1_log_y;
                        }
                        if constexpr (sd14_alpha_sigma_summand) {
                              logp -= sum_alpha_log_sigma;
                        }
                        return stan::math::var(new node_of_streamed_weibull_lpdf_alpha(logp, held_place, R, stream_chunk, y_ptr, y_sc, sigma_val, sigma_vi, d_sigma));
                  }
            }
      } else if constexpr ((sd4_y_is_scalar || sd4_y_is_contig_double)
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD25: TH2 O(chunk_size) zero-scratch streaming path for weibull_lpdf(y_const, alpha_held, sigma_held))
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
            long sigma_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place)
                && alpha_place != sigma_place) {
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
                  const double log_y_scalar = (sd4_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  constexpr bool sd25_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd25_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd25_alpha_sigma_summand = include_summand<propto, T_shape, T_scale>::value;
                  double sum_pow = 0.0;
                  double sum_log_alpha = 0.0;
                  double sum_alpha_minus_1_log_y = 0.0;
                  double sum_alpha_log_sigma = 0.0;
                  bool every_row_checks = true;
                  bool has_nonpos_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const alpha_vals,
                                            const double* const sigma_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd4_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double s_k = sigma_vals[k];
                              if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (y_k <= 0.0) {
                                    chunk_ok = false;
                                    has_nonpos_y = true;
                              }
                              if (!(a_k > 0.0 && std::isfinite(a_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                              if (!(s_k > 0.0 && std::isfinite(s_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_sigma) {
                                          has_bad_sigma = true;
                                          first_bad_sigma = s_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_alpha || has_bad_sigma) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd4_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double log_y_k = sd4_y_is_scalar ? log_y_scalar : std::log(y_k);
                              const double a_k = alpha_vals[k];
                              const double s_k = sigma_vals[k];
                              sum_pow += std::pow(y_k / s_k, a_k);
                              if constexpr (sd25_alpha_summand) {
                                    sum_log_alpha += std::log(a_k);
                              }
                              if constexpr (sd25_y_alpha_summand) {
                                    sum_alpha_minus_1_log_y += (a_k - 1.0) * log_y_k;
                              }
                              if constexpr (sd25_alpha_sigma_summand) {
                                    sum_alpha_log_sigma += a_k * std::log(s_k);
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, sigma_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (!has_nonpos_y) {
                              if constexpr (!include_summand<propto, T_y, T_shape, T_scale>::value) {
                                    return 0.0;
                              }
                              double logp = -sum_pow;
                              if constexpr (sd25_alpha_summand) logp += sum_log_alpha;
                              if constexpr (sd25_y_alpha_summand) logp += sum_alpha_minus_1_log_y;
                              if constexpr (sd25_alpha_sigma_summand) logp -= sum_alpha_log_sigma;
                              return stan::math::var(new node_of_streamed_weibull_lpdf_alpha_sigma(logp,
                                                                                                   alpha_place,
                                                                                                   sigma_place,
                                                                                                   R,
                                                                                                   stream_chunk,
                                                                                                   y_ptr,
                                                                                                   y_sc));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_shape>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_summand = include_summand<propto, T_shape>::value;
      constexpr bool y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
      constexpr bool alpha_sigma_summand = include_summand<propto, T_shape, T_scale>::value;
      constexpr bool y_is_a_column = !stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool alpha_is_a_column = !stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (the logs of a scalar operand, once: Stan's one value, for the summands of scalars only at the end)
      const double log_y_of_a_scalar = y_o.is_a_column ? 0.0 : std::log(y_o.number);
      const double log_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : std::log(sigma_o.number);
      double sum_pow = 0.0;
      double sum_log_alpha = 0.0;
      double sum_alpha_minus_1_log_y = 0.0;
      double sum_alpha_log_sigma = 0.0;
      bool every_row_checks = true;
      bool a_y_is_negative = false;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars, kind 3, read from the block at stride 1, on the block's
      ////  own main tape and in no open loop chunk: its partials go into the block's gradient in the forward, chunk by
      ////  chunk, its rows zeroed where first written as every writer's are, then added; its multiple 1, so at adjoint 1
      ////  the reverse adds nothing and reads nothing. rows_added_in_the_forward: the rows added, taken back out when a
      ////  negative y makes the density LOG_ZERO, with no gradient)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      long rows_added_in_the_forward = 0;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_log_sigma, w_inv_sigma, w_y_div_sigma_pow_alpha;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            //// (Stan's checks: y finite, alpha positive finite, sigma positive finite (between the bounds, so not nan);
            ////  Stan's own checks throw after the chunks)
            every_row_checks = every_row_checks && every_one_of((y_val > -infinity) && (y_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            //// (Stan's LOG_ZERO for a negative y)
            a_y_is_negative = a_y_is_negative || any_one_of(y_val < 0.0);
            const auto log_y = w_log_y.hold(log_of(y_val), m);
            const auto log_sigma = w_log_sigma.hold(log_of(sigma_val), m);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
            const auto y_div_sigma = y_val * inv_sigma;
            const auto y_div_sigma_pow_alpha = [&]() {
                  constexpr bool a_sc = std::is_arithmetic<std::decay_t<decltype(y_div_sigma)>>::value;
                  constexpr bool b_sc = std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value;
                  if constexpr (a_sc && b_sc) {
                        return w_y_div_sigma_pow_alpha.hold(std::pow(static_cast<double>(y_div_sigma), static_cast<double>(alpha_val)), m);
                  } else if constexpr (a_sc) {
                        const double a_number = static_cast<double>(y_div_sigma);
                        return w_y_div_sigma_pow_alpha.hold(alpha_val.unaryExpr([a_number](const double x) { return std::pow(a_number, x); }), m);
                  } else if constexpr (b_sc) {
                        const double b_number = static_cast<double>(alpha_val);
                        return w_y_div_sigma_pow_alpha.hold(y_div_sigma.unaryExpr([b_number](const double x) { return std::pow(x, b_number); }), m);
                  } else {
                        return w_y_div_sigma_pow_alpha.hold(y_div_sigma.binaryExpr(alpha_val, [](const double x, const double z) { return std::pow(x, z); }), m);
                  }
            }();
            sum_pow += sum_of_the_chunk(y_div_sigma_pow_alpha, m);
            if constexpr (alpha_summand && alpha_is_a_column) {
                  sum_log_alpha += sum_of_the_chunk(log_of(alpha_val), m);
            }
            if constexpr (y_alpha_summand && (y_is_a_column || alpha_is_a_column)) {
                  sum_alpha_minus_1_log_y += sum_of_the_chunk((alpha_val - 1.0) * log_y, m);
            }
            if constexpr (alpha_sigma_summand && (alpha_is_a_column || sigma_is_a_column)) {
                  sum_alpha_log_sigma += sum_of_the_chunk(alpha_val * log_sigma, m);
            }
            //// (Stan's partials: y (alpha (1 - p) - 1) / y; alpha 1 / alpha + (1 - p)(log y - log sigma);
            ////  sigma alpha / sigma (p - 1), p = (y / sigma)^alpha)
            if constexpr (y_has_vars) {
                  //// (cut IL1h: stock's inner int 1 (:101), so a one-number y's sum has stock's flags)
                  take_the_partials_of_the_chunk(y_o, s, m, (alpha_val * (1 - y_div_sigma_pow_alpha) - 1.0) / y_val);
            }
            if constexpr (alpha_has_vars) {
                  take_the_partials_of_the_chunk(alpha_o, s, m,
                                                 1.0 / alpha_val + (1.0 - y_div_sigma_pow_alpha) * (log_y - log_sigma));
            }
            if constexpr (sigma_has_vars) {
                  take_the_partials_of_the_chunk(sigma_o, s, m, alpha_val * inv_sigma * (y_div_sigma_pow_alpha - 1.0));
            }
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, Stan's, from the arrays
            ////  held above; none from the chunk of the first negative y on)
            if (column_added_in_the_forward != nullptr && !a_y_is_negative) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, m, (alpha_val * (1.0 - y_div_sigma_pow_alpha) - 1.0) / y_val);
                  } else if (&c == &alpha_o) {
                        c.add_the_partials_of_the_rows(s, m, 1.0 / alpha_val + (1.0 - y_div_sigma_pow_alpha) * (log_y - log_sigma));
                  } else {
                        c.add_the_partials_of_the_rows(s, m, alpha_val * inv_sigma * (y_div_sigma_pow_alpha - 1.0));
                  }
                  rows_added_in_the_forward = s + m;
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_negative) {
            //// (Stan's explicit result: LOG_ZERO, no gradient)
            //// (cut FWP1: so the rows the forward added are taken back out, chunk by chunk, the same values worked out
            ////  again in the same workspace and subtracted: rows first written by this forward go back to 0; rows another
            ////  writer had added into may differ from before in the last bit, harmless, as a LOG_ZERO proposal is
            ////  rejected)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  for (long s = 0; s < rows_added_in_the_forward; s += rows_of_a_chunk) {
                        const long m = std::min(rows_added_in_the_forward - s, rows_of_a_chunk);
                        fill_the_rows_of(y_o, y, s, m);
                        fill_the_rows_of(alpha_o, alpha, s, m);
                        fill_the_rows_of(sigma_o, sigma, s, m);
                        const auto y_val = values_of_the_chunk(y_o, y, s, m);
                        const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
                        const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
                        const auto log_y = w_log_y.hold(log_of(y_val), m);
                        const auto log_sigma = w_log_sigma.hold(log_of(sigma_val), m);
                        const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
                        const auto y_div_sigma = y_val * inv_sigma;
                        const auto y_div_sigma_pow_alpha = [&]() {
                              constexpr bool a_sc = std::is_arithmetic<std::decay_t<decltype(y_div_sigma)>>::value;
                              constexpr bool b_sc = std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value;
                              if constexpr (a_sc && b_sc) {
                                    return w_y_div_sigma_pow_alpha.hold(std::pow(static_cast<double>(y_div_sigma), static_cast<double>(alpha_val)), m);
                              } else if constexpr (a_sc) {
                                    const double a_number = static_cast<double>(y_div_sigma);
                                    return w_y_div_sigma_pow_alpha.hold(alpha_val.unaryExpr([a_number](const double x) { return std::pow(a_number, x); }), m);
                              } else if constexpr (b_sc) {
                                    const double b_number = static_cast<double>(alpha_val);
                                    return w_y_div_sigma_pow_alpha.hold(y_div_sigma.unaryExpr([b_number](const double x) { return std::pow(x, b_number); }), m);
                              } else {
                                    return w_y_div_sigma_pow_alpha.hold(y_div_sigma.binaryExpr(alpha_val, [](const double x, const double z) { return std::pow(x, z); }), m);
                              }
                        }();
                        Eigen::Map<Eigen::Array<double, -1, 1>> gradient_of_the_chunk(c.block_gradient + s, m);
                        if (&c == &y_o) {
                              gradient_of_the_chunk -= (alpha_val * (1.0 - y_div_sigma_pow_alpha) - 1.0) / y_val;
                        } else if (&c == &alpha_o) {
                              gradient_of_the_chunk -= 1.0 / alpha_val + (1.0 - y_div_sigma_pow_alpha) * (log_y - log_sigma);
                        } else {
                              gradient_of_the_chunk -= alpha_val * inv_sigma * (y_div_sigma_pow_alpha - 1.0);
                        }
                  }
            }
            return stan::math::var(stan::math::LOG_ZERO);
      }
      const double N = static_cast<double>(R);
      //// (cut SN1w, cdb946f3's 18:2x: stock's sum(term) * N / size, left to right (:88-96); a column arm's carried sum
      ////  takes its * N / size, a one-number arm is stock's one term * N / 1)
      if constexpr (alpha_summand) {
            if (!alpha_o.is_a_column) sum_log_alpha = std::log(alpha_o.number) * N;
            if (alpha_o.is_a_column) sum_log_alpha = sum_log_alpha * N / static_cast<double>(stan::math::size(alpha));
      }
      if constexpr (y_alpha_summand) {
            if (!y_o.is_a_column && !alpha_o.is_a_column) {
                  sum_alpha_minus_1_log_y = (alpha_o.number - 1.0) * log_y_of_a_scalar * N;
            } else {
                  sum_alpha_minus_1_log_y = sum_alpha_minus_1_log_y * N / static_cast<double>(stan::math::max_size(alpha, y));
            }
      }
      if constexpr (alpha_sigma_summand) {
            if (!alpha_o.is_a_column && !sigma_o.is_a_column) {
                  sum_alpha_log_sigma = alpha_o.number * log_sigma_of_a_scalar * N;
            } else {
                  sum_alpha_log_sigma = sum_alpha_log_sigma * N / static_cast<double>(stan::math::max_size(alpha, sigma));
            }
      }
      double logp = -sum_pow;
      if constexpr (alpha_summand) {
            logp += sum_log_alpha;
      }
      if constexpr (y_alpha_summand) {
            logp += sum_alpha_minus_1_log_y;
      }
      if constexpr (alpha_sigma_summand) {
            logp -= sum_alpha_log_sigma;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of weibull_lpdf, as the chunk loop above takes them, with p = pow(y / sigma, alpha):
            ////  (alpha (1 - p) - 1) / y for y, 1 / alpha + (1 - p)(log y - log sigma) for alpha, alpha inv_sigma (p - 1)
            ////  for sigma (prim/prob/weibull_lpdf.hpp); the operands' values read from their own records in the store,
            ////  nothing captured)
            //// (cut KL1lp, cdb946f3's KL1: the lines keep stock's pow (pow_of, captureless) and the places of the
            ////  forward's own pieces, chunk-long rooms of the evaluation's store the forward is done with)
            // const auto lines = [](const operand_run_by_chunks* operands,
            const auto lines = [room_of_log_y = w_log_y.place, room_of_log_sigma = w_log_sigma.place,
                                room_of_inv_sigma = w_inv_sigma.place,
                                room_of_pow = w_y_div_sigma_pow_alpha.place](const operand_run_by_chunks* operands,
                                                                             const long s,
                                                                             const long m,
                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut KL1lp: stock's to_ref sequence (prim/prob/weibull_lpdf :76-85), each one assignment of its own
                  ////  into the forward's pieces: inv(sigma_val), pow(y_val * inv_sigma, alpha_val) (std::pow each, as
                  ////  apply_scalar_binary), and for alpha's line log(y_val) and log(sigma_val) (Eigen's log); then the three
                  ////  lines (:101-112), each its own assignment into its room. A one-number operand is its double, stock's
                  ////  scalar log)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr)
                                                    && (!sigma_r.is_a_column || sigma_r.plain_values != nullptr);
                  const bool every_piece_is_there = (!y_r.is_a_column || room_of_log_y != nullptr)
                                                    && (!sigma_r.is_a_column || (room_of_log_sigma != nullptr && room_of_inv_sigma != nullptr))
                                                    && room_of_pow != nullptr;
                  if (m > 0 && every_value_is_plain && every_piece_is_there) {
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& sigma_val) {
                              const auto inv_sigma = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                          return 1.0 / static_cast<double>(sigma_val);
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_inv_sigma, m) = sigma_val.inverse();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_inv_sigma, m);
                                    }
                              }();
                              const auto y_div_sigma = y_val * inv_sigma;
                              constexpr bool a_sc = std::is_arithmetic<std::decay_t<decltype(y_div_sigma)>>::value;
                              constexpr bool b_sc = std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value;
                              if constexpr (a_sc && b_sc) {
                                    ::nico::auto_chunking::never_run_unchunked("weibull_lpdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> y_div_sigma_pow_alpha(room_of_pow, m);
                                    if constexpr (a_sc) {
                                          const double a_number = static_cast<double>(y_div_sigma);
                                          y_div_sigma_pow_alpha = alpha_val.unaryExpr([a_number](const double x) { return std::pow(a_number, x); });
                                    } else if constexpr (b_sc) {
                                          const double b_number = static_cast<double>(alpha_val);
                                          y_div_sigma_pow_alpha = y_div_sigma.unaryExpr([b_number](const double x) { return std::pow(x, b_number); });
                                    } else {
                                          y_div_sigma_pow_alpha = y_div_sigma.binaryExpr(alpha_val, [](const double x, const double z) { return std::pow(x, z); });
                                    }
                                    if (y_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m)
                                              = (alpha_val * (1.0 - y_div_sigma_pow_alpha) - 1.0) / y_val;
                                    }
                                    if (alpha_room != nullptr) {
                                          const auto log_y = [&]() {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                                                      return std::log(static_cast<double>(y_val));
                                                } else {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_y, m) = y_val.log();
                                                      return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_y, m);
                                                }
                                          }();
                                          const auto log_sigma = [&]() {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                                      return std::log(static_cast<double>(sigma_val));
                                                } else {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_sigma, m) = sigma_val.log();
                                                      return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_sigma, m);
                                                }
                                          }();
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                                                    = 1.0 / static_cast<double>(alpha_val) + (1.0 - y_div_sigma_pow_alpha) * (log_y - log_sigma);
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                                                    = alpha_val.inverse() + (1.0 - y_div_sigma_pow_alpha) * (log_y - log_sigma);
                                          }
                                    }
                                    if (sigma_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m)
                                              = alpha_val * inv_sigma * (y_div_sigma_pow_alpha - 1.0);
                                    }
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& alpha_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, alpha_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(sigma_r.plain_values + s, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, alpha_val, sigma_r.value(s));
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val) {
                              if (alpha_r.is_a_column) {
                                    with_sigma(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(alpha_r.plain_values + s, m));
                              } else {
                                    with_sigma(y_val, alpha_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_alpha(Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m));
                        } else {
                              with_alpha(y_r.value(s));
                        }
                        return;
                  }
                  //// (cut KL1lp b, KL1lpt b's form: a column with no plain values. Rows: inv_sigma = 1 / sigma and p =
                  ////  pow(y inv_sigma, alpha) (std::pow, as apply_scalar_binary), y's and sigma's lines (arithmetic), and,
                  ////  for alpha's line, y, sigma and p held in the forward's pieces and alpha in alpha's room; then
                  ////  log(y), log(sigma) and inv(alpha) + (1 - p)(log_y - log_sigma) over the chunk with Eigen, as stock's
                  ////  to_ref and packet log. A one-number y or sigma takes stock's scalar log)
                  const bool alpha_by_the_pieces = m > 0 && alpha_room != nullptr && room_of_pow != nullptr
                                                   && (y_r.is_a_column == false || room_of_log_y != nullptr)
                                                   && (sigma_r.is_a_column == false || room_of_log_sigma != nullptr);
                  if (alpha_by_the_pieces) {
                        for (long n = s; n < s + m; n++) {
                              const double y_dbl = y_r.value(n);
                              const double alpha_dbl = alpha_r.value(n);
                              const double sigma_dbl = sigma_r.value(n);
                              const double inv_sigma = 1.0 / sigma_dbl;
                              const double y_div_sigma_pow_alpha = std::pow(y_dbl * inv_sigma, alpha_dbl);
                              if (y_room != nullptr) y_room[n - s] = (alpha_dbl * (1.0 - y_div_sigma_pow_alpha) - 1.0) / y_dbl;
                              if (sigma_room != nullptr) sigma_room[n - s] = alpha_dbl * inv_sigma * (y_div_sigma_pow_alpha - 1.0);
                              if (y_r.is_a_column) room_of_log_y[n - s] = y_dbl;
                              if (sigma_r.is_a_column) room_of_log_sigma[n - s] = sigma_dbl;
                              room_of_pow[n - s] = y_div_sigma_pow_alpha;
                              alpha_room[n - s] = alpha_dbl;
                        }
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> y_div_sigma_pow_alpha(room_of_pow, m);
                        Eigen::Map<Eigen::Array<double, -1, 1>> alpha_line(alpha_room, m);
                        if (y_r.is_a_column) {
                              Eigen::Map<Eigen::Array<double, -1, 1>> log_y(room_of_log_y, m);
                              log_y = log_y.log();
                        }
                        if (sigma_r.is_a_column) {
                              Eigen::Map<Eigen::Array<double, -1, 1>> log_sigma(room_of_log_sigma, m);
                              log_sigma = log_sigma.log();
                        }
                        const double log_y_of_one_number = y_r.is_a_column ? 0.0 : std::log(y_r.value(s));
                        const double log_sigma_of_one_number = sigma_r.is_a_column ? 0.0 : std::log(sigma_r.value(s));
                        if (y_r.is_a_column && sigma_r.is_a_column) {
                              alpha_line = alpha_line.inverse() + (1.0 - y_div_sigma_pow_alpha)
                                                                      * (Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_y, m)
                                                                         - Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_sigma, m));
                        } else if (y_r.is_a_column) {
                              alpha_line = alpha_line.inverse() + (1.0 - y_div_sigma_pow_alpha)
                                                                      * (Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_y, m) - log_sigma_of_one_number);
                        } else if (sigma_r.is_a_column) {
                              alpha_line = alpha_line.inverse() + (1.0 - y_div_sigma_pow_alpha)
                                                                      * (log_y_of_one_number - Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_sigma, m));
                        } else {
                              alpha_line = alpha_line.inverse() + (1.0 - y_div_sigma_pow_alpha) * (log_y_of_one_number - log_sigma_of_one_number);
                        }
                        return;
                  }
                  //// (cut EX4: a scalar y's and a scalar sigma's log once, as stock's log(y_val) and log(sigma_val), sized
                  ////  to their operand, prim/prob/weibull_lpdf.hpp :76-81)
                  const double log_y_of_a_scalar
                      = (alpha_room != nullptr && !y_r.is_a_column) ? std::log(y_r.value(s)) : 0.0;
                  const double log_sigma_of_a_scalar
                      = (alpha_room != nullptr && !sigma_r.is_a_column) ? std::log(sigma_r.value(s)) : 0.0;
                  //// (cut LN1d, LN1b's form: a column y's log of the chunk is Stan's own log(y_val), Eigen's array log of
                  ////  the chunk's values, as the forward (log_of, :100) and stock's body take it, written into alpha's
                  ////  room; each row reads it back before its own alpha partial is written over it. A y with no plain
                  ////  values (a function of an operand) keeps the row's std::log below)
                  if (alpha_room != nullptr && y_r.is_a_column && m > 0) (void)y_r.value(s);
                  const bool log_y_of_the_chunk_at_once
                      = alpha_room != nullptr && y_r.is_a_column && m > 0 && y_r.plain_values != nullptr;
                  if (log_y_of_the_chunk_at_once) {
                        Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m)
                            = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m).log();
                  }
                  for (long n = s; n < s + m; n++) {
                        const double y_dbl = y_r.value(n);
                        const double alpha_dbl = alpha_r.value(n);
                        const double sigma_dbl = sigma_r.value(n);
                        const double inv_sigma = 1.0 / sigma_dbl;
                        const double y_div_sigma_pow_alpha = std::pow(y_dbl * inv_sigma, alpha_dbl);
                        if (y_room != nullptr) y_room[n - s] = (alpha_dbl * (1.0 - y_div_sigma_pow_alpha) - 1.0) / y_dbl;
                        // if (alpha_room != nullptr) alpha_room[n - s] = 1.0 / alpha_dbl + (1.0 - y_div_sigma_pow_alpha) * (std::log(y_dbl) - std::log(sigma_dbl));
                        // if (alpha_room != nullptr) alpha_room[n - s] = 1.0 / alpha_dbl + (1.0 - y_div_sigma_pow_alpha) * ((y_r.is_a_column ? std::log(y_dbl) : log_y_of_a_scalar) - (sigma_r.is_a_column ? std::log(sigma_dbl) : log_sigma_of_a_scalar));
                        if (alpha_room != nullptr) {
                              const double log_y = log_y_of_the_chunk_at_once ? alpha_room[n - s]
                                                   : (y_r.is_a_column ? std::log(y_dbl) : log_y_of_a_scalar);
                              alpha_room[n - s] = 1.0 / alpha_dbl + (1.0 - y_div_sigma_pow_alpha) * (log_y - (sigma_r.is_a_column ? std::log(sigma_dbl) : log_sigma_of_a_scalar));
                        }
                        if (sigma_room != nullptr) sigma_room[n - s] = alpha_dbl * inv_sigma * (y_div_sigma_pow_alpha - 1.0);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
