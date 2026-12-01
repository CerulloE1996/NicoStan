#pragma once
//// pareto_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/pareto_lpdf.hpp, term for term and in its order (log alpha,
//// -(alpha + 1) log y, alpha log y_min; its partials -(alpha / y + 1 / y), alpha / y_min, 1 / alpha + log y_min - log y),
//// written into the store of the evaluation made once instead of the containers Stan makes. The forward runs the value
//// and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// A scalar operand's log is taken once, as Stan's broadcast takes it once. Nothing bigger than min(50, chunk_size)
//// is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD9: streaming vari node for pareto_lpdf(y_const, y_min_scalar, alpha_held) over a pure-numbers held alpha
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double log_y_min_;
      stan::math::vari* const y_min_vi_;
      const double d_y_min_;

      node_of_streamed_pareto_lpdf_alpha(const double value,
                                         const long alpha_place,
                                         const long R,
                                         const long rows_of_a_chunk,
                                         const double* const y_ptr,
                                         const double y_scalar,
                                         const double log_y_min,
                                         stan::math::vari* const y_min_vi,
                                         const double d_y_min)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            log_y_min_(log_y_min),
            y_min_vi_(y_min_vi),
            d_y_min_(d_y_min) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (y_min_vi_ != nullptr) {
                  y_min_vi_->adj_ += seed * d_y_min_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double log_y_min_v = log_y_min_;
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (alpha_v.inverse() + log_y_min_v - y_v.log());
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (alpha_v.inverse() + log_y_min_v - log_y_sc);
                                                   }
                                             });

      }

};

//// (cut SD19: streaming vari node for pareto_lpdf(y_const, y_min_held, alpha_scalar) over a pure-numbers held y_min
////  DAG, Task 20b: 6 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_lpdf_y_min final : public stan::math::vari {

public:
      const long y_min_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_pareto_lpdf_y_min(const double value,
                                         const long y_min_place,
                                         const long R,
                                         const long rows_of_a_chunk,
                                         const double alpha_val,
                                         stan::math::vari* const alpha_vi,
                                         const double d_alpha)
          : stan::math::vari(value),
            y_min_place_(y_min_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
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
            stream_pure_numbers_held_reverse(y_min_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         adjs[k] = seed * (alpha_v / vals[k]);
                                                   }
                                             });

      }

};

//// (cut SD27: TH2 streaming vari node for pareto_lpdf(y_const, y_min_held, alpha_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_lpdf_y_min_alpha final : public stan::math::vari {

public:
      const long y_min_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_pareto_lpdf_y_min_alpha(const double value,
                                               const long y_min_place,
                                               const long alpha_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const double* const y_ptr,
                                               const double y_scalar)
          : stan::math::vari(value),
            y_min_place_(y_min_place),
            alpha_place_(alpha_place),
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
            const auto on_chunk = [seed, y_ptr, log_y_sc](const long b,
                                                          const long m,
                                                          const double* const ym_vals,
                                                          double* const ym_adjs,
                                                          const double* const alpha_vals,
                                                          double* const alpha_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double ym_k = ym_vals[k];
                        const double a_k = alpha_vals[k];
                        const double log_y_k = y_ptr != nullptr ? std::log(y_ptr[b + k]) : log_y_sc;
                        ym_adjs[k] = seed * (a_k / ym_k);
                        alpha_adjs[k] = seed * (1.0 / a_k + std::log(ym_k) - log_y_k);
                  }
            };
            stream_pure_numbers_two_held_reverse(y_min_place_, alpha_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_scale, T_shape> pareto_lpdf_by_chunks(const T_y& y,
                                                                 const T_scale& y_min,
                                                                 const T_shape& alpha) {

      using stan::math::include_summand;
      static constexpr const char* function = "pareto_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", y_min,
                                         "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, y_min, alpha));
      //// (cut SD9: Task 20b O(chunk_size) streaming path for pareto_lpdf(y_const, y_min_scalar, alpha_held))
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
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
                  constexpr bool sd9_y_min_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double y_min_val = static_cast<double>(stan::math::value_of(y_min));
                  stan::math::vari* const y_min_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd9_y_min_has_vars) {
                              return y_min.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd9_y_min_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), y_min_vi);
                        }
                  }
                  const bool y_min_ok = y_min_val > 0.0 && std::isfinite(y_min_val);
                  const double log_y_min = y_min_ok ? std::log(y_min_val) : 0.0;
                  const double log_y_scalar = (sd9_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  constexpr bool sd9_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd9_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd9_y_min_alpha_summand = include_summand<propto, T_scale, T_shape>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_log_alpha = 0.0;
                  double sum_alpha_log_y_plus_log_y = 0.0;
                  double sum_alpha_log_y_min = 0.0;
                  double d_y_min = 0.0;
                  bool every_row_checks = y_min_ok;
                  bool a_y_below_its_y_min = false;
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
                                                             bool chunk_y_lt_ymin = false;
                                                             if constexpr (sd9_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                                   chunk_y_lt_ymin = (y_sc < y_min_val);
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v == y_v).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (std::isnan(y_ptr[b + k])) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                                   chunk_y_lt_ymin = (y_v < y_min_val).any();
                                                             }
                                                             if (chunk_y_lt_ymin) {
                                                                   a_y_below_its_y_min = true;
                                                             }
                                                             if (!y_ok || !y_min_ok || !alpha_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if (chunk_y_lt_ymin) {
                                                                   return;
                                                             }
                                                             if constexpr (sd9_alpha_summand) {
                                                                   sum_log_alpha += alpha_v.log().sum();
                                                             }
                                                             if constexpr (sd9_y_alpha_summand) {
                                                                   if constexpr (sd9_y_is_scalar) {
                                                                         sum_alpha_log_y_plus_log_y += (alpha_v * log_y_scalar + log_y_scalar).sum();
                                                                   } else {
                                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                         const auto log_y = y_v.log();
                                                                         sum_alpha_log_y_plus_log_y += (alpha_v * log_y + log_y).sum();
                                                                   }
                                                             }
                                                             if constexpr (sd9_y_min_alpha_summand) {
                                                                   sum_alpha_log_y_min += (alpha_v * log_y_min).sum();
                                                             }
                                                             if constexpr (sd9_y_min_has_vars) {
                                                                   d_y_min += (alpha_v / y_min_val).sum();
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!y_min_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", y_min_val);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                        }
                        if (a_y_below_its_y_min) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        double logp = 0.0;
                        if constexpr (sd9_alpha_summand) {
                              logp += sum_log_alpha;
                        }
                        if constexpr (sd9_y_alpha_summand) {
                              logp -= sum_alpha_log_y_plus_log_y;
                        }
                        if constexpr (sd9_y_min_alpha_summand) {
                              logp += sum_alpha_log_y_min;
                        }
                        return stan::math::var(new node_of_streamed_pareto_lpdf_alpha(logp,
                                                                                      held_place,
                                                                                      R,
                                                                                      stream_chunk,
                                                                                      y_ptr,
                                                                                      y_sc,
                                                                                      log_y_min,
                                                                                      y_min_vi,
                                                                                      d_y_min));
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(y_min, R, held_place)) {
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
                  constexpr bool sd19_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd19_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd19_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double log_alpha = alpha_ok ? std::log(alpha_val) : 0.0;
                  const double inv_alpha = alpha_ok ? (1.0 / alpha_val) : 0.0;
                  const double log_y_scalar = (sd9_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  constexpr bool sd19_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd19_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd19_y_min_alpha_summand = include_summand<propto, T_scale, T_shape>::value;
                  double sum_log_y = 0.0;
                  double sum_log_y_min = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool a_y_below_its_y_min = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_y_min = false;
                  double first_bad_y_min = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double ym_k = vals[k];
                                                                   if (!(ym_k > 0.0 && std::isfinite(ym_k))) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y_min) {
                                                                               has_bad_y_min = true;
                                                                               first_bad_y_min = ym_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   } else if (y_k < ym_k) {
                                                                         a_y_below_its_y_min = true;
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                             }
                                                             if (!alpha_ok || has_bad_y || has_bad_y_min || a_y_below_its_y_min) {
                                                                   return;
                                                             }
                                                             for (long k = 0; k < m; k++) {
                                                                   const double log_ym_k = std::log(vals[k]);
                                                                   const double log_y_k = sd9_y_is_scalar ? log_y_scalar : std::log(y_ptr[b + k]);
                                                                   if constexpr (sd19_y_alpha_summand) {
                                                                         sum_log_y += log_y_k;
                                                                   }
                                                                   if constexpr (sd19_y_min_alpha_summand) {
                                                                         sum_log_y_min += log_ym_k;
                                                                   }
                                                                   if constexpr (sd19_alpha_has_vars) {
                                                                         d_alpha += inv_alpha + log_ym_k - log_y_k;
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_y_min) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_y_min);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_scale, T_shape>::value) {
                              return 0.0;
                        }
                        if (a_y_below_its_y_min) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd19_alpha_summand) {
                              logp = log_alpha * N_rows;
                        }
                        if constexpr (sd19_y_alpha_summand) {
                              logp -= (alpha_val + 1.0) * sum_log_y;
                        }
                        if constexpr (sd19_y_min_alpha_summand) {
                              logp += alpha_val * sum_log_y_min;
                        }
                        return stan::math::var(new node_of_streamed_pareto_lpdf_y_min(logp, held_place, R, stream_chunk, alpha_val, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            //// (cut SD27: TH2 O(chunk_size) zero-scratch streaming path for pareto_lpdf(y_const, y_min_held, alpha_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long y_min_place = -1;
            long alpha_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(y_min, R, y_min_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && y_min_place != alpha_place) {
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
                  const double log_y_scalar = (sd9_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  constexpr bool sd27_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd27_y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
                  constexpr bool sd27_y_min_alpha_summand = include_summand<propto, T_scale, T_shape>::value;
                  double sum_log_alpha = 0.0;
                  double sum_alpha_p1_log_y = 0.0;
                  double sum_alpha_log_y_min = 0.0;
                  bool every_row_checks = true;
                  bool has_edge_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_y_min = false;
                  double first_bad_y_min = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const ym_vals,
                                            const double* const alpha_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double ym_k = ym_vals[k];
                              const double a_k = alpha_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              }
                              if (!(ym_k > 0.0 && std::isfinite(ym_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_y_min) {
                                          has_bad_y_min = true;
                                          first_bad_y_min = ym_k;
                                    }
                              }
                              if (!(a_k > 0.0 && std::isfinite(a_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                              if (!std::isnan(y_k) && (y_k < ym_k || !std::isfinite(y_k))) {
                                    chunk_ok = false;
                                    has_edge_y = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_y_min || has_bad_alpha) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double log_y_k = sd9_y_is_scalar ? log_y_scalar : std::log(y_k);
                              const double ym_k = ym_vals[k];
                              const double a_k = alpha_vals[k];
                              if constexpr (sd27_alpha_summand) {
                                    sum_log_alpha += std::log(a_k);
                              }
                              if constexpr (sd27_y_alpha_summand) {
                                    sum_alpha_p1_log_y += (a_k + 1.0) * log_y_k;
                              }
                              if constexpr (sd27_y_min_alpha_summand) {
                                    sum_alpha_log_y_min += a_k * std::log(ym_k);
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(y_min_place, alpha_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_y_min) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_y_min);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                        }
                        if (!has_edge_y) {
                              if constexpr (!include_summand<propto, T_y, T_scale, T_shape>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd27_alpha_summand) logp = sum_log_alpha;
                              if constexpr (sd27_y_alpha_summand) logp -= sum_alpha_p1_log_y;
                              if constexpr (sd27_y_min_alpha_summand) logp += sum_alpha_log_y_min;
                              return stan::math::var(new node_of_streamed_pareto_lpdf_y_min_alpha(logp,
                                                                                                  y_min_place,
                                                                                                  alpha_place,
                                                                                                  R,
                                                                                                  stream_chunk,
                                                                                                  y_ptr,
                                                                                                  y_sc));
                        }
                  }
            }
      }
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>();
      //// (kind 3 (#3's bytes test) only when it saves a store: under kind 3 a column of numbers is copied into the
      ////  store of the evaluation for the reverse (operand_of), so its columns of vars must outnumber its columns of
      ////  numbers; a column of vars has no store of partials then, its partials worked out again chunk by chunk)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, y_min, alpha)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(y_min, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& y_min_o = o[1];
      operand_run_by_chunks& alpha_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool y_min_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool alpha_summand = include_summand<propto, T_shape>::value;
      constexpr bool y_alpha_summand = include_summand<propto, T_y, T_shape>::value;
      constexpr bool y_min_alpha_summand = include_summand<propto, T_scale, T_shape>::value;
      //// (the log of a scalar operand, taken once: Stan takes it once and broadcasts it to every row)
      const double log_y_of_a_scalar = y_o.is_a_column ? 0.0 : std::log(y_o.number);
      const double log_y_min_of_a_scalar = y_min_o.is_a_column ? 0.0 : std::log(y_min_o.number);
      const double log_alpha_of_a_scalar = alpha_o.is_a_column ? 0.0 : std::log(alpha_o.number);
      double logp = 0.0;
      bool every_row_checks = true;
      //// (Stan's early return: a y below its y_min gives LOG_ZERO, no gradient; such a row's maths is not made)
      bool a_y_below_its_y_min = false;
      //// (Stan's own Eigen body of pareto_lpdf on each chunk, term for term: log_y = log(y_val) and log_y_min =
      ////  log(y_min_val) held in the one workspace of the chunks (Stan's to_ref; of a scalar, the one number above),
      ////  sum(log(alpha_val)), sum(alpha_val log_y + log_y), sum(alpha_val log_y_min), the partials -(alpha_val inv_y +
      ////  inv_y), alpha_val / y_min_val and inv(alpha_val) + log_y_min - log_y; Stan's three summands kept apart and
      ////  added in Stan's order after the chunks; a scalar summand counts once a row, as Stan's * N / max_size)
      constexpr bool y_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool y_min_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      double sum_log_alpha = 0.0;
      double sum_alpha_log_y_plus_log_y = 0.0;
      double sum_alpha_log_y_min = 0.0;
      workspace_of_a_chunk w_log_y, w_log_y_min;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(y_min_o, y_min, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto y_min_val = values_of_the_chunk(y_min_o, y_min, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            //// (Stan's checks: y not NaN (equal to itself); y_min, alpha positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((y_min_val > 0.0) && (y_min_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity));
            a_y_below_its_y_min = a_y_below_its_y_min || any_one_of(y_val < y_min_val);
            const auto log_y = [&]() {
                  if constexpr (y_is_a_scalar) {
                        return log_y_of_a_scalar;
                  } else {
                        return w_log_y.hold(log_of(y_val), n);
                  }
            }();
            (void)log_y;
            if constexpr (alpha_summand) {
                  if constexpr (alpha_is_a_scalar) {
                        //// (cut SN1p b, cdb946f3's FASTER WAY: a one-number alpha's term is its log times N after the
                        ////  chunks, so its sum here is dead; kept)
                        // sum_log_alpha += sum_of_the_chunk(log_alpha_of_a_scalar, n);
                  } else {
                        sum_log_alpha += sum_of_the_chunk(log_of(alpha_val), n);
                  }
            }
            if constexpr (y_alpha_summand) {
                  sum_alpha_log_y_plus_log_y += sum_of_the_chunk(alpha_val * log_y + log_y, n);
            }
            if constexpr (y_has_vars) {
                  take_the_partials_of_the_chunk(y_o, s, n, -(alpha_val * (1.0 / y_val) + 1.0 / y_val));
            }
            if constexpr (y_min_has_vars) {
                  take_the_partials_of_the_chunk(y_min_o, s, n, alpha_val / y_min_val);
            }
            if constexpr (y_min_alpha_summand) {
                  const auto log_y_min = [&]() {
                        if constexpr (y_min_is_a_scalar) {
                              return log_y_min_of_a_scalar;
                        } else {
                              return w_log_y_min.hold(log_of(y_min_val), n);
                        }
                  }();
                  sum_alpha_log_y_min += sum_of_the_chunk(alpha_val * log_y_min, n);
                  if constexpr (alpha_has_vars) {
                        take_the_partials_of_the_chunk(alpha_o, s, n, 1.0 / alpha_val + log_y_min - log_y);
                  }
            }
      }
      //// (Stan's own log density, its terms in its order)
      //// (cut SN1p: stock's sum(...) * N / size or max_size of the term's own operands (:66, :69, :85), left to right;
      ////  when the term's operands are all one number, stock's sum is that one value, times N. The three lines
      ////  before, kept)
      // if constexpr (alpha_summand) logp += sum_log_alpha;
      // if constexpr (y_alpha_summand) logp -= sum_alpha_log_y_plus_log_y;
      // if constexpr (y_min_alpha_summand) logp += sum_alpha_log_y_min;
      const double N_of_the_rows = static_cast<double>(R);
      if constexpr (alpha_summand) {
            logp += alpha_o.is_a_column ? sum_log_alpha * N_of_the_rows / static_cast<double>(stan::math::size(alpha))
                                        : log_alpha_of_a_scalar * N_of_the_rows;
      }
      if constexpr (y_alpha_summand) {
            logp -= (y_o.is_a_column || alpha_o.is_a_column)
                        ? sum_alpha_log_y_plus_log_y * N_of_the_rows / static_cast<double>(stan::math::max_size(alpha, y))
                        : (alpha_o.number * log_y_of_a_scalar + log_y_of_a_scalar) * N_of_the_rows;
      }
      if constexpr (y_min_alpha_summand) {
            logp += (y_min_o.is_a_column || alpha_o.is_a_column)
                        ? sum_alpha_log_y_min * N_of_the_rows / static_cast<double>(stan::math::max_size(alpha, y_min))
                        : alpha_o.number * log_y_min_of_a_scalar * N_of_the_rows;
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(y_min_o, y_min, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double y_min_i = y_min_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: y not NaN; y_min, alpha positive finite)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(y_min_i) && y_min_i > 0
                      && std::isfinite(alpha_i) && alpha_i > 0;
                  if (y_i < y_min_i) {
                        a_y_below_its_y_min = true;
                        continue;
                  }
                  const double log_y = y_o.is_a_column ? std::log(y_i) : log_y_of_a_scalar;
                  //// (Stan's own log density, its terms in its order)
                  if constexpr (alpha_summand) {
                        logp += alpha_o.is_a_column ? std::log(alpha_i) : log_alpha_of_a_scalar;
                  }
                  if constexpr (y_alpha_summand) {
                        logp -= alpha_i * log_y + log_y;
                  }
                  //// (Stan's partials)
                  if constexpr (y_has_vars) {
                        const double inv_y = 1.0 / y_i;
                        y_o.take_the_partial(i, -(alpha_i * inv_y + inv_y));
                  }
                  if constexpr (y_min_has_vars) {
                        y_min_o.take_the_partial(i, alpha_i / y_min_i);
                  }
                  if constexpr (y_min_alpha_summand) {
                        const double log_y_min = y_min_o.is_a_column ? std::log(y_min_i) : log_y_min_of_a_scalar;
                        logp += alpha_i * log_y_min;
                        if constexpr (alpha_has_vars) {
                              alpha_o.take_the_partial(i, 1.0 / alpha_i + log_y_min - log_y);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(y_min));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
      }
      if (a_y_below_its_y_min) {
            return stan::math::var(stan::math::LOG_ZERO);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_lpdf, as the kept element loop above takes them: d/dy = -(alpha inv_y +
            ////  inv_y), d/dy_min = alpha / y_min, d/dalpha = 1 / alpha + log_y_min - log_y; the operands' values read
            ////  from their own records, nothing captured)
            const auto partials_of_a_chunk = [](const operand_run_by_chunks* operands,
                                                const int k,
                                                const long s,
                                                const long n,
                                                double* partials) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& y_min_r = operands[1];
                  const operand_run_by_chunks& alpha_r = operands[2];
                  if (k == 0) {
                        for (long i = s; i < s + n; i++) {
                              const double alpha_i = alpha_r.value(i);
                              const double inv_y = 1.0 / y_r.value(i);
                              partials[i - s] = -(alpha_i * inv_y + inv_y);
                        }
                  } else if (k == 1) {
                        for (long i = s; i < s + n; i++) {
                              partials[i - s] = alpha_r.value(i) / y_min_r.value(i);
                        }
                  } else {
                        for (long i = s; i < s + n; i++) {
                              const double log_y = std::log(y_r.value(i));
                              const double log_y_min = std::log(y_min_r.value(i));
                              partials[i - s] = 1.0 / alpha_r.value(i) + log_y_min - log_y;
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
