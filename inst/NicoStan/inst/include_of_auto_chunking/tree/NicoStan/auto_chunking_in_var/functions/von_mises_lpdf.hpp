#pragma once
//// von_mises_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/von_mises_lpdf.hpp, term for term (cos(mu - y), the sum of kappa times it,
//// -LOG_TWO_PI N, the sum of log_modified_bessel_first_kind(0, kappa), and the partials -kappa sin(y - mu) of y,
//// kappa sin(y - mu) of mu, cos(mu - y) - exp(lmbfk(1, kappa) - lmbfk(0, kappa)) of kappa), one row at a time,
//// written into the store of the evaluation made once instead of the containers Stan makes; a Bessel term of a scalar
//// kappa taken once, as Stan's sum(...) * N / size(kappa). The forward runs chunk by chunk, the chunk the calculator's
//// (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/log_modified_bessel_first_kind.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut SD10: streaming vari node for von_mises_lpdf(y_const, mu_held, kappa_scalar) over a pure-numbers held mu DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_von_mises_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double kappa_val_;
      stan::math::vari* const kappa_vi_;
      const double d_kappa_;

      node_of_streamed_von_mises_lpdf_mu(const double value,
                                         const long mu_place,
                                         const long R,
                                         const long rows_of_a_chunk,
                                         const double* const y_ptr,
                                         const double y_scalar,
                                         const double kappa_val,
                                         stan::math::vari* const kappa_vi,
                                         const double d_kappa)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            kappa_val_(kappa_val),
            kappa_vi_(kappa_vi),
            d_kappa_(d_kappa) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (kappa_vi_ != nullptr) {
                  kappa_vi_->adj_ += seed * d_kappa_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double kappa_v = kappa_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (kappa_v * (y_v - mu_v).sin());
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (kappa_v * (y_sc - mu_v).sin());
                                                   }
                                             });

      }

};

//// (cut SD16: streaming vari node for von_mises_lpdf(y_const, mu_scalar, kappa_held) over a pure-numbers held kappa
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_von_mises_lpdf_kappa final : public stan::math::vari {

public:
      const long kappa_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_von_mises_lpdf_kappa(const double value,
                                            const long kappa_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const double* const y_ptr,
                                            const double y_scalar,
                                            const double mu_val,
                                            stan::math::vari* const mu_vi,
                                            const double d_mu)
          : stan::math::vari(value),
            kappa_place_(kappa_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_val_(mu_val),
            mu_vi_(mu_vi),
            d_mu_(d_mu) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (mu_vi_ != nullptr) {
                  mu_vi_->adj_ += seed * d_mu_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double mu_v = mu_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(kappa_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double kappa_k = vals[k];
                                                         const double y_k = y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc;
                                                         adjs[k] = seed * (std::cos(mu_v - y_k) - std::exp(stan::math::log_modified_bessel_first_kind(1, kappa_k) - stan::math::log_modified_bessel_first_kind(0, kappa_k)));
                                                   }
                                             });

      }

};

//// (cut SD29: TH2 streaming vari node for von_mises_lpdf(y_const, mu_held, kappa_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_von_mises_lpdf_mu_kappa final : public stan::math::vari {

public:
      const long mu_place_;
      const long kappa_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_von_mises_lpdf_mu_kappa(const double value,
                                               const long mu_place,
                                               const long kappa_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const double* const y_ptr,
                                               const double y_scalar)
          : stan::math::vari(value),
            mu_place_(mu_place),
            kappa_place_(kappa_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const auto on_chunk = [seed, y_ptr, y_sc](const long b,
                                                      const long m,
                                                      const double* const mu_vals,
                                                      double* const mu_adjs,
                                                      const double* const kappa_vals,
                                                      double* const kappa_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double mu_k = mu_vals[k];
                        const double kap_k = kappa_vals[k];
                        mu_adjs[k] = seed * (kap_k * std::sin(y_k - mu_k));
                        kappa_adjs[k] = seed * (std::cos(mu_k - y_k)
                                                - std::exp(stan::math::log_modified_bessel_first_kind(1, kap_k)
                                                           - stan::math::log_modified_bessel_first_kind(0, kap_k)));
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, kappa_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> von_mises_lpdf_by_chunks(const T_y& y,
                                                                  const T_loc& mu,
                                                                  const T_scale& kappa) {

      using stan::math::include_summand;
      using stan::math::log_modified_bessel_first_kind;
      static constexpr const char* function = "von_mises_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         kappa);
      const long R = static_cast<long>(stan::math::max_size(y, mu, kappa));
      //// (cut SD10: Task 20b O(chunk_size) streaming path for von_mises_lpdf(y_const, mu_held, kappa_scalar))
      constexpr bool sd10_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd10_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                    && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                    && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd10_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd10_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd10_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd10_kappa_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double kappa_val = static_cast<double>(stan::math::value_of(kappa));
                  stan::math::vari* const kappa_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd10_kappa_has_vars) {
                              return kappa.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd10_kappa_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), kappa_vi);
                        }
                  }
                  const bool kappa_nonneg = kappa_val >= 0.0;
                  const bool kappa_finite = std::isfinite(kappa_val);
                  const bool kappa_ok = kappa_nonneg && kappa_finite;
                  const double log_bessel_0 = kappa_ok ? log_modified_bessel_first_kind(0, kappa_val) : 0.0;
                  const double bessel_ratio
                      = (sd10_kappa_has_vars && kappa_ok) ? std::exp(log_modified_bessel_first_kind(1, kappa_val) - log_bessel_0) : 0.0;
                  constexpr bool sd10_const_summand = include_summand<propto>::value;
                  constexpr bool sd10_kappa_summand = include_summand<propto, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_cos = 0.0;
                  bool every_row_checks = kappa_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                             const bool mu_ok = ((mu_v > -inf) && (mu_v < inf)).all();
                                                             if (!mu_ok && !has_bad_mu) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!std::isfinite(vals[k])) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd10_y_is_scalar) {
                                                                   y_ok = std::isfinite(y_sc);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v > -inf) && (y_v < inf)).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!std::isfinite(y_ptr[b + k])) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             if (!y_ok || !mu_ok || !kappa_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if constexpr (sd10_y_is_scalar) {
                                                                   sum_cos += (mu_v - y_sc).cos().sum();
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   sum_cos += (mu_v - y_v).cos().sum();
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (!kappa_nonneg) {
                                    stan::math::check_nonnegative(function, "Scale parameter", kappa_val);
                              }
                              if (!kappa_finite) {
                                    stan::math::check_finite(function, "Scale parameter", kappa_val);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = kappa_val * sum_cos;
                        if constexpr (sd10_const_summand) {
                              logp -= stan::math::LOG_TWO_PI * N_rows;
                        }
                        if constexpr (sd10_kappa_summand) {
                              logp -= log_bessel_0 * N_rows;
                        }
                        double d_kappa = 0.0;
                        if constexpr (sd10_kappa_has_vars) {
                              d_kappa = sum_cos - bessel_ratio * N_rows;
                        }
                        return stan::math::var(new node_of_streamed_von_mises_lpdf_mu(logp,
                                                                                      held_place,
                                                                                      R,
                                                                                      stream_chunk,
                                                                                      y_ptr,
                                                                                      y_sc,
                                                                                      kappa_val,
                                                                                      kappa_vi,
                                                                                      d_kappa));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd10_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(kappa, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd10_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd10_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd16_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd16_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd16_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  constexpr bool sd16_const_summand = include_summand<propto>::value;
                  constexpr bool sd16_kappa_summand = include_summand<propto, T_scale>::value;
                  double sum_k_cos = 0.0;
                  double sum_log_bessel0 = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = mu_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_kappa_nonneg = false;
                  double first_bad_kappa_nonneg = 0.0;
                  bool has_bad_kappa_finite = false;
                  double first_bad_kappa_finite = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double kappa_k = vals[k];
                                                                   if (!(kappa_k >= 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_kappa_nonneg) {
                                                                               has_bad_kappa_nonneg = true;
                                                                               first_bad_kappa_nonneg = kappa_k;
                                                                         }
                                                                   }
                                                                   if (!std::isfinite(kappa_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_kappa_finite) {
                                                                               has_bad_kappa_finite = true;
                                                                               first_bad_kappa_finite = kappa_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (!std::isfinite(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok || !mu_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             for (long k = 0; k < m; k++) {
                                                                   const double kappa_k = vals[k];
                                                                   const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   sum_k_cos += kappa_k * std::cos(mu_val - y_k);
                                                                   if constexpr (sd16_kappa_summand) {
                                                                         sum_log_bessel0 += log_modified_bessel_first_kind(0, kappa_k);
                                                                   }
                                                                   if constexpr (sd16_mu_has_vars) {
                                                                         d_mu += kappa_k * std::sin(y_k - mu_val);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_kappa_nonneg) {
                                    stan::math::check_nonnegative(function, "Scale parameter", first_bad_kappa_nonneg);
                              }
                              if (has_bad_kappa_finite) {
                                    stan::math::check_finite(function, "Scale parameter", first_bad_kappa_finite);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = sum_k_cos;
                        if constexpr (sd16_const_summand) {
                              logp -= stan::math::LOG_TWO_PI * N_rows;
                        }
                        if constexpr (sd16_kappa_summand) {
                              logp -= sum_log_bessel0;
                        }
                        return stan::math::var(new node_of_streamed_von_mises_lpdf_kappa(logp, held_place, R, stream_chunk, y_ptr, y_sc, mu_val, mu_vi, d_mu));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD29: TH2 O(chunk_size) zero-scratch streaming path for von_mises_lpdf(y_const, mu_held, kappa_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd10_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long mu_place = -1;
            long kappa_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(kappa, R, kappa_place)
                && mu_place != kappa_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd10_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd10_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd29_const_summand = include_summand<propto>::value;
                  constexpr bool sd29_kappa_summand = include_summand<propto, T_scale>::value;
                  double sum_k_cos = 0.0;
                  double sum_log_bessel0 = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_kappa_nonneg = false;
                  double first_bad_kappa_nonneg = 0.0;
                  bool has_bad_kappa_finite = false;
                  double first_bad_kappa_finite = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const kappa_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double kap_k = kappa_vals[k];
                              if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              }
                              if (!std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu) {
                                          has_bad_mu = true;
                                          first_bad_mu = mu_k;
                                    }
                              }
                              if (!(kap_k >= 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_kappa_nonneg) {
                                          has_bad_kappa_nonneg = true;
                                          first_bad_kappa_nonneg = kap_k;
                                    }
                              }
                              if (!std::isfinite(kap_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_kappa_finite) {
                                          has_bad_kappa_finite = true;
                                          first_bad_kappa_finite = kap_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double kap_k = kappa_vals[k];
                              sum_k_cos += kap_k * std::cos(mu_k - y_k);
                              if constexpr (sd29_kappa_summand) {
                                    sum_log_bessel0 += log_modified_bessel_first_kind(0, kap_k);
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, kappa_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_kappa_nonneg) {
                                    stan::math::check_nonnegative(function, "Scale parameter", first_bad_kappa_nonneg);
                              }
                              if (has_bad_kappa_finite) {
                                    stan::math::check_finite(function, "Scale parameter", first_bad_kappa_finite);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = sum_k_cos;
                        if constexpr (sd29_const_summand) {
                              logp -= stan::math::LOG_TWO_PI * N_rows;
                        }
                        if constexpr (sd29_kappa_summand) {
                              logp -= sum_log_bessel0;
                        }
                        return stan::math::var(new node_of_streamed_von_mises_lpdf_mu_kappa(logp,
                                                                                            mu_place,
                                                                                            kappa_place,
                                                                                            R,
                                                                                            stream_chunk,
                                                                                            y_ptr,
                                                                                            y_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (cut KD3 b: kind 3 for y and mu, the densities' own rule (inv_gamma_lpdf.hpp :34-46) with KD1's count; a kappa
      ////  of vars keeps its stored partial, kind 0, as it needs two Bessel functions an element; a kappa of numbers
      ////  takes y's kind, so the lines read its numbers where they are kept)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value);
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      const int kind_of_kappa = stan::is_constant_all<T_scale>::value ? kind_of_the_partials : 0;
      //// (operands 0, 1, 2: y, mu, kappa)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(kappa, R, kind_of_kappa)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& kappa_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool kappa_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool kappa_summand = include_summand<propto, T_scale>::value;
      //// (the Bessel terms of a scalar kappa, once: Stan's one value)
      double log_bessel_0_of_a_scalar = 0.0;
      double bessel_ratio_of_a_scalar = 0.0;
      if (!kappa_o.is_a_column && std::isfinite(kappa_o.number) && kappa_o.number >= 0) {
            log_bessel_0_of_a_scalar = log_modified_bessel_first_kind(0, kappa_o.number);
            if constexpr (kappa_has_vars) {
                  bessel_ratio_of_a_scalar
                      = std::exp(log_modified_bessel_first_kind(1, kappa_o.number) - log_bessel_0_of_a_scalar);
            }
      }
      double sum_kappa_cos = 0.0;
      double sum_log_bessel_0 = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, its rows zeroed where first
      ////  written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads
      ////  nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(kappa_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : kappa_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's cos and sin of a chunk: v.array().cos() and v.array().sin() (stan/math/prim/fun/cos.hpp, sin.hpp),
      ////  Eigen's own; a number takes std::cos and std::sin)
      auto cos_of_the_chunk = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::cos(static_cast<double>(e));
            } else {
                  return e.cos();
            }
      };
      auto sin_of_the_chunk = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::sin(static_cast<double>(e));
            } else {
                  return e.sin();
            }
      };
      //// (Stan's own Eigen body of von_mises_lpdf on each chunk, term for term: cos_mu_minus_y = cos(mu_val - y_val)
      ////  held in the one workspace of the chunks (Stan's to_ref), sum(kappa_val cos_mu_minus_y), of a column kappa
      ////  sum(log_modified_bessel_first_kind(0, kappa_val)) (Stan's scalar function on each element, as
      ////  apply_scalar_binary runs it, held for the partial), the partials -kappa_sin, kappa_sin (kappa_sin = kappa_val
      ////  sin(y_val - mu_val)) and cos_mu_minus_y - exp(lmbfk(1, kappa_val) - lmbfk(0, kappa_val)); a scalar kappa's
      ////  Bessel terms worked out once, above)
      constexpr bool kappa_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_cos_mu_minus_y, w_log_bessel_0, w_kappa_sin;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto kappa_val = values_of_the_chunk(kappa_o, kappa, s, m);
            //// (Stan's checks: y finite, mu finite, kappa nonnegative and finite)
            const bool this_chunk_checks = every_one_of((y_val > -infinity) && (y_val < infinity))
                                           && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                                           && every_one_of((kappa_val >= 0.0) && (kappa_val < infinity));
            every_row_checks = every_row_checks && this_chunk_checks;
            //// (a chunk with a row out of bounds is not computed, as before: Stan's checks throw Stan's message after
            ////  the chunks, never the Bessel function's)
            if (!this_chunk_checks) continue;
            const auto cos_mu_minus_y = w_cos_mu_minus_y.hold(cos_of_the_chunk(mu_val - y_val), m);
            sum_kappa_cos += sum_of_the_chunk(kappa_val * cos_mu_minus_y, m);
            if constexpr (!kappa_is_a_scalar) {
                  const auto log_bessel_0 = w_log_bessel_0.hold(
                      kappa_val.unaryExpr([](const double k) { return log_modified_bessel_first_kind(0, k); }), m);
                  if constexpr (kappa_summand) {
                        sum_log_bessel_0 += log_bessel_0.sum();
                  }
                  if constexpr (kappa_has_vars) {
                        take_the_partials_of_the_chunk(
                            kappa_o, s, m,
                            cos_mu_minus_y
                                - (kappa_val.unaryExpr([](const double k) {
                                     return log_modified_bessel_first_kind(1, k);
                                   }) - log_bessel_0).exp());
                  }
            } else {
                  if constexpr (kappa_has_vars) {
                        take_the_partials_of_the_chunk(kappa_o, s, m, cos_mu_minus_y - bessel_ratio_of_a_scalar);
                  }
            }
            //// (cut KD3 b2: under kind 3 the reverse works y's and mu's partials out, so kappa_sin is not held here;
            ////  cut KD3 b3: a scalar y or mu of vars still sums its partial here, as no room is ever its)
            if constexpr (y_has_vars || mu_has_vars) {
                  if (kind_of_the_partials != 3 || (y_has_vars && !y_o.is_a_column) || (mu_has_vars && !mu_o.is_a_column)) {
                        const auto kappa_sin = w_kappa_sin.hold(kappa_val * sin_of_the_chunk(y_val - mu_val), m);
                        if constexpr (y_has_vars) {
                              take_the_partials_of_the_chunk(y_o, s, m, -kappa_sin);
                        }
                        if constexpr (mu_has_vars) {
                              take_the_partials_of_the_chunk(mu_o, s, m, kappa_sin);
                        }
                  }
            }
            //// (cut FWP1: y or mu the one column, its partials of the chunk into the block's gradient, Stan's -kappa_sin for y
            ////  and kappa_sin for mu, kappa_sin = kappa sin(y - mu))
            if (column_added_in_the_forward == &y_o || column_added_in_the_forward == &mu_o) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  const auto kappa_sin = w_kappa_sin.hold(kappa_val * sin_of_the_chunk(y_val - mu_val), m);
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, m, -kappa_sin);
                  } else {
                        c.add_the_partials_of_the_rows(s, m, kappa_sin);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double mu_val = mu_o.value(n);
                  const double kappa_val = kappa_o.value(n);
                  //// (Stan's checks: y finite, mu finite, kappa nonnegative and finite; a row that fails one is not
                  ////  run, and Stan's own checks throw after the chunks)
                  if (!std::isfinite(y_val) || !std::isfinite(mu_val) || !(kappa_val >= 0) || !std::isfinite(kappa_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double cos_mu_minus_y = std::cos(mu_val - y_val);
                  sum_kappa_cos += kappa_val * cos_mu_minus_y;
                  double log_bessel_0 = log_bessel_0_of_a_scalar;
                  if (kappa_o.is_a_column) {
                        log_bessel_0 = log_modified_bessel_first_kind(0, kappa_val);
                        if constexpr (kappa_summand) {
                              sum_log_bessel_0 += log_bessel_0;
                        }
                  }
                  //// (Stan's partials)
                  if constexpr (y_has_vars || mu_has_vars) {
                        const double kappa_sin = kappa_val * std::sin(y_val - mu_val);
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, -kappa_sin);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(n, kappa_sin);
                        }
                  }
                  if constexpr (kappa_has_vars) {
                        const double bessel_ratio
                            = kappa_o.is_a_column
                                  ? std::exp(log_modified_bessel_first_kind(1, kappa_val) - log_bessel_0)
                                  : bessel_ratio_of_a_scalar;
                        kappa_o.take_the_partial(n, cos_mu_minus_y - bessel_ratio);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_nonnegative(function, "Scale parameter", stan::math::value_of(kappa));
            stan::math::check_finite(function, "Scale parameter", stan::math::value_of(kappa));
      }
      const double N = static_cast<double>(R);
      if constexpr (kappa_summand) {
            if (!kappa_o.is_a_column) sum_log_bessel_0 = log_bessel_0_of_a_scalar * N;
      }
      double logp = sum_kappa_cos;
      if constexpr (include_summand<propto>::value) {
            logp -= stan::math::LOG_TWO_PI * N;
      }
      if constexpr (kappa_summand) {
            //// (cut SN1vm, cdb946f3's 19:5x: stock's sum(log_modified_bessel_first_kind(0, kappa)) N / size(kappa) for a
            ////  column (:60-66), left to right; a one-number kappa's is already its value times N. The line before, kept)
            // logp -= sum_log_bessel_0;
            logp -= kappa_o.is_a_column ? sum_log_bessel_0 * N / static_cast<double>(stan::math::size(kappa)) : sum_log_bessel_0;
      }
      if (kind_of_the_partials == 3) {
            //// (cut KD3 b: Stan's partials of y and mu as the forward takes them, -kappa sin(y - mu) and kappa sin(y - mu),
            ////  worked out again chunk by chunk, both at once; kappa's room is none, its partial stored)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long n,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& kappa_r = operands[2];
                  for (long i = s; i < s + n; i++) {
                        const double kappa_sin_i = kappa_r.value(i) * std::sin(y_r.value(i) - mu_r.value(i));
                        if (rooms[0] != nullptr) rooms[0][i - s] = -kappa_sin_i;
                        if (rooms[1] != nullptr) rooms[1][i - s] = kappa_sin_i;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
