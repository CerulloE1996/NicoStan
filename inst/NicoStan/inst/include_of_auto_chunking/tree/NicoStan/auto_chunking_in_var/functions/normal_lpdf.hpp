#pragma once
//// normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/normal_lpdf.hpp, term for term and in its order (inv_sigma = 1 / sigma,
//// y_scaled = (y - mu) * inv_sigma, scaled_diff = inv_sigma * y_scaled; the partials -scaled_diff, scaled_diff and
//// inv_sigma * y_scaled^2 - inv_sigma), written into the store of the evaluation made once instead of the containers
//// Stan makes. The forward runs the value and each row's partials chunk by chunk (the calculator's chunk length); the
//// one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is
//// made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD2: streaming vari node for normal_lpdf(y_const, mu_held, sigma_scalar) over a pure-numbers held mu DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) chain scratch 2811281629L, zero O(R) stores)
class node_of_streamed_normal_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_normal_lpdf_mu(const double value,
                                      const long mu_place,
                                      const long R,
                                      const long rows_of_a_chunk,
                                      const double* const y_ptr,
                                      const double y_scalar,
                                      const double sigma_val,
                                      stan::math::vari* const sigma_vi,
                                      const double d_sigma)
          : stan::math::vari(value),
            mu_place_(mu_place),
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
            const double scale = seed * (inv_sigma * inv_sigma);
            const bool use_scale = std::isfinite(scale) && (scale != 0.0);
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         if (use_scale) {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = scale * (y_v - mu_v);
                                                         } else {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                                   = seed * (inv_sigma * ((y_v - mu_v) * inv_sigma));
                                                         }
                                                   } else {
                                                         if (use_scale) {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = scale * (y_scalar_ - mu_v);
                                                         } else {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                                   = seed * (inv_sigma * ((y_scalar_ - mu_v) * inv_sigma));
                                                         }
                                                   }
                                             });

      }

};

//// (cut SD12: streaming vari node for normal_lpdf(y_const, mu_scalar, sigma_held) over a pure-numbers held sigma DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_normal_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_normal_lpdf_sigma(const double value,
                                         const long sigma_place,
                                         const long R,
                                         const long rows_of_a_chunk,
                                         const double* const y_ptr,
                                         const double y_scalar,
                                         const double mu_val,
                                         stan::math::vari* const mu_vi,
                                         const double d_mu)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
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
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   out = sigma_v.inverse();
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         out = seed * (out * ((y_v - mu_v) * out).square() - out);
                                                   } else {
                                                         out = seed * (out * ((y_sc - mu_v) * out).square() - out);
                                                   }
                                             });

      }

};

//// (cut SD24: TH2 streaming vari node for normal_lpdf(y_const, mu_held, sigma_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_normal_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_normal_lpdf_mu_sigma(const double value,
                                            const long mu_place,
                                            const long sigma_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const double* const y_ptr,
                                            const double y_scalar)
          : stan::math::vari(value),
            mu_place_(mu_place),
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
            const auto on_chunk = [seed, y_ptr, y_sc](const long b,
                                                      const long m,
                                                      const double* const mu_vals,
                                                      double* const mu_adjs,
                                                      const double* const sigma_vals,
                                                      double* const sigma_adjs) {
                  if (y_ptr != nullptr) {
                        for (long k = 0L; k < m; k += 1L) {
                              const double inv_s = 1.0 / sigma_vals[k];
                              const double y_scaled = (y_ptr[b + k] - mu_vals[k]) * inv_s;
                              const double s_inv = seed * inv_s;
                              mu_adjs[k] = s_inv * y_scaled;
                              sigma_adjs[k] = s_inv * (y_scaled * y_scaled - 1.0);
                        }
                  } else {
                        for (long k = 0L; k < m; k += 1L) {
                              const double inv_s = 1.0 / sigma_vals[k];
                              const double y_scaled = (y_sc - mu_vals[k]) * inv_s;
                              const double s_inv = seed * inv_s;
                              mu_adjs[k] = s_inv * y_scaled;
                              sigma_adjs[k] = s_inv * (y_scaled * y_scaled - 1.0);
                        }
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> normal_lpdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma) {

      using stan::math::include_summand;
      static constexpr const char* function = "normal_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut SD2: Task 20b O(chunk_size) streaming path for normal_lpdf(y_const, mu_held, sigma_scalar))
      constexpr bool sd2_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd2_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd2_y_is_scalar || sd2_y_is_contig_double)
                    && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                    && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd2_y_is_scalar) {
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
                        if constexpr (sd2_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd2_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd2_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd2_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd2_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0;
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_y_scaled_sq = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = true;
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
                                                             if constexpr (sd2_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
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
                                                             }
                                                             every_row_checks = every_row_checks && y_ok && mu_ok;
                                                             if ((sigma_ok == false) || (y_ok == false) || (mu_ok == false)) return;
                                                             if constexpr (sd2_y_is_scalar) {
                                                                   sum_y_scaled_sq += ((y_sc - mu_v) * inv_sigma).square().sum();
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   sum_y_scaled_sq += ((y_v - mu_v) * inv_sigma).square().sum();
                                                             }
                                                       })) {
                        if ((every_row_checks == false) || (sigma_ok == false)) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              stan::math::check_positive(function, "Scale parameter", sigma_val);
                        }
                        if constexpr (include_summand<propto, T_y, T_loc, T_scale>::value == false) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        if constexpr (sd2_sigma_has_vars) {
                              d_sigma = inv_sigma * (sum_y_scaled_sq - N);
                        }
                        double logp = -0.5 * sum_y_scaled_sq;
                        if constexpr (include_summand<propto>::value) {
                              logp += stan::math::NEG_LOG_SQRT_TWO_PI * N;
                        }
                        if constexpr (include_summand<propto, T_scale>::value) {
                              logp -= std::log(sigma_val) * N;
                        }
                        return stan::math::var(new node_of_streamed_normal_lpdf_mu(logp, held_place, R, stream_chunk, y_ptr, y_sc, sigma_val, sigma_vi, d_sigma));
                  }
            }
      } else if constexpr ((sd2_y_is_scalar || sd2_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD12: Task 20b O(chunk_size) streaming path for normal_lpdf(y_const, mu_scalar, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd2_y_is_scalar) {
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
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd2_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd2_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd12_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd12_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd12_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  constexpr bool sd12_const_summand = include_summand<propto>::value;
                  constexpr bool sd12_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_y_scaled_sq = 0.0;
                  double sum_log_sigma = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = mu_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(vals, m);
                                                             const bool sigma_ok = (sigma_v > 0.0).all();
                                                             if (!sigma_ok && !has_bad_sigma) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0)) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd2_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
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
                                                             }
                                                             if (!y_ok || !mu_ok || !sigma_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if constexpr (sd2_y_is_scalar) {
                                                                   const double diff_sc = y_sc - mu_val;
                                                                   for (long k = 0L; k < m; k += 1L) {
                                                                         const double inv_s = 1.0 / vals[k];
                                                                         const double y_scaled = diff_sc * inv_s;
                                                                         sum_y_scaled_sq += y_scaled * y_scaled;
                                                                         if constexpr (sd12_mu_has_vars) {
                                                                               d_mu += y_scaled * inv_s;
                                                                         }
                                                                   }
                                                             } else {
                                                                   for (long k = 0L; k < m; k += 1L) {
                                                                         const double inv_s = 1.0 / vals[k];
                                                                         const double y_scaled = (y_ptr[b + k] - mu_val) * inv_s;
                                                                         sum_y_scaled_sq += y_scaled * y_scaled;
                                                                         if constexpr (sd12_mu_has_vars) {
                                                                               d_mu += y_scaled * inv_s;
                                                                         }
                                                                   }
                                                             }
                                                             if constexpr (sd12_sigma_summand) {
                                                                   sum_log_sigma += sigma_v.log().sum();
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = -0.5 * sum_y_scaled_sq;
                        if constexpr (sd12_const_summand) {
                              logp += stan::math::NEG_LOG_SQRT_TWO_PI * N_rows;
                        }
                        if constexpr (sd12_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        return stan::math::var(new node_of_streamed_normal_lpdf_sigma(logp,
                                                                                      held_place,
                                                                                      R,
                                                                                      stream_chunk,
                                                                                      y_ptr,
                                                                                      y_sc,
                                                                                      mu_val,
                                                                                      mu_vi,
                                                                                      d_mu));
                  }
            }
      } else if constexpr ((sd2_y_is_scalar || sd2_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD24: TH2 O(chunk_size) zero-scratch streaming path for normal_lpdf(y_const, mu_held, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd2_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long mu_place = -1;
            long sigma_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place)
                && mu_place != sigma_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd2_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd2_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd24_const_summand = include_summand<propto>::value;
                  constexpr bool sd24_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_y_scaled_sq = 0.0;
                  double sum_log_sigma = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  bool has_inf_sigma = false;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const sigma_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd2_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double sigma_k = sigma_vals[k];
                              if (std::isnan(y_k)) {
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
                              if (!(sigma_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_sigma) {
                                          has_bad_sigma = true;
                                          first_bad_sigma = sigma_k;
                                    }
                              } else if (std::isinf(sigma_k)) {
                                    chunk_ok = false;
                                    has_inf_sigma = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_mu || has_bad_sigma) every_row_checks = false;
                              return;
                        }
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(mu_vals, m);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(sigma_vals, m);
                        const auto inv_s = sigma_v.inverse();
                        if constexpr (sd2_y_is_scalar) {
                              const auto y_scaled = (y_sc - mu_v) * inv_s;
                              sum_y_scaled_sq += y_scaled.square().sum();
                        } else {
                              const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                              const auto y_scaled = (y_v - mu_v) * inv_s;
                              sum_y_scaled_sq += y_scaled.square().sum();
                        }
                        if constexpr (sd24_sigma_summand) {
                              sum_log_sigma += sigma_v.log().sum();
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, sigma_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (!has_inf_sigma) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = -0.5 * sum_y_scaled_sq;
                              if constexpr (sd24_const_summand) {
                                    logp += stan::math::NEG_LOG_SQRT_TWO_PI * N_rows;
                              }
                              if constexpr (sd24_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              return stan::math::var(new node_of_streamed_normal_lpdf_mu_sigma(logp,
                                                                                               mu_place,
                                                                                               sigma_place,
                                                                                               R,
                                                                                               stream_chunk,
                                                                                               y_ptr,
                                                                                               y_sc));
                        }
                  }
            }
      }
      //// (cut FIX-7b: inside an open c09 loop chunk or when any operand holds a non-leaf engine operation that SD2/13/24
      ////  could not stream, delegate to every_call_taken<of_normal_lpdf> as SU_HELD1 / FIX-6c do, avoiding operand_of)
      if constexpr (::nico::chunked_var::every_call_may_be_taken<
                        stan::return_type_t<T_y, T_loc, T_scale>, const T_y&, const T_loc&, const T_scale&>::value) {
            namespace ac = ::nico::auto_chunking;
            const bool open_chunk = ::nico::made_once_per_chain::this_thread_has_a_chain()
                                    && (ac::c09_chunk_active_of_this_chain() & 1) != 0;
            const auto is_non_leaf_held = [](const auto& x) -> bool {
                  if constexpr (stan::is_eigen_col_vector<std::decay_t<decltype(x)>>::value
                                && stan::is_var<stan::value_type_t<std::decay_t<decltype(x)>>>::value
                                && std::is_same<std::decay_t<decltype(x)>, stan::plain_type_t<std::decay_t<decltype(x)>>>::value) {
                        const auto& storage_of_x = ac::storage_of(const_cast<std::decay_t<decltype(x)>&>(x));
                        if (storage_of_x.nico_holds_an_operation()) {
                              const ac::operation& op
                                  = ac::state_of_this_thread().pool[static_cast<long>(storage_of_x.nico_operation()) - 1];
                              const auto* const block = stan::math::internal::nicostan_nuisance_block_of_this_chain();
                              const bool reads_the_real_block
                                  = op.reads_the_nuisance_block && op.nuisance_values != nullptr
                                    && op.nuisance_gradient != nullptr && block != nullptr
                                    && block->values != nullptr && block->size > 0
                                    && op.nuisance_values >= block->values
                                    && op.nuisance_values < block->values + block->size;
                              const bool a_leaf = reads_the_real_block || is_a_read_of_the_parameters(op)
                                                  || op.forward == &forward_of_an_elementwise_of_an_operand;
                              if (a_leaf == false) return true;
                        }
                  }
                  return false;
            };
            if ((open_chunk || is_non_leaf_held(y) || is_non_leaf_held(mu) || is_non_leaf_held(sigma))
                && ::nico::chunked_var::every_call_is_taken<
                    ::nico::chunked_var::plain_result_of_every_call_t<stan::return_type_t<T_y, T_loc, T_scale>>,
                    ::nico::chunked_var::call::of_normal_lpdf>(y, mu, sigma)) {
                  return ::nico::chunked_var::every_call_taken<
                      ::nico::chunked_var::plain_result_of_every_call_t<stan::return_type_t<T_y, T_loc, T_scale>>,
                      ::nico::chunked_var::call::of_normal_lpdf, propto>([](const auto&... nico_a) { return stan::math::normal_lpdf<propto>(nico_a...); },
                                                                         y,
                                                                         mu,
                                                                         sigma);
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, mu, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      double sum_y_scaled_sq = 0.0;
      double sum_log_sigma = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, cdb946f3's design: one column of vars, kind 3, read from the block at stride 1, on the block's own main
      ////  tape and in no open loop chunk: its partials go into the block's gradient in the forward, chunk by chunk, its
      ////  rows zeroed where first written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse
      ////  adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of normal_lpdf on each chunk, term for term: inv_sigma = inv(sigma), y_scaled = (y -
      ////  mu) inv_sigma, y_scaled_sq = y_scaled y_scaled, the sums of y_scaled_sq and log(sigma), scaled_diff =
      ////  inv_sigma y_scaled and the partials -scaled_diff, inv_sigma y_scaled_sq - inv_sigma, scaled_diff; its to_ref
      ////  intermediates held in the one workspace of the chunks, taken once and reused for every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_scaled, w_y_scaled_sq, w_scaled_diff;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y not NaN, mu finite, sigma positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(sigma_val > 0.0);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_scaled = w_y_scaled.hold((y_val - mu_val) * inv_sigma, n);
            //// (cut NP2: held only when sigma has vars, as Stan's to_ref_if of sigma's vars (prim/prob/normal_lpdf.hpp
            ////  :77-78); otherwise the lazy product, read by the sum alone)
            const auto y_scaled_sq = w_y_scaled_sq.hold_if<sigma_has_vars>(y_scaled * y_scaled, n);
            sum_y_scaled_sq += sum_of_the_chunk(y_scaled_sq, n);
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, from the arrays held above)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: assigned when the rows are wholly fresh in the record, else added, the operand's one copy)
                  if (&c == &mu_o) {
                        c.add_the_partials_of_the_rows(s, n, inv_sigma * y_scaled);
                  } else if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, -(inv_sigma * y_scaled));
                  } else {
                        c.add_the_partials_of_the_rows(s, n, inv_sigma * y_scaled_sq - inv_sigma);
                  }
            }
            if constexpr (sigma_summand) {
                  if (sigma_o.is_a_column) sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                  const auto scaled_diff = w_scaled_diff.hold(inv_sigma * y_scaled, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -scaled_diff);
                  }
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, inv_sigma * y_scaled_sq - inv_sigma);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, scaled_diff);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  //// (Stan's checks: y not NaN, mu finite, sigma positive)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i) && sigma_i > 0;
                  const double inv_sigma = 1.0 / sigma_i;
                  const double y_scaled = (y_i - mu_i) * inv_sigma;
                  const double y_scaled_sq = y_scaled * y_scaled;
                  sum_y_scaled_sq += y_scaled_sq;
                  if constexpr (sigma_summand) {
                        if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_i);
                  }
                  const double scaled_diff = inv_sigma * y_scaled;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -scaled_diff);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, inv_sigma * y_scaled_sq - inv_sigma);
                  }
                  if constexpr (mu_has_vars) {
                        mu_o.take_the_partial(i, scaled_diff);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      //// (Stan's log density, its terms in its order: -0.5 sum(y_scaled^2), N times the constant, and
      ////  sum(log(sigma)) * N / size(sigma), N times the one log when sigma is a scalar)
      const double N = static_cast<double>(R);
      double logp = -0.5 * sum_y_scaled_sq;
      if constexpr (include_summand<propto>::value) {
            logp += stan::math::NEG_LOG_SQRT_TWO_PI * N;
      }
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number);
            logp -= sum_log_sigma * N / static_cast<double>(stan::math::size(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of normal_lpdf, as the chunk loop above takes them: scaled_diff = inv_sigma y_scaled with
            ////  y_scaled = (y - mu) inv_sigma: -scaled_diff for y, scaled_diff for mu, inv_sigma y_scaled^2 - inv_sigma for
            ////  sigma (prim/prob/normal_lpdf.hpp :76-101); the operands' values read from their own records in the store,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut NP1: each operand once a chunk, its one number or an Eigen Map of its plain values + s (AA1's
                  ////  place, set by its first value(s)); then Stan's own partials of the chunk as Eigen array expressions
                  ////  into the rooms, in stock's order: inv_sigma = inv(sigma), one double when sigma is one number;
                  ////  y_scaled = (y - mu) inv_sigma; scaled_diff = inv_sigma y_scaled (prim/prob/normal_lpdf.hpp :76-101).
                  ////  A column with no plain values, or y and mu both single numbers, keeps the row loop below)
                  bool the_chunk_is_done = false;
                  const auto view_of = [s, m](const operand_run_by_chunks& r, const auto& f) {
                        if (!r.is_a_column) {
                              f(r.value(s));
                              return;
                        }
                        (void)r.value(s);
                        if (r.plain_values != nullptr) f(Eigen::Map<const Eigen::Array<double, -1, 1>>(r.plain_values + s, m));
                  };
                  if (m > 0) {
                        view_of(y_r, [&](const auto& y_v) {
                              view_of(mu_r, [&](const auto& mu_v) {
                                    view_of(sigma_r, [&](const auto& sigma_v) {
                                          if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(mu_v)>>::value)) {
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                      //// (sigma one number: inv_sigma once, a double)
                                                      const double inv_sigma = 1.0 / sigma_v;
                                                      const auto y_scaled = (y_v - mu_v) * inv_sigma;
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(inv_sigma * y_scaled);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = inv_sigma * y_scaled;
                                                      if (sigma_room != nullptr) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = inv_sigma * y_scaled * y_scaled - inv_sigma;
                                                      }
                                                } else {
                                                      const double* const s_p = sigma_v.data();
                                                      for (long k = 0L; k < m; k += 1L) {
                                                            double yk = 0.0;
                                                            if constexpr (std::is_arithmetic<std::decay_t<decltype(y_v)>>::value) {
                                                                  yk = static_cast<double>(y_v);
                                                            } else {
                                                                  yk = y_v.coeff(k);
                                                            }
                                                            double muk = 0.0;
                                                            if constexpr (std::is_arithmetic<std::decay_t<decltype(mu_v)>>::value) {
                                                                  muk = static_cast<double>(mu_v);
                                                            } else {
                                                                  muk = mu_v.coeff(k);
                                                            }
                                                            const double inv_s = 1.0 / s_p[k];
                                                            const double ys = (yk - muk) * inv_s;
                                                            const double sd = inv_s * ys;
                                                            if (y_room != nullptr) y_room[k] = -sd;
                                                            if (mu_room != nullptr) mu_room[k] = sd;
                                                            if (sigma_room != nullptr) sigma_room[k] = inv_s * ys * ys - inv_s;
                                                      }
                                                }
                                                the_chunk_is_done = true;
                                          }
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double y_scaled = (y_r.value(n) - mu_r.value(n)) * inv_sigma;
                        const double scaled_diff = inv_sigma * y_scaled;
                        if (y_room != nullptr) y_room[n - s] = -scaled_diff;
                        if (mu_room != nullptr) mu_room[n - s] = scaled_diff;
                        if (sigma_room != nullptr) sigma_room[n - s] = inv_sigma * y_scaled * y_scaled - inv_sigma;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
