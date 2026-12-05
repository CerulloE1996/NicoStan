#pragma once
//// cauchy_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/cauchy_lpdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions
//// (inv_sigma, y_minus_mu, log1p(square(y_minus_mu inv_sigma)), sigma_squared, y_minus_mu_squared, mu_deriv and the
//// partials) on the chunk's view of the operands (values_of_the_chunk), its to_ref intermediates held in the one
//// workspace of the chunks, taken once and reused for every chunk; a scalar operand is a number in them, its terms one
//// number a chunk, never one a row. Stan's summands are kept apart and added in Stan's order. The forward runs the value
//// and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD5: streaming vari node for cauchy_lpdf(y_const, mu_held, sigma_scalar) over a pure-numbers held mu DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281636L, zero O(R) stores)
class node_of_streamed_cauchy_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_cauchy_lpdf_mu(const double value,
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
            const double inv_s = 1.0 / sigma_val_;
            const double two_seed_inv_s = 2.0 * seed * inv_s;
            const bool use_scale = std::isfinite(two_seed_inv_s) && (two_seed_inv_s != 0.0);
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   if (y_ptr_ != nullptr) {
                                                         const double* const y_b = y_ptr_ + b;
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double z = (y_b[k] - vals[k]) * inv_s;
                                                               const double z2 = z * z;
                                                               adjs[k] = std::isfinite(z2)
                                                                             ? (use_scale ? (two_seed_inv_s * z / (1.0 + z2))
                                                                                          : (seed * (2.0 * inv_s * z / (1.0 + z2))))
                                                                             : 0.0;
                                                         }
                                                   } else {
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double z = (y_scalar_ - vals[k]) * inv_s;
                                                               const double z2 = z * z;
                                                               adjs[k] = std::isfinite(z2)
                                                                             ? (use_scale ? (two_seed_inv_s * z / (1.0 + z2))
                                                                                          : (seed * (2.0 * inv_s * z / (1.0 + z2))))
                                                                             : 0.0;
                                                         }
                                                   }
                                             });

      }

};

//// (cut SD13: streaming vari node for cauchy_lpdf(y_const, mu_scalar, sigma_held) over a pure-numbers held sigma DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_cauchy_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_cauchy_lpdf_sigma(const double value,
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
                                                   if (y_ptr_ != nullptr) {
                                                         const double* const y_b = y_ptr_ + b;
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double inv_s = 1.0 / vals[k];
                                                               const double z = (y_b[k] - mu_v) * inv_s;
                                                               const double z2 = z * z;
                                                               adjs[k] = seed * ((1.0 - 2.0 / (1.0 + z2)) * inv_s);
                                                         }
                                                   } else {
                                                         const double diff_sc = y_sc - mu_v;
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double inv_s = 1.0 / vals[k];
                                                               const double z = diff_sc * inv_s;
                                                               const double z2 = z * z;
                                                               adjs[k] = seed * ((1.0 - 2.0 / (1.0 + z2)) * inv_s);
                                                         }
                                                   }
                                             });

      }

};

//// (cut SD26: TH2 streaming vari node for cauchy_lpdf(y_const, mu_held, sigma_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_cauchy_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_cauchy_lpdf_mu_sigma(const double value,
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
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double diff = y_k - mu_vals[k];
                        const double diff_sq = diff * diff;
                        const double s_k = sigma_vals[k];
                        const double s_sq = s_k * s_k;
                        const double denom = s_sq + diff_sq;
                        mu_adjs[k] = seed * (2.0 * diff / denom);
                        sigma_adjs[k] = seed * ((diff_sq - s_sq) / (s_k * denom));
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> cauchy_lpdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& sigma) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::log;
      using stan::math::log1p;
      using stan::math::square;
      static constexpr const char* function = "cauchy_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut SD5: Task 20b O(chunk_size) streaming path for cauchy_lpdf(y_const, mu_held, sigma_scalar))
      constexpr bool sd5_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd5_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd5_y_is_scalar || sd5_y_is_contig_double)
                    && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                    && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd5_y_is_scalar) {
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
                        if constexpr (sd5_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd5_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd5_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd5_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd5_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  constexpr bool sd5_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_log1p = 0.0;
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
                                                             if ((mu_ok == false) && (has_bad_mu == false)) {
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         if (std::isfinite(vals[k]) == false) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd5_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v == y_v).all();
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         for (long k = 0L; k < m; k = k + 1L) {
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
                                                             double chunk_log1p = 0.0;
                                                             double chunk_d_sigma = 0.0;
                                                             if constexpr (sd5_y_is_scalar) {
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         const double z = (y_sc - vals[k]) * inv_sigma;
                                                                         const double z2 = z * z;
                                                                         chunk_log1p += std::log1p(z2);
                                                                         if constexpr (sd5_sigma_has_vars) {
                                                                               chunk_d_sigma += 1.0 - 2.0 / (1.0 + z2);
                                                                         }
                                                                   }
                                                             } else {
                                                                   const double* const y_b = y_ptr + b;
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         const double z = (y_b[k] - vals[k]) * inv_sigma;
                                                                         const double z2 = z * z;
                                                                         chunk_log1p += std::log1p(z2);
                                                                         if constexpr (sd5_sigma_has_vars) {
                                                                               chunk_d_sigma += 1.0 - 2.0 / (1.0 + z2);
                                                                         }
                                                                   }
                                                             }
                                                             sum_log1p += chunk_log1p;
                                                             if constexpr (sd5_sigma_has_vars) {
                                                                   d_sigma += chunk_d_sigma;
                                                             }
                                                       })) {
                        if ((every_row_checks == false) || (sigma_ok == false)) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                        }
                        if constexpr (include_summand<propto, T_y, T_loc, T_scale>::value == false) {
                              return 0.0;
                        }
                        if constexpr (sd5_sigma_has_vars) {
                              d_sigma *= inv_sigma;
                        }
                        const size_t N = static_cast<size_t>(R);
                        double logp = -sum_log1p;
                        if constexpr (include_summand<propto>::value) {
                              logp -= N * stan::math::LOG_PI;
                        }
                        if constexpr (sd5_sigma_summand) {
                              logp -= std::log(sigma_val) * N;
                        }
                        return stan::math::var(new node_of_streamed_cauchy_lpdf_mu(logp, held_place, R, stream_chunk, y_ptr, y_sc, sigma_val, sigma_vi, d_sigma));
                  }
            }
      } else if constexpr ((sd5_y_is_scalar || sd5_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD13: Task 20b O(chunk_size) streaming path for cauchy_lpdf(y_const, mu_scalar, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd5_y_is_scalar) {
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
                        if constexpr (sd5_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd5_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd13_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd13_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd13_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  constexpr bool sd13_const_summand = include_summand<propto>::value;
                  constexpr bool sd13_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_log1p = 0.0;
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
                                                             const bool sigma_ok = ((sigma_v > 0.0) && (sigma_v < inf)).all();
                                                             if (!sigma_ok && !has_bad_sigma) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && vals[k] < inf)) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd5_y_is_scalar) {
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
                                                             const auto inv_s = sigma_v.inverse();
                                                             if constexpr (sd5_y_is_scalar) {
                                                                   const double diff = y_sc - mu_val;
                                                                   sum_log1p += (diff * inv_s).square().unaryExpr([](const double x) { return std::log1p(x); }).sum();
                                                                   if constexpr (sd13_mu_has_vars) {
                                                                         d_mu += (2.0 * diff / (sigma_v.square() + diff * diff)).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   const auto diff = y_v - mu_val;
                                                                   sum_log1p += (diff * inv_s).square().unaryExpr([](const double x) { return std::log1p(x); }).sum();
                                                                   if constexpr (sd13_mu_has_vars) {
                                                                         d_mu += (2.0 * diff / (sigma_v.square() + diff.square())).sum();
                                                                   }
                                                             }
                                                             if constexpr (sd13_sigma_summand) {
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
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = -sum_log1p;
                        if constexpr (sd13_const_summand) {
                              logp -= N_rows * stan::math::LOG_PI;
                        }
                        if constexpr (sd13_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        return stan::math::var(new node_of_streamed_cauchy_lpdf_sigma(logp,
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
      } else if constexpr ((sd5_y_is_scalar || sd5_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD26: TH2 O(chunk_size) zero-scratch streaming path for cauchy_lpdf(y_const, mu_held, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd5_y_is_scalar) {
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
                        if constexpr (sd5_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd5_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd26_const_summand = include_summand<propto>::value;
                  constexpr bool sd26_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_log1p = 0.0;
                  double sum_log_sigma = 0.0;
                  bool every_row_checks = true;
                  bool has_inf_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const sigma_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd5_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double s_k = sigma_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_inf_y = true;
                              }
                              if (!std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu) {
                                          has_bad_mu = true;
                                          first_bad_mu = mu_k;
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
                              if (has_bad_y || has_bad_mu || has_bad_sigma) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd5_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double scaled = (y_k - mu_vals[k]) / sigma_vals[k];
                              sum_log1p += std::log1p(scaled * scaled);
                              if constexpr (sd26_sigma_summand) {
                                    sum_log_sigma += std::log(sigma_vals[k]);
                              }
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
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (!has_inf_y) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = -sum_log1p;
                              if constexpr (sd26_const_summand) {
                                    logp -= N_rows * stan::math::LOG_PI;
                              }
                              if constexpr (sd26_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              return stan::math::var(new node_of_streamed_cauchy_lpdf_mu_sigma(logp,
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
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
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
      if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
            return 0.0;
      }
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (Stan's arrays of a scalar sigma: one number each, made once when sigma passes Stan's check)
      const bool sigma_is_a_number = !sigma_o.is_a_column;
      const double sigma0 = sigma_o.number;
      // const bool sigma0_checks = std::isfinite(sigma0) && sigma0 > 0;
      // const double inv_sigma_once = (sigma_is_a_number && sigma0_checks) ? inv(sigma0) : 0.0;
      // const double sigma_squared_once = (sigma_is_a_number && sigma0_checks) ? square(sigma0) : 0.0;
      //// (Stan's summands, each kept apart and added in Stan's order at the end)
      double sum_log1p = 0.0;
      double sum_log_sigma = 0.0;
      bool every_row_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_minus_mu, w_sigma_squared, w_y_minus_mu_squared, w_mu_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            //// (Stan's checks: y not nan; mu finite; sigma positive finite (between the bounds, so not nan))
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
            const auto y_minus_mu = w_y_minus_mu.hold(y_val - mu_val, m);
            //// (cut SQ1: stock's sum(log1p(square(...))) has no packets, one sequential redux through every chunk; before,
            ////  sum_of_the_chunk, kept)
            // sum_log1p += sum_of_the_chunk(log1p_of(square_of(y_minus_mu * inv_sigma)), m);
            add_the_sum_of_the_chunk(sum_log1p, log1p_of([&]() {
                  const auto z = y_minus_mu * inv_sigma;
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(z)>>::value) {
                        return static_cast<double>(z) * static_cast<double>(z);
                  } else {
                        return z.square();
                  }
            }()), m);
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), m);
            }
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                  const auto sigma_squared = w_sigma_squared.hold([&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                              return static_cast<double>(sigma_val) * static_cast<double>(sigma_val);
                        } else {
                              return sigma_val.square();
                        }
                  }(), m);
                  const auto y_minus_mu_squared = w_y_minus_mu_squared.hold([&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(y_minus_mu)>>::value) {
                              return static_cast<double>(y_minus_mu) * static_cast<double>(y_minus_mu);
                        } else {
                              return y_minus_mu.square();
                        }
                  }(), m);
                  //// (cut SQ1g: stock holds mu_deriv only when y and mu both have vars (:93-95), a plain array; else it is
                  ////  the lazy 2 * y_minus_mu / (...), int 2 with doubles, which has no packets, so a one-number operand's
                  ////  sum of it (broadcast_array :31-33) is sequential: stock's own lazy expression then, its sum through
                  ////  add_the_sum_of_the_chunk, which follows the expression's own flags)
                  if constexpr (y_has_vars && mu_has_vars) {
                        const auto mu_deriv
                            = w_mu_deriv.hold(2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared), m);
                        take_the_partials_of_the_chunk(y_o, s, m, -mu_deriv);
                        take_the_partials_of_the_chunk(mu_o, s, m, mu_deriv);
                  } else if constexpr (y_has_vars || mu_has_vars) {
                        const auto mu_deriv = 2 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
                        operand_run_by_chunks& the_operand = y_has_vars ? y_o : mu_o;
                        if (the_operand.is_a_column) {
                              if constexpr (y_has_vars) {
                                    take_the_partials_of_the_chunk(y_o, s, m, -mu_deriv);
                              } else {
                                    take_the_partials_of_the_chunk(mu_o, s, m, mu_deriv);
                              }
                        } else {
                              if constexpr (y_has_vars) {
                                    add_the_sum_of_the_chunk(y_o.partial_of_the_scalar, -mu_deriv, m);
                              } else {
                                    add_the_sum_of_the_chunk(mu_o.partial_of_the_scalar, mu_deriv, m);
                              }
                        }
                  }
                  if constexpr (sigma_has_vars) {
                        take_the_partials_of_the_chunk(
                            sigma_o, s, m,
                            (y_minus_mu_squared - sigma_squared) * inv_sigma / (sigma_squared + y_minus_mu_squared));
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long m = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, m);
      //       fill_the_rows_of(mu_o, mu, s, m);
      //       fill_the_rows_of(sigma_o, sigma, s, m);
      //       for (long i = s; i < s + m; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             //// (Stan's checks: y not nan; mu finite; sigma positive finite; a row out of bounds takes no maths)
      //             if (!(!std::isnan(y_i) && std::isfinite(mu_i) && std::isfinite(sigma_i) && sigma_i > 0)) {
      //                   every_row_checks = false;
      //                   continue;
      //             }
      //             const double inv_sigma = sigma_is_a_number ? inv_sigma_once : inv(sigma_i);
      //             const double y_minus_mu = y_i - mu_i;
      //             sum_log1p += log1p(square(y_minus_mu * inv_sigma));
      //             if constexpr (sigma_summand) {
      //                   if (sigma_o.is_a_column) sum_log_sigma += log(sigma_i);
      //             }
      //             const double sigma_squared = sigma_is_a_number ? sigma_squared_once : square(sigma_i);
      //             const double y_minus_mu_squared = square(y_minus_mu);
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double mu_deriv = 2 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
      //                   if constexpr (y_has_vars) y_o.take_the_partial(i, -mu_deriv);
      //                   if constexpr (mu_has_vars) mu_o.take_the_partial(i, mu_deriv);
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i,
      //                                            (y_minus_mu_squared - sigma_squared) * inv_sigma
      //                                                / (sigma_squared + y_minus_mu_squared));
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const size_t N = static_cast<size_t>(R);
      double logp = 0.0;
      logp -= sum_log1p;
      if constexpr (include_summand<propto>::value) {
            logp -= N * stan::math::LOG_PI;
      }
      if constexpr (sigma_summand) {
            if (sigma_is_a_number) sum_log_sigma = std::log(sigma0);
            logp -= sum_log_sigma * N / (sigma_is_a_number ? size_t(1) : N);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of cauchy_lpdf, as the chunk loop above takes them, worked out once an element for every
            ////  column asked for: -mu_deriv for y, mu_deriv for mu, (y_minus_mu_squared - sigma_squared) inv_sigma /
            ////  (sigma_squared + y_minus_mu_squared) for sigma, with mu_deriv = 2 y_minus_mu / (sigma_squared +
            ////  y_minus_mu_squared) shared (prim/prob/cauchy_lpdf.hpp :95-110); the operands' values read from their own
            ////  records in the store, nothing captured)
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
                  //// (cut EX5c, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/cauchy_lpdf.hpp :85-115) into the rooms, all arithmetic. A column
                  ////  with no plain values keeps the loop below)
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
                                                          && std::is_arithmetic<std::decay_t<decltype(mu_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value)) {
                                                const auto y_minus_mu = y_v - mu_v;
                                                const auto sigma_squared = sigma_v * sigma_v;
                                                const auto y_minus_mu_squared = y_minus_mu * y_minus_mu;
                                                if (y_room != nullptr) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m)
                                                          = -(2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared));
                                                }
                                                if (mu_room != nullptr) {
                                                      Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m)
                                                          = 2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
                                                }
                                                if (sigma_room != nullptr) {
                                                      if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                            (void)sigma_squared;
                                                      } else {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m)
                                                                = (y_minus_mu_squared - sigma_squared) * sigma_v.inverse()
                                                                  / (sigma_squared + y_minus_mu_squared);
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
                        const double sigma_dbl = sigma_r.value(n);
                        const double inv_sigma = 1.0 / sigma_dbl;
                        const double y_minus_mu = y_r.value(n) - mu_r.value(n);
                        const double sigma_squared = sigma_dbl * sigma_dbl;
                        const double y_minus_mu_squared = y_minus_mu * y_minus_mu;
                        const double mu_deriv = 2.0 * y_minus_mu / (sigma_squared + y_minus_mu_squared);
                        if (y_room != nullptr) y_room[n - s] = -mu_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = mu_deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = (y_minus_mu_squared - sigma_squared) * inv_sigma / (sigma_squared + y_minus_mu_squared);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
