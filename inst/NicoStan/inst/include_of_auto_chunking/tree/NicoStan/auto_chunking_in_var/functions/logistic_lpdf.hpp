#pragma once
//// logistic_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/logistic_lpdf.hpp, term for term and in its order, written into the store
//// of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions
//// (inv_sigma, y_minus_mu, y_minus_mu_div_sigma, the sums, log1p_exp, y_deriv, exp_mu_div_sigma and the partials) on
//// the chunk's view of the operands (values_of_the_chunk), its to_ref intermediates held in the one workspace of the
//// chunks, taken once and reused for every chunk; a scalar operand is a number in them, its terms one number a chunk,
//// never one a row. The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the
//// adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/logistic_lpdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD7: streaming vari node for logistic_lpdf(y_const, mu_held, sigma_scalar) over a pure-numbers held mu DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281637L, zero O(R) stores)
class node_of_streamed_logistic_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_logistic_lpdf_mu(const double value,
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
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const e_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281637L>>(chunk_cap).data();
            const double inv_sigma = 1.0 / sigma_val_;
            const double seed_inv_s = seed * inv_sigma;
            const bool use_scale = std::isfinite(seed_inv_s) && (seed_inv_s != 0.0);
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         const auto z = (y_v - mu_v) * inv_sigma;
                                                         e_arr = (-z.abs()).exp();
                                                         const auto sgn = (z >= 0.0).select((1.0 - e_arr) / (1.0 + e_arr), (e_arr - 1.0) / (e_arr + 1.0));
                                                         if (use_scale) {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed_inv_s * sgn;
                                                         } else {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (sgn * inv_sigma);
                                                         }
                                                   } else {
                                                         const auto z = (y_scalar_ - mu_v) * inv_sigma;
                                                         e_arr = (-z.abs()).exp();
                                                         const auto sgn = (z >= 0.0).select((1.0 - e_arr) / (1.0 + e_arr), (e_arr - 1.0) / (e_arr + 1.0));
                                                         if (use_scale) {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed_inv_s * sgn;
                                                         } else {
                                                               Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (sgn * inv_sigma);
                                                         }
                                                   }
                                             });

      }

};

//// (cut SD13: streaming vari node for logistic_lpdf(y_const, mu_scalar, sigma_held) over a pure-numbers held sigma DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_logistic_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_logistic_lpdf_sigma(const double value,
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
            const double diff_sc = y_ptr_ == nullptr ? (y_scalar_ - mu_v) : 0.0;
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   out = sigma_v.inverse();
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         const auto diff = y_v - mu_v;
                                                         const auto y_deriv = (2.0 / (1.0 + (diff * out).exp()) - 1.0) * out;
                                                         out = seed * ((-y_deriv * diff - 1.0) * out);
                                                   } else {
                                                         const auto y_deriv = (2.0 / (1.0 + (diff_sc * out).exp()) - 1.0) * out;
                                                         out = seed * ((-y_deriv * diff_sc - 1.0) * out);
                                                   }
                                             });

      }

};

//// (cut SD26: TH2 streaming vari node for logistic_lpdf(y_const, mu_held, sigma_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_logistic_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_logistic_lpdf_mu_sigma(const double value,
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
                  for (long k = 0L; k < m; k = k + 1L) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double diff = y_k - mu_vals[k];
                        const double inv_s = 1.0 / sigma_vals[k];
                        const double z = diff * inv_s;
                        const double e = std::exp(z >= 0.0 ? -z : z);
                        const double sgn_term = (z >= 0.0) ? ((1.0 - e) / (1.0 + e)) : ((e - 1.0) / (e + 1.0));
                        mu_adjs[k] = seed * (sgn_term * inv_s);
                        sigma_adjs[k] = seed * ((z * sgn_term - 1.0) * inv_s);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> logistic_lpdf_by_chunks(const T_y& y,
                                                                 const T_loc& mu,
                                                                 const T_scale& sigma) {

      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::log1p_exp;
      static constexpr const char* function = "logistic_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut SD7: Task 20b O(chunk_size) streaming path for logistic_lpdf(y_const, mu_held, sigma_scalar))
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
                    && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const e_buf = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281637L>>(chunk_cap).data();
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
                  constexpr bool sd7_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd7_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd7_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  constexpr bool sd7_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_neg_logp_core = 0.0;
                  double sum_z_sgn = 0.0;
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
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   y_ok = std::isfinite(y_sc);
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v > -inf) && (y_v < inf)).all();
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                                               if (std::isfinite(y_ptr[b + k]) == false) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && y_ok && mu_ok;
                                                             if ((sigma_ok == false) || (y_ok == false) || (mu_ok == false)) return;
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> e_arr(e_buf, m);
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   e_arr = (-((y_sc - mu_v) * inv_sigma).abs()).exp();
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   e_arr = (-((y_v - mu_v) * inv_sigma).abs()).exp();
                                                             }
                                                             double chunk_core = 0.0;
                                                             double chunk_z_sgn = 0.0;
                                                             for (long k = 0L; k < m; k = k + 1L) {
                                                                   const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   const double z_k = (y_k - vals[k]) * inv_sigma;
                                                                   const double e_k = e_buf[k];
                                                                   chunk_core += std::fabs(z_k) + 2.0 * std::log1p(e_k);
                                                                   if constexpr (sd7_sigma_has_vars) {
                                                                         const double sgn_k = (z_k >= 0.0) ? ((1.0 - e_k) / (1.0 + e_k)) : ((e_k - 1.0) / (e_k + 1.0));
                                                                         chunk_z_sgn += z_k * sgn_k;
                                                                   }
                                                             }
                                                             sum_neg_logp_core += chunk_core;
                                                             if constexpr (sd7_sigma_has_vars) {
                                                                   sum_z_sgn += chunk_z_sgn;
                                                             }
                                                       })) {
                        if ((every_row_checks == false) || (sigma_ok == false)) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                        }
                        if constexpr (include_summand<propto, T_y, T_loc, T_scale>::value == false) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        const double d_sigma = sd7_sigma_has_vars ? ((sum_z_sgn - N) * inv_sigma) : 0.0;
                        double logp = -sum_neg_logp_core;
                        if constexpr (sd7_sigma_summand) {
                              logp -= std::log(sigma_val) * N;
                        }
                        return stan::math::var(new node_of_streamed_logistic_lpdf_mu(logp, held_place, R, stream_chunk, y_ptr, y_sc, sigma_val, sigma_vi, d_sigma));
                  }
            }
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD13: Task 20b O(chunk_size) streaming path for logistic_lpdf(y_const, mu_scalar, sigma_held))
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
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
                  constexpr bool sd13_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_z = 0.0;
                  double sum_log1p_exp_mz = 0.0;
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
                                                             if constexpr (sd7_y_is_scalar) {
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
                                                             if (!y_ok || !mu_ok || !sigma_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             const auto inv_s = sigma_v.inverse();
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   const auto z = (y_sc - mu_val) * inv_s;
                                                                   sum_z += z.sum();
                                                                   sum_log1p_exp_mz += (-z).unaryExpr([](const double x) { return stan::math::log1p_exp(x); }).sum();
                                                                   if constexpr (sd13_mu_has_vars) {
                                                                         const auto exp_mu = (mu_val * inv_s).exp();
                                                                         d_mu += ((1.0 - 2.0 * exp_mu / (exp_mu + (y_sc * inv_s).exp())) * inv_s).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   const auto z = (y_v - mu_val) * inv_s;
                                                                   sum_z += z.sum();
                                                                   sum_log1p_exp_mz += (-z).unaryExpr([](const double x) { return stan::math::log1p_exp(x); }).sum();
                                                                   if constexpr (sd13_mu_has_vars) {
                                                                         const auto exp_mu = (mu_val * inv_s).exp();
                                                                         d_mu += ((1.0 - 2.0 * exp_mu / (exp_mu + (y_v * inv_s).exp())) * inv_s).sum();
                                                                   }
                                                             }
                                                             if constexpr (sd13_sigma_summand) {
                                                                   sum_log_sigma += sigma_v.log().sum();
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        double logp = -sum_z - 2.0 * sum_log1p_exp_mz;
                        if constexpr (sd13_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        return stan::math::var(new node_of_streamed_logistic_lpdf_sigma(logp,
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
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD26: TH2 O(chunk_size) zero-scratch streaming path for logistic_lpdf(y_const, mu_held, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd7_y_is_scalar) {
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
                  constexpr bool sd26_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_z = 0.0;
                  double sum_log1p_exp_mz = 0.0;
                  double sum_log_sigma = 0.0;
                  bool every_row_checks = true;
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
                              const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double s_k = sigma_vals[k];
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
                              if (!(s_k > 0.0 && std::isfinite(s_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_sigma) {
                                          has_bad_sigma = true;
                                          first_bad_sigma = s_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double z = (y_k - mu_vals[k]) / sigma_vals[k];
                              sum_z += z;
                              sum_log1p_exp_mz += log1p_exp(-z);
                              if constexpr (sd26_sigma_summand) {
                                    sum_log_sigma += std::log(sigma_vals[k]);
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, sigma_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        double logp = -sum_z - 2.0 * sum_log1p_exp_mz;
                        if constexpr (sd26_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        return stan::math::var(new node_of_streamed_logistic_lpdf_mu_sigma(logp,
                                                                                           mu_place,
                                                                                           sigma_place,
                                                                                           R,
                                                                                           stream_chunk,
                                                                                           y_ptr,
                                                                                           y_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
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
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      double sum_y_minus_mu_div_sigma = 0.0;
      double sum_log1p_exp_of_minus_y_minus_mu_div_sigma = 0.0;
      double sum_log_sigma = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars, kind 3, read from the block at stride 1, on the block's
      ////  own main tape and in no open loop chunk: its partials go into the block's gradient in the forward, chunk by
      ////  chunk, its rows zeroed where first written as every writer's are, then added; its multiple 1, so at adjoint 1
      ////  the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_minus_mu, w_y_minus_mu_div_sigma, w_y_deriv, w_exp_mu_div_sigma;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y, mu finite; sigma positive finite (between the bounds, so not nan))
            every_row_checks = every_row_checks && every_one_of((y_val > -infinity) && (y_val < infinity))
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_minus_mu = w_y_minus_mu.hold(y_val - mu_val, n);
            const auto y_minus_mu_div_sigma = w_y_minus_mu_div_sigma.hold(y_minus_mu * inv_sigma, n);
            //// (Stan: logp = -sum(y_minus_mu_div_sigma) - 2.0 * sum(log1p_exp(-y_minus_mu_div_sigma)))
            sum_y_minus_mu_div_sigma += sum_of_the_chunk(y_minus_mu_div_sigma, n);
            //// (cut SQ1: stock's sum(log1p_exp(-z)) has no packets, one sequential redux through every chunk; before,
            ////  sum_of_the_chunk, kept)
            // sum_log1p_exp_of_minus_y_minus_mu_div_sigma += sum_of_the_chunk(log1p_exp_of(-y_minus_mu_div_sigma), n);
            add_the_sum_of_the_chunk(sum_log1p_exp_of_minus_y_minus_mu_div_sigma, [&]() {
                  const auto minus_z = -y_minus_mu_div_sigma;
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(minus_z)>>::value) {
                        return stan::math::log1p_exp(static_cast<double>(minus_z));
                  } else {
                        return minus_z.unaryExpr([](const double x) { return stan::math::log1p_exp(x); });
                  }
            }(), n);
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            //// (Stan's partials: y_deriv = (2 / (1 + exp(y_minus_mu_div_sigma)) - 1) * inv_sigma; d/dy = y_deriv;
            ////  d/dsigma = (-y_deriv * y_minus_mu - 1) * inv_sigma; d/dmu = (1 - 2 * exp(mu * inv_sigma)
            ////  / (exp(mu * inv_sigma) + exp(y * inv_sigma))) * inv_sigma)
            //// (cut IL1a: stock's int literals (:73-89), so these expressions have no packets: the lazy exps in them are
            ////  std::exp each element and a one-number operand's sum is sequential; exp_mu_div_sigma stays held, the packet
            ////  exp, as stock's to_ref (:85). Before, 2.0 and 1.0, kept)
            if (y_takes_it_here || sigma_takes_it_here) {
                  // const auto y_deriv
                  //     = w_y_deriv.hold((2.0 / (1.0 + exp_of(y_minus_mu_div_sigma)) - 1.0) * inv_sigma, n);
                  //// (cut IL1a b: stock :74-76 holds y_deriv only when y and sigma both have vars (to_ref_if); else it is the
                  ////  lazy int expression, so a one-number y's sum is sequential. Before, the hold always, kept)
                  // const auto y_deriv = w_y_deriv.hold((2 / (1 + exp_of(y_minus_mu_div_sigma)) - 1) * inv_sigma, n);
                  const auto y_deriv = [&]() {
                        if constexpr (y_has_vars && sigma_has_vars) {
                              return w_y_deriv.hold((2 / (1 + exp_of(y_minus_mu_div_sigma)) - 1) * inv_sigma, n);
                        } else {
                              return (2 / (1 + exp_of(y_minus_mu_div_sigma)) - 1) * inv_sigma;
                        }
                  }();
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, y_deriv);
                  }
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, (-y_deriv * y_minus_mu - 1) * inv_sigma);
                  }
            }
            if (mu_takes_it_here) {
                  const auto exp_mu_div_sigma = w_exp_mu_div_sigma.hold(exp_of(mu_val * inv_sigma), n);
                  take_the_partials_of_the_chunk(
                      mu_o, s, n,
                      (1 - 2 * exp_mu_div_sigma / (exp_mu_div_sigma + exp_of(y_val * inv_sigma))) * inv_sigma);
            }
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, Stan's: for mu (1 - 2
            ////  exp(mu inv_sigma) / (exp(mu inv_sigma) + exp(y inv_sigma))) inv_sigma; for y or sigma y_deriv = (2 / (1 +
            ////  exp(y_minus_mu_div_sigma)) - 1) inv_sigma, y_deriv for y, (-y_deriv y_minus_mu - 1) inv_sigma for sigma)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  if (&c == &mu_o) {
                        const auto exp_mu_div_sigma = w_exp_mu_div_sigma.hold(exp_of(mu_val * inv_sigma), n);
                        //// (cut IL1a: stock's int literals, as above)
                        c.add_the_partials_of_the_rows(s, n, (1 - 2 * exp_mu_div_sigma / (exp_mu_div_sigma + exp_of(y_val * inv_sigma))) * inv_sigma);
                  } else {
                        const auto y_deriv = w_y_deriv.hold((2 / (1 + exp_of(y_minus_mu_div_sigma)) - 1) * inv_sigma, n);
                        if (&c == &y_o) {
                              c.add_the_partials_of_the_rows(s, n, y_deriv);
                        } else {
                              c.add_the_partials_of_the_rows(s, n, (-y_deriv * y_minus_mu - 1) * inv_sigma);
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             //// (Stan's checks: y, mu finite; sigma positive finite)
      //             every_row_checks = every_row_checks && std::isfinite(y_i) && std::isfinite(mu_i)
      //                 && std::isfinite(sigma_i) && sigma_i > 0;
      //             const double inv_sigma_i = inv(sigma_i);
      //             const double y_minus_mu_i = y_i - mu_i;
      //             const double y_minus_mu_div_sigma_i = y_minus_mu_i * inv_sigma_i;
      //             sum_y_minus_mu_div_sigma += y_minus_mu_div_sigma_i;
      //             sum_log1p_exp_of_minus_y_minus_mu_div_sigma += log1p_exp(-y_minus_mu_div_sigma_i);
      //             if constexpr (sigma_summand) {
      //                   if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_i);
      //             }
      //             if constexpr (y_has_vars || sigma_has_vars) {
      //                   const double exp_y_minus_mu_div_sigma_i = std::exp(y_minus_mu_div_sigma_i);
      //                   const double y_deriv_i = (2 / (1 + exp_y_minus_mu_div_sigma_i) - 1) * inv_sigma_i;
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, y_deriv_i);
      //                   }
      //                   if constexpr (sigma_has_vars) {
      //                         sigma_o.take_the_partial(i, (-y_deriv_i * y_minus_mu_i - 1) * inv_sigma_i);
      //                   }
      //             }
      //             if constexpr (mu_has_vars) {
      //                   const double exp_mu_div_sigma_i = std::exp(mu_i * inv_sigma_i);
      //                   mu_o.take_the_partial(i, (1 - 2 * exp_mu_div_sigma_i
      //                                                     / (exp_mu_div_sigma_i + std::exp(y_i * inv_sigma_i)))
      //                                                * inv_sigma_i);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_finite(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const double N = static_cast<double>(R);
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number) * N;
            //// (cut SN1lo, cdb946f3's 20:0x: stock's sum(log(sigma)) * N / size(sigma) (:69) for a column sigma)
            if (sigma_o.is_a_column) sum_log_sigma = sum_log_sigma * N / static_cast<double>(stan::math::size(sigma));
      }
      double logp = -sum_y_minus_mu_div_sigma - 2.0 * sum_log1p_exp_of_minus_y_minus_mu_div_sigma;
      if constexpr (sigma_summand) logp -= sum_log_sigma;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of logistic_lpdf, as the chunk loop above takes them: y_deriv = (2 / (1 + exp((y - mu)
            ////  inv_sigma)) - 1) inv_sigma for y, (-y_deriv (y - mu) - 1) inv_sigma for sigma, (1 - 2 exp(mu inv_sigma) /
            ////  (exp(mu inv_sigma) + exp(y inv_sigma))) inv_sigma for mu (prim/prob/logistic_lpdf.hpp :74-89); the
            ////  operands' values read from their own records in the store, nothing captured)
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
                  //// (cut EX4e: exp(mu inv_sigma) once when mu and sigma are one value, as stock's
                  ////  to_ref(exp(mu_val * inv_sigma)) sized to them, prim/prob/logistic_lpdf.hpp :85)
                  const bool mu_div_sigma_is_one_value = !mu_r.is_a_column && !sigma_r.is_a_column;
                  const double exp_mu_div_sigma_of_scalars
                      = (mu_room != nullptr && mu_div_sigma_is_one_value)
                            ? std::exp(mu_r.value(s) * (1.0 / sigma_r.value(s)))
                            : 0.0;
                  //// (cut LG1, NP1's form: each operand once a chunk, its one number or an Eigen Map of its plain values + s
                  ////  (AA1's place, set by its first value(s)); then the forward's own Eigen expressions of Stan's partials
                  ////  (:101, :110-113, prim/prob/logistic_lpdf.hpp :80-90) into the rooms, in stock's order, inv_sigma one
                  ////  double when sigma is one number. A column with no plain values, or y and mu both single numbers,
                  ////  keeps the row loop below)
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
                                                const auto y_minus_mu = y_v - mu_v;
                                                //// (cut IL1a: stock's int literals (:73-89), so y's and mu's exps of the lazy
                                                ////  arguments are std::exp each element; exp_mu_div_sigma, stock's held to_ref
                                                ////  (:85), its packet exp, goes first into mu's room, then mu's line in place)
                                                const auto lines_of_the_chunk = [&](const auto& inv_sigma) {
                                                      if (y_room != nullptr || sigma_room != nullptr) {
                                                            const auto y_deriv = (2 / (1 + exp_of(y_minus_mu * inv_sigma)) - 1) * inv_sigma;
                                                            //// (y's partial once into its room; sigma's reads it back from there, so y_deriv's
                                                            ////  exp runs once an element, as stock's to_ref of y_deriv)
                                                            if (y_room != nullptr) {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = y_deriv;
                                                                  if (sigma_room != nullptr) {
                                                                        Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m)
                                                                            = (-Eigen::Map<const Eigen::Array<double, -1, 1>>(y_room, m) * y_minus_mu - 1) * inv_sigma;
                                                                  }
                                                            } else {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = (-y_deriv * y_minus_mu - 1) * inv_sigma;
                                                            }
                                                      }
                                                      if (mu_room != nullptr) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>> exp_mu_div_sigma(mu_room, m);
                                                            exp_mu_div_sigma = exp_of(mu_v * inv_sigma);
                                                            exp_mu_div_sigma = (1 - 2 * exp_mu_div_sigma / (exp_mu_div_sigma + exp_of(y_v * inv_sigma))) * inv_sigma;
                                                      }
                                                };
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                      //// (sigma one number: inv_sigma once, a double)
                                                      lines_of_the_chunk(1.0 / sigma_v);
                                                } else {
                                                      //// (sigma a column: inv_sigma the column's inverse, element by element)
                                                      lines_of_the_chunk(sigma_v.inverse());
                                                }
                                                the_chunk_is_done = true;
                                          }
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double y_dbl = y_r.value(n);
                        const double mu_dbl = mu_r.value(n);
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double y_minus_mu = y_dbl - mu_dbl;
                        if (y_room != nullptr || sigma_room != nullptr) {
                              const double y_deriv = (2.0 / (1.0 + std::exp(y_minus_mu * inv_sigma)) - 1.0) * inv_sigma;
                              if (y_room != nullptr) y_room[n - s] = y_deriv;
                              if (sigma_room != nullptr) sigma_room[n - s] = (-y_deriv * y_minus_mu - 1.0) * inv_sigma;
                        }
                        if (mu_room != nullptr) {
                              // const double exp_mu_div_sigma = std::exp(mu_dbl * inv_sigma);
                              const double exp_mu_div_sigma
                                  = mu_div_sigma_is_one_value ? exp_mu_div_sigma_of_scalars : std::exp(mu_dbl * inv_sigma);
                              mu_room[n - s] = (1.0 - 2.0 * exp_mu_div_sigma / (exp_mu_div_sigma + std::exp(y_dbl * inv_sigma))) * inv_sigma;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
