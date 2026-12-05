#pragma once
//// double_exponential_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/double_exponential_lpdf.hpp, term for term and in its order,
//// written into the store of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own
//// Eigen expressions (inv_sigma, y_m_mu, fabs, scaled_diff, sign, rep_deriv and the partials) on the chunk's view of
//// the operands (values_of_the_chunk), its to_ref intermediates held in the one workspace of the chunks, taken once and
//// reused for every chunk; a scalar operand is a number in them, its terms one number a chunk, never one a row. The
//// forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD6: streaming vari node for double_exponential_lpdf(y_const, mu_held, sigma_scalar) over a pure-numbers
////  held mu DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_double_exponential_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_double_exponential_lpdf_mu(const double value,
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
            const double seed_inv_sigma = seed / sigma_val_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const auto diff = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m) - mu_v;
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = ((diff > 0.0).cast<double>() - (diff < 0.0).cast<double>()) * seed_inv_sigma;
                                                   } else {
                                                         const auto diff = y_scalar_ - mu_v;
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = ((diff > 0.0).cast<double>() - (diff < 0.0).cast<double>()) * seed_inv_sigma;
                                                   }
                                             });

      }

};

//// (cut SD13: streaming vari node for double_exponential_lpdf(y_const, mu_scalar, sigma_held) over a pure-numbers held
////  sigma DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_double_exponential_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_double_exponential_lpdf_sigma(const double value,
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
            const double abs_diff_sc = y_ptr_ == nullptr ? std::fabs(y_scalar_ - mu_v) : 0.0;
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> out(adjs, m);
                                                   out = sigma_v.inverse();
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         out = seed * (out * ((y_v - mu_v).abs() * out - 1.0));
                                                   } else {
                                                         out = seed * (out * (abs_diff_sc * out - 1.0));
                                                   }
                                             });

      }

};

//// (cut SD26: TH2 streaming vari node for double_exponential_lpdf(y_const, mu_held, sigma_held) over two pure-numbers
////  held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_double_exponential_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_double_exponential_lpdf_mu_sigma(const double value,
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
                        const double inv_s = 1.0 / sigma_vals[k];
                        const double sgn = static_cast<double>(stan::math::sign(diff));
                        mu_adjs[k] = seed * (sgn * inv_s);
                        sigma_adjs[k] = seed * (inv_s * (std::fabs(diff) * inv_s - 1.0));
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> double_exponential_lpdf_by_chunks(const T_y& y,
                                                                           const T_loc& mu,
                                                                           const T_scale& sigma) {

      using stan::math::fabs;
      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::LOG_TWO;
      using stan::math::sign;
      static constexpr const char* function = "double_exponential_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Shape parameter",
                                         sigma);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma));
      //// (cut SD6: Task 20b O(chunk_size) streaming path for double_exponential_lpdf(y_const, mu_held, sigma_scalar))
      constexpr bool sd6_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd6_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd6_y_is_scalar || sd6_y_is_contig_double)
                    && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                    && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd6_y_is_scalar) {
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
                        if constexpr (sd6_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd6_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd6_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd6_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd6_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  constexpr bool sd6_constant_summand = include_summand<propto>::value;
                  constexpr bool sd6_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_scaled_diff = 0.0;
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
                                                             if constexpr (sd6_y_is_scalar) {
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
                                                             every_row_checks = every_row_checks && y_ok && mu_ok;
                                                             if (!sigma_ok || !y_ok || !mu_ok) return;
                                                             if constexpr (sd6_y_is_scalar) {
                                                                   const auto scaled_diff = (y_sc - mu_v).abs() * inv_sigma;
                                                                   sum_scaled_diff += sum_of_the_chunk(scaled_diff, m);
                                                                   if constexpr (sd6_sigma_has_vars) {
                                                                         d_sigma += sum_of_the_chunk(inv_sigma * (scaled_diff - 1.0), m);
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   const auto scaled_diff = (y_v - mu_v).abs() * inv_sigma;
                                                                   sum_scaled_diff += sum_of_the_chunk(scaled_diff, m);
                                                                   if constexpr (sd6_sigma_has_vars) {
                                                                         d_sigma += sum_of_the_chunk(inv_sigma * (scaled_diff - 1.0), m);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !sigma_ok) {
                              if (has_bad_y) {
                                    stan::math::check_finite(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd6_constant_summand) {
                              logp -= N * LOG_TWO;
                        }
                        if constexpr (sd6_sigma_summand) {
                              logp -= std::log(sigma_val) * N;
                        }
                        logp -= sum_scaled_diff;
                        return stan::math::var(new node_of_streamed_double_exponential_lpdf_mu(logp, held_place, R, stream_chunk, y_ptr, y_sc, sigma_val, sigma_vi, d_sigma));
                  }
            }
      } else if constexpr ((sd6_y_is_scalar || sd6_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD13: Task 20b O(chunk_size) streaming path for double_exponential_lpdf(y_const, mu_scalar, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd6_y_is_scalar) {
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
                        if constexpr (sd6_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd6_y_is_scalar) {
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
                  double sum_scaled = 0.0;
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
                                                             if constexpr (sd6_y_is_scalar) {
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
                                                             if constexpr (sd6_y_is_scalar) {
                                                                   const double diff = y_sc - mu_val;
                                                                   sum_scaled += (std::fabs(diff) * inv_s).sum();
                                                                   if constexpr (sd13_mu_has_vars) {
                                                                         const double sgn = (diff == 0.0) ? 0.0 : (diff < 0.0 ? -1.0 : 1.0);
                                                                         d_mu += (sgn * inv_s).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   const auto diff = y_v - mu_val;
                                                                   sum_scaled += (diff.abs() * inv_s).sum();
                                                                   if constexpr (sd13_mu_has_vars) {
                                                                         d_mu += (diff.sign() * inv_s).sum();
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
                        const double N_rows = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd13_const_summand) {
                              logp -= N_rows * LOG_TWO;
                        }
                        if constexpr (sd13_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        logp -= sum_scaled;
                        return stan::math::var(new node_of_streamed_double_exponential_lpdf_sigma(logp,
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
      } else if constexpr ((sd6_y_is_scalar || sd6_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD26: TH2 O(chunk_size) zero-scratch streaming path for double_exponential_lpdf(y_const, mu_held, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd6_y_is_scalar) {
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
                        if constexpr (sd6_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd6_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd26_const_summand = include_summand<propto>::value;
                  constexpr bool sd26_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_scaled = 0.0;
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
                              const double y_k = sd6_y_is_scalar ? y_sc : y_ptr[b + k];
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
                              const double y_k = sd6_y_is_scalar ? y_sc : y_ptr[b + k];
                              sum_scaled += std::fabs(y_k - mu_vals[k]) / sigma_vals[k];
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
                        const double N_rows = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd26_const_summand) {
                              logp -= N_rows * LOG_TWO;
                        }
                        if constexpr (sd26_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        logp -= sum_scaled;
                        return stan::math::var(new node_of_streamed_double_exponential_lpdf_mu_sigma(logp,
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
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool constant_summand = include_summand<propto>::value;
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (a scalar sigma: 1 / sigma once, as Stan's inv(sigma_val) of a scalar)
      // const double inv_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : inv(sigma_o.number);
      //// (Stan's fabs and sign of a number or of a chunk's array are written in place below: fabs of an array is Eigen's
      ////  abs (Stan's prim fabs); sign is Stan's scalar sign on each element, as apply_scalar_unary runs it,
      ////  (z == 0) ? 0 : z < 0 ? -1 : 1; cut SQ1g: a number's sign an int, as Stan's sign (prim/fun/sign.hpp :12), so
      ////  int x double keeps stock's flags)
      double sum_log_sigma = 0.0;
      double sum_scaled_diff = 0.0;
      bool every_row_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_m_mu, w_scaled_diff, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y finite; mu finite; sigma positive finite (between the bounds, so not nan))
            every_row_checks = every_row_checks && every_one_of((y_val > -infinity) && (y_val < infinity))
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_m_mu = w_y_m_mu.hold(y_val - mu_val, n);
            const auto scaled_diff = w_scaled_diff.hold([&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(y_m_mu)>>::value) {
                        return std::fabs(static_cast<double>(y_m_mu));
                  } else {
                        return y_m_mu.abs();
                  }
            }() * inv_sigma, n);
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            sum_scaled_diff += sum_of_the_chunk(scaled_diff, n);
            //// (Stan's partials: d/dy = -sign(y - mu) / sigma, d/dmu = sign(y - mu) / sigma; d/dsigma
            ////  = (|y - mu| / sigma - 1) / sigma)
            //// (cut SQ1g: stock holds rep_deriv only when y and mu both have vars (:91-93), a plain array; else it is the
            ////  lazy sign(y - mu) * inv_sigma, int with doubles, no packets, so a one-number operand's sum of it
            ////  (broadcast_array :31-33) is sequential: stock's lazy expression then, through add_the_sum_of_the_chunk)
            if (y_takes_it_here || mu_takes_it_here) {
                  const auto sign_of_y_m_mu = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(y_m_mu)>>::value) {
                              return static_cast<int>((y_m_mu == 0) ? 0 : y_m_mu < 0 ? -1 : 1);
                        } else {
                              return y_m_mu.unaryExpr([](const double z) { return static_cast<double>((z == 0) ? 0 : z < 0 ? -1 : 1); });
                        }
                  }();
                  if constexpr (y_has_vars && mu_has_vars) {
                        const auto rep_deriv = w_rep_deriv.hold(sign_of_y_m_mu * inv_sigma, n);
                        take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv);
                        take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                  } else if constexpr (y_has_vars) {
                        const auto rep_deriv = sign_of_y_m_mu * inv_sigma;
                        if (y_o.is_a_column) {
                              take_the_partials_of_the_chunk(y_o, s, n, -rep_deriv);
                        } else {
                              add_the_sum_of_the_chunk(y_o.partial_of_the_scalar, -rep_deriv, n);
                        }
                  } else if constexpr (mu_has_vars) {
                        const auto rep_deriv = sign_of_y_m_mu * inv_sigma;
                        if (mu_o.is_a_column) {
                              take_the_partials_of_the_chunk(mu_o, s, n, rep_deriv);
                        } else {
                              add_the_sum_of_the_chunk(mu_o.partial_of_the_scalar, rep_deriv, n);
                        }
                  }
            }
            if constexpr (sigma_has_vars) {
                  take_the_partials_of_the_chunk(sigma_o, s, n, inv_sigma * (scaled_diff - 1.0));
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
      //             //// (Stan's checks: y finite; mu finite; sigma positive finite)
      //             every_row_checks = every_row_checks && std::isfinite(y_i) && std::isfinite(mu_i)
      //                 && std::isfinite(sigma_i) && sigma_i > 0;
      //             const double inv_sigma_i = sigma_o.is_a_column ? inv(sigma_i) : inv_sigma_of_a_scalar;
      //             const double y_m_mu_i = y_i - mu_i;
      //             const double scaled_diff_i = fabs(y_m_mu_i) * inv_sigma_i;
      //             if constexpr (sigma_summand) {
      //                   if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_i);
      //             }
      //             sum_scaled_diff += scaled_diff_i;
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double rep_deriv_i = sign(y_m_mu_i) * inv_sigma_i;
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, -rep_deriv_i);
      //                   }
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, rep_deriv_i);
      //                   }
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i, inv_sigma_i * (scaled_diff_i - 1));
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
      }
      double logp = 0.0;
      if constexpr (constant_summand) logp -= N * LOG_TWO;
      if constexpr (sigma_summand) {
            // logp -= sum_log_sigma;
            //// (cut SN1d: stock's sum(log(sigma)) * N / size(sigma), :85, left to right; a one-number sigma's is already
            ////  its log times N, stock's * N / 1)
            logp -= sigma_o.is_a_column ? sum_log_sigma * N / static_cast<double>(stan::math::size(sigma)) : sum_log_sigma;
      }
      logp -= sum_scaled_diff;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of double_exponential_lpdf, as the chunk loop above takes them: -rep_deriv for y,
            ////  rep_deriv for mu, inv_sigma (|y - mu| inv_sigma - 1) for sigma, with inv_sigma = 1 / sigma and rep_deriv =
            ////  sign(y - mu) inv_sigma (prim/prob/double_exponential_lpdf.hpp :73-102); the operands' values from their
            ////  own records, nothing captured)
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
                  //// (cut EX5d, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/double_exponential_lpdf.hpp :73-105) into the rooms: Stan's sign
                  ////  coefficient-wise, abs, the inverse and products. A column with no plain values keeps the loop below)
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
                                                const auto y_m_mu = y_v - mu_v;
                                                //// (Stan's sign of a number or of each element, 0 / -1 / 1, held once)
                                                const auto sign_of_y_m_mu = [&]() {
                                                      if constexpr (std::is_arithmetic<std::decay_t<decltype(y_m_mu)>>::value) {
                                                            return y_m_mu == 0 ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                                                      } else {
                                                            return y_m_mu.unaryExpr([](const double x) { return x == 0 ? 0.0 : (x < 0 ? -1.0 : 1.0); });
                                                      }
                                                }();
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_v)>>::value) {
                                                      const double inv_sigma = 1.0 / sigma_v;
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(sign_of_y_m_mu * inv_sigma);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = sign_of_y_m_mu * inv_sigma;
                                                } else {
                                                      const auto inv_sigma = sigma_v.inverse();
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(sign_of_y_m_mu * inv_sigma);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = sign_of_y_m_mu * inv_sigma;
                                                      if (sigma_room != nullptr) {
                                                            if constexpr (std::is_arithmetic<std::decay_t<decltype(y_m_mu)>>::value) {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = inv_sigma * (std::fabs(y_m_mu) * inv_sigma - 1.0);
                                                            } else {
                                                                  Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = inv_sigma * (y_m_mu.abs() * inv_sigma - 1.0);
                                                            }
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
                        const double y_m_mu = y_r.value(n) - mu_r.value(n);
                        const double sign_of_y_m_mu = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                        const double rep_deriv = sign_of_y_m_mu * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -rep_deriv;
                        if (mu_room != nullptr) mu_room[n - s] = rep_deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = inv_sigma * (std::fabs(y_m_mu) * inv_sigma - 1.0);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
