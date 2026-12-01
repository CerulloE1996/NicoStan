#pragma once
//// scaled_inv_chi_square_lpdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/scaled_inv_chi_square_lpdf.hpp, line
//// for line and in its order (half_nu, log_y, inv_y, log_s, log_half_nu, lgamma_half_nu, digamma_half_nu_over_two;
//// the log density of each row and its partials), written into the store of the evaluation made once instead of the
//// containers Stan makes. The forward runs the value and each row's partials chunk by chunk; the one node's reverse
//// adds the adjoint times the partials chunk by chunk. A scalar nu's lgamma, digamma and log are taken once, as Stan
//// takes them once for each element of nu. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD8: streaming vari node for scaled_inv_chi_square_lpdf(y_const, nu_scalar, s_held) over a pure-numbers held s
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_scaled_inv_chi_square_lpdf_s final : public stan::math::vari {

public:
      const long s_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double nu_val_;
      stan::math::vari* const nu_vi_;
      const double d_nu_;

      node_of_streamed_scaled_inv_chi_square_lpdf_s(const double value,
                                                    const long s_place,
                                                    const long R,
                                                    const long rows_of_a_chunk,
                                                    const double* const y_ptr,
                                                    const double y_scalar,
                                                    const double nu_val,
                                                    stan::math::vari* const nu_vi,
                                                    const double d_nu)
          : stan::math::vari(value),
            s_place_(s_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            nu_val_(nu_val),
            nu_vi_(nu_vi),
            d_nu_(d_nu) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (nu_vi_ != nullptr) {
                  nu_vi_->adj_ += seed * d_nu_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double nu_v = nu_val_;
            const double inv_y_sc = y_ptr_ == nullptr ? (1.0 / y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(s_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> s_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (nu_v / s_v - nu_v * (1.0 / y_v) * s_v);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (nu_v / s_v - nu_v * inv_y_sc * s_v);
                                                   }
                                             });

      }

};

//// (cut SD16: streaming vari node for scaled_inv_chi_square_lpdf(y_const, nu_held, s_scalar) over a pure-numbers held
////  nu DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_scaled_inv_chi_square_lpdf_nu final : public stan::math::vari {

public:
      const long nu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double s_val_;
      stan::math::vari* const s_vi_;
      const double d_s_;

      node_of_streamed_scaled_inv_chi_square_lpdf_nu(const double value,
                                                     const long nu_place,
                                                     const long R,
                                                     const long rows_of_a_chunk,
                                                     const double* const y_ptr,
                                                     const double y_scalar,
                                                     const double s_val,
                                                     stan::math::vari* const s_vi,
                                                     const double d_s)
          : stan::math::vari(value),
            nu_place_(nu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            s_val_(s_val),
            s_vi_(s_vi),
            d_s_(d_s) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (s_vi_ != nullptr) {
                  s_vi_->adj_ += seed * d_s_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double s2 = s_val_ * s_val_;
            const double log_s = std::log(s_val_);
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            const double inv_y_sc = y_ptr_ == nullptr ? (1.0 / y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(nu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double half_nu = 0.5 * vals[k];
                                                         const double log_y_k = y_ptr_ != nullptr ? std::log(y_ptr_[b + k]) : log_y_sc;
                                                         const double inv_y_k = y_ptr_ != nullptr ? (1.0 / y_ptr_[b + k]) : inv_y_sc;
                                                         adjs[k] = seed * (0.5 * std::log(half_nu) + 0.5 - stan::math::digamma(half_nu) * 0.5 + log_s - 0.5 * log_y_k - 0.5 * s2 * inv_y_k);
                                                   }
                                             });

      }

};

//// (cut SD28: TH2 streaming vari node for scaled_inv_chi_square_lpdf(y_const, nu_held, s_held) over two pure-numbers
////  held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_scaled_inv_chi_square_lpdf_nu_s final : public stan::math::vari {

public:
      const long nu_place_;
      const long s_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_scaled_inv_chi_square_lpdf_nu_s(const double value,
                                                       const long nu_place,
                                                       const long s_place,
                                                       const long R,
                                                       const long rows_of_a_chunk,
                                                       const double* const y_ptr,
                                                       const double y_scalar)
          : stan::math::vari(value),
            nu_place_(nu_place),
            s_place_(s_place),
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
                                                                    const double* const nu_vals,
                                                                    double* const nu_adjs,
                                                                    const double* const s_vals,
                                                                    double* const s_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double nu_k = nu_vals[k];
                        const double half_nu = 0.5 * nu_k;
                        const double s_k = s_vals[k];
                        const double log_y_k = y_ptr != nullptr ? std::log(y_ptr[b + k]) : log_y_sc;
                        const double inv_y_k = y_ptr != nullptr ? (1.0 / y_ptr[b + k]) : inv_y_sc;
                        nu_adjs[k] = seed * (0.5 * std::log(half_nu) + 0.5 - 0.5 * stan::math::digamma(half_nu)
                                             + std::log(s_k) - 0.5 * log_y_k - 0.5 * (s_k * s_k) * inv_y_k);
                        s_adjs[k] = seed * (nu_k / s_k - nu_k * inv_y_k * s_k);
                  }
            };
            stream_pure_numbers_two_held_reverse(nu_place_, s_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_lpdf_by_chunks(const T_y& y,
                                                                               const T_dof& nu,
                                                                               const T_scale& s) {

      using stan::math::include_summand;
      static constexpr const char* function = "scaled_inv_chi_square_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu,
                                         "Scale parameter", s);
      const long R = static_cast<long>(stan::math::max_size(y, nu, s));
      //// (cut SD8: Task 20b O(chunk_size) streaming path for scaled_inv_chi_square_lpdf(y_const, nu_scalar, s_held))
      constexpr bool sd8_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd8_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd8_y_is_scalar || sd8_y_is_contig_double)
                    && stan::is_stan_scalar<std::decay_t<T_dof>>::value
                    && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd8_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(s, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd8_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd8_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd8_nu_has_vars = !stan::is_constant_all<T_dof>::value;
                  const double nu_val = static_cast<double>(stan::math::value_of(nu));
                  stan::math::vari* const nu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd8_nu_has_vars) {
                              return nu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd8_nu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), nu_vi);
                        }
                  }
                  const bool nu_ok = nu_val > 0.0 && std::isfinite(nu_val);
                  const double half_nu = 0.5 * nu_val;
                  const double log_half_nu = nu_ok ? std::log(half_nu) : 0.0;
                  constexpr bool sd8_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd8_nu_s_summand = include_summand<propto, T_dof, T_scale>::value;
                  constexpr bool sd8_nu_y_summand = include_summand<propto, T_dof, T_y>::value;
                  constexpr bool sd8_nu_y_s_summand = include_summand<propto, T_dof, T_y, T_scale>::value;
                  const double lgamma_half_nu = (sd8_nu_summand && nu_ok) ? stan::math::lgamma(half_nu) : 0.0;
                  const double digamma_half_nu_over_two = (sd8_nu_has_vars && nu_ok) ? (stan::math::digamma(half_nu) * 0.5) : 0.0;
                  const double log_y_scalar = (sd8_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  const double inv_y_scalar = (sd8_y_is_scalar && y_sc > 0.0) ? (1.0 / y_sc) : 0.0;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_log_s = 0.0;
                  double sum_log_y = 0.0;
                  double sum_s2_inv_y = 0.0;
                  bool every_row_checks = nu_ok;
                  bool a_y_at_or_below_0 = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_s = false;
                  double first_bad_s = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> s_v(vals, m);
                                                             const bool s_ok = ((s_v > 0.0) && (s_v < inf)).all();
                                                             if (!s_ok && !has_bad_s) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && vals[k] < inf)) {
                                                                               has_bad_s = true;
                                                                               first_bad_s = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             bool chunk_y_le_0 = false;
                                                             if constexpr (sd8_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                                   chunk_y_le_0 = (y_sc <= 0.0);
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
                                                                   chunk_y_le_0 = (y_v <= 0.0).any();
                                                             }
                                                             if (chunk_y_le_0) {
                                                                   a_y_at_or_below_0 = true;
                                                             }
                                                             if (!y_ok || !nu_ok || !s_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if (chunk_y_le_0) {
                                                                   return;
                                                             }
                                                             if constexpr (sd8_nu_s_summand || sd8_nu_has_vars) {
                                                                   sum_log_s += s_v.log().sum();
                                                             }
                                                             if constexpr (sd8_y_is_scalar) {
                                                                   if constexpr (sd8_nu_y_s_summand || sd8_nu_has_vars) {
                                                                         sum_s2_inv_y += (s_v.square() * inv_y_scalar).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   if constexpr (sd8_nu_y_summand || sd8_nu_has_vars) {
                                                                         sum_log_y += y_v.log().sum();
                                                                   }
                                                                   if constexpr (sd8_nu_y_s_summand || sd8_nu_has_vars) {
                                                                         sum_s2_inv_y += (s_v.square() * (1.0 / y_v)).sum();
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!nu_ok) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", nu_val);
                              }
                              if (has_bad_s) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_s);
                              }
                        }
                        if (a_y_at_or_below_0) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        const double N_rows = static_cast<double>(R);
                        const double total_log_y = sd8_y_is_scalar ? (log_y_scalar * N_rows) : sum_log_y;
                        double logp = 0.0;
                        if constexpr (sd8_nu_summand) {
                              logp += (half_nu * log_half_nu - lgamma_half_nu) * N_rows;
                        }
                        if constexpr (sd8_nu_s_summand) {
                              logp += nu_val * sum_log_s;
                        }
                        if constexpr (sd8_nu_y_summand) {
                              logp -= (half_nu + 1.0) * total_log_y;
                        }
                        if constexpr (sd8_nu_y_s_summand) {
                              logp -= half_nu * sum_s2_inv_y;
                        }
                        double d_nu = 0.0;
                        if constexpr (sd8_nu_has_vars) {
                              d_nu = (0.5 * log_half_nu + 0.5 - digamma_half_nu_over_two) * N_rows
                                     + sum_log_s - 0.5 * total_log_y - 0.5 * sum_s2_inv_y;
                        }
                        return stan::math::var(new node_of_streamed_scaled_inv_chi_square_lpdf_s(logp,
                                                                                                 held_place,
                                                                                                 R,
                                                                                                 stream_chunk,
                                                                                                 y_ptr,
                                                                                                 y_sc,
                                                                                                 nu_val,
                                                                                                 nu_vi,
                                                                                                 d_nu));
                  }
            }
      } else if constexpr ((sd8_y_is_scalar || sd8_y_is_contig_double)
                           && !stan::is_constant_all<T_dof>::value && !stan::is_stan_scalar<std::decay_t<T_dof>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd8_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(nu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd8_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd8_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd16_s_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double s_val = static_cast<double>(stan::math::value_of(s));
                  stan::math::vari* const s_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd16_s_has_vars) {
                              return s.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd16_s_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), s_vi);
                        }
                  }
                  const bool s_ok = s_val > 0.0 && std::isfinite(s_val);
                  const double s2 = s_val * s_val;
                  const double log_s = s_ok ? std::log(s_val) : 0.0;
                  const double log_y_scalar = (sd8_y_is_scalar && y_sc > 0.0) ? std::log(y_sc) : 0.0;
                  const double inv_y_scalar = (sd8_y_is_scalar && y_sc > 0.0) ? (1.0 / y_sc) : 0.0;
                  constexpr bool sd16_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd16_nu_s_summand = include_summand<propto, T_dof, T_scale>::value;
                  constexpr bool sd16_nu_y_summand = include_summand<propto, T_dof, T_y>::value;
                  constexpr bool sd16_nu_y_s_summand = include_summand<propto, T_dof, T_y, T_scale>::value;
                  double sum_nu_term = 0.0;
                  double sum_nu_log_s = 0.0;
                  double sum_half_nu_p1_log_y = 0.0;
                  double sum_half_nu_s2_inv_y = 0.0;
                  double d_s = 0.0;
                  bool every_row_checks = s_ok;
                  bool a_y_at_or_below_0 = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             bool chunk_y_le_0 = false;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double nu_k = vals[k];
                                                                   if (!(nu_k > 0.0 && std::isfinite(nu_k))) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_nu) {
                                                                               has_bad_nu = true;
                                                                               first_bad_nu = nu_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd8_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   } else if (y_k <= 0.0) {
                                                                         chunk_y_le_0 = true;
                                                                   }
                                                             }
                                                             if (chunk_y_le_0) {
                                                                   a_y_at_or_below_0 = true;
                                                             }
                                                             if (!chunk_ok || !s_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if (chunk_y_le_0) {
                                                                   return;
                                                             }
                                                             for (long k = 0; k < m; k++) {
                                                                   const double nu_k = vals[k];
                                                                   const double half_nu = 0.5 * nu_k;
                                                                   const double y_k = sd8_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   const double log_y_k = sd8_y_is_scalar ? log_y_scalar : std::log(y_k);
                                                                   const double inv_y_k = sd8_y_is_scalar ? inv_y_scalar : (1.0 / y_k);
                                                                   if constexpr (sd16_nu_summand) {
                                                                         sum_nu_term += half_nu * std::log(half_nu) - stan::math::lgamma(half_nu);
                                                                   }
                                                                   if constexpr (sd16_nu_s_summand) {
                                                                         sum_nu_log_s += nu_k * log_s;
                                                                   }
                                                                   if constexpr (sd16_nu_y_summand) {
                                                                         sum_half_nu_p1_log_y += (half_nu + 1.0) * log_y_k;
                                                                   }
                                                                   if constexpr (sd16_nu_y_s_summand) {
                                                                         sum_half_nu_s2_inv_y += half_nu * s2 * inv_y_k;
                                                                   }
                                                                   if constexpr (sd16_s_has_vars) {
                                                                         d_s += nu_k / s_val - nu_k * inv_y_k * s_val;
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_nu) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                              }
                              if (!s_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", s_val);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_dof, T_scale>::value) {
                              return 0.0;
                        }
                        if (a_y_at_or_below_0) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        double logp = 0.0;
                        if constexpr (sd16_nu_summand) {
                              logp += sum_nu_term;
                        }
                        if constexpr (sd16_nu_s_summand) {
                              logp += sum_nu_log_s;
                        }
                        if constexpr (sd16_nu_y_summand) {
                              logp -= sum_half_nu_p1_log_y;
                        }
                        if constexpr (sd16_nu_y_s_summand) {
                              logp -= sum_half_nu_s2_inv_y;
                        }
                        return stan::math::var(new node_of_streamed_scaled_inv_chi_square_lpdf_nu(logp, held_place, R, stream_chunk, y_ptr, y_sc, s_val, s_vi, d_s));
                  }
            }
      } else if constexpr ((sd8_y_is_scalar || sd8_y_is_contig_double)
                           && !stan::is_constant_all<T_dof>::value && !stan::is_stan_scalar<std::decay_t<T_dof>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD28: TH2 O(chunk_size) zero-scratch streaming path for scaled_inv_chi_square_lpdf(y_const, nu_held, s_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd8_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long nu_place = -1;
            long s_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(nu, R, nu_place)
                && can_stream_pure_numbers_held_operand(s, R, s_place)
                && nu_place != s_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd8_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd8_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  const double log_y_scalar = (sd8_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? std::log(y_sc) : 0.0;
                  const double inv_y_scalar = (sd8_y_is_scalar && y_sc > 0.0 && std::isfinite(y_sc)) ? (1.0 / y_sc) : 0.0;
                  constexpr bool sd28_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd28_nu_s_summand = include_summand<propto, T_dof, T_scale>::value;
                  constexpr bool sd28_nu_y_summand = include_summand<propto, T_y, T_dof>::value;
                  constexpr bool sd28_nu_y_s_summand = include_summand<propto, T_y, T_dof, T_scale>::value;
                  double sum_nu_term = 0.0;
                  double sum_nu_log_s = 0.0;
                  double sum_half_nu_p1_log_y = 0.0;
                  double sum_half_nu_s2_inv_y = 0.0;
                  bool every_row_checks = true;
                  bool has_edge_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  bool has_bad_s = false;
                  double first_bad_s = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const nu_vals,
                                            const double* const s_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd8_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double nu_k = nu_vals[k];
                              const double s_k = s_vals[k];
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
                              if (!(nu_k > 0.0 && std::isfinite(nu_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_nu) {
                                          has_bad_nu = true;
                                          first_bad_nu = nu_k;
                                    }
                              }
                              if (!(s_k > 0.0 && std::isfinite(s_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_s) {
                                          has_bad_s = true;
                                          first_bad_s = s_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_nu || has_bad_s) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd8_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double log_y_k = sd8_y_is_scalar ? log_y_scalar : std::log(y_k);
                              const double inv_y_k = sd8_y_is_scalar ? inv_y_scalar : (1.0 / y_k);
                              const double nu_k = nu_vals[k];
                              const double half_nu = 0.5 * nu_k;
                              const double s_k = s_vals[k];
                              if constexpr (sd28_nu_summand) {
                                    sum_nu_term += half_nu * std::log(half_nu) - stan::math::lgamma(half_nu);
                              }
                              if constexpr (sd28_nu_s_summand) {
                                    sum_nu_log_s += nu_k * std::log(s_k);
                              }
                              if constexpr (sd28_nu_y_summand) {
                                    sum_half_nu_p1_log_y += (half_nu + 1.0) * log_y_k;
                              }
                              if constexpr (sd28_nu_y_s_summand) {
                                    sum_half_nu_s2_inv_y += half_nu * (s_k * s_k) * inv_y_k;
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(nu_place, s_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_nu) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                              }
                              if (has_bad_s) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_s);
                              }
                        }
                        if (!has_edge_y) {
                              if constexpr (!include_summand<propto, T_y, T_dof, T_scale>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd28_nu_summand) logp += sum_nu_term;
                              if constexpr (sd28_nu_s_summand) logp += sum_nu_log_s;
                              if constexpr (sd28_nu_y_summand) logp -= sum_half_nu_p1_log_y;
                              if constexpr (sd28_nu_y_s_summand) logp -= sum_half_nu_s2_inv_y;
                              return stan::math::var(new node_of_streamed_scaled_inv_chi_square_lpdf_nu_s(logp,
                                                                                                          nu_place,
                                                                                                          s_place,
                                                                                                          R,
                                                                                                          stream_chunk,
                                                                                                          y_ptr,
                                                                                                          y_sc));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_dof>>::value && !stan::is_constant_all<T_dof>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_dof>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, nu, s)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(nu, R, kind_of_the_partials), operand_of(s, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& s_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool s_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool nu_takes_it_here = nu_has_vars && !(nu_o.is_a_column && nu_o.kind_of_the_partial == 3);
      const bool s_takes_it_here = s_has_vars && !(s_o.is_a_column && s_o.kind_of_the_partial == 3);
      constexpr bool nu_summand = include_summand<propto, T_dof>::value;
      constexpr bool nu_s_summand = include_summand<propto, T_dof, T_scale>::value;
      constexpr bool nu_y_summand = include_summand<propto, T_dof, T_y>::value;
      constexpr bool nu_y_s_summand = include_summand<propto, T_dof, T_y, T_scale>::value;
      //// (a scalar nu's half_nu, log_half_nu, lgamma_half_nu and digamma_half_nu_over_two, taken once)
      const double half_nu_of_a_scalar = 0.5 * nu_o.number;
      const double log_half_nu_of_a_scalar = nu_o.is_a_column ? 0.0 : std::log(half_nu_of_a_scalar);
      const double lgamma_half_nu_of_a_scalar
          = (nu_o.is_a_column || !nu_summand) ? 0.0 : stan::math::lgamma(half_nu_of_a_scalar);
      const double digamma_half_nu_over_two_of_a_scalar
          = (nu_o.is_a_column || !nu_has_vars) ? 0.0 : stan::math::digamma(half_nu_of_a_scalar) * 0.5;
      //// (Stan's log_y and inv_y are as long as y, its log_s as long as s: a scalar y's log and inverse, and a scalar
      ////  s's log, are worked out once, here, before the chunks, as stock does; a column's stay one a row, in the row)
      constexpr bool y_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value;
      constexpr bool s_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      const double log_y_of_a_scalar = y_is_a_scalar ? std::log(y_o.number) : 0.0;
      const double inv_y_of_a_scalar = y_is_a_scalar ? 1.0 / y_o.number : 0.0;
      const double log_s_of_a_scalar = s_is_a_scalar ? std::log(s_o.number) : 0.0;
      double logp = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(nu_has_vars) + static_cast<int>(s_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& the_column = y_has_vars ? y_o : (nu_has_vars ? nu_o : s_o);
            if (the_column.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &the_column;
                  the_column.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      //// (Stan's early return: a y at or below 0 gives LOG_ZERO, no gradient; such a row's maths is not made)
      bool a_y_at_or_below_0 = false;
      for (long c = 0; c < R; c += rows_of_a_chunk) {
            const long n = std::min(R - c, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, c, n);
            fill_the_rows_of(nu_o, nu, c, n);
            fill_the_rows_of(s_o, s, c, n);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + c, n);
            for (long i = c; i < c + n; i++) {
                  const double y_i = y_o.value(i);
                  const double nu_dbl = nu_o.value(i);
                  const double s_dbl = s_o.value(i);
                  //// (Stan's checks: y not NaN; nu, s positive finite)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(nu_dbl) && nu_dbl > 0
                      && std::isfinite(s_dbl) && s_dbl > 0;
                  if (y_i <= 0) {
                        a_y_at_or_below_0 = true;
                        //// (cut FWP1-FW: a row skipped in an assigned chunk is written 0, as the zeroing would have left it)
                        if (the_rows_are_assigned) gradient_of_the_column[i] = 0.0;
                        continue;
                  }
                  const double half_nu = nu_o.is_a_column ? 0.5 * nu_dbl : half_nu_of_a_scalar;
                  //// (the row's own, kept as a dead copy; a scalar's are the numbers made once above)
                  // const double log_y = std::log(y_i);
                  // const double inv_y = 1.0 / y_i;
                  // const double log_s = std::log(s_dbl);
                  double log_y = log_y_of_a_scalar;
                  double inv_y = inv_y_of_a_scalar;
                  double log_s = log_s_of_a_scalar;
                  if constexpr (!y_is_a_scalar) {
                        log_y = std::log(y_i);
                        inv_y = 1.0 / y_i;
                  }
                  if constexpr (!s_is_a_scalar) {
                        log_s = std::log(s_dbl);
                  }
                  const double log_half_nu = nu_o.is_a_column ? std::log(half_nu) : log_half_nu_of_a_scalar;
                  //// (Stan's own log density, row n, its terms in its order)
                  if constexpr (nu_summand) {
                        const double lgamma_half_nu
                            = nu_o.is_a_column ? stan::math::lgamma(half_nu) : lgamma_half_nu_of_a_scalar;
                        logp += half_nu * log_half_nu - lgamma_half_nu;
                  }
                  if constexpr (nu_s_summand) {
                        logp += nu_dbl * log_s;
                  }
                  if constexpr (nu_y_summand) {
                        logp -= (half_nu + 1.0) * log_y;
                  }
                  if constexpr (nu_y_s_summand) {
                        logp -= half_nu * s_dbl * s_dbl * inv_y;
                  }
                  //// (Stan's partials, row n, only for an operand that takes its partial here: a column of kind 3 takes
                  ////  them in the reverse, from the lines below)
                  if (y_takes_it_here) {
                        y_o.take_the_partial(i, -(half_nu + 1.0) * inv_y + half_nu * s_dbl * s_dbl * inv_y * inv_y);
                  }
                  if (nu_takes_it_here) {
                        const double digamma_half_nu_over_two = nu_o.is_a_column
                                                                    ? stan::math::digamma(half_nu) * 0.5
                                                                    : digamma_half_nu_over_two_of_a_scalar;
                        nu_o.take_the_partial(i, 0.5 * log_half_nu + 0.5 - digamma_half_nu_over_two + log_s
                                                     - 0.5 * log_y - 0.5 * s_dbl * s_dbl * inv_y);
                  }
                  if (s_takes_it_here) {
                        s_o.take_the_partial(i, nu_dbl / s_dbl - nu_dbl * inv_y * s_dbl);
                  }
                  //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                  if (gradient_of_the_column != nullptr) {
                        double partial_of_the_row;
                        if (column_added_in_the_forward == &y_o) {
                              partial_of_the_row = -(half_nu + 1.0) * inv_y + half_nu * s_dbl * s_dbl * inv_y * inv_y;
                        } else if (column_added_in_the_forward == &nu_o) {
                              const double digamma_half_nu_over_two = nu_o.is_a_column
                                                                          ? stan::math::digamma(half_nu) * 0.5
                                                                          : digamma_half_nu_over_two_of_a_scalar;
                              partial_of_the_row = 0.5 * log_half_nu + 0.5 - digamma_half_nu_over_two + log_s
                                                   - 0.5 * log_y - 0.5 * s_dbl * s_dbl * inv_y;
                        } else {
                              partial_of_the_row = nu_dbl / s_dbl - nu_dbl * inv_y * s_dbl;
                        }
                        if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(s));
      }
      if (a_y_at_or_below_0) {
            //// (cut FWP1-FW: the LOG_ZERO return makes no node, so the one column's partials the forward put into the
            ////  block's gradient are taken back, chunk by chunk, as lognormal_lpdf.hpp's take-back: each row of y above 0
            ////  worked out again as the forward did and subtracted; an assigned row goes back to 0, a row another writer
            ////  had added into may differ from before in its last bit, harmless as a LOG_ZERO proposal is rejected)
            if (gradient_of_the_column != nullptr) {
                  for (long c = 0; c < R; c += rows_of_a_chunk) {
                        const long n = std::min(R - c, rows_of_a_chunk);
                        fill_the_rows_of(y_o, y, c, n);
                        fill_the_rows_of(nu_o, nu, c, n);
                        fill_the_rows_of(s_o, s, c, n);
                        for (long i = c; i < c + n; i++) {
                              const double y_i = y_o.value(i);
                              if (y_i <= 0) continue;
                              const double nu_dbl = nu_o.value(i);
                              const double s_dbl = s_o.value(i);
                              const double half_nu = nu_o.is_a_column ? 0.5 * nu_dbl : half_nu_of_a_scalar;
                              double log_y = log_y_of_a_scalar;
                              double inv_y = inv_y_of_a_scalar;
                              double log_s = log_s_of_a_scalar;
                              if constexpr (!y_is_a_scalar) {
                                    log_y = std::log(y_i);
                                    inv_y = 1.0 / y_i;
                              }
                              if constexpr (!s_is_a_scalar) {
                                    log_s = std::log(s_dbl);
                              }
                              const double log_half_nu = nu_o.is_a_column ? std::log(half_nu) : log_half_nu_of_a_scalar;
                              double partial_of_the_row;
                              if (column_added_in_the_forward == &y_o) {
                                    partial_of_the_row = -(half_nu + 1.0) * inv_y + half_nu * s_dbl * s_dbl * inv_y * inv_y;
                              } else if (column_added_in_the_forward == &nu_o) {
                                    const double digamma_half_nu_over_two = nu_o.is_a_column
                                                                                ? stan::math::digamma(half_nu) * 0.5
                                                                                : digamma_half_nu_over_two_of_a_scalar;
                                    partial_of_the_row = 0.5 * log_half_nu + 0.5 - digamma_half_nu_over_two + log_s
                                                         - 0.5 * log_y - 0.5 * s_dbl * s_dbl * inv_y;
                              } else {
                                    partial_of_the_row = nu_dbl / s_dbl - nu_dbl * inv_y * s_dbl;
                              }
                              gradient_of_the_column[i] -= partial_of_the_row;
                        }
                  }
            }
            return stan::math::var(stan::math::LOG_ZERO);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of scaled_inv_chi_square_lpdf, as the element loop above takes them
            ////  (prim/prob/scaled_inv_chi_square_lpdf.hpp :155-168): half_nu = nu / 2, inv_y = 1 / y, log_y, log_s:
            ////  -(half_nu + 1) inv_y + half_nu s^2 inv_y^2 for y, 0.5 log(half_nu) + 0.5 - digamma(half_nu) / 2 + log_s
            ////  - 0.5 log_y - 0.5 s^2 inv_y for nu, nu / s - nu inv_y s for s; the operands' values from their own
            ////  records, nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s_of_the_chunk,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& nu_r = operands[1];
                  const operand_run_by_chunks& s_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const nu_room = rooms[1];
                  double* const s_room = rooms[2];
                  //// (cut EX4: a scalar nu's log(half_nu) and digamma(half_nu) * 0.5, a scalar s's log and a scalar y's
                  ////  log once, as stock's log_half_nu, digamma_half_nu_over_two, log_s and log_y, sized to their operand,
                  ////  prim/prob/scaled_inv_chi_square_lpdf.hpp :98-137)
                  const bool nu_is_one_value = nu_room != nullptr && !nu_r.is_a_column;
                  const double half_nu_of_a_scalar = nu_is_one_value ? 0.5 * nu_r.value(s_of_the_chunk) : 0.0;
                  const double log_half_nu_of_a_scalar = nu_is_one_value ? std::log(half_nu_of_a_scalar) : 0.0;
                  const double digamma_half_nu_over_two_of_a_scalar
                      = nu_is_one_value ? stan::math::digamma(half_nu_of_a_scalar) * 0.5 : 0.0;
                  const double log_s_of_a_scalar
                      = (nu_room != nullptr && !s_r.is_a_column) ? std::log(s_r.value(s_of_the_chunk)) : 0.0;
                  const double log_y_of_a_scalar
                      = (nu_room != nullptr && !y_r.is_a_column) ? std::log(y_r.value(s_of_the_chunk)) : 0.0;
                  for (long i = s_of_the_chunk; i < s_of_the_chunk + m; i++) {
                        const double y_i = y_r.value(i);
                        const double nu_dbl = nu_r.value(i);
                        const double s_dbl = s_r.value(i);
                        const double half_nu = 0.5 * nu_dbl;
                        const double inv_y = 1.0 / y_i;
                        if (y_room != nullptr) y_room[i - s_of_the_chunk] = -(half_nu + 1.0) * inv_y + half_nu * s_dbl * s_dbl * inv_y * inv_y;
                        if (nu_room != nullptr) {
                              // nu_room[i - s_of_the_chunk] = 0.5 * std::log(half_nu) + 0.5 - stan::math::digamma(half_nu) * 0.5 + std::log(s_dbl)
                              //                               - 0.5 * std::log(y_i) - 0.5 * s_dbl * s_dbl * inv_y;
                              nu_room[i - s_of_the_chunk]
                                  = 0.5 * (nu_r.is_a_column ? std::log(half_nu) : log_half_nu_of_a_scalar) + 0.5
                                    - (nu_r.is_a_column ? stan::math::digamma(half_nu) * 0.5 : digamma_half_nu_over_two_of_a_scalar)
                                    + (s_r.is_a_column ? std::log(s_dbl) : log_s_of_a_scalar)
                                    - 0.5 * (y_r.is_a_column ? std::log(y_i) : log_y_of_a_scalar) - 0.5 * s_dbl * s_dbl * inv_y;
                        }
                        if (s_room != nullptr) s_room[i - s_of_the_chunk] = nu_dbl / s_dbl - nu_dbl * inv_y * s_dbl;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
