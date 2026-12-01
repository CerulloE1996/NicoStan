#pragma once
//// skew_double_exponential_lpdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/skew_double_exponential_lpdf.hpp, term
//// for term and in its order (diff_sign = sign(y - mu), diff_sign_smaller_0 = step(-diff_sign), expo =
//// (diff_sign_smaller_0 + diff_sign tau) |y - mu| / sigma; -2 sum(expo), N log 2, -log sigma, log tau + log1m tau; its
//// partials through deriv), written into the store of the evaluation made once instead of the containers Stan makes.
//// The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times
//// the partials chunk by chunk. A scalar operand's logs are taken once, as Stan's broadcast takes them once. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/log1m.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD10: streaming vari node for skew_double_exponential_lpdf(y_const, mu_held, sigma_scalar, tau_scalar) over a
////  pure-numbers held mu DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_double_exponential_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double inv_sigma_;
      const double tau_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;
      stan::math::vari* const tau_vi_;
      const double d_tau_;

      node_of_streamed_skew_double_exponential_lpdf_mu(const double value,
                                                       const long mu_place,
                                                       const long R,
                                                       const long rows_of_a_chunk,
                                                       const double* const y_ptr,
                                                       const double y_scalar,
                                                       const double inv_sigma,
                                                       const double tau_val,
                                                       stan::math::vari* const sigma_vi,
                                                       const double d_sigma,
                                                       stan::math::vari* const tau_vi,
                                                       const double d_tau)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            inv_sigma_(inv_sigma),
            tau_val_(tau_val),
            sigma_vi_(sigma_vi),
            d_sigma_(d_sigma),
            tau_vi_(tau_vi),
            d_tau_(d_tau) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (sigma_vi_ != nullptr) {
                  sigma_vi_->adj_ += seed * d_sigma_;
            }
            if (tau_vi_ != nullptr) {
                  tau_vi_->adj_ += seed * d_tau_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double inv_s = inv_sigma_;
            const double tau_v = tau_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_k = y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc;
                                                         const double y_m_mu = y_k - vals[k];
                                                         const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                                                         const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                         adjs[k] = seed * (2.0 * (diff_sign_smaller_0 + diff_sign * tau_v) * diff_sign * inv_s);
                                                   }
                                             });

      }

};

//// (cut SD19: streaming vari node for skew_double_exponential_lpdf(y_const, mu_scalar, sigma_held, tau_scalar) over a
////  pure-numbers held sigma DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_double_exponential_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      const double tau_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;
      stan::math::vari* const tau_vi_;
      const double d_tau_;

      node_of_streamed_skew_double_exponential_lpdf_sigma(const double value,
                                                          const long sigma_place,
                                                          const long R,
                                                          const long rows_of_a_chunk,
                                                          const double* const y_ptr,
                                                          const double y_scalar,
                                                          const double mu_val,
                                                          const double tau_val,
                                                          stan::math::vari* const mu_vi,
                                                          const double d_mu,
                                                          stan::math::vari* const tau_vi,
                                                          const double d_tau)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_val_(mu_val),
            tau_val_(tau_val),
            mu_vi_(mu_vi),
            d_mu_(d_mu),
            tau_vi_(tau_vi),
            d_tau_(d_tau) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (mu_vi_ != nullptr) {
                  mu_vi_->adj_ += seed * d_mu_;
            }
            if (tau_vi_ != nullptr) {
                  tau_vi_->adj_ += seed * d_tau_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double mu_v = mu_val_;
            const double tau_v = tau_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double inv_s = 1.0 / vals[k];
                                                         const double y_m_mu = (y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc) - mu_v;
                                                         const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                                                         const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                         const double expo = (diff_sign_smaller_0 + diff_sign * tau_v) * std::fabs(y_m_mu) * inv_s;
                                                         adjs[k] = seed * (-inv_s + 2.0 * expo * inv_s);
                                                   }
                                             });

      }

};

//// (cut SD21: streaming vari node for skew_double_exponential_lpdf(y_const, mu_scalar, sigma_scalar, tau_held) over a
////  pure-numbers held tau DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_double_exponential_lpdf_tau final : public stan::math::vari {

public:
      const long tau_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      const double inv_sigma_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_skew_double_exponential_lpdf_tau(const double value,
                                                        const long tau_place,
                                                        const long R,
                                                        const long rows_of_a_chunk,
                                                        const double* const y_ptr,
                                                        const double y_scalar,
                                                        const double mu_val,
                                                        const double inv_sigma,
                                                        stan::math::vari* const mu_vi,
                                                        const double d_mu,
                                                        stan::math::vari* const sigma_vi,
                                                        const double d_sigma)
          : stan::math::vari(value),
            tau_place_(tau_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_val_(mu_val),
            inv_sigma_(inv_sigma),
            mu_vi_(mu_vi),
            d_mu_(d_mu),
            sigma_vi_(sigma_vi),
            d_sigma_(d_sigma) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (mu_vi_ != nullptr) {
                  mu_vi_->adj_ += seed * d_mu_;
            }
            if (sigma_vi_ != nullptr) {
                  sigma_vi_->adj_ += seed * d_sigma_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double mu_v = mu_val_;
            const double inv_s = inv_sigma_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(tau_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double tau_k = vals[k];
                                                         const double y_m_mu = (y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc) - mu_v;
                                                         const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                                                         const double abs_over_s = std::fabs(y_m_mu) * inv_s;
                                                         adjs[k] = seed * (1.0 / tau_k - 1.0 / (1.0 - tau_k) + (-1.0 * diff_sign) * 2.0 * abs_over_s);
                                                   }
                                             });

      }

};

//// (cut SD29: TH2 streaming vari node for skew_double_exponential_lpdf(y_const, mu_held, sigma_held, tau_scalar) over
////  two pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_double_exponential_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double tau_val_;
      stan::math::vari* const tau_vi_;
      const double d_tau_;

      node_of_streamed_skew_double_exponential_lpdf_mu_sigma(const double value,
                                                             const long mu_place,
                                                             const long sigma_place,
                                                             const long R,
                                                             const long rows_of_a_chunk,
                                                             const double* const y_ptr,
                                                             const double y_scalar,
                                                             const double tau_val,
                                                             stan::math::vari* const tau_vi,
                                                             const double d_tau)
          : stan::math::vari(value),
            mu_place_(mu_place),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            tau_val_(tau_val),
            tau_vi_(tau_vi),
            d_tau_(d_tau) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (tau_vi_ != nullptr) {
                  tau_vi_->adj_ += seed * d_tau_;
            }
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const double tau_v = tau_val_;
            const auto on_chunk = [seed, y_ptr, y_sc, tau_v](const long b,
                                                             const long m,
                                                             const double* const mu_vals,
                                                             double* const mu_adjs,
                                                             const double* const sigma_vals,
                                                             double* const sigma_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double inv_s = 1.0 / sigma_vals[k];
                        const double y_m_mu = y_k - mu_vals[k];
                        const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                        const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                        const double coeff = diff_sign_smaller_0 + diff_sign * tau_v;
                        const double expo = coeff * std::fabs(y_m_mu) * inv_s;
                        mu_adjs[k] = seed * (2.0 * coeff * diff_sign * inv_s);
                        sigma_adjs[k] = seed * (-inv_s + 2.0 * expo * inv_s);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD31: TH2 streaming vari node for skew_double_exponential_lpdf(y_const, mu_held, sigma_scalar, tau_held) over
////  two pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_double_exponential_lpdf_mu_tau final : public stan::math::vari {

public:
      const long mu_place_;
      const long tau_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double inv_sigma_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_skew_double_exponential_lpdf_mu_tau(const double value,
                                                           const long mu_place,
                                                           const long tau_place,
                                                           const long R,
                                                           const long rows_of_a_chunk,
                                                           const double* const y_ptr,
                                                           const double y_scalar,
                                                           const double inv_sigma,
                                                           stan::math::vari* const sigma_vi,
                                                           const double d_sigma)
          : stan::math::vari(value),
            mu_place_(mu_place),
            tau_place_(tau_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            inv_sigma_(inv_sigma),
            sigma_vi_(sigma_vi),
            d_sigma_(d_sigma) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (sigma_vi_ != nullptr) {
                  sigma_vi_->adj_ += seed * d_sigma_;
            }
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const double inv_s = inv_sigma_;
            const auto on_chunk = [seed, y_ptr, y_sc, inv_s](const long b,
                                                             const long m,
                                                             const double* const mu_vals,
                                                             double* const mu_adjs,
                                                             const double* const tau_vals,
                                                             double* const tau_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double y_m_mu = y_k - mu_vals[k];
                        const double tau_k = tau_vals[k];
                        const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                        const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                        const double coeff = diff_sign_smaller_0 + diff_sign * tau_k;
                        mu_adjs[k] = seed * (2.0 * coeff * diff_sign * inv_s);
                        tau_adjs[k] = seed * ((1.0 / tau_k - 1.0 / (1.0 - tau_k)) - 2.0 * diff_sign * std::fabs(y_m_mu) * inv_s);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, tau_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD32: TH2 streaming vari node for skew_double_exponential_lpdf(y_const, mu_scalar, sigma_held, tau_held) over
////  two pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_double_exponential_lpdf_sigma_tau final : public stan::math::vari {

public:
      const long sigma_place_;
      const long tau_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_skew_double_exponential_lpdf_sigma_tau(const double value,
                                                              const long sigma_place,
                                                              const long tau_place,
                                                              const long R,
                                                              const long rows_of_a_chunk,
                                                              const double* const y_ptr,
                                                              const double y_scalar,
                                                              const double mu_val,
                                                              stan::math::vari* const mu_vi,
                                                              const double d_mu)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            tau_place_(tau_place),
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
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const double mu_v = mu_val_;
            const auto on_chunk = [seed, y_ptr, y_sc, mu_v](const long b,
                                                            const long m,
                                                            const double* const sigma_vals,
                                                            double* const sigma_adjs,
                                                            const double* const tau_vals,
                                                            double* const tau_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double inv_s = 1.0 / sigma_vals[k];
                        const double y_m_mu = y_k - mu_v;
                        const double tau_k = tau_vals[k];
                        const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                        const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                        const double coeff = diff_sign_smaller_0 + diff_sign * tau_k;
                        const double abs_diff = std::fabs(y_m_mu);
                        const double expo = coeff * abs_diff * inv_s;
                        sigma_adjs[k] = seed * (-inv_s + 2.0 * expo * inv_s);
                        tau_adjs[k] = seed * ((1.0 / tau_k - 1.0 / (1.0 - tau_k)) - 2.0 * diff_sign * abs_diff * inv_s);
                  }
            };
            stream_pure_numbers_two_held_reverse(sigma_place_, tau_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_skewness>
stan::return_type_t<T_y, T_loc, T_scale, T_skewness> skew_double_exponential_lpdf_by_chunks(const T_y& y,
                                                                                            const T_loc& mu,
                                                                                            const T_scale& sigma,
                                                                                            const T_skewness& tau) {

      using stan::math::include_summand;
      static constexpr const char* function = "skew_double_exponential_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Shape parameter", sigma, "Skewness parameter", tau);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, tau));
      //// (cut SD10: Task 20b O(chunk_size) streaming path for skew_double_exponential_lpdf(y_const, mu_held, sigma_scalar, tau_scalar))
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
                    && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                    && stan::is_stan_scalar<std::decay_t<T_skewness>>::value) {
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
                  constexpr bool sd10_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  constexpr bool sd10_tau_has_vars = !stan::is_constant_all<T_skewness>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  const double tau_val = static_cast<double>(stan::math::value_of(tau));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd10_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const tau_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd10_tau_has_vars) {
                              return tau.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd10_sigma_has_vars || sd10_tau_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              if constexpr (sd10_sigma_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                              }
                              if constexpr (sd10_tau_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), tau_vi);
                              }
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const bool tau_ok = tau_val >= 0.0 && tau_val <= 1.0;
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  const double log_tau_terms = tau_ok ? (std::log(tau_val) + stan::math::log1m(tau_val)) : 0.0;
                  const double tau_scalar_deriv = (sd10_tau_has_vars && tau_ok) ? (1.0 / tau_val - 1.0 / (1.0 - tau_val)) : 0.0;
                  constexpr bool sd10_const_summand = include_summand<propto>::value;
                  constexpr bool sd10_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd10_tau_summand = include_summand<propto, T_skewness>::value;
                  double sum_expo = 0.0;
                  double sum_signed_abs = 0.0;
                  bool every_row_checks = sigma_ok && tau_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = sigma_ok && tau_ok;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                                   if (!std::isfinite(vals[k])) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_mu) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_expo = 0.0;
                                                             double chunk_signed_abs = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   const double y_m_mu = y_k - vals[k];
                                                                   const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                                                                   const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                                   const double abs_over_s = std::fabs(y_m_mu) * inv_sigma;
                                                                   chunk_expo += (diff_sign_smaller_0 + diff_sign * tau_val) * abs_over_s;
                                                                   if constexpr (sd10_tau_has_vars) {
                                                                         chunk_signed_abs += (-1.0 * diff_sign) * 2.0 * abs_over_s;
                                                                   }
                                                             }
                                                             sum_expo += chunk_expo;
                                                             if constexpr (sd10_tau_has_vars) {
                                                                   sum_signed_abs += chunk_signed_abs;
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                              if (!tau_ok) {
                                    stan::math::check_bounded(function, "Skewness parameter", tau_val, 0.0, 1.0);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = -2.0 * sum_expo;
                        if constexpr (sd10_const_summand) {
                              logp += N_rows * stan::math::LOG_TWO;
                        }
                        if constexpr (sd10_sigma_summand) {
                              logp -= log_sigma * N_rows;
                        }
                        if constexpr (sd10_tau_summand) {
                              logp += log_tau_terms * N_rows;
                        }
                        double d_sigma = 0.0;
                        if constexpr (sd10_sigma_has_vars) {
                              d_sigma = (-inv_sigma) * N_rows + 2.0 * sum_expo * inv_sigma;
                        }
                        double d_tau = 0.0;
                        if constexpr (sd10_tau_has_vars) {
                              d_tau = tau_scalar_deriv * N_rows + sum_signed_abs;
                        }
                        return stan::math::var(new node_of_streamed_skew_double_exponential_lpdf_mu(logp,
                                                                                                    held_place,
                                                                                                    R,
                                                                                                    stream_chunk,
                                                                                                    y_ptr,
                                                                                                    y_sc,
                                                                                                    inv_sigma,
                                                                                                    tau_val,
                                                                                                    sigma_vi,
                                                                                                    d_sigma,
                                                                                                    tau_vi,
                                                                                                    d_tau));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_skewness>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd10_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            const double tau_val = static_cast<double>(stan::math::value_of(tau));
            long held_place = -1;
            if (R > 0 && y_persists && tau_val > 0.0 && tau_val < 1.0 && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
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
                  constexpr bool sd19_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd19_tau_has_vars = !stan::is_constant_all<T_skewness>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd19_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const tau_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd19_tau_has_vars) {
                              return tau.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd19_mu_has_vars || sd19_tau_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd19_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                              if constexpr (sd19_tau_has_vars) note_outer_ptr_if_chunk_open(st, tau_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  const double log_tau_terms = std::log(tau_val) + stan::math::log1m(tau_val);
                  const double tau_scalar_deriv = sd19_tau_has_vars ? (1.0 / tau_val - 1.0 / (1.0 - tau_val)) : 0.0;
                  constexpr bool sd19_const_summand = include_summand<propto>::value;
                  constexpr bool sd19_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd19_tau_summand = include_summand<propto, T_skewness>::value;
                  double sum_expo = 0.0;
                  double sum_log_sigma = 0.0;
                  double d_mu = 0.0;
                  double sum_signed_abs = 0.0;
                  bool every_row_checks = mu_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double sigma_k = vals[k];
                                                                   if (!(sigma_k > 0.0 && std::isfinite(sigma_k))) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_sigma) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = sigma_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (std::isnan(y_k)) {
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
                                                                   const double sigma_k = vals[k];
                                                                   const double inv_s = 1.0 / sigma_k;
                                                                   const double y_m_mu = (sd10_y_is_scalar ? y_sc : y_ptr[b + k]) - mu_val;
                                                                   const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                                                                   const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                                   const double abs_over_s = std::fabs(y_m_mu) * inv_s;
                                                                   sum_expo += (diff_sign_smaller_0 + diff_sign * tau_val) * abs_over_s;
                                                                   if constexpr (sd19_sigma_summand) {
                                                                         sum_log_sigma += std::log(sigma_k);
                                                                   }
                                                                   if constexpr (sd19_mu_has_vars) {
                                                                         d_mu += 2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign * inv_s;
                                                                   }
                                                                   if constexpr (sd19_tau_has_vars) {
                                                                         sum_signed_abs += (-1.0 * diff_sign) * 2.0 * abs_over_s;
                                                                   }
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
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_skewness>::value) {
                              return 0.0;
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = -2.0 * sum_expo;
                        if constexpr (sd19_const_summand) {
                              logp += N_rows * stan::math::LOG_TWO;
                        }
                        if constexpr (sd19_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        if constexpr (sd19_tau_summand) {
                              logp += log_tau_terms * N_rows;
                        }
                        double d_tau = 0.0;
                        if constexpr (sd19_tau_has_vars) {
                              d_tau = tau_scalar_deriv * N_rows + sum_signed_abs;
                        }
                        return stan::math::var(new node_of_streamed_skew_double_exponential_lpdf_sigma(logp, held_place, R, stream_chunk, y_ptr, y_sc, mu_val, tau_val, mu_vi, d_mu, tau_vi, d_tau));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_skewness>::value && !stan::is_stan_scalar<std::decay_t<T_skewness>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(tau, R, held_place)) {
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
                  constexpr bool sd21_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd21_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd21_mu_has_vars || sd21_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd21_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                              if constexpr (sd21_sigma_has_vars) note_outer_ptr_if_chunk_open(st, sigma_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  constexpr bool sd21_const_summand = include_summand<propto>::value;
                  constexpr bool sd21_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd21_tau_summand = include_summand<propto, T_skewness>::value;
                  double sum_expo = 0.0;
                  double sum_log_tau = 0.0;
                  double d_mu = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = mu_ok && sigma_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_tau = false;
                  double first_bad_tau = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = mu_ok && sigma_ok;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                                   const double tau_k = vals[k];
                                                                   if (!(tau_k >= 0.0 && tau_k <= 1.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_tau) {
                                                                               has_bad_tau = true;
                                                                               first_bad_tau = tau_k;
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_expo = 0.0;
                                                             double chunk_log_tau = 0.0;
                                                             double chunk_d_mu = 0.0;
                                                             double chunk_d_sigma = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double tau_k = vals[k];
                                                                   const double y_m_mu = (y_ptr != nullptr ? y_ptr[b + k] : y_sc) - mu_val;
                                                                   const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                                                                   const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                                                                   const double abs_over_s = std::fabs(y_m_mu) * inv_sigma;
                                                                   const double expo = (diff_sign_smaller_0 + diff_sign * tau_k) * abs_over_s;
                                                                   chunk_expo += expo;
                                                                   if constexpr (sd21_tau_summand) {
                                                                         chunk_log_tau += std::log(tau_k) + stan::math::log1m(tau_k);
                                                                   }
                                                                   if constexpr (sd21_mu_has_vars) {
                                                                         chunk_d_mu += 2.0 * (diff_sign_smaller_0 + diff_sign * tau_k) * diff_sign * inv_sigma;
                                                                   }
                                                                   if constexpr (sd21_sigma_has_vars) {
                                                                         chunk_d_sigma += -inv_sigma + 2.0 * expo * inv_sigma;
                                                                   }
                                                             }
                                                             sum_expo += chunk_expo;
                                                             if constexpr (sd21_tau_summand) sum_log_tau += chunk_log_tau;
                                                             if constexpr (sd21_mu_has_vars) d_mu += chunk_d_mu;
                                                             if constexpr (sd21_sigma_has_vars) d_sigma += chunk_d_sigma;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                              if (has_bad_tau) {
                                    stan::math::check_bounded(function, "Skewness parameter", first_bad_tau, 0.0, 1.0);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_skewness>::value) {
                              return 0.0;
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = -2.0 * sum_expo;
                        if constexpr (sd21_const_summand) {
                              logp += N_rows * stan::math::LOG_TWO;
                        }
                        if constexpr (sd21_sigma_summand) {
                              logp -= log_sigma * N_rows;
                        }
                        if constexpr (sd21_tau_summand) {
                              logp += sum_log_tau;
                        }
                        return stan::math::var(new node_of_streamed_skew_double_exponential_lpdf_tau(logp,
                                                                                                     held_place,
                                                                                                     R,
                                                                                                     stream_chunk,
                                                                                                     y_ptr,
                                                                                                     y_sc,
                                                                                                     mu_val,
                                                                                                     inv_sigma,
                                                                                                     mu_vi,
                                                                                                     d_mu,
                                                                                                     sigma_vi,
                                                                                                     d_sigma));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_skewness>>::value) {
            //// (cut SD29: TH2 O(chunk_size) zero-scratch streaming path for skew_double_exponential_lpdf(y_const, mu_held, sigma_held, tau_scalar))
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
            long sigma_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place)
                && mu_place != sigma_place) {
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
                  constexpr bool sd29_tau_has_vars = !stan::is_constant_all<T_skewness>::value;
                  const double tau_val = static_cast<double>(stan::math::value_of(tau));
                  stan::math::vari* const tau_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd29_tau_has_vars) {
                              return tau.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd29_tau_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), tau_vi);
                        }
                  }
                  const bool tau_ok = tau_val >= 0.0 && tau_val <= 1.0;
                  const bool tau_boundary = (tau_val == 0.0 || tau_val == 1.0);
                  constexpr bool sd29_const_summand = include_summand<propto>::value;
                  constexpr bool sd29_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd29_tau_summand = include_summand<propto, T_skewness>::value;
                  double sum_expo = 0.0;
                  double sum_log_sigma = 0.0;
                  double sum_sgn_abs = 0.0;
                  bool every_row_checks = tau_ok;
                  bool has_edge = tau_boundary;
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
                        bool chunk_ok = tau_ok && !tau_boundary;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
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
                                    has_edge = true;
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
                              if (has_bad_y || has_bad_mu || has_bad_sigma || !tau_ok) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double inv_s = 1.0 / sigma_vals[k];
                              const double y_m_mu = y_k - mu_vals[k];
                              const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                              const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                              const double abs_over_s = std::fabs(y_m_mu) * inv_s;
                              sum_expo += (diff_sign_smaller_0 + diff_sign * tau_val) * abs_over_s;
                              if constexpr (sd29_sigma_summand) sum_log_sigma += std::log(sigma_vals[k]);
                              if constexpr (sd29_tau_has_vars) sum_sgn_abs += diff_sign * abs_over_s;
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
                              if (!tau_ok) {
                                    stan::math::check_bounded(function, "Skewness parameter", tau_val, 0.0, 1.0);
                              }
                        }
                        if (!has_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_skewness>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = -2.0 * sum_expo;
                              if constexpr (sd29_const_summand) {
                                    logp += stan::math::LOG_TWO * N_rows;
                              }
                              if constexpr (sd29_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              if constexpr (sd29_tau_summand) {
                                    logp += (std::log(tau_val) + stan::math::log1m(tau_val)) * N_rows;
                              }
                              double d_tau = 0.0;
                              if constexpr (sd29_tau_has_vars) {
                                    d_tau = (1.0 / tau_val - 1.0 / (1.0 - tau_val)) * N_rows - 2.0 * sum_sgn_abs;
                              }
                              return stan::math::var(new node_of_streamed_skew_double_exponential_lpdf_mu_sigma(logp,
                                                                                                                mu_place,
                                                                                                                sigma_place,
                                                                                                                R,
                                                                                                                stream_chunk,
                                                                                                                y_ptr,
                                                                                                                y_sc,
                                                                                                                tau_val,
                                                                                                                tau_vi,
                                                                                                                d_tau));
                        }
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_skewness>::value && !stan::is_stan_scalar<std::decay_t<T_skewness>>::value) {
            //// (cut SD31: TH2 O(chunk_size) zero-scratch streaming path for skew_double_exponential_lpdf(y_const, mu_held, sigma_scalar, tau_held))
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
            long tau_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(tau, R, tau_place)
                && mu_place != tau_place) {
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
                  constexpr bool sd31_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd31_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd31_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  constexpr bool sd31_const_summand = include_summand<propto>::value;
                  constexpr bool sd31_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd31_tau_summand = include_summand<propto, T_skewness>::value;
                  double sum_expo = 0.0;
                  double sum_log_tau = 0.0;
                  bool every_row_checks = sigma_ok;
                  bool has_edge = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_tau = false;
                  double first_bad_tau = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const tau_vals) {
                        bool chunk_ok = sigma_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double tau_k = tau_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_edge = true;
                              }
                              if (!std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu) {
                                          has_bad_mu = true;
                                          first_bad_mu = mu_k;
                                    }
                              }
                              if (!(tau_k >= 0.0 && tau_k <= 1.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_tau) {
                                          has_bad_tau = true;
                                          first_bad_tau = tau_k;
                                    }
                              } else if (tau_k == 0.0 || tau_k == 1.0) {
                                    chunk_ok = false;
                                    has_edge = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_mu || !sigma_ok || has_bad_tau) every_row_checks = false;
                              return;
                        }
                        double chunk_expo = 0.0;
                        double chunk_log_tau = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double y_m_mu = y_k - mu_vals[k];
                              const double tau_k = tau_vals[k];
                              const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                              const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                              const double coeff = diff_sign_smaller_0 + diff_sign * tau_k;
                              chunk_expo += coeff * std::fabs(y_m_mu) * inv_sigma;
                              if constexpr (sd31_tau_summand) {
                                    chunk_log_tau += std::log(tau_k) + stan::math::log1m(tau_k);
                              }
                        }
                        sum_expo += chunk_expo;
                        if constexpr (sd31_tau_summand) sum_log_tau += chunk_log_tau;
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, tau_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                              if (has_bad_tau) {
                                    stan::math::check_bounded(function, "Skewness parameter", first_bad_tau, 0.0, 1.0);
                              }
                        }
                        if (!has_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_skewness>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = -2.0 * sum_expo;
                              if constexpr (sd31_const_summand) {
                                    logp += stan::math::LOG_TWO * N_rows;
                              }
                              if constexpr (sd31_sigma_summand) {
                                    logp -= log_sigma * N_rows;
                              }
                              if constexpr (sd31_tau_summand) {
                                    logp += sum_log_tau;
                              }
                              const double d_sigma = sd31_sigma_has_vars ? ((-inv_sigma) * N_rows + 2.0 * sum_expo * inv_sigma) : 0.0;
                              return stan::math::var(new node_of_streamed_skew_double_exponential_lpdf_mu_tau(logp,
                                                                                                              mu_place,
                                                                                                              tau_place,
                                                                                                              R,
                                                                                                              stream_chunk,
                                                                                                              y_ptr,
                                                                                                              y_sc,
                                                                                                              inv_sigma,
                                                                                                              sigma_vi,
                                                                                                              d_sigma));
                        }
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_skewness>::value && !stan::is_stan_scalar<std::decay_t<T_skewness>>::value) {
            //// (cut SD32: TH2 O(chunk_size) zero-scratch streaming path for skew_double_exponential_lpdf(y_const, mu_scalar, sigma_held, tau_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd10_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long sigma_place = -1;
            long tau_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place)
                && can_stream_pure_numbers_held_operand(tau, R, tau_place)
                && sigma_place != tau_place) {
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
                  constexpr bool sd32_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd32_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd32_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  constexpr bool sd32_const_summand = include_summand<propto>::value;
                  constexpr bool sd32_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd32_tau_summand = include_summand<propto, T_skewness>::value;
                  double sum_expo = 0.0;
                  double sum_log_sigma = 0.0;
                  double sum_log_tau = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = mu_ok;
                  bool has_edge = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  bool has_bad_tau = false;
                  double first_bad_tau = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const sigma_vals,
                                            const double* const tau_vals) {
                        bool chunk_ok = mu_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double s_k = sigma_vals[k];
                              const double tau_k = tau_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_edge = true;
                              }
                              if (!(s_k > 0.0 && std::isfinite(s_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_sigma) {
                                          has_bad_sigma = true;
                                          first_bad_sigma = s_k;
                                    }
                              }
                              if (!(tau_k >= 0.0 && tau_k <= 1.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_tau) {
                                          has_bad_tau = true;
                                          first_bad_tau = tau_k;
                                    }
                              } else if (tau_k == 0.0 || tau_k == 1.0) {
                                    chunk_ok = false;
                                    has_edge = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || !mu_ok || has_bad_sigma || has_bad_tau) every_row_checks = false;
                              return;
                        }
                        double chunk_expo = 0.0;
                        double chunk_log_s = 0.0;
                        double chunk_log_tau = 0.0;
                        double chunk_d_mu = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double s_k = sigma_vals[k];
                              const double inv_s = 1.0 / s_k;
                              const double y_m_mu = y_k - mu_val;
                              const double tau_k = tau_vals[k];
                              const double diff_sign = static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0));
                              const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                              const double coeff = diff_sign_smaller_0 + diff_sign * tau_k;
                              chunk_expo += coeff * std::fabs(y_m_mu) * inv_s;
                              if constexpr (sd32_sigma_summand) {
                                    chunk_log_s += std::log(s_k);
                              }
                              if constexpr (sd32_tau_summand) {
                                    chunk_log_tau += std::log(tau_k) + stan::math::log1m(tau_k);
                              }
                              if constexpr (sd32_mu_has_vars) {
                                    chunk_d_mu += 2.0 * coeff * diff_sign * inv_s;
                              }
                        }
                        sum_expo += chunk_expo;
                        if constexpr (sd32_sigma_summand) sum_log_sigma += chunk_log_s;
                        if constexpr (sd32_tau_summand) sum_log_tau += chunk_log_tau;
                        if constexpr (sd32_mu_has_vars) d_mu += chunk_d_mu;
                  };
                  if (stream_pure_numbers_two_held_forward(sigma_place, tau_place, R, stream_chunk, on_chunk)) {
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
                              if (has_bad_tau) {
                                    stan::math::check_bounded(function, "Skewness parameter", first_bad_tau, 0.0, 1.0);
                              }
                        }
                        if (!has_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_skewness>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = -2.0 * sum_expo;
                              if constexpr (sd32_const_summand) {
                                    logp += stan::math::LOG_TWO * N_rows;
                              }
                              if constexpr (sd32_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              if constexpr (sd32_tau_summand) {
                                    logp += sum_log_tau;
                              }
                              return stan::math::var(new node_of_streamed_skew_double_exponential_lpdf_sigma_tau(logp,
                                                                                                                 sigma_place,
                                                                                                                 tau_place,
                                                                                                                 R,
                                                                                                                 stream_chunk,
                                                                                                                 y_ptr,
                                                                                                                 y_sc,
                                                                                                                 mu_val,
                                                                                                                 mu_vi,
                                                                                                                 d_mu));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_skewness>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>()
                                      + bytes_of_a_row_of<T_skewness>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_skewness>>::value && !stan::is_constant_all<T_skewness>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>() + number_column_copied_under_kind_3<T_skewness>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, sigma, tau)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials), operand_of(tau, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& tau_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool tau_has_vars = !stan::is_constant_all<T_skewness>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      const bool tau_takes_it_here = tau_has_vars && !(tau_o.is_a_column && tau_o.kind_of_the_partial == 3);
      constexpr bool constant_summand = include_summand<propto>::value;
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool tau_summand = include_summand<propto, T_skewness>::value;
      //// (the logs of a scalar operand, taken once: Stan takes them once and broadcasts them to every row)
      const double log_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : std::log(sigma_o.number);
      const double log_tau_terms_of_a_scalar
          = tau_o.is_a_column ? 0.0 : std::log(tau_o.number) + std::log1p(-tau_o.number);
      double sum_of_expo = 0.0;
      double sum_of_log_sigma = 0.0;
      double sum_of_log_tau_terms = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars)
                                       + static_cast<int>(tau_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : (sigma_has_vars ? sigma_o : tau_o));
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of skew_double_exponential_lpdf on each chunk, term for term: inv_sigma = inv(sigma),
      ////  y_m_mu = y - mu, diff_sign = sign(y_m_mu), diff_sign_smaller_0 = step(-diff_sign), abs_diff_y_mu_over_sigma =
      ////  fabs(y_m_mu) inv_sigma, expo, the sums of expo, log(sigma) and log(tau) + log1m(tau) (a scalar's log once,
      ////  times N after the chunks, as Stan's sum(...) N / size), deriv and the partials; its to_ref intermediates held
      ////  in the one workspace of the chunks, taken once and reused for every chunk. Stan's sign, step and log1m are its
      ////  scalar functions on each element (Eigen's sign is the same (0 < x) - (x < 0)); Stan's fabs of an array is
      ////  Eigen's abs. A chunk that fails Stan's checks takes no maths, as Stan's checks throw first)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_y_m_mu, w_diff_sign, w_diff_sign_smaller_0, w_abs_diff_y_mu_over_sigma, w_expo,
          w_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(tau_o, tau, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            const auto tau_val = values_of_the_chunk(tau_o, tau, s, n);
            //// (Stan's checks: y not NaN; mu finite; sigma positive finite; tau in [0, 1])
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity))
                               && every_one_of((tau_val >= 0.0) && (tau_val <= 1.0));
            if (!every_row_checks) continue;
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_m_mu = w_y_m_mu.hold(y_val - mu_val, n);
            const auto diff_sign = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(y_m_mu)>>::value) {
                        return w_diff_sign.hold(static_cast<double>((0.0 < y_m_mu) - (y_m_mu < 0.0)), n);
                  } else {
                        return w_diff_sign.hold(y_m_mu.sign(), n);
                  }
            }();
            const auto diff_sign_smaller_0 = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(diff_sign)>>::value) {
                        return w_diff_sign_smaller_0.hold((-diff_sign) < 0.0 ? 0.0 : 1.0, n);
                  } else {
                        return w_diff_sign_smaller_0.hold(1.0 - ((-diff_sign) < 0.0).template cast<double>(), n);
                  }
            }();
            const auto abs_diff_y_mu_over_sigma = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(y_m_mu)>>::value) {
                        return w_abs_diff_y_mu_over_sigma.hold(std::fabs(static_cast<double>(y_m_mu)) * inv_sigma, n);
                  } else {
                        return w_abs_diff_y_mu_over_sigma.hold(y_m_mu.abs() * inv_sigma, n);
                  }
            }();
            const auto expo
                = w_expo.hold((diff_sign_smaller_0 + diff_sign * tau_val) * abs_diff_y_mu_over_sigma, n);
            sum_of_expo += sum_of_the_chunk(expo, n);
            if constexpr (sigma_summand) {
                  if (sigma_o.is_a_column) sum_of_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if constexpr (tau_summand) {
                  if (tau_o.is_a_column) {
                        //// (cut SQ1: stock's sum(log(tau) + log1m(tau)) has no packets, one sequential redux through
                        ////  every chunk; before, sum_of_the_chunk, kept)
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(tau_val)>>::value) {
                              add_the_sum_of_the_chunk(sum_of_log_tau_terms, log_of(tau_val) + stan::math::log1m(static_cast<double>(tau_val)), n);
                        } else {
                              add_the_sum_of_the_chunk(sum_of_log_tau_terms, log_of(tau_val) + tau_val.unaryExpr([](const double x) { return stan::math::log1m(x); }), n);
                        }
                  }
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here) {
                  const auto deriv
                      = w_deriv.hold(2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign * inv_sigma, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -deriv);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, deriv);
                  }
            }
            if (sigma_takes_it_here) {
                  take_the_partials_of_the_chunk(sigma_o, s, n, -inv_sigma + 2.0 * expo * inv_sigma);
            }
            if (tau_takes_it_here) {
                  take_the_partials_of_the_chunk(tau_o, s, n,
                                                 1.0 / tau_val - 1.0 / (1.0 - tau_val)
                                                     + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -deriv for y,
            ////  deriv for mu, -inv_sigma + 2 expo inv_sigma for sigma, and tau's line above)
            if (column_added_in_the_forward == &y_o || column_added_in_the_forward == &mu_o) {
                  const auto deriv = w_deriv.hold(2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign * inv_sigma, n);
                  if (column_added_in_the_forward == &y_o) {
                        y_o.add_the_partials_of_the_rows(s, n, -deriv);
                  } else {
                        mu_o.add_the_partials_of_the_rows(s, n, deriv);
                  }
            } else if (column_added_in_the_forward == &sigma_o) {
                  sigma_o.add_the_partials_of_the_rows(s, n, -inv_sigma + 2.0 * expo * inv_sigma);
            } else if (column_added_in_the_forward == &tau_o) {
                  tau_o.add_the_partials_of_the_rows(s, n, 1.0 / tau_val - 1.0 / (1.0 - tau_val)
                                                               + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma);
            }
      }
      //// (a scalar sigma's or tau's logs, taken once before the chunks, times N, as Stan's sum(...) N / size)
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_of_log_sigma = log_sigma_of_a_scalar * static_cast<double>(R);
      }
      if constexpr (tau_summand) {
            if (!tau_o.is_a_column) sum_of_log_tau_terms = log_tau_terms_of_a_scalar * static_cast<double>(R);
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(tau_o, tau, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double sigma_i = sigma_o.value(i);
                  const double tau_i = tau_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; sigma positive finite; tau in [0, 1])
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i)
                      && std::isfinite(sigma_i) && sigma_i > 0 && tau_i >= 0 && tau_i <= 1;
                  const double inv_sigma = 1.0 / sigma_i;
                  const double y_m_mu = y_i - mu_i;
                  //// (Stan's sign and step: sign 0, -1 or 1; step(x) 0 below 0, else 1)
                  const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                  const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                  const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
                  const double expo = (diff_sign_smaller_0 + diff_sign * tau_i) * abs_diff_y_mu_over_sigma;
                  sum_of_expo += expo;
                  if constexpr (sigma_summand) {
                        sum_of_log_sigma += sigma_o.is_a_column ? std::log(sigma_i) : log_sigma_of_a_scalar;
                  }
                  if constexpr (tau_summand) {
                        sum_of_log_tau_terms
                            += tau_o.is_a_column ? std::log(tau_i) + std::log1p(-tau_i) : log_tau_terms_of_a_scalar;
                  }
                  //// (Stan's partials)
                  if constexpr (y_has_vars || mu_has_vars) {
                        const double deriv
                            = 2.0 * (diff_sign_smaller_0 + diff_sign * tau_i) * diff_sign * inv_sigma;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -deriv);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, deriv);
                        }
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(i, -inv_sigma + 2.0 * expo * inv_sigma);
                  }
                  if constexpr (tau_has_vars) {
                        tau_o.take_the_partial(i, 1.0 / tau_i - 1.0 / (1.0 - tau_i)
                                                      + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_bounded(function, "Skewness parameter", stan::math::value_of(tau), 0.0, 1.0);
      }
      //// (Stan's own log density, its terms in its order)
      double logp = -2.0 * sum_of_expo;
      if constexpr (constant_summand) {
            logp += static_cast<double>(R) * stan::math::LOG_TWO;
      }
      //// (cut SN1sde, cdb946f3's 20:0x: stock's sum(term) * N / size, left to right (:99-104); a column arm's carried
      ////  sum takes its * N / size here, a one-number arm is already stock's one term * N / 1)
      if constexpr (sigma_summand) {
            // logp -= sum_of_log_sigma;
            logp -= sigma_o.is_a_column
                        ? sum_of_log_sigma * static_cast<double>(R) / static_cast<double>(stan::math::size(sigma))
                        : sum_of_log_sigma;
      }
      if constexpr (tau_summand) {
            // logp += sum_of_log_tau_terms;
            logp += tau_o.is_a_column
                        ? sum_of_log_tau_terms * static_cast<double>(R) / static_cast<double>(stan::math::size(tau))
                        : sum_of_log_tau_terms;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of skew_double_exponential_lpdf, as the chunk loop above takes them
            ////  (prim/prob/skew_double_exponential_lpdf.hpp :86-125): inv_sigma, y_m_mu = y - mu, diff_sign = sign(y_m_mu),
            ////  diff_sign_smaller_0 = step(-diff_sign), abs_diff_y_mu_over_sigma = |y_m_mu| inv_sigma, expo =
            ////  (diff_sign_smaller_0 + diff_sign tau) abs_diff_y_mu_over_sigma, deriv = 2 (diff_sign_smaller_0 + diff_sign
            ////  tau) diff_sign inv_sigma: -deriv for y, deriv for mu, -inv_sigma + 2 expo inv_sigma for sigma, 1 / tau - 1
            ////  / (1 - tau) - diff_sign 2 abs_diff_y_mu_over_sigma for tau; the operands' values from their own records,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const operand_run_by_chunks& tau_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  double* const tau_room = rooms[3];
                  for (long n = s; n < s + m; n++) {
                        const double tau_val = tau_r.value(n);
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double y_m_mu = y_r.value(n) - mu_r.value(n);
                        const double diff_sign = (y_m_mu == 0) ? 0.0 : (y_m_mu < 0 ? -1.0 : 1.0);
                        const double diff_sign_smaller_0 = (-diff_sign < 0.0) ? 0.0 : 1.0;
                        const double abs_diff_y_mu_over_sigma = std::fabs(y_m_mu) * inv_sigma;
                        const double expo = (diff_sign_smaller_0 + diff_sign * tau_val) * abs_diff_y_mu_over_sigma;
                        const double deriv = 2.0 * (diff_sign_smaller_0 + diff_sign * tau_val) * diff_sign * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -deriv;
                        if (mu_room != nullptr) mu_room[n - s] = deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = -inv_sigma + 2.0 * expo * inv_sigma;
                        if (tau_room != nullptr) {
                              tau_room[n - s] = 1.0 / tau_val - 1.0 / (1.0 - tau_val) + (-1.0 * diff_sign) * 2.0 * abs_diff_y_mu_over_sigma;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
