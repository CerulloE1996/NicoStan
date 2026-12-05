#pragma once
//// neg_binomial_2_log_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_log_lpmf.hpp, term for term and in its order
//// (log_phi, exp(eta), 1 / (phi / exp(eta) + 1), log1p_exp(eta - log_phi), n + phi; binomial_coefficient_log(n + phi
//// - 1, n), n eta, -phi log1p_exp(eta - log_phi) - n (log_phi + log1p_exp(eta - log_phi)); the partials of eta and
//// phi), written into the store of the evaluation made once instead of the VectorBuilders Stan makes. The counts n
//// are read in place as data. The forward runs the value and each row's partials chunk by chunk (the calculator's
//// chunk length); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD3: streaming vari node for neg_binomial_2_log_lpmf(n, eta_held, phi_scalar) over a pure-numbers held eta DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero O(R) stores)
class node_of_streamed_neg_binomial_2_log_lpmf final : public stan::math::vari {

public:
      const long eta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double phi_val_;
      stan::math::vari* const phi_vi_;
      const double d_phi_;

      node_of_streamed_neg_binomial_2_log_lpmf(const double value,
                                               const long eta_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const int* const n_ptr,
                                               const int n_scalar,
                                               const double phi_val,
                                               stan::math::vari* const phi_vi,
                                               const double d_phi)
          : stan::math::vari(value),
            eta_place_(eta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            phi_val_(phi_val),
            phi_vi_(phi_vi),
            d_phi_(d_phi) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (phi_vi_ != nullptr) {
                  phi_vi_->adj_ += seed * d_phi_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double phi_v = phi_val_;
            stream_pure_numbers_held_reverse(eta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> eta_v(vals, m);
                                                   const auto ratio = (1.0 + phi_v * (-eta_v).exp()).inverse();
                                                   if (n_ptr_ != nullptr) {
                                                         const auto n_v = Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr_ + b, m).template cast<double>();
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (n_v - (n_v + phi_v) * ratio);
                                                   } else {
                                                         const double n_d = static_cast<double>(n_scalar_);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (n_d - (n_d + phi_v) * ratio);
                                                   }
                                             });

      }

};

//// (cut SD15: streaming vari node for neg_binomial_2_log_lpmf(n_const, eta_scalar, phi_held) over a pure-numbers held
////  phi DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_2_log_lpmf_phi final : public stan::math::vari {

public:
      const long phi_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double eta_val_;
      stan::math::vari* const eta_vi_;
      const double d_eta_;

      node_of_streamed_neg_binomial_2_log_lpmf_phi(const double value,
                                                   const long phi_place,
                                                   const long R,
                                                   const long rows_of_a_chunk,
                                                   const int* const n_ptr,
                                                   const int n_scalar,
                                                   const double eta_val,
                                                   stan::math::vari* const eta_vi,
                                                   const double d_eta)
          : stan::math::vari(value),
            phi_place_(phi_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            eta_val_(eta_val),
            eta_vi_(eta_vi),
            d_eta_(d_eta) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (eta_vi_ != nullptr) {
                  eta_vi_->adj_ += seed * d_eta_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double eta_v = eta_val_;
            const double exp_eta = std::exp(eta_v);
            const int n_sc = n_scalar_;
            stream_pure_numbers_held_reverse(phi_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_i = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const double phi_k = vals[k];
                                                         const double log_phi = std::log(phi_k);
                                                         const double n_plus_phi = n_i + phi_k;
                                                         const double exp_eta_over = stan::math::inv(phi_k / exp_eta + 1.0);
                                                         const double log1p_exp_v = stan::math::log1p_exp(eta_v - log_phi);
                                                         adjs[k] = seed * (exp_eta_over - n_i / (exp_eta + phi_k) - log1p_exp_v - (stan::math::digamma(phi_k) - stan::math::digamma(n_plus_phi)));
                                                   }
                                             });

      }

};

//// (cut SD25: TH2 streaming vari node for neg_binomial_2_log_lpmf(n_const, eta_held, phi_held) over two pure-numbers
////  held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_2_log_lpmf_eta_phi final : public stan::math::vari {

public:
      const long eta_place_;
      const long phi_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_neg_binomial_2_log_lpmf_eta_phi(const double value,
                                                       const long eta_place,
                                                       const long phi_place,
                                                       const long R,
                                                       const long rows_of_a_chunk,
                                                       const int* const n_ptr,
                                                       const int n_scalar)
          : stan::math::vari(value),
            eta_place_(eta_place),
            phi_place_(phi_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const int* const n_ptr = n_ptr_;
            const int n_sc = n_scalar_;
            const auto on_chunk = [seed, n_ptr, n_sc](const long b,
                                                      const long m,
                                                      const double* const eta_vals,
                                                      double* const eta_adjs,
                                                      const double* const phi_vals,
                                                      double* const phi_adjs) {
                  for (long k = 0; k < m; k++) {
                        const int n_i = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                        const double eta_k = eta_vals[k];
                        const double phi_k = phi_vals[k];
                        const double log_phi = std::log(phi_k);
                        const double exp_eta = std::exp(eta_k);
                        const double n_plus_phi = n_i + phi_k;
                        const double exp_eta_over = stan::math::inv(phi_k / exp_eta + 1.0);
                        const double log1p_exp_v = stan::math::log1p_exp(eta_k - log_phi);
                        eta_adjs[k] = seed * (n_i - n_plus_phi * exp_eta_over);
                        phi_adjs[k] = seed * (exp_eta_over - n_i / (exp_eta + phi_k) - log1p_exp_v - (stan::math::digamma(phi_k) - stan::math::digamma(n_plus_phi)));
                  }
            };
            stream_pure_numbers_two_held_reverse(eta_place_, phi_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_n, typename T_log_location, typename T_precision>
stan::return_type_t<T_log_location, T_precision> neg_binomial_2_log_lpmf_by_chunks(const T_n& n,
                                                                                   const T_log_location& eta,
                                                                                   const T_precision& phi) {

      using stan::math::include_summand;
      static constexpr const char* function = "neg_binomial_2_log_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Log location parameter", eta,
                                         "Precision parameter", phi);
      const long R = static_cast<long>(stan::math::max_size(n, eta, phi));
      //// (cut SD3: Task 20b O(chunk_size) streaming path for neg_binomial_2_log_lpmf(n, eta_held, phi_scalar))
      if constexpr (!stan::is_constant_all<T_log_location>::value && !stan::is_stan_scalar<std::decay_t<T_log_location>>::value
                    && stan::is_stan_scalar<std::decay_t<T_precision>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool sd3_n_is_int = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd3_n_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n);
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(eta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd3_n_is_int) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd3_n_is_int) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd3_phi_has_vars = !stan::is_constant_all<T_precision>::value;
                  const double phi_val = static_cast<double>(stan::math::value_of(phi));
                  stan::math::vari* const phi_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd3_phi_has_vars) {
                              return phi.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd3_phi_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), phi_vi);
                        }
                  }
                  const bool phi_ok = std::isfinite(phi_val) && phi_val > 0.0;
                  const double log_phi = phi_ok ? std::log(phi_val) : 0.0;
                  const double digamma_phi = (sd3_phi_has_vars && phi_ok) ? stan::math::digamma(phi_val) : 0.0;
                  double logp = 0.0;
                  double d_phi = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_eta = false;
                  double first_bad_eta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_i = sd3_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const double eta_v = vals[k];
                                                                   if (!std::isfinite(eta_v) && !has_bad_eta) {
                                                                         has_bad_eta = true;
                                                                         first_bad_eta = eta_v;
                                                                   }
                                                                   if (!(n_i >= 0 && std::isfinite(eta_v))) {
                                                                         chunk_ok = false;
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             if (!phi_ok || !chunk_ok) return;
                                                             for (long k = 0L; k < m; k += 1L) {
                                                                   const int n_i = sd3_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const double eta_v = vals[k];
                                                                   const double log1p_exp_eta_m_logphi = stan::math::log1p_exp(eta_v - log_phi);
                                                                   const double n_plus_phi = n_i + phi_val;
                                                                   if constexpr (include_summand<propto, T_precision>::value) {
                                                                         logp += stan::math::binomial_coefficient_log(n_plus_phi - 1.0, n_i);
                                                                   }
                                                                   if constexpr (include_summand<propto, T_log_location>::value) {
                                                                         logp += n_i * eta_v;
                                                                   }
                                                                   logp += -phi_val * log1p_exp_eta_m_logphi - n_i * (log_phi + log1p_exp_eta_m_logphi);
                                                                   if constexpr (sd3_phi_has_vars) {
                                                                         const double exp_eta = std::exp(eta_v);
                                                                         const double exp_eta_over_exp_eta_phi = stan::math::inv(phi_val / exp_eta + 1.0);
                                                                         d_phi += exp_eta_over_exp_eta_phi - n_i / (exp_eta + phi_val)
                                                                                  - log1p_exp_eta_m_logphi
                                                                                  - (digamma_phi - stan::math::digamma(n_plus_phi));
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !phi_ok) {
                              stan::math::check_nonnegative(function, "Failures variable", n);
                              if (has_bad_eta) {
                                    stan::math::check_finite(function, "Log location parameter", first_bad_eta);
                              }
                              stan::math::check_positive_finite(function, "Precision parameter", phi_val);
                        }
                        if constexpr (!include_summand<propto, T_log_location, T_precision>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_2_log_lpmf(logp, held_place, R, stream_chunk, n_ptr, n_sc, phi_val, phi_vi, d_phi));
                  }
            }
      } else if constexpr (stan::is_stan_scalar<std::decay_t<T_log_location>>::value
                           && !stan::is_constant_all<T_precision>::value && !stan::is_stan_scalar<std::decay_t<T_precision>>::value
                           && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool sd15_n_is_int = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd15_n_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(phi, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd15_n_is_int) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd15_n_is_int) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd15_eta_has_vars = !stan::is_constant_all<T_log_location>::value;
                  const double eta_val = static_cast<double>(stan::math::value_of(eta));
                  stan::math::vari* const eta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd15_eta_has_vars) {
                              return eta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd15_eta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), eta_vi);
                        }
                  }
                  const bool eta_ok = std::isfinite(eta_val);
                  const double exp_eta = eta_ok ? std::exp(eta_val) : 0.0;
                  double logp = 0.0;
                  double d_eta = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_phi = false;
                  double first_bad_phi = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_i = sd15_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const double phi_k = vals[k];
                                                                   if (!(std::isfinite(phi_k) && phi_k > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_phi) {
                                                                               has_bad_phi = true;
                                                                               first_bad_phi = phi_k;
                                                                         }
                                                                   }
                                                                   if (n_i < 0) {
                                                                         chunk_ok = false;
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             if (!eta_ok || !chunk_ok) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_i = sd15_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const double phi_k = vals[k];
                                                                   const double log_phi = std::log(phi_k);
                                                                   const double n_plus_phi = n_i + phi_k;
                                                                   const double log1p_exp_v = stan::math::log1p_exp(eta_val - log_phi);
                                                                   if constexpr (include_summand<propto, T_precision>::value) {
                                                                         logp += stan::math::binomial_coefficient_log(n_plus_phi - 1.0, n_i);
                                                                   }
                                                                   if constexpr (include_summand<propto, T_log_location>::value) {
                                                                         logp += n_i * eta_val;
                                                                   }
                                                                   logp += -phi_k * log1p_exp_v - n_i * (log_phi + log1p_exp_v);
                                                                   if constexpr (sd15_eta_has_vars) {
                                                                         const double exp_eta_over = stan::math::inv(phi_k / exp_eta + 1.0);
                                                                         d_eta += n_i - n_plus_phi * exp_eta_over;
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !eta_ok) {
                              stan::math::check_nonnegative(function, "Failures variable", n);
                              stan::math::check_finite(function, "Log location parameter", eta_val);
                              if (has_bad_phi) {
                                    stan::math::check_positive_finite(function, "Precision parameter", first_bad_phi);
                              }
                        }
                        if constexpr (!include_summand<propto, T_log_location, T_precision>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_2_log_lpmf_phi(logp, held_place, R, stream_chunk, n_ptr, n_sc, eta_val, eta_vi, d_eta));
                  }
            }
      } else if constexpr (!stan::is_constant_all<T_log_location>::value && !stan::is_stan_scalar<std::decay_t<T_log_location>>::value
                           && !stan::is_constant_all<T_precision>::value && !stan::is_stan_scalar<std::decay_t<T_precision>>::value
                           && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            //// (cut SD25: TH2 O(chunk_size) zero-scratch streaming path for neg_binomial_2_log_lpmf(n_const, eta_held, phi_held))
            constexpr bool sd25_n_is_int = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd25_n_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long eta_place = -1;
            long phi_place = -1;
            if (R > 0 && n_persists
                && can_stream_pure_numbers_held_operand(eta, R, eta_place)
                && can_stream_pure_numbers_held_operand(phi, R, phi_place)
                && eta_place != phi_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd25_n_is_int) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd25_n_is_int) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double logp = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_eta = false;
                  double first_bad_eta = 0.0;
                  bool has_bad_phi = false;
                  double first_bad_phi = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const eta_vals,
                                            const double* const phi_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const int n_i = sd25_n_is_int ? n_sc : n_ptr[b + k];
                              const double eta_k = eta_vals[k];
                              const double phi_k = phi_vals[k];
                              if (n_i < 0) chunk_ok = false;
                              if (!std::isfinite(eta_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_eta) {
                                          has_bad_eta = true;
                                          first_bad_eta = eta_k;
                                    }
                              }
                              if (!(std::isfinite(phi_k) && phi_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_phi) {
                                          has_bad_phi = true;
                                          first_bad_phi = phi_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const int n_i = sd25_n_is_int ? n_sc : n_ptr[b + k];
                              const double eta_k = eta_vals[k];
                              const double phi_k = phi_vals[k];
                              const double log_phi = std::log(phi_k);
                              const double n_plus_phi = n_i + phi_k;
                              const double log1p_exp_v = stan::math::log1p_exp(eta_k - log_phi);
                              if constexpr (include_summand<propto, T_precision>::value) {
                                    logp += stan::math::binomial_coefficient_log(n_plus_phi - 1.0, n_i);
                              }
                              if constexpr (include_summand<propto, T_log_location>::value) {
                                    logp += n_i * eta_k;
                              }
                              logp += -phi_k * log1p_exp_v - n_i * (log_phi + log1p_exp_v);
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(eta_place, phi_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              stan::math::check_nonnegative(function, "Failures variable", n);
                              if (has_bad_eta) {
                                    stan::math::check_finite(function, "Log location parameter", first_bad_eta);
                              }
                              if (has_bad_phi) {
                                    stan::math::check_positive_finite(function, "Precision parameter", first_bad_phi);
                              }
                        }
                        if constexpr (!include_summand<propto, T_log_location, T_precision>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_2_log_lpmf_eta_phi(logp,
                                                                                                   eta_place,
                                                                                                   phi_place,
                                                                                                   R,
                                                                                                   stream_chunk,
                                                                                                   n_ptr,
                                                                                                   n_sc));
                  }
            }
      }
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_log_location>() + bytes_of_a_row_of<T_precision>());
      //// (the partials of a column kept in the store of the evaluation (kind 0) while its R of them fit in one chunk's
      ////  bytes; past it, worked out again by the reverse chunk by chunk from Stan's own partial lines below (kind 3),
      ////  as inv_gamma_lpdf.hpp:29-44; kind 3 only when its columns of vars outnumber its columns of numbers)
      constexpr long bytes_of_a_row
          = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_log_location>() + bytes_of_a_row_of<T_precision>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_log_location>>::value
                             && !stan::is_constant_all<T_log_location>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_precision>>::value
                               && !stan::is_constant_all<T_precision>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_log_location>>::value
                             && stan::is_constant_all<T_log_location>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_precision>>::value
                               && stan::is_constant_all<T_precision>::value);
      const int kind_of_the_partials = 0;
      //// (the counts, read in place; operands 0, 1: eta, phi)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(eta, R, kind_of_the_partials), operand_of(phi, R, kind_of_the_partials)};
      operand_run_by_chunks& eta_o = o[0];
      operand_run_by_chunks& phi_o = o[1];
      constexpr bool eta_has_vars = !stan::is_constant_all<T_log_location>::value;
      constexpr bool phi_has_vars = !stan::is_constant_all<T_precision>::value;
      double logp = 0.0;
      bool every_row_checks = true;
      //// (Stan's VectorBuilders log_phi (as long as phi), exp_eta (as long as eta), exp_eta_over_exp_eta_phi and
      ////  log1p_exp_eta_m_logphi (as long as the longer of eta and phi): a scalar operand's terms are worked out once,
      ////  here, before the chunks, as stock does; a column's stay one a row. n_plus_phi and digamma(phi) stay one a row,
      ////  as stock works them out for every row)
      constexpr bool eta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_log_location>>::value;
      constexpr bool phi_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_precision>>::value;
      const double log_phi_of_a_scalar = phi_is_a_scalar ? std::log(phi_o.number) : 0.0;
      const double exp_eta_of_a_scalar = eta_is_a_scalar ? std::exp(eta_o.number) : 0.0;
      const double exp_eta_over_exp_eta_phi_of_two_scalars
          = (eta_is_a_scalar && phi_is_a_scalar) ? stan::math::inv(phi_o.number / exp_eta_of_a_scalar + 1) : 0.0;
      const double log1p_exp_eta_m_logphi_of_two_scalars
          = (eta_is_a_scalar && phi_is_a_scalar) ? stan::math::log1p_exp(eta_o.number - log_phi_of_a_scalar) : 0.0;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(eta_o, eta, s, c);
            fill_the_rows_of(phi_o, phi, s, c);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double eta_val = eta_o.value(i);
                  const double phi_val = phi_o.value(i);
                  //// (Stan's checks: n nonnegative, eta finite, phi positive finite)
                  every_row_checks = every_row_checks && n_i >= 0 && std::isfinite(eta_val) && std::isfinite(phi_val)
                      && phi_val > 0;
                  // const double log_phi = std::log(phi_val);
                  // const double exp_eta = std::exp(eta_val);
                  // const double exp_eta_over_exp_eta_phi = stan::math::inv(phi_val / exp_eta + 1);
                  // const double log1p_exp_eta_m_logphi = stan::math::log1p_exp(eta_val - log_phi);
                  const double log_phi = phi_is_a_scalar ? log_phi_of_a_scalar : std::log(phi_val);
                  const double exp_eta = eta_is_a_scalar ? exp_eta_of_a_scalar : std::exp(eta_val);
                  const double exp_eta_over_exp_eta_phi = (eta_is_a_scalar && phi_is_a_scalar)
                                                              ? exp_eta_over_exp_eta_phi_of_two_scalars
                                                              : stan::math::inv(phi_val / exp_eta + 1);
                  const double log1p_exp_eta_m_logphi = (eta_is_a_scalar && phi_is_a_scalar)
                                                            ? log1p_exp_eta_m_logphi_of_two_scalars
                                                            : stan::math::log1p_exp(eta_val - log_phi);
                  const double n_plus_phi = n_i + phi_val;
                  if constexpr (include_summand<propto, T_precision>::value) {
                        logp += stan::math::binomial_coefficient_log(n_plus_phi - 1, n_i);
                  }
                  if constexpr (include_summand<propto, T_log_location>::value) {
                        logp += n_i * eta_val;
                  }
                  logp += -phi_val * log1p_exp_eta_m_logphi - n_i * (log_phi + log1p_exp_eta_m_logphi);
                  //// (a column of kind 3 takes no partial here: the reverse works it out again, chunk by chunk)
                  if (eta_has_vars && !(eta_o.is_a_column && kind_of_the_partials == 3)) {
                        eta_o.take_the_partial(i, n_i - n_plus_phi * exp_eta_over_exp_eta_phi);
                  }
                  if (phi_has_vars && !(phi_o.is_a_column && kind_of_the_partials == 3)) {
                        phi_o.take_the_partial(i, exp_eta_over_exp_eta_phi - n_i / (exp_eta + phi_val)
                                                      - log1p_exp_eta_m_logphi
                                                      - (stan::math::digamma(phi_val)
                                                         - stan::math::digamma(n_plus_phi)));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_finite(function, "Log location parameter", stan::math::value_of(eta));
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(phi));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of neg_binomial_2_log_lpmf, as the element loop above takes them: d/deta = n - (n +
            ////  phi) exp_eta_over_exp_eta_phi, d/dphi = exp_eta_over_exp_eta_phi - n / (exp_eta + phi) -
            ////  log1p_exp_eta_m_logphi - (digamma(phi) - digamma(n + phi)); the counts read where they are, one pointer and
            ////  one number captured, nothing else)
            const int* const n_data = [&]() -> const int* {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_n>>::value) {
                        return nullptr;
                  } else {
                        return n.data();
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (stan::is_stan_scalar<std::decay_t<T_n>>::value) {
                        return static_cast<int>(n);
                  } else {
                        return 0;
                  }
            }();
            const auto partials_of_a_chunk = [n_data, n_one](const operand_run_by_chunks* operands,
                                                              const int k,
                                                              const long s,
                                                              const long m,
                                                              double* partials) {

                  const operand_run_by_chunks& eta_r = operands[0];
                  const operand_run_by_chunks& phi_r = operands[1];
                  for (long i = s; i < s + m; i++) {
                        const double n_i = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        const double eta_val = eta_r.value(i);
                        const double phi_val = phi_r.value(i);
                        const double exp_eta = std::exp(eta_val);
                        const double exp_eta_over_exp_eta_phi = stan::math::inv(phi_val / exp_eta + 1);
                        const double n_plus_phi = n_i + phi_val;
                        if (k == 0) {
                              partials[i - s] = n_i - n_plus_phi * exp_eta_over_exp_eta_phi;
                        } else {
                              const double log1p_exp_eta_m_logphi = stan::math::log1p_exp(eta_val - std::log(phi_val));
                              partials[i - s] = exp_eta_over_exp_eta_phi - n_i / (exp_eta + phi_val) - log1p_exp_eta_m_logphi
                                                - (stan::math::digamma(phi_val) - stan::math::digamma(n_plus_phi));
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, decltype(partials_of_a_chunk)>(logp,
                                                                                                            o,
                                                                                                            R,
                                                                                                            rows_of_a_chunk,
                                                                                                            partials_of_a_chunk));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
