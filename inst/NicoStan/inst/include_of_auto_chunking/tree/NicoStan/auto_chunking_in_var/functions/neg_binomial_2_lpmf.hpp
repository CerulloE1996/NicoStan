#pragma once
//// neg_binomial_2_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_2_lpmf.hpp, term for term and in its order (log_phi,
//// mu + phi and its log, n + phi; binomial_coefficient_log(n + phi - 1, n), multiply_log(n, mu), -phi log1p(mu / phi)
//// - n log(mu + phi); the partials of mu and phi), written into the store of the evaluation made once instead of the
//// VectorBuilders Stan makes. The counts n are read in place as data. The forward runs the value and each row's
//// partials chunk by chunk (the calculator's chunk length); the one node's reverse adds the adjoint times the partials
//// chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD6: streaming vari node for neg_binomial_2_lpmf(n, mu_held, phi_scalar) over a pure-numbers held mu DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_2_lpmf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double phi_val_;
      stan::math::vari* const phi_vi_;
      const double d_phi_;

      node_of_streamed_neg_binomial_2_lpmf(const double value,
                                           const long mu_place,
                                           const long R,
                                           const long rows_of_a_chunk,
                                           const int* const n_ptr,
                                           const int n_scalar,
                                           const double phi_val,
                                           stan::math::vari* const phi_vi,
                                           const double d_phi)
          : stan::math::vari(value),
            mu_place_(mu_place),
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
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   if (n_ptr_ != nullptr) {
                                                         const auto n_v = Eigen::Map<const Eigen::Array<int, -1, 1>>(n_ptr_ + b, m).template cast<double>();
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (n_v / mu_v - (n_v + phi_v) / (mu_v + phi_v));
                                                   } else {
                                                         const double n_d = static_cast<double>(n_scalar_);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (n_d / mu_v - (n_d + phi_v) / (mu_v + phi_v));
                                                   }
                                             });

      }

};

//// (cut SD15: streaming vari node for neg_binomial_2_lpmf(n_const, mu_scalar, phi_held) over a pure-numbers held phi
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_2_lpmf_phi final : public stan::math::vari {

public:
      const long phi_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_neg_binomial_2_lpmf_phi(const double value,
                                               const long phi_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const int* const n_ptr,
                                               const int n_scalar,
                                               const double mu_val,
                                               stan::math::vari* const mu_vi,
                                               const double d_mu)
          : stan::math::vari(value),
            phi_place_(phi_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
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
            const int n_sc = n_scalar_;
            stream_pure_numbers_held_reverse(phi_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_i = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const double phi_k = vals[k];
                                                         const double mu_plus_phi = mu_v + phi_k;
                                                         const double n_plus_phi = n_i + phi_k;
                                                         const double log_term = (mu_v < phi_k) ? stan::math::log1p(-mu_v / mu_plus_phi) : (std::log(phi_k) - std::log(mu_plus_phi));
                                                         adjs[k] = seed * ((mu_v - n_i) / mu_plus_phi + log_term - stan::math::digamma(phi_k) + stan::math::digamma(n_plus_phi));
                                                   }
                                             });

      }

};

//// (cut SD24: TH2 streaming vari node for neg_binomial_2_lpmf(n_const, mu_held, phi_held) over two pure-numbers held
////  DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_2_lpmf_mu_phi final : public stan::math::vari {

public:
      const long mu_place_;
      const long phi_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_neg_binomial_2_lpmf_mu_phi(const double value,
                                                  const long mu_place,
                                                  const long phi_place,
                                                  const long R,
                                                  const long rows_of_a_chunk,
                                                  const int* const n_ptr,
                                                  const int n_scalar)
          : stan::math::vari(value),
            mu_place_(mu_place),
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
                                                      const double* const mu_vals,
                                                      double* const mu_adjs,
                                                      const double* const phi_vals,
                                                      double* const phi_adjs) {
                  for (long k = 0; k < m; k++) {
                        const int n_i = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                        const double mu_k = mu_vals[k];
                        const double phi_k = phi_vals[k];
                        const double mu_plus_phi = mu_k + phi_k;
                        const double n_plus_phi = n_i + phi_k;
                        mu_adjs[k] = seed * (n_i / mu_k - n_plus_phi / mu_plus_phi);
                        const double log_term = (mu_k < phi_k) ? stan::math::log1p(-mu_k / mu_plus_phi) : (std::log(phi_k) - std::log(mu_plus_phi));
                        phi_adjs[k] = seed * ((mu_k - n_i) / mu_plus_phi + log_term - stan::math::digamma(phi_k) + stan::math::digamma(n_plus_phi));
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, phi_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_n, typename T_location, typename T_precision>
stan::return_type_t<T_location, T_precision> neg_binomial_2_lpmf_by_chunks(const T_n& n,
                                                                           const T_location& mu,
                                                                           const T_precision& phi) {

      using stan::math::include_summand;
      static constexpr const char* function = "neg_binomial_2_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Location parameter", mu,
                                         "Precision parameter", phi);
      const long R = static_cast<long>(stan::math::max_size(n, mu, phi));
      //// (cut SD6: Task 20b O(chunk_size) streaming path for neg_binomial_2_lpmf(n, mu_held, phi_scalar))
      if constexpr (!stan::is_constant_all<T_location>::value && !stan::is_stan_scalar<std::decay_t<T_location>>::value
                    && stan::is_stan_scalar<std::decay_t<T_precision>>::value
                    && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            constexpr bool sd6_n_is_int = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd6_n_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R && !::nico::auto_chunking::is_on_the_stack(&n);
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd6_n_is_int) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd6_n_is_int) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd6_phi_has_vars = !stan::is_constant_all<T_precision>::value;
                  const double phi_val = static_cast<double>(stan::math::value_of(phi));
                  stan::math::vari* const phi_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd6_phi_has_vars) {
                              return phi.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd6_phi_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), phi_vi);
                        }
                  }
                  const bool phi_ok = std::isfinite(phi_val) && phi_val > 0.0;
                  const double log_phi = phi_ok ? std::log(phi_val) : 0.0;
                  const double digamma_phi = (sd6_phi_has_vars && phi_ok) ? stan::math::digamma(phi_val) : 0.0;
                  double logp = 0.0;
                  double d_phi = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_i = sd6_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const double mu_v = vals[k];
                                                                   if (!(std::isfinite(mu_v) && mu_v > 0.0) && !has_bad_mu) {
                                                                         has_bad_mu = true;
                                                                         first_bad_mu = mu_v;
                                                                   }
                                                                   if (!(n_i >= 0 && std::isfinite(mu_v) && mu_v > 0.0)) {
                                                                         chunk_ok = false;
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             if (!phi_ok || !chunk_ok) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_i = sd6_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const double mu_v = vals[k];
                                                                   const double mu_plus_phi = mu_v + phi_val;
                                                                   const double log_mu_plus_phi = std::log(mu_plus_phi);
                                                                   const double n_plus_phi = n_i + phi_val;
                                                                   if constexpr (include_summand<propto, T_precision>::value) {
                                                                         logp += stan::math::binomial_coefficient_log(n_plus_phi - 1.0, n_i);
                                                                   }
                                                                   if constexpr (include_summand<propto, T_location>::value) {
                                                                         logp += stan::math::multiply_log(n_i, mu_v);
                                                                   }
                                                                   logp += -phi_val * stan::math::log1p(mu_v / phi_val) - n_i * log_mu_plus_phi;
                                                                   if constexpr (sd6_phi_has_vars) {
                                                                         const double log_term = (mu_v < phi_val)
                                                                                                     ? stan::math::log1p(-mu_v / mu_plus_phi)
                                                                                                     : (log_phi - log_mu_plus_phi);
                                                                         d_phi += (mu_v - n_i) / mu_plus_phi + log_term
                                                                                  - digamma_phi + stan::math::digamma(n_plus_phi);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !phi_ok) {
                              stan::math::check_nonnegative(function, "Failures variable", n);
                              if (has_bad_mu) {
                                    stan::math::check_positive_finite(function, "Location parameter", first_bad_mu);
                              }
                              stan::math::check_positive_finite(function, "Precision parameter", phi_val);
                        }
                        if constexpr (!include_summand<propto, T_location, T_precision>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_2_lpmf(logp, held_place, R, stream_chunk, n_ptr, n_sc, phi_val, phi_vi, d_phi));
                  }
            }
      } else if constexpr (stan::is_stan_scalar<std::decay_t<T_location>>::value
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
                  constexpr bool sd15_mu_has_vars = !stan::is_constant_all<T_location>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd15_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd15_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val) && mu_val > 0.0;
                  double logp = 0.0;
                  double d_mu = 0.0;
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
                                                             if (!mu_ok || !chunk_ok) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_i = sd15_n_is_int ? n_sc : n_ptr[b + k];
                                                                   const double phi_k = vals[k];
                                                                   const double mu_plus_phi = mu_val + phi_k;
                                                                   const double log_mu_plus_phi = std::log(mu_plus_phi);
                                                                   const double n_plus_phi = n_i + phi_k;
                                                                   if constexpr (include_summand<propto, T_precision>::value) {
                                                                         logp += stan::math::binomial_coefficient_log(n_plus_phi - 1.0, n_i);
                                                                   }
                                                                   if constexpr (include_summand<propto, T_location>::value) {
                                                                         logp += stan::math::multiply_log(n_i, mu_val);
                                                                   }
                                                                   logp += -phi_k * stan::math::log1p(mu_val / phi_k) - n_i * log_mu_plus_phi;
                                                                   if constexpr (sd15_mu_has_vars) {
                                                                         d_mu += n_i / mu_val - n_plus_phi / mu_plus_phi;
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !mu_ok) {
                              stan::math::check_nonnegative(function, "Failures variable", n);
                              stan::math::check_positive_finite(function, "Location parameter", mu_val);
                              if (has_bad_phi) {
                                    stan::math::check_positive_finite(function, "Precision parameter", first_bad_phi);
                              }
                        }
                        if constexpr (!include_summand<propto, T_location, T_precision>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_2_lpmf_phi(logp, held_place, R, stream_chunk, n_ptr, n_sc, mu_val, mu_vi, d_mu));
                  }
            }
      } else if constexpr (!stan::is_constant_all<T_location>::value && !stan::is_stan_scalar<std::decay_t<T_location>>::value
                           && !stan::is_constant_all<T_precision>::value && !stan::is_stan_scalar<std::decay_t<T_precision>>::value
                           && (std::is_integral<std::decay_t<T_n>>::value || std::is_same<std::decay_t<T_n>, std::vector<int>>::value)) {
            //// (cut SD24: TH2 O(chunk_size) zero-scratch streaming path for neg_binomial_2_lpmf(n_const, mu_held, phi_held))
            constexpr bool sd24_n_is_int = std::is_integral<std::decay_t<T_n>>::value;
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd24_n_is_int) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long mu_place = -1;
            long phi_place = -1;
            if (R > 0 && n_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(phi, R, phi_place)
                && mu_place != phi_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd24_n_is_int) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd24_n_is_int) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double logp = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_phi = false;
                  double first_bad_phi = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const phi_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const int n_i = sd24_n_is_int ? n_sc : n_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double phi_k = phi_vals[k];
                              if (n_i < 0) chunk_ok = false;
                              if (!(std::isfinite(mu_k) && mu_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu) {
                                          has_bad_mu = true;
                                          first_bad_mu = mu_k;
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
                              const int n_i = sd24_n_is_int ? n_sc : n_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double phi_k = phi_vals[k];
                              const double mu_plus_phi = mu_k + phi_k;
                              const double n_plus_phi = n_i + phi_k;
                              if constexpr (include_summand<propto, T_precision>::value) {
                                    logp += stan::math::binomial_coefficient_log(n_plus_phi - 1.0, n_i);
                              }
                              if constexpr (include_summand<propto, T_location>::value) {
                                    logp += stan::math::multiply_log(n_i, mu_k);
                              }
                              logp += -phi_k * stan::math::log1p(mu_k / phi_k) - n_i * std::log(mu_plus_phi);
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, phi_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              stan::math::check_nonnegative(function, "Failures variable", n);
                              if (has_bad_mu) {
                                    stan::math::check_positive_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_phi) {
                                    stan::math::check_positive_finite(function, "Precision parameter", first_bad_phi);
                              }
                        }
                        if constexpr (!include_summand<propto, T_location, T_precision>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_2_lpmf_mu_phi(logp,
                                                                                               mu_place,
                                                                                               phi_place,
                                                                                               R,
                                                                                               stream_chunk,
                                                                                               n_ptr,
                                                                                               n_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_location>() + bytes_of_a_row_of<T_precision>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as poisson_log_lpmf.hpp :26-36)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_location>() + bytes_of_a_row_of<T_precision>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_location>>::value && !stan::is_constant_all<T_location>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_precision>>::value && !stan::is_constant_all<T_precision>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_location>() + number_column_copied_under_kind_3<T_precision>();
      const int kind_of_the_partials = 0;
      //// (the counts, read in place; operands 0, 1: mu, phi)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(mu, R, kind_of_the_partials), operand_of(phi, R, kind_of_the_partials)};
      operand_run_by_chunks& mu_o = o[0];
      operand_run_by_chunks& phi_o = o[1];
      constexpr bool mu_has_vars = !stan::is_constant_all<T_location>::value;
      constexpr bool phi_has_vars = !stan::is_constant_all<T_precision>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool phi_takes_it_here = phi_has_vars && !(phi_o.is_a_column && phi_o.kind_of_the_partial == 3);
      //// (Stan's VectorBuilders log_phi, mu_plus_phi, log_mu_plus_phi and n_plus_phi are as long as their
      ////  operands: the terms of scalar operands are worked out once, here, before the chunks, as stock does; a
      ////  column's stay in their row)
      constexpr bool n_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_n>>::value;
      constexpr bool mu_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_location>>::value;
      constexpr bool phi_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_precision>>::value;
      constexpr bool mu_phi_are_scalars = mu_is_a_scalar && phi_is_a_scalar;
      constexpr bool n_phi_are_scalars = n_is_a_scalar && phi_is_a_scalar;
      const double log_phi_of_a_scalar = phi_is_a_scalar ? std::log(phi_o.number) : 0.0;
      const double mu_plus_phi_of_two_scalars = mu_phi_are_scalars ? mu_o.number + phi_o.number : 0.0;
      const double log_mu_plus_phi_of_two_scalars
          = mu_phi_are_scalars ? std::log(mu_plus_phi_of_two_scalars) : 0.0;
      const double n_plus_phi_of_two_scalars = n_phi_are_scalars ? n_vec[0] + phi_o.number : 0.0;
      double logp = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(mu_has_vars) + static_cast<int>(phi_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& the_column = mu_has_vars ? mu_o : phi_o;
            if (the_column.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &the_column;
                  the_column.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(mu_o, mu, s, c);
            fill_the_rows_of(phi_o, phi, s, c);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, c);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double mu_val = mu_o.value(i);
                  const double phi_val = phi_o.value(i);
                  //// (Stan's checks: n nonnegative, mu and phi positive finite)
                  every_row_checks = every_row_checks && n_i >= 0 && std::isfinite(mu_val) && mu_val > 0
                      && std::isfinite(phi_val) && phi_val > 0;
                  //// (cut LP1 d: a row that fails Stan's checks takes no maths, so binomial_coefficient_log's and log1p's
                  ////  own checks never throw before Stan's checks below throw Stan's message)
                  if (!every_row_checks) continue;
                  // const double log_phi = std::log(phi_val);
                  // const double mu_plus_phi = mu_val + phi_val;
                  // const double log_mu_plus_phi = std::log(mu_plus_phi);
                  // const double n_plus_phi = n_i + phi_val;
                  const double log_phi = phi_is_a_scalar ? log_phi_of_a_scalar : std::log(phi_val);
                  const double mu_plus_phi = mu_phi_are_scalars ? mu_plus_phi_of_two_scalars : mu_val + phi_val;
                  const double log_mu_plus_phi
                      = mu_phi_are_scalars ? log_mu_plus_phi_of_two_scalars : std::log(mu_plus_phi);
                  const double n_plus_phi = n_phi_are_scalars ? n_plus_phi_of_two_scalars : n_i + phi_val;
                  if constexpr (include_summand<propto, T_precision>::value) {
                        logp += stan::math::binomial_coefficient_log(n_plus_phi - 1, n_i);
                  }
                  if constexpr (include_summand<propto, T_location>::value) {
                        logp += stan::math::multiply_log(n_i, mu_val);
                  }
                  logp += -phi_val * (stan::math::log1p(mu_val / phi_val)) - n_i * log_mu_plus_phi;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (mu_takes_it_here) {
                        mu_o.take_the_partial(i, n_i / mu_val - (n_i + phi_val) / mu_plus_phi);
                  }
                  if (phi_takes_it_here) {
                        double log_term;
                        if (mu_val < phi_val) {
                              log_term = stan::math::log1p(-mu_val / mu_plus_phi);
                        } else {
                              log_term = log_phi - log_mu_plus_phi;
                        }
                        phi_o.take_the_partial(i, (mu_val - n_i) / mu_plus_phi + log_term
                                                      - stan::math::digamma(phi_val)
                                                      + stan::math::digamma(n_plus_phi));
                  }
                  //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                  if (gradient_of_the_column != nullptr) {
                        double partial_of_the_row;
                        if (column_added_in_the_forward == &mu_o) {
                              partial_of_the_row = n_i / mu_val - (n_i + phi_val) / mu_plus_phi;
                        } else {
                              double log_term;
                              if (mu_val < phi_val) {
                                    log_term = stan::math::log1p(-mu_val / mu_plus_phi);
                              } else {
                                    log_term = log_phi - log_mu_plus_phi;
                              }
                              partial_of_the_row = (mu_val - n_i) / mu_plus_phi + log_term - stan::math::digamma(phi_val)
                                                   + stan::math::digamma(n_plus_phi);
                        }
                        if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_positive_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(phi));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of neg_binomial_2_lpmf, as the element loop above takes them
            ////  (prim/prob/neg_binomial_2_lpmf.hpp :101-113): n / mu - (n + phi) / (mu + phi) for mu, (mu - n) / (mu + phi) +
            ////  log_term - digamma(phi) + digamma(n + phi) for phi, log_term log1p(-mu / (mu + phi)) below phi, else log(phi) -
            ////  log(mu + phi); the counts read where they are, one pointer and one number held, as poisson_log_lpmf.hpp
            ////  :166-200; the operands' values from their own records)
            constexpr bool n_is_a_column = !stan::is_stan_scalar<std::decay_t<T_n>>::value;
            const int* const n_data = [&]() -> const int* {
                  if constexpr (n_is_a_column) {
                        return n.data();
                  } else {
                        return nullptr;
                  }
            }();
            const int n_one = [&]() -> int {
                  if constexpr (n_is_a_column) {
                        return 0;
                  } else {
                        return static_cast<int>(n);
                  }
            }();
            const auto lines = [n_data, n_one](const operand_run_by_chunks* operands,
                                               const long s,
                                               const long m,
                                               double* const* rooms) {

                  const operand_run_by_chunks& mu_r = operands[0];
                  const operand_run_by_chunks& phi_r = operands[1];
                  double* const mu_room = rooms[0];
                  double* const phi_room = rooms[1];
                  //// (cut EX4e: a scalar phi's log, and log(mu + phi) when both are one value, once, as stock's log_phi
                  ////  sized to phi and log_mu_plus_phi sized to max(mu, phi), prim/prob/neg_binomial_2_lpmf.hpp :69-81;
                  ////  digamma(phi_val) stays per row, as stock :112 takes it per element)
                  const bool mu_plus_phi_is_one_value = !mu_r.is_a_column && !phi_r.is_a_column;
                  const double log_phi_of_a_scalar
                      = (phi_room != nullptr && !phi_r.is_a_column) ? std::log(phi_r.value(s)) : 0.0;
                  const double log_mu_plus_phi_of_scalars
                      = (phi_room != nullptr && mu_plus_phi_is_one_value) ? std::log(mu_r.value(s) + phi_r.value(s)) : 0.0;
                  for (long i = s; i < s + m; i++) {
                        const double n_i = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        const double mu_val = mu_r.value(i);
                        const double phi_val = phi_r.value(i);
                        const double mu_plus_phi = mu_val + phi_val;
                        if (mu_room != nullptr) mu_room[i - s] = n_i / mu_val - (n_i + phi_val) / mu_plus_phi;
                        if (phi_room != nullptr) {
                              // const double log_term = mu_val < phi_val ? stan::math::log1p(-mu_val / mu_plus_phi)
                              //                                          : std::log(phi_val) - std::log(mu_plus_phi);
                              const double log_term
                                  = mu_val < phi_val
                                        ? stan::math::log1p(-mu_val / mu_plus_phi)
                                        : (phi_r.is_a_column ? std::log(phi_val) : log_phi_of_a_scalar)
                                              - (mu_plus_phi_is_one_value ? log_mu_plus_phi_of_scalars : std::log(mu_plus_phi));
                              phi_room[i - s] = (mu_val - n_i) / mu_plus_phi + log_term - stan::math::digamma(phi_val)
                                                + stan::math::digamma(n_i + phi_val);
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
