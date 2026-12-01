#pragma once
//// neg_binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/neg_binomial_lpmf.hpp, term for term and in its order
//// (digamma(alpha), log1p(1 / beta), log1p(beta), alpha / beta - alpha / (1 + beta); binomial_coefficient_log(n + alpha
//// - 1, alpha - 1) when n is not 0, -(alpha log1p(1 / beta) + n log1p(beta)); the partials of alpha and beta), written
//// into the store of the evaluation made once instead of the VectorBuilders Stan makes. The counts n are read in place
//// as data. The forward runs the value and each row's partials chunk by chunk (the calculator's chunk length); the one
//// node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/binomial_coefficient_log.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD11: streaming vari node for neg_binomial_lpmf(n_const, alpha_held, beta_scalar) over a pure-numbers held
////  alpha DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_lpmf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double log1p_inv_beta_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_neg_binomial_lpmf_alpha(const double value,
                                               const long alpha_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const int* const n_ptr,
                                               const int n_scalar,
                                               const double log1p_inv_beta,
                                               stan::math::vari* const beta_vi,
                                               const double d_beta)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            log1p_inv_beta_(log1p_inv_beta),
            beta_vi_(beta_vi),
            d_beta_(d_beta) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (beta_vi_ != nullptr) {
                  beta_vi_->adj_ += seed * d_beta_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double log1p_inv_b = log1p_inv_beta_;
            const int n_sc = n_scalar_;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_k = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const double a_k = vals[k];
                                                         adjs[k] = seed * (stan::math::digamma(a_k + n_k) - stan::math::digamma(a_k) - log1p_inv_b);
                                                   }
                                             });

      }

};

//// (cut SD15: streaming vari node for neg_binomial_lpmf(n_const, alpha_scalar, beta_held) over a pure-numbers held
////  beta DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_lpmf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_neg_binomial_lpmf_beta(const double value,
                                              const long beta_place,
                                              const long R,
                                              const long rows_of_a_chunk,
                                              const int* const n_ptr,
                                              const int n_scalar,
                                              const double alpha_val,
                                              stan::math::vari* const alpha_vi,
                                              const double d_alpha)
          : stan::math::vari(value),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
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
            const int n_sc = n_scalar_;
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_i = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const double beta_k = vals[k];
                                                         adjs[k] = seed * (alpha_v / beta_k - alpha_v / (1.0 + beta_k) - n_i / (beta_k + 1.0));
                                                   }
                                             });

      }

};

//// (cut SD28: TH2 streaming vari node for neg_binomial_lpmf(n_const, alpha_held, beta_held) over two pure-numbers held
////  DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_neg_binomial_lpmf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;

      node_of_streamed_neg_binomial_lpmf_alpha_beta(const double value,
                                                    const long alpha_place,
                                                    const long beta_place,
                                                    const long R,
                                                    const long rows_of_a_chunk,
                                                    const int* const n_ptr,
                                                    const int n_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            beta_place_(beta_place),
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
                                                      const double* const alpha_vals,
                                                      double* const alpha_adjs,
                                                      const double* const beta_vals,
                                                      double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const int n_i = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                        const double a_k = alpha_vals[k];
                        const double b_k = beta_vals[k];
                        alpha_adjs[k] = seed * (stan::math::digamma(a_k + n_i) - stan::math::digamma(a_k) - stan::math::log1p(1.0 / b_k));
                        beta_adjs[k] = seed * (a_k / b_k - a_k / (1.0 + b_k) - n_i / (b_k + 1.0));
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_n, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_shape, T_inv_scale> neg_binomial_lpmf_by_chunks(const T_n& n,
                                                                      const T_shape& alpha,
                                                                      const T_inv_scale& beta) {

      using stan::math::include_summand;
      static constexpr const char* function = "neg_binomial_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Shape parameter", alpha,
                                         "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, alpha, beta));
      //// (cut SD11: Task 20b O(chunk_size) streaming path for neg_binomial_lpmf(n_const, alpha_held, beta_scalar))
      constexpr bool sd11_n_is_scalar = std::is_integral<std::decay_t<T_n>>::value;
      constexpr bool sd11_n_is_vec_int = std::is_same<std::decay_t<T_n>, std::vector<int>>::value;
      if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                    && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                    && stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd11_n_is_scalar) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd11_n_is_scalar) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd11_beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd11_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd11_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                        }
                  }
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  const double log1p_inv_beta = beta_ok ? std::log1p(stan::math::inv(beta_val)) : 0.0;
                  const double log1p_beta = beta_ok ? std::log1p(beta_val) : 0.0;
                  constexpr bool sd11_alpha_summand = include_summand<propto, T_shape>::value;
                  double logp = 0.0;
                  double d_beta = 0.0;
                  bool every_row_checks = beta_ok;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = beta_ok;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   if (n_k < 0) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_n) {
                                                                               has_bad_n = true;
                                                                               first_bad_n = n_k;
                                                                         }
                                                                   }
                                                                   if (!(std::isfinite(vals[k]) && vals[k] > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_alpha) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = vals[k];
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_lp = 0.0;
                                                             double chunk_d_beta = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const double a_k = vals[k];
                                                                   if constexpr (sd11_alpha_summand) {
                                                                         if (n_k != 0) {
                                                                               chunk_lp += stan::math::binomial_coefficient_log(n_k + a_k - 1.0, a_k - 1.0);
                                                                         }
                                                                   }
                                                                   chunk_lp -= a_k * log1p_inv_beta + n_k * log1p_beta;
                                                                   if constexpr (sd11_beta_has_vars) {
                                                                         chunk_d_beta += a_k / beta_val - a_k / (1.0 + beta_val) - n_k / (beta_val + 1.0);
                                                                   }
                                                             }
                                                             logp += chunk_lp;
                                                             if constexpr (sd11_beta_has_vars) {
                                                                   d_beta += chunk_d_beta;
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Inverse scale parameter", beta_val);
                              }
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_lpmf_alpha(logp,
                                                                                            held_place,
                                                                                            R,
                                                                                            stream_chunk,
                                                                                            n_ptr,
                                                                                            n_sc,
                                                                                            log1p_inv_beta,
                                                                                            beta_vi,
                                                                                            d_beta));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && !stan::is_constant_all<T_inv_scale>::value && !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(beta, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd11_n_is_scalar) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd11_n_is_scalar) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd15_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd15_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd15_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double digamma_alpha = (sd15_alpha_has_vars && alpha_ok) ? stan::math::digamma(alpha_val) : 0.0;
                  constexpr bool sd15_alpha_summand = include_summand<propto, T_shape>::value;
                  double logp = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = alpha_ok;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   if (n_k < 0) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_n) {
                                                                               has_bad_n = true;
                                                                               first_bad_n = n_k;
                                                                         }
                                                                   }
                                                                   if (!(std::isfinite(vals[k]) && vals[k] > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_beta) {
                                                                               has_bad_beta = true;
                                                                               first_bad_beta = vals[k];
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_lp = 0.0;
                                                             double chunk_d_alpha = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const double beta_k = vals[k];
                                                                   const double log1p_inv_beta = std::log1p(stan::math::inv(beta_k));
                                                                   const double log1p_beta = std::log1p(beta_k);
                                                                   if constexpr (sd15_alpha_summand) {
                                                                         if (n_k != 0) {
                                                                               chunk_lp += stan::math::binomial_coefficient_log(n_k + alpha_val - 1.0, alpha_val - 1.0);
                                                                         }
                                                                   }
                                                                   chunk_lp -= alpha_val * log1p_inv_beta + n_k * log1p_beta;
                                                                   if constexpr (sd15_alpha_has_vars) {
                                                                         chunk_d_alpha += stan::math::digamma(alpha_val + n_k) - digamma_alpha - log1p_inv_beta;
                                                                   }
                                                             }
                                                             logp += chunk_lp;
                                                             if constexpr (sd15_alpha_has_vars) {
                                                                   d_alpha += chunk_d_alpha;
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Inverse scale parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_shape, T_inv_scale>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_lpmf_beta(logp, held_place, R, stream_chunk, n_ptr, n_sc, alpha_val, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value
                           && !stan::is_constant_all<T_inv_scale>::value && !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            //// (cut SD28: TH2 O(chunk_size) zero-scratch streaming path for neg_binomial_lpmf(n_const, alpha_held, beta_held))
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long alpha_place = -1;
            long beta_place = -1;
            if (R > 0 && n_persists
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(beta, R, beta_place)
                && alpha_place != beta_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const int* const n_ptr = [&]() -> const int* {
                        if constexpr (sd11_n_is_scalar) {
                              return nullptr;
                        } else {
                              return n.data();
                        }
                  }();
                  const int n_sc = [&]() -> int {
                        if constexpr (sd11_n_is_scalar) {
                              return static_cast<int>(n);
                        } else {
                              return 0;
                        }
                  }();
                  double logp = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const alpha_vals,
                                            const double* const beta_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const int n_i = sd11_n_is_scalar ? n_sc : n_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if (n_i < 0) {
                                    chunk_ok = false;
                                    if (!has_bad_n) {
                                          has_bad_n = true;
                                          first_bad_n = n_i;
                                    }
                              }
                              if (!(std::isfinite(a_k) && a_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                              if (!(std::isfinite(b_k) && b_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_beta) {
                                          has_bad_beta = true;
                                          first_bad_beta = b_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const int n_i = sd11_n_is_scalar ? n_sc : n_ptr[b + k];
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if constexpr (include_summand<propto, T_shape>::value) {
                                    if (n_i != 0) {
                                          logp += stan::math::binomial_coefficient_log(n_i + a_k - 1.0, a_k - 1.0);
                                    }
                              }
                              logp -= a_k * stan::math::log1p(1.0 / b_k) + n_i * stan::math::log1p(b_k);
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Inverse scale parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_shape, T_inv_scale>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_neg_binomial_lpmf_alpha_beta(logp,
                                                                                                 alpha_place,
                                                                                                 beta_place,
                                                                                                 R,
                                                                                                 stream_chunk,
                                                                                                 n_ptr,
                                                                                                 n_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_inv_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as poisson_log_lpmf.hpp :26-36)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_inv_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_shape>() + number_column_copied_under_kind_3<T_inv_scale>();
      const int kind_of_the_partials = 0;
      //// (the counts, read in place; operands 0, 1: alpha, beta)
      stan::scalar_seq_view<T_n> n_vec(n);
      operand_run_by_chunks o[2] = {operand_of(alpha, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& alpha_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      double logp = 0.0;
      bool every_row_checks = true;
      //// (Stan's VectorBuilders digamma_alpha, log1p_inv_beta, log1p_beta and lambda_m_alpha_over_1p_beta are as long
      ////  as their operands: a scalar operand's terms are worked out once, here, before the chunks, as stock does)
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr bool beta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value;
      const double digamma_alpha_of_a_scalar
          = (alpha_is_a_scalar && alpha_has_vars) ? stan::math::digamma(alpha_o.number) : 0.0;
      //// (cut LP1 d: std::log1p, Stan's log1p's value for x >= -1, its check left to stock's own check of beta; before,
      ////  stan::math::log1p, kept)
      // const double log1p_inv_beta_of_a_scalar
      //     = beta_is_a_scalar ? stan::math::log1p(stan::math::inv(beta_o.number)) : 0.0;
      // const double log1p_beta_of_a_scalar = beta_is_a_scalar ? stan::math::log1p(beta_o.number) : 0.0;
      const double log1p_inv_beta_of_a_scalar = beta_is_a_scalar ? std::log1p(stan::math::inv(beta_o.number)) : 0.0;
      const double log1p_beta_of_a_scalar = beta_is_a_scalar ? std::log1p(beta_o.number) : 0.0;
      const double lambda_of_two_scalars
          = (alpha_is_a_scalar && beta_is_a_scalar)
                ? alpha_o.number / beta_o.number - alpha_o.number / (1 + beta_o.number)
                : 0.0;
      //// (cut FWP1-FW, normal_lccdf.hpp's element form: one column of vars that can take its partials in the forward
      ////  (the operand's own test): each row's partial goes into the block's gradient in the forward, the chunk's rows
      ////  assigned where first written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(alpha_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& the_column = alpha_has_vars ? alpha_o : beta_o;
            if (the_column.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &the_column;
                  the_column.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      double* const gradient_of_the_column = column_added_in_the_forward != nullptr ? column_added_in_the_forward->block_gradient : nullptr;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long c = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, c);
            fill_the_rows_of(beta_o, beta, s, c);
            //// (cut FWP1-FW: the rows assigned where first written in the gradient, else zeroed by the same call and added)
            const bool the_rows_are_assigned = gradient_of_the_column != nullptr && stan::math::internal::nicostan_zero_the_nuisance_gradient_first_written<true>(stan::math::internal::nicostan_nuisance_block_of_this_chain(), gradient_of_the_column + s, c);
            for (long i = s; i < s + c; i++) {
                  const int n_i = n_vec[i];
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  //// (Stan's checks: n nonnegative, alpha and beta positive finite)
                  every_row_checks = every_row_checks && n_i >= 0 && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(beta_dbl) && beta_dbl > 0;
                  //// (cut LP1 d b: a row that fails Stan's checks takes no maths, so binomial_coefficient_log's own checks
                  ////  never throw before Stan's checks throw Stan's message)
                  if (!every_row_checks) continue;
                  double log1p_inv_beta = log1p_inv_beta_of_a_scalar;
                  double log1p_beta = log1p_beta_of_a_scalar;
                  if constexpr (!beta_is_a_scalar) {
                        //// (cut LP1 d: std::log1p, as above; before, stan::math::log1p, kept)
                        // log1p_inv_beta = stan::math::log1p(stan::math::inv(beta_dbl));
                        // log1p_beta = stan::math::log1p(beta_dbl);
                        log1p_inv_beta = std::log1p(stan::math::inv(beta_dbl));
                        log1p_beta = std::log1p(beta_dbl);
                  }
                  if constexpr (include_summand<propto, T_shape>::value) {
                        if (n_i != 0) {
                              logp += stan::math::binomial_coefficient_log(n_i + alpha_dbl - 1.0, alpha_dbl - 1.0);
                        }
                  }
                  logp -= alpha_dbl * log1p_inv_beta + n_i * log1p_beta;
                  //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in
                  ////  the reverse, from the lines below)
                  if (alpha_takes_it_here) {
                        const double digamma_alpha
                            = alpha_is_a_scalar ? digamma_alpha_of_a_scalar : stan::math::digamma(alpha_dbl);
                        alpha_o.take_the_partial(i, stan::math::digamma(alpha_dbl + n_i) - digamma_alpha
                                                        - log1p_inv_beta);
                  }
                  if (beta_takes_it_here) {
                        const double lambda_m_alpha_over_1p_beta
                            = (alpha_is_a_scalar && beta_is_a_scalar)
                                  ? lambda_of_two_scalars
                                  : alpha_dbl / beta_dbl - alpha_dbl / (1 + beta_dbl);
                        beta_o.take_the_partial(i, lambda_m_alpha_over_1p_beta - n_i / (beta_dbl + 1.0));
                  }
                  //// (cut FWP1-FW: the one column's own partial of the row into the block's gradient, Stan's lines above)
                  if (gradient_of_the_column != nullptr) {
                        double partial_of_the_row;
                        if (column_added_in_the_forward == &alpha_o) {
                              const double digamma_alpha = alpha_is_a_scalar ? digamma_alpha_of_a_scalar : stan::math::digamma(alpha_dbl);
                              partial_of_the_row = stan::math::digamma(alpha_dbl + n_i) - digamma_alpha - log1p_inv_beta;
                        } else {
                              const double lambda_m_alpha_over_1p_beta = (alpha_is_a_scalar && beta_is_a_scalar)
                                                                             ? lambda_of_two_scalars
                                                                             : alpha_dbl / beta_dbl - alpha_dbl / (1 + beta_dbl);
                              partial_of_the_row = lambda_m_alpha_over_1p_beta - n_i / (beta_dbl + 1.0);
                        }
                        if (the_rows_are_assigned) gradient_of_the_column[i] = partial_of_the_row; else gradient_of_the_column[i] += partial_of_the_row;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of neg_binomial_lpmf, as the element loop above takes them (prim/prob/neg_binomial_lpmf.hpp
            ////  :110-116): digamma(alpha + n) - digamma(alpha) - log1p(1 / beta) for alpha, alpha / beta - alpha / (1 +
            ////  beta) - n / (beta + 1) for beta; the counts read where they are, one pointer and one number held, as
            ////  poisson_log_lpmf.hpp :166-200; the operands' values from their own records)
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

                  const operand_run_by_chunks& alpha_r = operands[0];
                  const operand_run_by_chunks& beta_r = operands[1];
                  double* const alpha_room = rooms[0];
                  double* const beta_room = rooms[1];
                  //// (cut EX4: a scalar alpha's digamma and a scalar beta's log1p(inv(beta)) once, as stock's
                  ////  digamma_alpha and log1p_inv_beta, sized to their operand, prim/prob/neg_binomial_lpmf.hpp :69-82)
                  const double digamma_alpha_of_a_scalar
                      = (alpha_room != nullptr && !alpha_r.is_a_column) ? stan::math::digamma(alpha_r.value(s)) : 0.0;
                  const double log1p_inv_beta_of_a_scalar
                      = (alpha_room != nullptr && !beta_r.is_a_column) ? stan::math::log1p(stan::math::inv(beta_r.value(s))) : 0.0;
                  for (long i = s; i < s + m; i++) {
                        const double n_i = static_cast<double>(n_data != nullptr ? n_data[i] : n_one);
                        const double alpha_dbl = alpha_r.value(i);
                        const double beta_dbl = beta_r.value(i);
                        if (alpha_room != nullptr) {
                              // alpha_room[i - s] = stan::math::digamma(alpha_dbl + n_i) - stan::math::digamma(alpha_dbl)
                              //                     - stan::math::log1p(stan::math::inv(beta_dbl));
                              alpha_room[i - s] = stan::math::digamma(alpha_dbl + n_i)
                                                  - (alpha_r.is_a_column ? stan::math::digamma(alpha_dbl) : digamma_alpha_of_a_scalar)
                                                  - (beta_r.is_a_column ? stan::math::log1p(stan::math::inv(beta_dbl)) : log1p_inv_beta_of_a_scalar);
                        }
                        if (beta_room != nullptr) {
                              beta_room[i - s] = alpha_dbl / beta_dbl - alpha_dbl / (1 + beta_dbl) - n_i / (beta_dbl + 1.0);
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
