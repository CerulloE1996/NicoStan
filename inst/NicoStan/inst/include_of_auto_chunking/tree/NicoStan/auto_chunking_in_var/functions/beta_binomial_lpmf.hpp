#pragma once
//// beta_binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_binomial_lpmf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the VectorBuilders Stan makes (a VectorBuilder of scalars
//// only is Stan's one number, made once here as there). The forward runs the value and each row's partials chunk by
//// chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data n and N are read
//// in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD11: streaming vari node for beta_binomial_lpmf(n_const, N_const, alpha_held, beta_scalar) over a
////  pure-numbers held alpha DAG, Task 20b: 10 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_binomial_lpmf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const int* const N_ptr_;
      const int N_scalar_;
      const double beta_val_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_beta_binomial_lpmf_alpha(const double value,
                                                const long alpha_place,
                                                const long R,
                                                const long rows_of_a_chunk,
                                                const int* const n_ptr,
                                                const int n_scalar,
                                                const int* const N_ptr,
                                                const int N_scalar,
                                                const double beta_val,
                                                stan::math::vari* const beta_vi,
                                                const double d_beta)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            N_ptr_(N_ptr),
            N_scalar_(N_scalar),
            beta_val_(beta_val),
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
            const double beta_v = beta_val_;
            const int n_sc = n_scalar_;
            const int N_sc = N_scalar_;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_k = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const int N_k = N_ptr_ != nullptr ? N_ptr_[b + k] : N_sc;
                                                         const double a_k = vals[k];
                                                         const double dg_diff = stan::math::digamma(a_k + beta_v) - stan::math::digamma(N_k + a_k + beta_v);
                                                         adjs[k] = seed * (stan::math::digamma(n_k + a_k) + dg_diff - stan::math::digamma(a_k));
                                                   }
                                             });

      }

};

//// (cut SD20: streaming vari node for beta_binomial_lpmf(n_const, N_const, alpha_scalar, beta_held) over a
////  pure-numbers held beta DAG, Task 20b: 10 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_binomial_lpmf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const int* const N_ptr_;
      const int N_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_beta_binomial_lpmf_beta(const double value,
                                               const long beta_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const int* const n_ptr,
                                               const int n_scalar,
                                               const int* const N_ptr,
                                               const int N_scalar,
                                               const double alpha_val,
                                               stan::math::vari* const alpha_vi,
                                               const double d_alpha)
          : stan::math::vari(value),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            N_ptr_(N_ptr),
            N_scalar_(N_scalar),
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
            const int N_sc = N_scalar_;
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_k = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const int N_k = N_ptr_ != nullptr ? N_ptr_[b + k] : N_sc;
                                                         const double b_k = vals[k];
                                                         const double dg_diff = stan::math::digamma(alpha_v + b_k) - stan::math::digamma(N_k + alpha_v + b_k);
                                                         adjs[k] = seed * (stan::math::digamma(N_k - n_k + b_k) + dg_diff - stan::math::digamma(b_k));
                                                   }
                                             });

      }

};

//// (cut SD28: TH2 streaming vari node for beta_binomial_lpmf(n_const, N_const, alpha_held, beta_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_binomial_lpmf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const int* const N_ptr_;
      const int N_scalar_;

      node_of_streamed_beta_binomial_lpmf_alpha_beta(const double value,
                                                     const long alpha_place,
                                                     const long beta_place,
                                                     const long R,
                                                     const long rows_of_a_chunk,
                                                     const int* const n_ptr,
                                                     const int n_scalar,
                                                     const int* const N_ptr,
                                                     const int N_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            N_ptr_(N_ptr),
            N_scalar_(N_scalar) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            const int* const n_ptr = n_ptr_;
            const int n_sc = n_scalar_;
            const int* const N_ptr = N_ptr_;
            const int N_sc = N_scalar_;
            const auto on_chunk = [seed, n_ptr, n_sc, N_ptr, N_sc](const long b,
                                                                   const long m,
                                                                   const double* const alpha_vals,
                                                                   double* const alpha_adjs,
                                                                   const double* const beta_vals,
                                                                   double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                        const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                        const double a_k = alpha_vals[k];
                        const double b_k = beta_vals[k];
                        const double dg_diff = stan::math::digamma(a_k + b_k) - stan::math::digamma(N_k + a_k + b_k);
                        alpha_adjs[k] = seed * (stan::math::digamma(n_k + a_k) + dg_diff - stan::math::digamma(a_k));
                        beta_adjs[k] = seed * (stan::math::digamma(N_k - n_k + b_k) + dg_diff - stan::math::digamma(b_k));
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_n, typename T_N, typename T_size1, typename T_size2>
stan::return_type_t<T_size1, T_size2> beta_binomial_lpmf_by_chunks(const T_n& n,
                                                                   const T_N& N,
                                                                   const T_size1& alpha,
                                                                   const T_size2& beta) {

      using stan::math::binomial_coefficient_log;
      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lbeta;
      static constexpr const char* function = "beta_binomial_lpmf";
      stan::math::check_consistent_sizes(function, "Successes variable", n, "Population size parameter", N,
                                         "First prior sample size parameter", alpha,
                                         "Second prior sample size parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, N, alpha, beta));
      //// (cut SD11: Task 20b O(chunk_size) streaming path for beta_binomial_lpmf(n_const, N_const, alpha_held, beta_scalar))
      constexpr bool sd11_n_is_scalar = std::is_integral<std::decay_t<T_n>>::value;
      constexpr bool sd11_n_is_vec_int = std::is_same<std::decay_t<T_n>, std::vector<int>>::value;
      constexpr bool sd11_N_is_scalar = std::is_integral<std::decay_t<T_N>>::value;
      constexpr bool sd11_N_is_vec_int = std::is_same<std::decay_t<T_N>, std::vector<int>>::value;
      if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                    && (sd11_N_is_scalar || sd11_N_is_vec_int)
                    && !stan::is_constant_all<T_size1>::value && !stan::is_stan_scalar<std::decay_t<T_size1>>::value
                    && stan::is_stan_scalar<std::decay_t<T_size2>>::value) {
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            const bool N_persists = [&]() -> bool {
                  if constexpr (sd11_N_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(N.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&N)
                               && !::nico::auto_chunking::is_on_the_stack(N.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && N_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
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
                  const int* const N_ptr = [&]() -> const int* {
                        if constexpr (sd11_N_is_scalar) {
                              return nullptr;
                        } else {
                              return N.data();
                        }
                  }();
                  const int N_sc = [&]() -> int {
                        if constexpr (sd11_N_is_scalar) {
                              return static_cast<int>(N);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd11_beta_has_vars = !stan::is_constant_all<T_size2>::value;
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
                  const double digamma_beta = (sd11_beta_has_vars && beta_ok) ? digamma(beta_val) : 0.0;
                  constexpr bool sd11_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_beta = 0.0;
                  bool every_row_checks = beta_ok;
                  bool an_n_is_out_of_range = false;
                  bool has_bad_N = false;
                  int first_bad_N = 0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = beta_ok;
                                                             bool chunk_out_of_range = false;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                                                                   if (N_k < 0) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_N) {
                                                                               has_bad_N = true;
                                                                               first_bad_N = N_k;
                                                                         }
                                                                   }
                                                                   if (!(std::isfinite(vals[k]) && vals[k] > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_alpha) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = vals[k];
                                                                         }
                                                                   }
                                                                   if (n_k < 0 || n_k > N_k) {
                                                                         chunk_out_of_range = true;
                                                                   }
                                                             }
                                                             if (chunk_out_of_range) {
                                                                   an_n_is_out_of_range = true;
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if (chunk_out_of_range || an_n_is_out_of_range) {
                                                                   return;
                                                             }
                                                             double chunk_lp = 0.0;
                                                             double chunk_d_beta = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                                                                   const double a_k = vals[k];
                                                                   if constexpr (sd11_const_summand) {
                                                                         chunk_lp += binomial_coefficient_log(N_k, n_k);
                                                                   }
                                                                   chunk_lp += lbeta(n_k + a_k, N_k - n_k + beta_val) - lbeta(a_k, beta_val);
                                                                   if constexpr (sd11_beta_has_vars) {
                                                                         const double dg_diff = digamma(a_k + beta_val) - digamma(N_k + a_k + beta_val);
                                                                         chunk_d_beta += digamma(N_k - n_k + beta_val) + dg_diff - digamma_beta;
                                                                   }
                                                             }
                                                             logp += chunk_lp;
                                                             if constexpr (sd11_beta_has_vars) {
                                                                   d_beta += chunk_d_beta;
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_N) {
                                    stan::math::check_nonnegative(function, "Population size parameter", first_bad_N);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "First prior sample size parameter", first_bad_alpha);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Second prior sample size parameter", beta_val);
                              }
                        }
                        if (an_n_is_out_of_range) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        return stan::math::var(new node_of_streamed_beta_binomial_lpmf_alpha(logp,
                                                                                             held_place,
                                                                                             R,
                                                                                             stream_chunk,
                                                                                             n_ptr,
                                                                                             n_sc,
                                                                                             N_ptr,
                                                                                             N_sc,
                                                                                             beta_val,
                                                                                             beta_vi,
                                                                                             d_beta));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && (sd11_N_is_scalar || sd11_N_is_vec_int)
                           && stan::is_stan_scalar<std::decay_t<T_size1>>::value
                           && !stan::is_constant_all<T_size2>::value && !stan::is_stan_scalar<std::decay_t<T_size2>>::value) {
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            const bool N_persists = [&]() -> bool {
                  if constexpr (sd11_N_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(N.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&N)
                               && !::nico::auto_chunking::is_on_the_stack(N.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && n_persists && N_persists && can_stream_pure_numbers_held_operand(beta, R, held_place)) {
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
                  const int* const N_ptr = [&]() -> const int* {
                        if constexpr (sd11_N_is_scalar) {
                              return nullptr;
                        } else {
                              return N.data();
                        }
                  }();
                  const int N_sc = [&]() -> int {
                        if constexpr (sd11_N_is_scalar) {
                              return static_cast<int>(N);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd20_alpha_has_vars = !stan::is_constant_all<T_size1>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd20_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd20_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double digamma_alpha = (sd20_alpha_has_vars && alpha_ok) ? digamma(alpha_val) : 0.0;
                  constexpr bool sd20_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool an_n_is_out_of_range = false;
                  bool has_bad_N = false;
                  int first_bad_N = 0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = alpha_ok;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                                                                   if (N_k < 0) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_N) {
                                                                               has_bad_N = true;
                                                                               first_bad_N = N_k;
                                                                         }
                                                                   }
                                                                   if (!(std::isfinite(vals[k]) && vals[k] > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_beta) {
                                                                               has_bad_beta = true;
                                                                               first_bad_beta = vals[k];
                                                                         }
                                                                   }
                                                                   if (n_k < 0 || n_k > N_k) {
                                                                         an_n_is_out_of_range = true;
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                             }
                                                             if (!alpha_ok || has_bad_N || has_bad_beta || an_n_is_out_of_range) {
                                                                   return;
                                                             }
                                                             double chunk_lp = 0.0;
                                                             double chunk_d_alpha = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                                                                   const double b_k = vals[k];
                                                                   if constexpr (sd20_const_summand) {
                                                                         chunk_lp += binomial_coefficient_log(N_k, n_k);
                                                                   }
                                                                   chunk_lp += lbeta(n_k + alpha_val, N_k - n_k + b_k) - lbeta(alpha_val, b_k);
                                                                   if constexpr (sd20_alpha_has_vars) {
                                                                         const double dg_diff = digamma(alpha_val + b_k) - digamma(N_k + alpha_val + b_k);
                                                                         chunk_d_alpha += digamma(n_k + alpha_val) + dg_diff - digamma_alpha;
                                                                   }
                                                             }
                                                             logp += chunk_lp;
                                                             if constexpr (sd20_alpha_has_vars) {
                                                                   d_alpha += chunk_d_alpha;
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_N) {
                                    stan::math::check_nonnegative(function, "Population size parameter", first_bad_N);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "First prior sample size parameter", alpha_val);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Second prior sample size parameter", first_bad_beta);
                              }
                        }
                        if (an_n_is_out_of_range) {
                              return stan::math::var(stan::math::LOG_ZERO);
                        }
                        return stan::math::var(new node_of_streamed_beta_binomial_lpmf_beta(logp,
                                                                                            held_place,
                                                                                            R,
                                                                                            stream_chunk,
                                                                                            n_ptr,
                                                                                            n_sc,
                                                                                            N_ptr,
                                                                                            N_sc,
                                                                                            alpha_val,
                                                                                            alpha_vi,
                                                                                            d_alpha));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && (sd11_N_is_scalar || sd11_N_is_vec_int)
                           && !stan::is_constant_all<T_size1>::value && !stan::is_stan_scalar<std::decay_t<T_size1>>::value
                           && !stan::is_constant_all<T_size2>::value && !stan::is_stan_scalar<std::decay_t<T_size2>>::value) {
            //// (cut SD28: TH2 O(chunk_size) zero-scratch streaming path for beta_binomial_lpmf(n_const, N_const, alpha_held, beta_held))
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            const bool N_persists = [&]() -> bool {
                  if constexpr (sd11_N_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(N.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&N)
                               && !::nico::auto_chunking::is_on_the_stack(N.data());
                  }
            }();
            long alpha_place = -1;
            long beta_place = -1;
            if (R > 0 && n_persists && N_persists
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
                  const int* const N_ptr = [&]() -> const int* {
                        if constexpr (sd11_N_is_scalar) {
                              return nullptr;
                        } else {
                              return N.data();
                        }
                  }();
                  const int N_sc = [&]() -> int {
                        if constexpr (sd11_N_is_scalar) {
                              return static_cast<int>(N);
                        } else {
                              return 0;
                        }
                  }();
                  constexpr bool sd28_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  bool every_row_checks = true;
                  bool an_n_is_out_of_range = false;
                  bool has_bad_N = false;
                  int first_bad_N = 0;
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
                              const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                              const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if (N_k < 0) {
                                    chunk_ok = false;
                                    if (!has_bad_N) {
                                          has_bad_N = true;
                                          first_bad_N = N_k;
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
                              if (n_k < 0 || n_k > N_k) {
                                    an_n_is_out_of_range = true;
                              }
                        }
                        if (!chunk_ok) {
                              every_row_checks = false;
                              return;
                        }
                        if (an_n_is_out_of_range) return;
                        double chunk_lp = 0.0;
                        for (long k = 0; k < m; k++) {
                              const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                              const int N_k = N_ptr != nullptr ? N_ptr[b + k] : N_sc;
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if constexpr (sd28_const_summand) {
                                    chunk_lp += binomial_coefficient_log(N_k, n_k);
                              }
                              chunk_lp += lbeta(n_k + a_k, N_k - n_k + b_k) - lbeta(a_k, b_k);
                        }
                        logp += chunk_lp;
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_N) {
                                    stan::math::check_nonnegative(function, "Population size parameter", first_bad_N);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "First prior sample size parameter", first_bad_alpha);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Second prior sample size parameter", first_bad_beta);
                              }
                        }
                        if (!an_n_is_out_of_range) {
                              if constexpr (!include_summand<propto, T_size1, T_size2>::value) {
                                    return 0.0;
                              }
                              return stan::math::var(new node_of_streamed_beta_binomial_lpmf_alpha_beta(logp,
                                                                                                        alpha_place,
                                                                                                        beta_place,
                                                                                                        R,
                                                                                                        stream_chunk,
                                                                                                        n_ptr,
                                                                                                        n_sc,
                                                                                                        N_ptr,
                                                                                                        N_sc));
                        }
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_N>()
          + bytes_of_a_row_of<T_size1>() + bytes_of_a_row_of<T_size2>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1: alpha, beta; n and N are integer data, read in place)
      operand_run_by_chunks o[2] = {operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& alpha_o = o[0];
      operand_run_by_chunks& beta_o = o[1];
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_size1>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_size2>::value;
      constexpr bool n_is_a_number = std::is_integral<std::decay_t<T_n>>::value;
      constexpr bool N_is_a_number = std::is_integral<std::decay_t<T_N>>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (n_is_a_number) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      auto N_at = [&](const long i) -> int {
            if constexpr (N_is_a_number) {
                  return N;
            } else {
                  return N.data()[i];
            }
      };
      if constexpr (!include_summand<propto, T_size1, T_size2>::value) {
            return 0.0;
      }
      //// (Stan's VectorBuilders whose operands are all scalars: one number each, made once, here only when those
      ////  scalars pass Stan's checks; a scalar that fails them fails every row, and Stan's checks throw)
      const bool alpha_is_a_number = !alpha_o.is_a_column;
      const bool beta_is_a_number = !beta_o.is_a_column;
      const double a0 = alpha_o.number;
      const double b0 = beta_o.number;
      const bool a0_checks = std::isfinite(a0) && a0 > 0;
      const bool b0_checks = std::isfinite(b0) && b0 > 0;
      double normalizing_constant_once = 0.0;
      if constexpr (include_summand<propto>::value && n_is_a_number && N_is_a_number) {
            if (N_at(0) >= 0 && n_at(0) >= 0 && n_at(0) <= N_at(0)) {
                  normalizing_constant_once = binomial_coefficient_log(N_at(0), n_at(0));
            }
      }
      const bool alpha_beta_are_numbers = alpha_is_a_number && beta_is_a_number;
      const bool once_ab = alpha_beta_are_numbers && a0_checks && b0_checks;
      const double lbeta_denominator_once = once_ab ? lbeta(a0, b0) : 0.0;
      const double digamma_alpha_plus_beta_once = once_ab ? digamma(a0 + b0) : 0.0;
      const bool N_alpha_beta_are_numbers = N_is_a_number && alpha_beta_are_numbers;
      const double digamma_diff_once = (N_alpha_beta_are_numbers && once_ab && N_at(0) >= 0)
                                           ? digamma_alpha_plus_beta_once - digamma(N_at(0) + a0 + b0)
                                           : 0.0;
      const bool n_alpha_are_numbers = n_is_a_number && alpha_is_a_number;
      double digamma_n_plus_alpha_once = 0.0;
      double digamma_alpha_once = 0.0;
      double digamma_beta_once = 0.0;
      if constexpr (alpha_has_vars) {
            if (n_alpha_are_numbers && a0_checks && n_at(0) >= 0) digamma_n_plus_alpha_once = digamma(n_at(0) + a0);
            if (alpha_is_a_number && a0_checks) digamma_alpha_once = digamma(a0);
      }
      if constexpr (beta_has_vars) {
            if (beta_is_a_number && b0_checks) digamma_beta_once = digamma(b0);
      }
      double logp = 0.0;
      bool every_row_checks = true;
      bool an_n_is_out_of_range = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const int N_i = N_at(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: N nonnegative; alpha, beta positive finite; a row out of bounds takes no maths)
                  if (!(N_i >= 0 && std::isfinite(alpha_i) && alpha_i > 0 && std::isfinite(beta_i) && beta_i > 0)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's n < 0 or n > N: the log density is LOG_ZERO)
                  if (n_i < 0 || n_i > N_i) {
                        an_n_is_out_of_range = true;
                        continue;
                  }
                  //// (Stan's last loop: logp += normalizing_constant[i]; logp += lbeta_diff[i])
                  if constexpr (include_summand<propto>::value) {
                        logp += (n_is_a_number && N_is_a_number) ? normalizing_constant_once
                                                                 : binomial_coefficient_log(N_i, n_i);
                  }
                  const double lbeta_denominator = alpha_beta_are_numbers ? lbeta_denominator_once
                                                                          : lbeta(alpha_i, beta_i);
                  logp += lbeta(n_i + alpha_i, N_i - n_i + beta_i) - lbeta_denominator;
                  const double digamma_alpha_plus_beta = alpha_beta_are_numbers ? digamma_alpha_plus_beta_once
                                                                                : digamma(alpha_i + beta_i);
                  const double digamma_diff = N_alpha_beta_are_numbers
                                                  ? digamma_diff_once
                                                  : digamma_alpha_plus_beta - digamma(N_i + alpha_i + beta_i);
                  if constexpr (alpha_has_vars) {
                        const double digamma_n_plus_alpha = n_alpha_are_numbers ? digamma_n_plus_alpha_once
                                                                                : digamma(n_i + alpha_i);
                        const double digamma_alpha = alpha_is_a_number ? digamma_alpha_once : digamma(alpha_i);
                        alpha_o.take_the_partial(i, digamma_n_plus_alpha + digamma_diff - digamma_alpha);
                  }
                  if constexpr (beta_has_vars) {
                        const double digamma_beta = beta_is_a_number ? digamma_beta_once : digamma(beta_i);
                        beta_o.take_the_partial(i, digamma(N_i - n_i + beta_i) + digamma_diff - digamma_beta);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Population size parameter", N);
            stan::math::check_positive_finite(function, "First prior sample size parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Second prior sample size parameter", stan::math::value_of(beta));
      }
      if (an_n_is_out_of_range) {
            //// (Stan's ops_partials.build(LOG_ZERO): the value LOG_ZERO, every partial zero)
            return stan::math::var(stan::math::LOG_ZERO);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
