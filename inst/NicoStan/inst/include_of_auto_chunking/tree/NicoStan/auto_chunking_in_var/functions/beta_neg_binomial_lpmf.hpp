#pragma once
//// beta_neg_binomial_lpmf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_neg_binomial_lpmf.hpp, term for term and in its order (Stan's
//// one loop over the rows, each term worked out in that row as Stan does). The forward runs the value and each row's
//// partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. The integer data
//// n is read in place, never stored and never in the reverse. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD11: streaming vari node for beta_neg_binomial_lpmf(n_const, r_held, alpha_scalar, beta_scalar) over a
////  pure-numbers held r DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_neg_binomial_lpmf_r final : public stan::math::vari {

public:
      const long r_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double alpha_val_;
      const double beta_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_beta_neg_binomial_lpmf_r(const double value,
                                                const long r_place,
                                                const long R,
                                                const long rows_of_a_chunk,
                                                const int* const n_ptr,
                                                const int n_scalar,
                                                const double alpha_val,
                                                const double beta_val,
                                                stan::math::vari* const alpha_vi,
                                                const double d_alpha,
                                                stan::math::vari* const beta_vi,
                                                const double d_beta)
          : stan::math::vari(value),
            r_place_(r_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            alpha_val_(alpha_val),
            beta_val_(beta_val),
            alpha_vi_(alpha_vi),
            d_alpha_(d_alpha),
            beta_vi_(beta_vi),
            d_beta_(d_beta) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (alpha_vi_ != nullptr) {
                  alpha_vi_->adj_ += seed * d_alpha_;
            }
            if (beta_vi_ != nullptr) {
                  beta_vi_->adj_ += seed * d_beta_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double alpha_v = alpha_val_;
            const double beta_v = beta_val_;
            const int n_sc = n_scalar_;
            stream_pure_numbers_held_reverse(r_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_k = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const double r_k = vals[k];
                                                         const double dg_all = stan::math::digamma(n_k + r_k + alpha_v + beta_v);
                                                         const double dg_ra = stan::math::digamma(r_k + alpha_v);
                                                         adjs[k] = seed * (stan::math::digamma(n_k + r_k) - dg_all - (stan::math::digamma(r_k) - dg_ra));
                                                   }
                                             });

      }

};

//// (cut SD20: streaming vari node for beta_neg_binomial_lpmf(n_const, r_scalar, alpha_scalar, beta_held) over a
////  pure-numbers held beta DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_neg_binomial_lpmf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double r_val_;
      const double alpha_val_;
      stan::math::vari* const r_vi_;
      const double d_r_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_beta_neg_binomial_lpmf_beta(const double value,
                                                   const long beta_place,
                                                   const long R,
                                                   const long rows_of_a_chunk,
                                                   const int* const n_ptr,
                                                   const int n_scalar,
                                                   const double r_val,
                                                   const double alpha_val,
                                                   stan::math::vari* const r_vi,
                                                   const double d_r,
                                                   stan::math::vari* const alpha_vi,
                                                   const double d_alpha)
          : stan::math::vari(value),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            r_val_(r_val),
            alpha_val_(alpha_val),
            r_vi_(r_vi),
            d_r_(d_r),
            alpha_vi_(alpha_vi),
            d_alpha_(d_alpha) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (r_vi_ != nullptr) {
                  r_vi_->adj_ += seed * d_r_;
            }
            if (alpha_vi_ != nullptr) {
                  alpha_vi_->adj_ += seed * d_alpha_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double r_v = r_val_;
            const double alpha_v = alpha_val_;
            const int n_sc = n_scalar_;
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_k = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const double b_k = vals[k];
                                                         adjs[k] = seed * (stan::math::digamma(alpha_v + b_k)
                                                                           - stan::math::digamma(n_k + r_v + alpha_v + b_k)
                                                                           + stan::math::digamma(n_k + b_k)
                                                                           - stan::math::digamma(b_k));
                                                   }
                                             });

      }

};

//// (cut SD21: streaming vari node for beta_neg_binomial_lpmf(n_const, r_scalar, alpha_held, beta_scalar) over a
////  pure-numbers held alpha DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_neg_binomial_lpmf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double r_val_;
      const double beta_val_;
      stan::math::vari* const r_vi_;
      const double d_r_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_beta_neg_binomial_lpmf_alpha(const double value,
                                                    const long alpha_place,
                                                    const long R,
                                                    const long rows_of_a_chunk,
                                                    const int* const n_ptr,
                                                    const int n_scalar,
                                                    const double r_val,
                                                    const double beta_val,
                                                    stan::math::vari* const r_vi,
                                                    const double d_r,
                                                    stan::math::vari* const beta_vi,
                                                    const double d_beta)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            r_val_(r_val),
            beta_val_(beta_val),
            r_vi_(r_vi),
            d_r_(d_r),
            beta_vi_(beta_vi),
            d_beta_(d_beta) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (r_vi_ != nullptr) {
                  r_vi_->adj_ += seed * d_r_;
            }
            if (beta_vi_ != nullptr) {
                  beta_vi_->adj_ += seed * d_beta_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double r_v = r_val_;
            const double beta_v = beta_val_;
            const int n_sc = n_scalar_;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const int n_k = n_ptr_ != nullptr ? n_ptr_[b + k] : n_sc;
                                                         const double a_k = vals[k];
                                                         const double dg_all = stan::math::digamma(n_k + r_v + a_k + beta_v);
                                                         const double dg_ra = stan::math::digamma(r_v + a_k);
                                                         adjs[k] = seed * ((-dg_all - (stan::math::digamma(a_k) - dg_ra)) + stan::math::digamma(a_k + beta_v));
                                                   }
                                             });

      }

};

//// (cut SD30: TH2 streaming vari node for beta_neg_binomial_lpmf(n_const, r_scalar, alpha_held, beta_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_neg_binomial_lpmf_alpha_beta final : public stan::math::vari {

public:
      const long alpha_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double r_val_;
      stan::math::vari* const r_vi_;
      const double d_r_;

      node_of_streamed_beta_neg_binomial_lpmf_alpha_beta(const double value,
                                                         const long alpha_place,
                                                         const long beta_place,
                                                         const long R,
                                                         const long rows_of_a_chunk,
                                                         const int* const n_ptr,
                                                         const int n_scalar,
                                                         const double r_val,
                                                         stan::math::vari* const r_vi,
                                                         const double d_r)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            beta_place_(beta_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            r_val_(r_val),
            r_vi_(r_vi),
            d_r_(d_r) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (r_vi_ != nullptr) {
                  r_vi_->adj_ += seed * d_r_;
            }
            const int* const n_ptr = n_ptr_;
            const int n_sc = n_scalar_;
            const double r_v = r_val_;
            const auto on_chunk = [seed, n_ptr, n_sc, r_v](const long b,
                                                           const long m,
                                                           const double* const alpha_vals,
                                                           double* const alpha_adjs,
                                                           const double* const beta_vals,
                                                           double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                        const double a_k = alpha_vals[k];
                        const double b_k = beta_vals[k];
                        const double dg_all = stan::math::digamma(n_k + r_v + a_k + b_k);
                        const double dg_ab = stan::math::digamma(a_k + b_k);
                        alpha_adjs[k] = seed * ((-dg_all - (stan::math::digamma(a_k) - stan::math::digamma(r_v + a_k))) + dg_ab);
                        beta_adjs[k] = seed * (dg_ab - dg_all + stan::math::digamma(n_k + b_k) - stan::math::digamma(b_k));
                  }
            };
            stream_pure_numbers_two_held_reverse(alpha_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD33: TH2 streaming vari node for beta_neg_binomial_lpmf(n_const, r_held, alpha_held, beta_scalar) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_neg_binomial_lpmf_r_alpha final : public stan::math::vari {

public:
      const long r_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double beta_val_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_beta_neg_binomial_lpmf_r_alpha(const double value,
                                                      const long r_place,
                                                      const long alpha_place,
                                                      const long R,
                                                      const long rows_of_a_chunk,
                                                      const int* const n_ptr,
                                                      const int n_scalar,
                                                      const double beta_val,
                                                      stan::math::vari* const beta_vi,
                                                      const double d_beta)
          : stan::math::vari(value),
            r_place_(r_place),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            n_ptr_(n_ptr),
            n_scalar_(n_scalar),
            beta_val_(beta_val),
            beta_vi_(beta_vi),
            d_beta_(d_beta) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (beta_vi_ != nullptr) {
                  beta_vi_->adj_ += seed * d_beta_;
            }
            const int* const n_ptr = n_ptr_;
            const int n_sc = n_scalar_;
            const double beta_v = beta_val_;
            const auto on_chunk = [seed, n_ptr, n_sc, beta_v](const long b,
                                                              const long m,
                                                              const double* const r_vals,
                                                              double* const r_adjs,
                                                              const double* const alpha_vals,
                                                              double* const alpha_adjs) {
                  for (long k = 0; k < m; k++) {
                        const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                        const double r_k = r_vals[k];
                        const double a_k = alpha_vals[k];
                        const double dg_all = stan::math::digamma(n_k + r_k + a_k + beta_v);
                        const double dg_ra = stan::math::digamma(r_k + a_k);
                        r_adjs[k] = seed * (stan::math::digamma(n_k + r_k) - dg_all - (stan::math::digamma(r_k) - dg_ra));
                        alpha_adjs[k] = seed * ((-dg_all - (stan::math::digamma(a_k) - dg_ra)) + stan::math::digamma(a_k + beta_v));
                  }
            };
            stream_pure_numbers_two_held_reverse(r_place_, alpha_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD33: TH2 streaming vari node for beta_neg_binomial_lpmf(n_const, r_held, alpha_scalar, beta_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_neg_binomial_lpmf_r_beta final : public stan::math::vari {

public:
      const long r_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const int* const n_ptr_;
      const int n_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_beta_neg_binomial_lpmf_r_beta(const double value,
                                                     const long r_place,
                                                     const long beta_place,
                                                     const long R,
                                                     const long rows_of_a_chunk,
                                                     const int* const n_ptr,
                                                     const int n_scalar,
                                                     const double alpha_val,
                                                     stan::math::vari* const alpha_vi,
                                                     const double d_alpha)
          : stan::math::vari(value),
            r_place_(r_place),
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
            const int* const n_ptr = n_ptr_;
            const int n_sc = n_scalar_;
            const double alpha_v = alpha_val_;
            const auto on_chunk = [seed, n_ptr, n_sc, alpha_v](const long b,
                                                               const long m,
                                                               const double* const r_vals,
                                                               double* const r_adjs,
                                                               const double* const beta_vals,
                                                               double* const beta_adjs) {
                  for (long k = 0; k < m; k++) {
                        const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                        const double r_k = r_vals[k];
                        const double b_k = beta_vals[k];
                        const double dg_all = stan::math::digamma(n_k + r_k + alpha_v + b_k);
                        const double dg_ra = stan::math::digamma(r_k + alpha_v);
                        r_adjs[k] = seed * (stan::math::digamma(n_k + r_k) - dg_all - (stan::math::digamma(r_k) - dg_ra));
                        beta_adjs[k] = seed * (stan::math::digamma(alpha_v + b_k) - dg_all + stan::math::digamma(n_k + b_k) - stan::math::digamma(b_k));
                  }
            };
            stream_pure_numbers_two_held_reverse(r_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_n, typename T_r, typename T_alpha, typename T_beta>
stan::return_type_t<T_r, T_alpha, T_beta> beta_neg_binomial_lpmf_by_chunks(const T_n& n,
                                                                           const T_r& r,
                                                                           const T_alpha& alpha,
                                                                           const T_beta& beta) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lbeta;
      using stan::math::lgamma;
      static constexpr const char* function = "beta_neg_binomial_lpmf";
      stan::math::check_consistent_sizes(function, "Failures variable", n, "Number of successes parameter", r,
                                         "Prior success parameter", alpha, "Prior failure parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(n, r, alpha, beta));
      //// (cut SD11: Task 20b O(chunk_size) streaming path for beta_neg_binomial_lpmf(n_const, r_held, alpha_scalar, beta_scalar))
      constexpr bool sd11_n_is_scalar = std::is_integral<std::decay_t<T_n>>::value;
      constexpr bool sd11_n_is_vec_int = std::is_same<std::decay_t<T_n>, std::vector<int>>::value;
      if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                    && !stan::is_constant_all<T_r>::value && !stan::is_stan_scalar<std::decay_t<T_r>>::value
                    && stan::is_stan_scalar<std::decay_t<T_alpha>>::value
                    && stan::is_stan_scalar<std::decay_t<T_beta>>::value) {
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
            if (R > 0 && n_persists && can_stream_pure_numbers_held_operand(r, R, held_place)) {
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
                  constexpr bool sd11_alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
                  constexpr bool sd11_beta_has_vars = !stan::is_constant_all<T_beta>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd11_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd11_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd11_alpha_has_vars || sd11_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              if constexpr (sd11_alpha_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                              }
                              if constexpr (sd11_beta_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                              }
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  const double lgamma_beta = beta_ok ? lgamma(beta_val) : 0.0;
                  const double digamma_alpha = (sd11_alpha_has_vars && alpha_ok) ? digamma(alpha_val) : 0.0;
                  const double digamma_beta = (sd11_beta_has_vars && beta_ok) ? digamma(beta_val) : 0.0;
                  const double digamma_alpha_beta
                      = ((sd11_alpha_has_vars || sd11_beta_has_vars) && alpha_ok && beta_ok) ? digamma(alpha_val + beta_val) : 0.0;
                  constexpr bool sd11_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_alpha = 0.0;
                  double d_beta = 0.0;
                  bool every_row_checks = alpha_ok && beta_ok;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_r = false;
                  double first_bad_r = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = alpha_ok && beta_ok;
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
                                                                         if (!has_bad_r) {
                                                                               has_bad_r = true;
                                                                               first_bad_r = vals[k];
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_lp = 0.0;
                                                             double chunk_d_alpha = 0.0;
                                                             double chunk_d_beta = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const double r_k = vals[k];
                                                                   if constexpr (sd11_const_summand) {
                                                                         chunk_lp -= lgamma(n_k + 1);
                                                                   }
                                                                   const double lb_den = lbeta(r_k, alpha_val);
                                                                   const double lg_num = lgamma(n_k + beta_val);
                                                                   const double lb_num = lbeta(n_k + r_k, alpha_val + beta_val);
                                                                   chunk_lp += lb_num + lg_num - lb_den - lgamma_beta;
                                                                   if constexpr (sd11_alpha_has_vars || sd11_beta_has_vars) {
                                                                         const double dg_all = digamma(n_k + r_k + alpha_val + beta_val);
                                                                         if constexpr (sd11_alpha_has_vars) {
                                                                               const double dg_ra = digamma(r_k + alpha_val);
                                                                               chunk_d_alpha += (-dg_all - (digamma_alpha - dg_ra)) + digamma_alpha_beta;
                                                                         }
                                                                         if constexpr (sd11_beta_has_vars) {
                                                                               chunk_d_beta += digamma_alpha_beta - dg_all + digamma(n_k + beta_val) - digamma_beta;
                                                                         }
                                                                   }
                                                             }
                                                             logp += chunk_lp;
                                                             if constexpr (sd11_alpha_has_vars) {
                                                                   d_alpha += chunk_d_alpha;
                                                             }
                                                             if constexpr (sd11_beta_has_vars) {
                                                                   d_beta += chunk_d_beta;
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (has_bad_r) {
                                    stan::math::check_positive_finite(function, "Number of successes parameter", first_bad_r);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Prior success parameter", alpha_val);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Prior failure parameter", beta_val);
                              }
                        }
                        return stan::math::var(new node_of_streamed_beta_neg_binomial_lpmf_r(logp,
                                                                                             held_place,
                                                                                             R,
                                                                                             stream_chunk,
                                                                                             n_ptr,
                                                                                             n_sc,
                                                                                             alpha_val,
                                                                                             beta_val,
                                                                                             alpha_vi,
                                                                                             d_alpha,
                                                                                             beta_vi,
                                                                                             d_beta));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && stan::is_stan_scalar<std::decay_t<T_r>>::value
                           && stan::is_stan_scalar<std::decay_t<T_alpha>>::value
                           && !stan::is_constant_all<T_beta>::value && !stan::is_stan_scalar<std::decay_t<T_beta>>::value) {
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
                  constexpr bool sd20_r_has_vars = !stan::is_constant_all<T_r>::value;
                  constexpr bool sd20_alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
                  const double r_val = static_cast<double>(stan::math::value_of(r));
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const r_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd20_r_has_vars) {
                              return r.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd20_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd20_r_has_vars || sd20_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd20_r_has_vars) note_outer_ptr_if_chunk_open(st, r_vi);
                              if constexpr (sd20_alpha_has_vars) note_outer_ptr_if_chunk_open(st, alpha_vi);
                        }
                  }
                  const bool r_ok = r_val > 0.0 && std::isfinite(r_val);
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double lbeta_r_alpha = (r_ok && alpha_ok) ? lbeta(r_val, alpha_val) : 0.0;
                  const double digamma_r = (sd20_r_has_vars && r_ok) ? digamma(r_val) : 0.0;
                  const double digamma_alpha = (sd20_alpha_has_vars && alpha_ok) ? digamma(alpha_val) : 0.0;
                  const double digamma_r_alpha
                      = ((sd20_r_has_vars || sd20_alpha_has_vars) && r_ok && alpha_ok) ? digamma(r_val + alpha_val) : 0.0;
                  constexpr bool sd20_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_r = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = r_ok && alpha_ok;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = r_ok && alpha_ok;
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
                                                             double chunk_d_r = 0.0;
                                                             double chunk_d_alpha = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const double b_k = vals[k];
                                                                   if constexpr (sd20_const_summand) {
                                                                         chunk_lp -= lgamma(n_k + 1);
                                                                   }
                                                                   chunk_lp += lbeta(n_k + r_val, alpha_val + b_k) + lgamma(n_k + b_k) - lbeta_r_alpha - lgamma(b_k);
                                                                   if constexpr (sd20_r_has_vars || sd20_alpha_has_vars) {
                                                                         const double dg_all = digamma(n_k + r_val + alpha_val + b_k);
                                                                         if constexpr (sd20_r_has_vars) {
                                                                               chunk_d_r += digamma(n_k + r_val) - dg_all - (digamma_r - digamma_r_alpha);
                                                                         }
                                                                         if constexpr (sd20_alpha_has_vars) {
                                                                               chunk_d_alpha += (-dg_all - (digamma_alpha - digamma_r_alpha)) + digamma(alpha_val + b_k);
                                                                         }
                                                                   }
                                                             }
                                                             logp += chunk_lp;
                                                             if constexpr (sd20_r_has_vars) d_r += chunk_d_r;
                                                             if constexpr (sd20_alpha_has_vars) d_alpha += chunk_d_alpha;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (!r_ok) {
                                    stan::math::check_positive_finite(function, "Number of successes parameter", r_val);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Prior success parameter", alpha_val);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Prior failure parameter", first_bad_beta);
                              }
                        }
                        return stan::math::var(new node_of_streamed_beta_neg_binomial_lpmf_beta(logp,
                                                                                                held_place,
                                                                                                R,
                                                                                                stream_chunk,
                                                                                                n_ptr,
                                                                                                n_sc,
                                                                                                r_val,
                                                                                                alpha_val,
                                                                                                r_vi,
                                                                                                d_r,
                                                                                                alpha_vi,
                                                                                                d_alpha));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && stan::is_stan_scalar<std::decay_t<T_r>>::value
                           && !stan::is_constant_all<T_alpha>::value && !stan::is_stan_scalar<std::decay_t<T_alpha>>::value
                           && stan::is_stan_scalar<std::decay_t<T_beta>>::value) {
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
                  constexpr bool sd21_r_has_vars = !stan::is_constant_all<T_r>::value;
                  constexpr bool sd21_beta_has_vars = !stan::is_constant_all<T_beta>::value;
                  const double r_val = static_cast<double>(stan::math::value_of(r));
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const r_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_r_has_vars) {
                              return r.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd21_r_has_vars || sd21_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd21_r_has_vars) note_outer_ptr_if_chunk_open(st, r_vi);
                              if constexpr (sd21_beta_has_vars) note_outer_ptr_if_chunk_open(st, beta_vi);
                        }
                  }
                  const bool r_ok = r_val > 0.0 && std::isfinite(r_val);
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  const double lgamma_beta = beta_ok ? lgamma(beta_val) : 0.0;
                  const double digamma_r = (sd21_r_has_vars && r_ok) ? digamma(r_val) : 0.0;
                  const double digamma_beta = (sd21_beta_has_vars && beta_ok) ? digamma(beta_val) : 0.0;
                  constexpr bool sd21_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_r = 0.0;
                  double d_beta = 0.0;
                  bool every_row_checks = r_ok && beta_ok;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = r_ok && beta_ok;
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
                                                             double chunk_d_r = 0.0;
                                                             double chunk_d_beta = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                                                                   const double a_k = vals[k];
                                                                   if constexpr (sd21_const_summand) {
                                                                         chunk_lp -= lgamma(n_k + 1);
                                                                   }
                                                                   chunk_lp += lbeta(n_k + r_val, a_k + beta_val) + lgamma(n_k + beta_val) - lbeta(r_val, a_k) - lgamma_beta;
                                                                   if constexpr (sd21_r_has_vars || sd21_beta_has_vars) {
                                                                         const double dg_all = digamma(n_k + r_val + a_k + beta_val);
                                                                         if constexpr (sd21_r_has_vars) {
                                                                               chunk_d_r += digamma(n_k + r_val) - dg_all - (digamma_r - digamma(r_val + a_k));
                                                                         }
                                                                         if constexpr (sd21_beta_has_vars) {
                                                                               chunk_d_beta += digamma(a_k + beta_val) - dg_all + digamma(n_k + beta_val) - digamma_beta;
                                                                         }
                                                                   }
                                                             }
                                                             logp += chunk_lp;
                                                             if constexpr (sd21_r_has_vars) d_r += chunk_d_r;
                                                             if constexpr (sd21_beta_has_vars) d_beta += chunk_d_beta;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (!r_ok) {
                                    stan::math::check_positive_finite(function, "Number of successes parameter", r_val);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Prior success parameter", first_bad_alpha);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Prior failure parameter", beta_val);
                              }
                        }
                        return stan::math::var(new node_of_streamed_beta_neg_binomial_lpmf_alpha(logp,
                                                                                                 held_place,
                                                                                                 R,
                                                                                                 stream_chunk,
                                                                                                 n_ptr,
                                                                                                 n_sc,
                                                                                                 r_val,
                                                                                                 beta_val,
                                                                                                 r_vi,
                                                                                                 d_r,
                                                                                                 beta_vi,
                                                                                                 d_beta));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && stan::is_stan_scalar<std::decay_t<T_r>>::value
                           && !stan::is_constant_all<T_alpha>::value && !stan::is_stan_scalar<std::decay_t<T_alpha>>::value
                           && !stan::is_constant_all<T_beta>::value && !stan::is_stan_scalar<std::decay_t<T_beta>>::value) {
            //// (cut SD30: TH2 O(chunk_size) zero-scratch streaming path for beta_neg_binomial_lpmf(n_const, r_scalar, alpha_held, beta_held))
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
                  constexpr bool sd30_r_has_vars = !stan::is_constant_all<T_r>::value;
                  const double r_val = static_cast<double>(stan::math::value_of(r));
                  stan::math::vari* const r_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd30_r_has_vars) {
                              return r.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd30_r_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), r_vi);
                        }
                  }
                  const bool r_ok = r_val > 0.0 && std::isfinite(r_val);
                  const double digamma_r = (sd30_r_has_vars && r_ok) ? digamma(r_val) : 0.0;
                  constexpr bool sd30_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_r = 0.0;
                  bool every_row_checks = r_ok;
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
                        bool chunk_ok = r_ok;
                        for (long k = 0; k < m; k++) {
                              const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if (n_k < 0) {
                                    chunk_ok = false;
                                    if (!has_bad_n) {
                                          has_bad_n = true;
                                          first_bad_n = n_k;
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
                        double chunk_lp = 0.0;
                        double chunk_d_r = 0.0;
                        for (long k = 0; k < m; k++) {
                              const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                              const double a_k = alpha_vals[k];
                              const double b_k = beta_vals[k];
                              if constexpr (sd30_const_summand) {
                                    chunk_lp -= lgamma(n_k + 1);
                              }
                              chunk_lp += lbeta(n_k + r_val, a_k + b_k) + lgamma(n_k + b_k) - lbeta(r_val, a_k) - lgamma(b_k);
                              if constexpr (sd30_r_has_vars) {
                                    chunk_d_r += digamma(n_k + r_val) - digamma(n_k + r_val + a_k + b_k) - (digamma_r - digamma(r_val + a_k));
                              }
                        }
                        logp += chunk_lp;
                        if constexpr (sd30_r_has_vars) d_r += chunk_d_r;
                  };
                  if (stream_pure_numbers_two_held_forward(alpha_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (!r_ok) {
                                    stan::math::check_positive_finite(function, "Number of successes parameter", r_val);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Prior success parameter", first_bad_alpha);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Prior failure parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_r, T_alpha, T_beta>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_beta_neg_binomial_lpmf_alpha_beta(logp,
                                                                                                      alpha_place,
                                                                                                      beta_place,
                                                                                                      R,
                                                                                                      stream_chunk,
                                                                                                      n_ptr,
                                                                                                      n_sc,
                                                                                                      r_val,
                                                                                                      r_vi,
                                                                                                      d_r));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && !stan::is_constant_all<T_r>::value && !stan::is_stan_scalar<std::decay_t<T_r>>::value
                           && !stan::is_constant_all<T_alpha>::value && !stan::is_stan_scalar<std::decay_t<T_alpha>>::value
                           && stan::is_stan_scalar<std::decay_t<T_beta>>::value) {
            //// (cut SD33: TH2 O(chunk_size) zero-scratch streaming path for beta_neg_binomial_lpmf(n_const, r_held, alpha_held, beta_scalar))
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long r_place = -1;
            long alpha_place = -1;
            if (R > 0 && n_persists
                && can_stream_pure_numbers_held_operand(r, R, r_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && r_place != alpha_place) {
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
                  constexpr bool sd33_beta_has_vars = !stan::is_constant_all<T_beta>::value;
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd33_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd33_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                        }
                  }
                  const bool beta_ok = beta_val > 0.0 && std::isfinite(beta_val);
                  const double lgamma_beta = beta_ok ? lgamma(beta_val) : 0.0;
                  const double digamma_beta = (sd33_beta_has_vars && beta_ok) ? digamma(beta_val) : 0.0;
                  constexpr bool sd33_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_beta = 0.0;
                  bool every_row_checks = beta_ok;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_r = false;
                  double first_bad_r = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const r_vals,
                                            const double* const alpha_vals) {
                        bool chunk_ok = beta_ok;
                        for (long k = 0; k < m; k++) {
                              const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                              const double r_k = r_vals[k];
                              const double a_k = alpha_vals[k];
                              if (n_k < 0) {
                                    chunk_ok = false;
                                    if (!has_bad_n) {
                                          has_bad_n = true;
                                          first_bad_n = n_k;
                                    }
                              }
                              if (!(std::isfinite(r_k) && r_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_r) {
                                          has_bad_r = true;
                                          first_bad_r = r_k;
                                    }
                              }
                              if (!(std::isfinite(a_k) && a_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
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
                              const double r_k = r_vals[k];
                              const double a_k = alpha_vals[k];
                              if constexpr (sd33_const_summand) {
                                    chunk_lp -= lgamma(n_k + 1);
                              }
                              chunk_lp += lbeta(n_k + r_k, a_k + beta_val) + lgamma(n_k + beta_val) - lbeta(r_k, a_k) - lgamma_beta;
                              if constexpr (sd33_beta_has_vars) {
                                    chunk_d_beta += digamma(a_k + beta_val) - digamma(n_k + r_k + a_k + beta_val) + digamma(n_k + beta_val) - digamma_beta;
                              }
                        }
                        logp += chunk_lp;
                        if constexpr (sd33_beta_has_vars) d_beta += chunk_d_beta;
                  };
                  if (stream_pure_numbers_two_held_forward(r_place, alpha_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (has_bad_r) {
                                    stan::math::check_positive_finite(function, "Number of successes parameter", first_bad_r);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Prior success parameter", first_bad_alpha);
                              }
                              if (!beta_ok) {
                                    stan::math::check_positive_finite(function, "Prior failure parameter", beta_val);
                              }
                        }
                        if constexpr (!include_summand<propto, T_r, T_alpha, T_beta>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_beta_neg_binomial_lpmf_r_alpha(logp,
                                                                                                   r_place,
                                                                                                   alpha_place,
                                                                                                   R,
                                                                                                   stream_chunk,
                                                                                                   n_ptr,
                                                                                                   n_sc,
                                                                                                   beta_val,
                                                                                                   beta_vi,
                                                                                                   d_beta));
                  }
            }
      } else if constexpr ((sd11_n_is_scalar || sd11_n_is_vec_int)
                           && !stan::is_constant_all<T_r>::value && !stan::is_stan_scalar<std::decay_t<T_r>>::value
                           && stan::is_stan_scalar<std::decay_t<T_alpha>>::value
                           && !stan::is_constant_all<T_beta>::value && !stan::is_stan_scalar<std::decay_t<T_beta>>::value) {
            //// (cut SD33: TH2 O(chunk_size) zero-scratch streaming path for beta_neg_binomial_lpmf(n_const, r_held, alpha_scalar, beta_held))
            const bool n_persists = [&]() -> bool {
                  if constexpr (sd11_n_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(n.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&n)
                               && !::nico::auto_chunking::is_on_the_stack(n.data());
                  }
            }();
            long r_place = -1;
            long beta_place = -1;
            if (R > 0 && n_persists
                && can_stream_pure_numbers_held_operand(r, R, r_place)
                && can_stream_pure_numbers_held_operand(beta, R, beta_place)
                && r_place != beta_place) {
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
                  constexpr bool sd33_alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd33_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd33_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double digamma_alpha = (sd33_alpha_has_vars && alpha_ok) ? digamma(alpha_val) : 0.0;
                  constexpr bool sd33_const_summand = include_summand<propto>::value;
                  double logp = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool has_bad_n = false;
                  int first_bad_n = 0;
                  bool has_bad_r = false;
                  double first_bad_r = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const r_vals,
                                            const double* const beta_vals) {
                        bool chunk_ok = alpha_ok;
                        for (long k = 0; k < m; k++) {
                              const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                              const double r_k = r_vals[k];
                              const double b_k = beta_vals[k];
                              if (n_k < 0) {
                                    chunk_ok = false;
                                    if (!has_bad_n) {
                                          has_bad_n = true;
                                          first_bad_n = n_k;
                                    }
                              }
                              if (!(std::isfinite(r_k) && r_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_r) {
                                          has_bad_r = true;
                                          first_bad_r = r_k;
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
                        double chunk_lp = 0.0;
                        double chunk_d_alpha = 0.0;
                        for (long k = 0; k < m; k++) {
                              const int n_k = n_ptr != nullptr ? n_ptr[b + k] : n_sc;
                              const double r_k = r_vals[k];
                              const double b_k = beta_vals[k];
                              if constexpr (sd33_const_summand) {
                                    chunk_lp -= lgamma(n_k + 1);
                              }
                              chunk_lp += lbeta(n_k + r_k, alpha_val + b_k) + lgamma(n_k + b_k) - lbeta(r_k, alpha_val) - lgamma(b_k);
                              if constexpr (sd33_alpha_has_vars) {
                                    chunk_d_alpha += (-digamma(n_k + r_k + alpha_val + b_k) - (digamma_alpha - digamma(r_k + alpha_val))) + digamma(alpha_val + b_k);
                              }
                        }
                        logp += chunk_lp;
                        if constexpr (sd33_alpha_has_vars) d_alpha += chunk_d_alpha;
                  };
                  if (stream_pure_numbers_two_held_forward(r_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_n) {
                                    stan::math::check_nonnegative(function, "Failures variable", first_bad_n);
                              }
                              if (has_bad_r) {
                                    stan::math::check_positive_finite(function, "Number of successes parameter", first_bad_r);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Prior success parameter", alpha_val);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive_finite(function, "Prior failure parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_r, T_alpha, T_beta>::value) {
                              return 0.0;
                        }
                        return stan::math::var(new node_of_streamed_beta_neg_binomial_lpmf_r_beta(logp,
                                                                                                  r_place,
                                                                                                  beta_place,
                                                                                                  R,
                                                                                                  stream_chunk,
                                                                                                  n_ptr,
                                                                                                  n_sc,
                                                                                                  alpha_val,
                                                                                                  alpha_vi,
                                                                                                  d_alpha));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_n>() + bytes_of_a_row_of<T_r>()
          + bytes_of_a_row_of<T_alpha>() + bytes_of_a_row_of<T_beta>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: r, alpha, beta; n is integer data, read in place)
      operand_run_by_chunks o[3] = {operand_of(r, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& r_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool r_has_vars = !stan::is_constant_all<T_r>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      auto n_at = [&](const long i) -> int {
            if constexpr (std::is_integral<std::decay_t<T_n>>::value) {
                  return n;
            } else {
                  return n.data()[i];
            }
      };
      if constexpr (!include_summand<propto, T_r, T_alpha, T_beta>::value) {
            return 0.0;
      }
      double logp = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(r_o, r, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(beta_o, beta, s, m);
            for (long i = s; i < s + m; i++) {
                  const int n_i = n_at(i);
                  const double r_i = r_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: n nonnegative; r, alpha, beta positive finite; a row out of bounds takes no maths)
                  if (!(n_i >= 0 && std::isfinite(r_i) && r_i > 0 && std::isfinite(alpha_i) && alpha_i > 0
                        && std::isfinite(beta_i) && beta_i > 0)) {
                        every_row_checks = false;
                        continue;
                  }
                  if constexpr (include_summand<propto>::value) {
                        logp -= lgamma(n_i + 1);
                  }
                  const double lbeta_denominator = lbeta(r_i, alpha_i);
                  const double lgamma_numerator = lgamma(n_i + beta_i);
                  const double lgamma_denominator = lgamma(beta_i);
                  const double lbeta_numerator = lbeta(n_i + r_i, alpha_i + beta_i);
                  logp += lbeta_numerator + lgamma_numerator - lbeta_denominator - lgamma_denominator;
                  const double digamma_n_r_alpha_beta = digamma(n_i + r_i + alpha_i + beta_i);
                  //// (alpha's two partials of the row, added in Stan's order: into a column's place as their sum, into a
                  ////  scalar's sum one after the other)
                  double partial_of_alpha = 0.0;
                  if constexpr (r_has_vars || alpha_has_vars) {
                        const double digamma_r_alpha = digamma(r_i + alpha_i);
                        if constexpr (r_has_vars) {
                              r_o.take_the_partial(i,
                                                   digamma(n_i + r_i) - digamma_n_r_alpha_beta
                                                       - (digamma(r_i) - digamma_r_alpha));
                        }
                        if constexpr (alpha_has_vars) {
                              partial_of_alpha = -digamma_n_r_alpha_beta - (digamma(alpha_i) - digamma_r_alpha);
                        }
                  }
                  if constexpr (beta_has_vars || alpha_has_vars) {
                        const double digamma_alpha_beta = digamma(alpha_i + beta_i);
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i,
                                                      digamma_alpha_beta - digamma_n_r_alpha_beta
                                                          + digamma(n_i + beta_i) - digamma(beta_i));
                        }
                        if constexpr (alpha_has_vars) {
                              if (alpha_o.is_a_column) {
                                    alpha_o.take_the_partial(i, partial_of_alpha + digamma_alpha_beta);
                              } else {
                                    alpha_o.take_the_partial(i, partial_of_alpha);
                                    alpha_o.take_the_partial(i, digamma_alpha_beta);
                              }
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Failures variable", n);
            stan::math::check_positive_finite(function, "Number of successes parameter", stan::math::value_of(r));
            stan::math::check_positive_finite(function, "Prior success parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Prior failure parameter", stan::math::value_of(beta));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
