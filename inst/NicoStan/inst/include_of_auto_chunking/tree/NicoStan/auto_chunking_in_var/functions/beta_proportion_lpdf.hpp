#pragma once
//// beta_proportion_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_proportion_lpdf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the containers Stan makes (its log_y, log1m_y, mukappa and
//// digamma arrays become one row's numbers; an array of scalars only is Stan's one number, made once here as there).
//// The forward runs the value and each row's partials chunk by chunk; the one node's reverse adds the adjoint times the
//// partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD7: streaming vari node for beta_proportion_lpdf(y_const, mu_held, kappa_scalar) over a pure-numbers held mu
////  DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281640L, zero O(R) stores)
class node_of_streamed_beta_proportion_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double kappa_val_;
      stan::math::vari* const kappa_vi_;
      const double d_kappa_;

      node_of_streamed_beta_proportion_lpdf_mu(const double value,
                                               const long mu_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const double* const y_ptr,
                                               const double y_scalar,
                                               const double kappa_val,
                                               stan::math::vari* const kappa_vi,
                                               const double d_kappa)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            kappa_val_(kappa_val),
            kappa_vi_(kappa_vi),
            d_kappa_(d_kappa) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (kappa_vi_ != nullptr) {
                  kappa_vi_->adj_ += seed * d_kappa_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double kappa_v = kappa_val_;
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            const double log1m_y_sc = y_ptr_ == nullptr ? stan::math::log1m(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double mukappa = vals[k] * kappa_v;
                                                         const double log_y = y_ptr_ != nullptr ? std::log(y_ptr_[b + k]) : log_y_sc;
                                                         const double log1m_y = y_ptr_ != nullptr ? stan::math::log1m(y_ptr_[b + k]) : log1m_y_sc;
                                                         adjs[k] = seed * (kappa_v * (stan::math::digamma(kappa_v - mukappa) - stan::math::digamma(mukappa) + log_y - log1m_y));
                                                   }
                                             });

      }

};

//// (cut SD15: streaming vari node for beta_proportion_lpdf(y_const, mu_scalar, kappa_held) over a pure-numbers held
////  kappa DAG, Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_proportion_lpdf_kappa final : public stan::math::vari {

public:
      const long kappa_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_beta_proportion_lpdf_kappa(const double value,
                                                  const long kappa_place,
                                                  const long R,
                                                  const long rows_of_a_chunk,
                                                  const double* const y_ptr,
                                                  const double y_scalar,
                                                  const double mu_val,
                                                  stan::math::vari* const mu_vi,
                                                  const double d_mu)
          : stan::math::vari(value),
            kappa_place_(kappa_place),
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
            const double log_y_sc = y_ptr_ == nullptr ? std::log(y_scalar_) : 0.0;
            const double log1m_y_sc = y_ptr_ == nullptr ? stan::math::log1m(y_scalar_) : 0.0;
            stream_pure_numbers_held_reverse(kappa_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double kappa_k = vals[k];
                                                         const double mukappa = mu_v * kappa_k;
                                                         const double log_y = y_ptr_ != nullptr ? std::log(y_ptr_[b + k]) : log_y_sc;
                                                         const double log1m_y = y_ptr_ != nullptr ? stan::math::log1m(y_ptr_[b + k]) : log1m_y_sc;
                                                         adjs[k] = seed * (stan::math::digamma(kappa_k) + mu_v * (log_y - stan::math::digamma(mukappa)) + (1.0 - mu_v) * (log1m_y - stan::math::digamma(kappa_k - mukappa)));
                                                   }
                                             });

      }

};

//// (cut SD27: TH2 streaming vari node for beta_proportion_lpdf(y_const, mu_held, kappa_held) over two pure-numbers
////  held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_beta_proportion_lpdf_mu_kappa final : public stan::math::vari {

public:
      const long mu_place_;
      const long kappa_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_beta_proportion_lpdf_mu_kappa(const double value,
                                                     const long mu_place,
                                                     const long kappa_place,
                                                     const long R,
                                                     const long rows_of_a_chunk,
                                                     const double* const y_ptr,
                                                     const double y_scalar)
          : stan::math::vari(value),
            mu_place_(mu_place),
            kappa_place_(kappa_place),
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
            const double log1m_y_sc = y_ptr == nullptr ? stan::math::log1m(y_sc) : 0.0;
            const auto on_chunk = [seed, y_ptr, log_y_sc, log1m_y_sc](const long b,
                                                                      const long m,
                                                                      const double* const mu_vals,
                                                                      double* const mu_adjs,
                                                                      const double* const kappa_vals,
                                                                      double* const kappa_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double mu_k = mu_vals[k];
                        const double kappa_k = kappa_vals[k];
                        const double mukappa = mu_k * kappa_k;
                        const double dig_mk = stan::math::digamma(mukappa);
                        const double dig_kmk = stan::math::digamma(kappa_k - mukappa);
                        const double log_y_k = y_ptr != nullptr ? std::log(y_ptr[b + k]) : log_y_sc;
                        const double log1m_y_k = y_ptr != nullptr ? stan::math::log1m(y_ptr[b + k]) : log1m_y_sc;
                        mu_adjs[k] = seed * (kappa_k * (dig_kmk - dig_mk + log_y_k - log1m_y_k));
                        kappa_adjs[k] = seed * (stan::math::digamma(kappa_k) + mu_k * (log_y_k - dig_mk) + (1.0 - mu_k) * (log1m_y_k - dig_kmk));
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, kappa_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_prec>
stan::return_type_t<T_y, T_loc, T_prec> beta_proportion_lpdf_by_chunks(const T_y& y,
                                                                       const T_loc& mu,
                                                                       const T_prec& kappa) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lgamma;
      using stan::math::log;
      using stan::math::log1m;
      static constexpr const char* function = "beta_proportion_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Precision parameter", kappa);
      const long R = static_cast<long>(stan::math::max_size(y, mu, kappa));
      //// (cut SD7: Task 20b O(chunk_size) streaming path for beta_proportion_lpdf(y_const, mu_held, kappa_scalar))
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
                    && stan::is_stan_scalar<std::decay_t<T_prec>>::value) {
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
                  double* const work = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281640L>>(3 * chunk_cap).data();
                  double* const log_y_buf = work;
                  double* const log1m_y_buf = work + chunk_cap;
                  double* const mukappa_buf = work + 2 * chunk_cap;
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
                  constexpr bool sd7_kappa_has_vars = !stan::is_constant_all<T_prec>::value;
                  const double kappa_val = static_cast<double>(stan::math::value_of(kappa));
                  stan::math::vari* const kappa_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd7_kappa_has_vars) {
                              return kappa.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd7_kappa_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), kappa_vi);
                        }
                  }
                  const bool kappa_ok = kappa_val > 0.0 && std::isfinite(kappa_val);
                  const double log_y_scalar = (sd7_y_is_scalar && y_sc >= 0.0 && y_sc <= 1.0) ? log(y_sc) : 0.0;
                  const double log1m_y_scalar = (sd7_y_is_scalar && y_sc >= 0.0 && y_sc <= 1.0) ? log1m(y_sc) : 0.0;
                  const double digamma_kappa = (sd7_kappa_has_vars && kappa_ok) ? digamma(kappa_val) : 0.0;
                  constexpr bool sd7_kappa_summand = include_summand<propto, T_prec>::value;
                  constexpr bool sd7_mu_kappa_summand = include_summand<propto, T_loc, T_prec>::value;
                  double sum_lgamma_mukappa = 0.0;
                  double sum_of_the_y_terms = 0.0;
                  double d_kappa = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                             const bool mu_ok = ((mu_v > 0.0) && (mu_v < 1.0)).all();
                                                             if (!mu_ok && !has_bad_mu) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && vals[k] < 1.0)) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   y_ok = (y_sc >= 0.0 && y_sc <= 1.0);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = ((y_v >= 0.0) && (y_v <= 1.0)).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] >= 0.0 && y_ptr[b + k] <= 1.0)) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && mu_ok && y_ok;
                                                             if (!kappa_ok || !mu_ok || !y_ok) return;
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> mukappa(mukappa_buf, m);
                                                             mukappa = mu_v * kappa_val;
                                                             if constexpr (sd7_mu_kappa_summand) {
                                                                   add_the_sum_of_the_chunk(sum_lgamma_mukappa,
                                                                                            mukappa.unaryExpr([](const double x) { return stan::math::lgamma(x); })
                                                                                                + (kappa_val - mukappa).unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                                                            m);
                                                             }
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   add_the_sum_of_the_chunk(sum_of_the_y_terms,
                                                                                            (mukappa - 1) * log_y_scalar + (kappa_val - mukappa - 1) * log1m_y_scalar,
                                                                                            m);
                                                                   if constexpr (sd7_kappa_has_vars) {
                                                                         add_the_sum_of_the_chunk(d_kappa,
                                                                                                  digamma_kappa
                                                                                                      + mu_v * (log_y_scalar - mukappa.unaryExpr([](const double x) { return stan::math::digamma(x); }))
                                                                                                      + (1 - mu_v) * (log1m_y_scalar - (kappa_val - mukappa).unaryExpr([](const double x) { return stan::math::digamma(x); })),
                                                                                                  m);
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_y(log_y_buf, m);
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log1m_y(log1m_y_buf, m);
                                                                   log_y = y_v.log();
                                                                   log1m_y = y_v.unaryExpr([](const double x) { return stan::math::log1m(x); });
                                                                   add_the_sum_of_the_chunk(sum_of_the_y_terms,
                                                                                            (mukappa - 1) * log_y + (kappa_val - mukappa - 1) * log1m_y,
                                                                                            m);
                                                                   if constexpr (sd7_kappa_has_vars) {
                                                                         add_the_sum_of_the_chunk(d_kappa,
                                                                                                  digamma_kappa
                                                                                                      + mu_v * (log_y - mukappa.unaryExpr([](const double x) { return stan::math::digamma(x); }))
                                                                                                      + (1 - mu_v) * (log1m_y - (kappa_val - mukappa).unaryExpr([](const double x) { return stan::math::digamma(x); })),
                                                                                                  m);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !kappa_ok) {
                              if (has_bad_mu) {
                                    stan::math::check_positive(function, "Location parameter", first_bad_mu);
                                    stan::math::check_less(function, "Location parameter", first_bad_mu, 1.0);
                              }
                              stan::math::check_positive_finite(function, "Precision parameter", kappa_val);
                              if (has_bad_y) {
                                    stan::math::check_bounded(function, "Random variable", first_bad_y, 0, 1);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_prec>::value) {
                              return 0.0;
                        }
                        const size_t N = static_cast<size_t>(R);
                        double logp = 0.0;
                        if constexpr (sd7_kappa_summand) {
                              logp += lgamma(kappa_val) * N;
                        }
                        if constexpr (sd7_mu_kappa_summand) {
                              logp -= sum_lgamma_mukappa;
                        }
                        logp += sum_of_the_y_terms;
                        return stan::math::var(new node_of_streamed_beta_proportion_lpdf_mu(logp, held_place, R, stream_chunk, y_ptr, y_sc, kappa_val, kappa_vi, d_kappa));
                  }
            }
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_prec>::value && !stan::is_stan_scalar<std::decay_t<T_prec>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(kappa, R, held_place)) {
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
                  constexpr bool sd15_mu_has_vars = !stan::is_constant_all<T_loc>::value;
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
                  const bool mu_ok = mu_val > 0.0 && mu_val < 1.0;
                  const double log_y_scalar = (sd7_y_is_scalar && y_sc >= 0.0 && y_sc <= 1.0) ? log(y_sc) : 0.0;
                  const double log1m_y_scalar = (sd7_y_is_scalar && y_sc >= 0.0 && y_sc <= 1.0) ? log1m(y_sc) : 0.0;
                  constexpr bool sd15_kappa_summand = include_summand<propto, T_prec>::value;
                  constexpr bool sd15_mu_kappa_summand = include_summand<propto, T_loc, T_prec>::value;
                  double sum_lgamma_kappa = 0.0;
                  double sum_lgamma_mukappa = 0.0;
                  double sum_of_the_y_terms = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_kappa = false;
                  double first_bad_kappa = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double kappa_k = vals[k];
                                                                   if (!(kappa_k > 0.0 && std::isfinite(kappa_k))) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_kappa) {
                                                                               has_bad_kappa = true;
                                                                               first_bad_kappa = kappa_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (!(y_k >= 0.0 && y_k <= 1.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             if (!mu_ok || !chunk_ok) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double kappa_k = vals[k];
                                                                   const double mukappa = mu_val * kappa_k;
                                                                   const double log_y = sd7_y_is_scalar ? log_y_scalar : log(y_ptr[b + k]);
                                                                   const double log1m_y = sd7_y_is_scalar ? log1m_y_scalar : log1m(y_ptr[b + k]);
                                                                   if constexpr (sd15_kappa_summand) {
                                                                         sum_lgamma_kappa += lgamma(kappa_k);
                                                                   }
                                                                   if constexpr (sd15_mu_kappa_summand) {
                                                                         sum_lgamma_mukappa += lgamma(mukappa) + lgamma(kappa_k - mukappa);
                                                                   }
                                                                   sum_of_the_y_terms += (mukappa - 1.0) * log_y + (kappa_k - mukappa - 1.0) * log1m_y;
                                                                   if constexpr (sd15_mu_has_vars) {
                                                                         d_mu += kappa_k * (digamma(kappa_k - mukappa) - digamma(mukappa) + log_y - log1m_y);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !mu_ok) {
                              stan::math::check_positive(function, "Location parameter", mu_val);
                              stan::math::check_less(function, "Location parameter", mu_val, 1.0);
                              if (has_bad_kappa) {
                                    stan::math::check_positive_finite(function, "Precision parameter", first_bad_kappa);
                              }
                              if (has_bad_y) {
                                    stan::math::check_bounded(function, "Random variable", first_bad_y, 0, 1);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_prec>::value) {
                              return 0.0;
                        }
                        double logp = 0.0;
                        if constexpr (sd15_kappa_summand) {
                              logp += sum_lgamma_kappa;
                        }
                        if constexpr (sd15_mu_kappa_summand) {
                              logp -= sum_lgamma_mukappa;
                        }
                        logp += sum_of_the_y_terms;
                        return stan::math::var(new node_of_streamed_beta_proportion_lpdf_kappa(logp, held_place, R, stream_chunk, y_ptr, y_sc, mu_val, mu_vi, d_mu));
                  }
            }
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_prec>::value && !stan::is_stan_scalar<std::decay_t<T_prec>>::value) {
            //// (cut SD27: TH2 O(chunk_size) zero-scratch streaming path for beta_proportion_lpdf(y_const, mu_held, kappa_held))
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
            long kappa_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(kappa, R, kappa_place)
                && mu_place != kappa_place) {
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
                  const double log_y_scalar = (sd7_y_is_scalar && y_sc > 0.0 && y_sc < 1.0) ? std::log(y_sc) : 0.0;
                  const double log1m_y_scalar = (sd7_y_is_scalar && y_sc > 0.0 && y_sc < 1.0) ? log1m(y_sc) : 0.0;
                  constexpr bool sd27_kappa_summand = include_summand<propto, T_prec>::value;
                  constexpr bool sd27_mu_kappa_summand = include_summand<propto, T_loc, T_prec>::value;
                  double sum_lgamma_kappa = 0.0;
                  double sum_lgamma_mukappa = 0.0;
                  double sum_lgamma_kmk = 0.0;
                  double sum_y_terms = 0.0;
                  bool every_row_checks = true;
                  bool has_boundary_y = false;
                  bool has_bad_mu_pos = false;
                  double first_bad_mu_pos = 0.0;
                  bool has_bad_mu_less = false;
                  double first_bad_mu_less = 0.0;
                  bool has_bad_kappa = false;
                  double first_bad_kappa = 0.0;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const kappa_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double kap_k = kappa_vals[k];
                              if (!(mu_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu_pos) {
                                          has_bad_mu_pos = true;
                                          first_bad_mu_pos = mu_k;
                                    }
                              }
                              if (!(mu_k < 1.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu_less) {
                                          has_bad_mu_less = true;
                                          first_bad_mu_less = mu_k;
                                    }
                              }
                              if (!(kap_k > 0.0 && std::isfinite(kap_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_kappa) {
                                          has_bad_kappa = true;
                                          first_bad_kappa = kap_k;
                                    }
                              }
                              if (!(y_k >= 0.0 && y_k <= 1.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (y_k == 0.0 || y_k == 1.0) {
                                    chunk_ok = false;
                                    has_boundary_y = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_mu_pos || has_bad_mu_less || has_bad_kappa || has_bad_y) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double kap_k = kappa_vals[k];
                              const double mukappa = mu_k * kap_k;
                              const double kmk = kap_k - mukappa;
                              if constexpr (sd27_kappa_summand) {
                                    sum_lgamma_kappa += lgamma(kap_k);
                              }
                              if constexpr (sd27_mu_kappa_summand) {
                                    sum_lgamma_mukappa += lgamma(mukappa);
                                    sum_lgamma_kmk += lgamma(kmk);
                              }
                              const double log_y_k = sd7_y_is_scalar ? log_y_scalar : std::log(y_k);
                              const double log1m_y_k = sd7_y_is_scalar ? log1m_y_scalar : log1m(y_k);
                              sum_y_terms += (mukappa - 1.0) * log_y_k + (kmk - 1.0) * log1m_y_k;
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, kappa_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_mu_pos) {
                                    stan::math::check_positive(function, "Location parameter", first_bad_mu_pos);
                              }
                              if (has_bad_mu_less) {
                                    stan::math::check_less(function, "Location parameter", first_bad_mu_less, 1.0);
                              }
                              if (has_bad_kappa) {
                                    stan::math::check_positive_finite(function, "Precision parameter", first_bad_kappa);
                              }
                              if (has_bad_y) {
                                    stan::math::check_bounded(function, "Random variable", first_bad_y, 0.0, 1.0);
                              }
                        }
                        if (!has_boundary_y) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_prec>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd27_kappa_summand) logp += sum_lgamma_kappa;
                              if constexpr (sd27_mu_kappa_summand) {
                                    logp -= sum_lgamma_mukappa;
                                    logp -= sum_lgamma_kmk;
                              }
                              logp += sum_y_terms;
                              return stan::math::var(new node_of_streamed_beta_proportion_lpdf_mu_kappa(logp,
                                                                                                        mu_place,
                                                                                                        kappa_place,
                                                                                                        R,
                                                                                                        stream_chunk,
                                                                                                        y_ptr,
                                                                                                        y_sc));
                        }
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_prec>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_prec>>::value && !stan::is_constant_all<T_prec>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_prec>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, mu, kappa)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(kappa, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& kappa_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool kappa_has_vars = !stan::is_constant_all<T_prec>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool kappa_takes_it_here = kappa_has_vars && !(kappa_o.is_a_column && kappa_o.kind_of_the_partial == 3);
      if constexpr (!include_summand<propto, T_y, T_loc, T_prec>::value) {
            return 0.0;
      }
      constexpr bool kappa_summand = include_summand<propto, T_prec>::value;
      constexpr bool mu_kappa_summand = include_summand<propto, T_loc, T_prec>::value;
      //// (Stan's arrays whose operands are all scalars: one number each, made once, here only when those scalars pass
      ////  Stan's checks; a scalar that fails them fails every row, and Stan's checks throw)
      const bool y_is_a_number = !y_o.is_a_column;
      const bool mu_kappa_are_numbers = !mu_o.is_a_column && !kappa_o.is_a_column;
      const double y0 = y_o.number;
      const double mu0 = mu_o.number;
      const double kappa0 = kappa_o.number;
      const bool y0_checks = y0 >= 0 && y0 <= 1;
      const bool mu0_checks = mu0 > 0 && mu0 < 1;
      const bool kappa0_checks = std::isfinite(kappa0) && kappa0 > 0;
      const double log_y_once = (y_is_a_number && y0_checks) ? log(y0) : 0.0;
      const double log1m_y_once = (y_is_a_number && y0_checks) ? log1m(y0) : 0.0;
      const double mukappa_once = mu0 * kappa0;
      const bool once_mk = mu_kappa_are_numbers && mu0_checks && kappa0_checks;
      const double digamma_mukappa_once = (once_mk && (mu_has_vars || kappa_has_vars)) ? digamma(mukappa_once) : 0.0;
      const double digamma_kappa_mukappa_once
          = (once_mk && (mu_has_vars || kappa_has_vars)) ? digamma(kappa0 - mukappa_once) : 0.0;
      //// (Stan's summands, each kept apart and added in Stan's order at the end: sum(...) * N / size)
      double sum_lgamma_kappa = 0.0;
      double sum_lgamma_mukappa = 0.0;
      double sum_of_the_y_terms = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(kappa_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : kappa_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of beta_proportion_lpdf on each chunk, term for term: log_y = log(y), log1m_y =
      ////  log1m(y), mukappa = mu kappa, the sums of lgamma(kappa), lgamma(mukappa) + lgamma(kappa - mukappa) and
      ////  (mukappa - 1) log_y + (kappa - mukappa - 1) log1m_y, digamma(mukappa), digamma(kappa - mukappa) and the
      ////  partials; its to_ref intermediates held in the one workspace of the chunks, taken once and reused for every
      ////  chunk; a chunk that fails Stan's checks takes no maths, as Stan's checks throw before its maths)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_log1m_y, w_mukappa, w_digamma_mukappa, w_digamma_kappa_mukappa;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto kappa_val = values_of_the_chunk(kappa_o, kappa, s, m);
            //// (Stan's checks: mu in (0, 1); kappa positive finite; y in [0, 1])
            if (!(every_one_of((mu_val > 0.0) && (mu_val < 1.0)) && every_one_of((kappa_val > 0.0) && (kappa_val < infinity))
                  && every_one_of((y_val >= 0.0) && (y_val <= 1.0)))) {
                  every_row_checks = false;
                  break;
            }
            //// (cut SQ1l b: stock :83-86 holds log_y and log1m_y only when mu or kappa has vars (to_ref_if<loc, prec>);
            ////  else they are lazy, read by nothing but the y terms' sum. Before, the holds always, kept)
            // const auto log_y = w_log_y.hold(log_of(y_val), m);
            // const auto log1m_y = w_log1m_y.hold(log1m_of_beta_proportion_lpdf(y_val), m);
            const auto log_y = [&]() {
                  if constexpr (mu_has_vars || kappa_has_vars) {
                        return w_log_y.hold(log_of(y_val), m);
                  } else {
                        return log_of(y_val);
                  }
            }();
            const auto log1m_y = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                        return stan::math::log1m(static_cast<double>(y_val));
                  } else if constexpr (mu_has_vars || kappa_has_vars) {
                        return w_log1m_y.hold(y_val.unaryExpr([](const double x) { return stan::math::log1m(x); }), m);
                  } else {
                        return y_val.unaryExpr([](const double x) { return stan::math::log1m(x); });
                  }
            }();
            const auto mukappa = w_mukappa.hold(mu_val * kappa_val, m);
            //// (cut SQ1: stock's sum(lgamma(kappa)) and sum(lgamma(mukappa) + lgamma(kappa - mukappa)) have no packets,
            ////  each one sequential redux through every chunk; before, sum_of_the_chunk, kept)
            if constexpr (kappa_summand) {
                  // if (kappa_o.is_a_column) sum_lgamma_kappa += sum_of_the_chunk(lgamma_of_beta_proportion_lpdf(kappa_val), m);
                  if (kappa_o.is_a_column) {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(kappa_val)>>::value) {
                              add_the_sum_of_the_chunk(sum_lgamma_kappa, stan::math::lgamma(static_cast<double>(kappa_val)), m);
                        } else {
                              add_the_sum_of_the_chunk(sum_lgamma_kappa, kappa_val.unaryExpr([](const double x) { return stan::math::lgamma(x); }), m);
                        }
                  }
            }
            if constexpr (mu_kappa_summand) {
                  if (!mu_kappa_are_numbers) {
                        // sum_lgamma_mukappa += sum_of_the_chunk(lgamma_of_beta_proportion_lpdf(mukappa)
                        //                                            + lgamma_of_beta_proportion_lpdf(kappa_val - mukappa),
                        //                                        m);
                        const auto k_m_mk = kappa_val - mukappa;
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(mukappa)>>::value) {
                              add_the_sum_of_the_chunk(sum_lgamma_mukappa,
                                                       stan::math::lgamma(static_cast<double>(mukappa))
                                                           + stan::math::lgamma(static_cast<double>(k_m_mk)),
                                                       m);
                        } else {
                              add_the_sum_of_the_chunk(sum_lgamma_mukappa,
                                                       mukappa.unaryExpr([](const double x) { return stan::math::lgamma(x); })
                                                           + k_m_mk.unaryExpr([](const double x) { return stan::math::lgamma(x); }),
                                                       m);
                        }
                  }
            }
            //// (cut SQ1l: stock's own expression (:83-86, :95): its int 1 (no packets with an array mukappa, Stan's
            ////  ScalarBinaryOpTraits<double, int>), log_y and log1m_y held when mu or kappa has vars, else lazy (log1m's
            ////  lambda, log then std::log each element); the sum follows its flags. Before, sum_of_the_chunk, kept)
            // sum_of_the_y_terms += sum_of_the_chunk((mukappa - 1.0) * log_y + (kappa_val - mukappa - 1.0) * log1m_y, m);
            if constexpr (mu_has_vars || kappa_has_vars) {
                  add_the_sum_of_the_chunk(sum_of_the_y_terms, (mukappa - 1) * log_y + (kappa_val - mukappa - 1) * log1m_y, m);
            } else {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                        add_the_sum_of_the_chunk(sum_of_the_y_terms,
                                                 (mukappa - 1) * log_of(y_val) + (kappa_val - mukappa - 1) * stan::math::log1m(static_cast<double>(y_val)), m);
                  } else {
                        add_the_sum_of_the_chunk(sum_of_the_y_terms,
                                                 (mukappa - 1) * log_of(y_val) + (kappa_val - mukappa - 1) * y_val.unaryExpr([](const double x) { return stan::math::log1m(x); }), m);
                  }
            }
            if (y_takes_it_here) {
                  //// (cut SQ1l b: stock :102-103's int 1s, so a one-number y's sum follows stock's flags (no packets with an
                  ////  array mukappa); before, 1.0, kept)
                  // take_the_partials_of_the_chunk(y_o, s, m,
                  //                                (mukappa - 1.0) / y_val + (kappa_val - mukappa - 1.0) / (y_val - 1.0));
                  take_the_partials_of_the_chunk(y_o, s, m, (mukappa - 1) / y_val + (kappa_val - mukappa - 1) / (y_val - 1));
            }
            if (mu_takes_it_here || kappa_takes_it_here) {
                  //// (cut SQ1l b: stock :106-111 holds the two digammas only when mu and kappa both have vars; else they are
                  ////  lazy lambdas, each read once, so a one-number operand's sum follows stock's flags. Before, the holds
                  ////  always, kept)
                  // const auto digamma_mukappa = w_digamma_mukappa.hold(digamma_of_beta_proportion_lpdf(mukappa), m);
                  // const auto digamma_kappa_mukappa
                  //     = w_digamma_kappa_mukappa.hold(digamma_of_beta_proportion_lpdf(kappa_val - mukappa), m);
                  const auto digamma_mukappa = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(mukappa)>>::value) {
                              return stan::math::digamma(static_cast<double>(mukappa));
                        } else if constexpr (mu_has_vars && kappa_has_vars) {
                              return w_digamma_mukappa.hold(mukappa.unaryExpr([](const double x) { return stan::math::digamma(x); }), m);
                        } else {
                              return mukappa.unaryExpr([](const double x) { return stan::math::digamma(x); });
                        }
                  }();
                  const auto digamma_kappa_mukappa = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(kappa_val - mukappa)>>::value) {
                              return stan::math::digamma(static_cast<double>(kappa_val - mukappa));
                        } else if constexpr (mu_has_vars && kappa_has_vars) {
                              return w_digamma_kappa_mukappa.hold((kappa_val - mukappa).unaryExpr([](const double x) { return stan::math::digamma(x); }), m);
                        } else {
                              return (kappa_val - mukappa).unaryExpr([](const double x) { return stan::math::digamma(x); });
                        }
                  }();
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, m,
                                                       kappa_val
                                                           * (digamma_kappa_mukappa - digamma_mukappa + log_y - log1m_y));
                  }
                  if (kappa_takes_it_here) {
                        //// (cut SQ1l b: stock :117's int 1 in (1 - mu_val); before, 1.0)
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(kappa_val)>>::value) {
                              take_the_partials_of_the_chunk(kappa_o, s, m,
                                                             stan::math::digamma(static_cast<double>(kappa_val))
                                                                 + mu_val * (log_y - digamma_mukappa)
                                                                 + (1 - mu_val) * (log1m_y - digamma_kappa_mukappa));
                        } else {
                              take_the_partials_of_the_chunk(kappa_o, s, m,
                                                             kappa_val.unaryExpr([](const double x) { return stan::math::digamma(x); })
                                                                 + mu_val * (log_y - digamma_mukappa)
                                                                 + (1 - mu_val) * (log1m_y - digamma_kappa_mukappa));
                        }
                  }
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's lines above)
            if (column_added_in_the_forward == &y_o) {
                  y_o.add_the_partials_of_the_rows(s, m, (mukappa - 1.0) / y_val + (kappa_val - mukappa - 1.0) / (y_val - 1.0));
            } else if (column_added_in_the_forward != nullptr) {
                  const auto digamma_mukappa = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(mukappa)>>::value) {
                              return stan::math::digamma(static_cast<double>(mukappa));
                        } else {
                              return w_digamma_mukappa.hold(mukappa.unaryExpr([](const double x) { return stan::math::digamma(x); }), m);
                        }
                  }();
                  const auto digamma_kappa_mukappa = [&]() {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(kappa_val - mukappa)>>::value) {
                              return stan::math::digamma(static_cast<double>(kappa_val - mukappa));
                        } else {
                              return w_digamma_kappa_mukappa.hold((kappa_val - mukappa).unaryExpr([](const double x) { return stan::math::digamma(x); }), m);
                        }
                  }();
                  if (column_added_in_the_forward == &mu_o) {
                        mu_o.add_the_partials_of_the_rows(s, m, kappa_val * (digamma_kappa_mukappa - digamma_mukappa + log_y - log1m_y));
                  } else {
                        if constexpr (std::is_arithmetic<std::decay_t<decltype(kappa_val)>>::value) {
                              kappa_o.add_the_partials_of_the_rows(s, m, stan::math::digamma(static_cast<double>(kappa_val)) + mu_val * (log_y - digamma_mukappa)
                                                                             + (1.0 - mu_val) * (log1m_y - digamma_kappa_mukappa));
                        } else {
                              kappa_o.add_the_partials_of_the_rows(s, m, kappa_val.unaryExpr([](const double x) { return stan::math::digamma(x); }) + mu_val * (log_y - digamma_mukappa)
                                                                             + (1.0 - mu_val) * (log1m_y - digamma_kappa_mukappa));
                        }
                  }
            }
      }
      (void)log_y_once;
      (void)log1m_y_once;
      (void)digamma_mukappa_once;
      (void)digamma_kappa_mukappa_once;
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            for (long i = s; i < s + m; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double kappa_i = kappa_o.value(i);
                  //// (Stan's checks: mu in (0, 1); kappa positive finite; y in [0, 1]; a row out of bounds takes no
                  ////  maths)
                  if (!(mu_i > 0 && mu_i < 1 && std::isfinite(kappa_i) && kappa_i > 0 && y_i >= 0 && y_i <= 1)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double log_y = y_is_a_number ? log_y_once : log(y_i);
                  const double log1m_y = y_is_a_number ? log1m_y_once : log1m(y_i);
                  const double mukappa = mu_kappa_are_numbers ? mukappa_once : mu_i * kappa_i;
                  if constexpr (kappa_summand) {
                        if (kappa_o.is_a_column) sum_lgamma_kappa += lgamma(kappa_i);
                  }
                  if constexpr (mu_kappa_summand) {
                        if (!mu_kappa_are_numbers) sum_lgamma_mukappa += lgamma(mukappa) + lgamma(kappa_i - mukappa);
                  }
                  sum_of_the_y_terms += (mukappa - 1) * log_y + (kappa_i - mukappa - 1) * log1m_y;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, (mukappa - 1) / y_i + (kappa_i - mukappa - 1) / (y_i - 1));
                  }
                  if constexpr (mu_has_vars || kappa_has_vars) {
                        const double digamma_mukappa = mu_kappa_are_numbers ? digamma_mukappa_once : digamma(mukappa);
                        const double digamma_kappa_mukappa = mu_kappa_are_numbers ? digamma_kappa_mukappa_once
                                                                                  : digamma(kappa_i - mukappa);
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i,
                                                    kappa_i
                                                        * (digamma_kappa_mukappa - digamma_mukappa + log_y - log1m_y));
                        }
                        if constexpr (kappa_has_vars) {
                              kappa_o.take_the_partial(i,
                                                       digamma(kappa_i) + mu_i * (log_y - digamma_mukappa)
                                                           + (1 - mu_i) * (log1m_y - digamma_kappa_mukappa));
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_less(function, "Location parameter", stan::math::value_of(mu), 1.0);
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(kappa));
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0, 1);
      }
      const size_t N = static_cast<size_t>(R);
      double logp = 0.0;
      if constexpr (kappa_summand) {
            if (!kappa_o.is_a_column) sum_lgamma_kappa = lgamma(kappa0);
            logp += sum_lgamma_kappa * N / (kappa_o.is_a_column ? N : size_t(1));
      }
      if constexpr (mu_kappa_summand) {
            if (mu_kappa_are_numbers) sum_lgamma_mukappa = lgamma(mukappa_once) + lgamma(kappa0 - mukappa_once);
            logp -= sum_lgamma_mukappa * N / (mu_kappa_are_numbers ? size_t(1) : N);
      }
      logp += sum_of_the_y_terms;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of beta_proportion_lpdf (prim/prob/beta_proportion_lpdf.hpp), as the chunk loop above
            ////  takes them: mukappa = mu kappa; (mukappa - 1) / y + (kappa - mukappa - 1) / (y - 1) for y; kappa
            ////  (digamma(kappa - mukappa) - digamma(mukappa) + log(y) - log1m(y)) for mu; digamma(kappa) + mu (log(y) -
            ////  digamma(mukappa)) + (1 - mu) (log1m(y) - digamma(kappa - mukappa)) for kappa; the operands' values from
            ////  their own records)
            const auto lines = [piece_of_log_y = w_log_y](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& kappa_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const kappa_room = rooms[2];
                  //// (cut EX4e: a one-value operand's log / digamma once, as stock's log_y and log1m_y sized to y,
                  ////  digamma(mukappa) and digamma(kappa_val - mukappa) sized to mu kappa, and digamma(kappa_val),
                  ////  prim/prob/beta_proportion_lpdf.hpp :83-87, :106-120)
                  const bool either_room = mu_room != nullptr || kappa_room != nullptr;
                  const bool y_is_one_value = !y_r.is_a_column;
                  const bool mukappa_is_one_value = !mu_r.is_a_column && !kappa_r.is_a_column;
                  const double log_y_of_a_scalar = (either_room && y_is_one_value) ? std::log(y_r.value(s)) : 0.0;
                  const double log1m_y_of_a_scalar
                      = (either_room && y_is_one_value) ? stan::math::log1m(y_r.value(s)) : 0.0;
                  const double mukappa_of_scalars = mukappa_is_one_value ? mu_r.value(s) * kappa_r.value(s) : 0.0;
                  const double digamma_mukappa_of_scalars
                      = (either_room && mukappa_is_one_value) ? stan::math::digamma(mukappa_of_scalars) : 0.0;
                  const double digamma_kappa_mukappa_of_scalars
                      = (either_room && mukappa_is_one_value)
                            ? stan::math::digamma(kappa_r.value(s) - mukappa_of_scalars)
                            : 0.0;
                  const double digamma_kappa_of_a_scalar
                      = (kappa_room != nullptr && !kappa_r.is_a_column) ? stan::math::digamma(kappa_r.value(s)) : 0.0;
                  //// (cut KL1bp: a column y's log_y as stock's held log(y_val) (:83-84), Eigen's packet log over the chunk,
                  ////  in the forward's piece; a one-number y keeps its scalar log above)
                  double* place_of_log_y = nullptr;
                  if (either_room && !y_is_one_value && m > 0) {
                        if (piece_of_log_y.place == nullptr || piece_of_log_y.room < m) {
                              ::nico::auto_chunking::never_run_unchunked("beta_proportion_lpdf's lines with no piece of the forward for log_y", m);
                        }
                        place_of_log_y = piece_of_log_y.place;
                        for (long i = s; i < s + m; i++) place_of_log_y[i - s] = y_r.value(i);
                        partials_of_a_chunk log_y_of_the_chunk(place_of_log_y, m);
                        log_y_of_the_chunk = log_y_of_the_chunk.log();
                  }
                  for (long i = s; i < s + m; i++) {
                        const double y_val = y_r.value(i);
                        const double mu_val = mu_r.value(i);
                        const double kappa_val = kappa_r.value(i);
                        const double mukappa = mu_val * kappa_val;
                        if (y_room != nullptr) {
                              y_room[i - s] = (mukappa - 1.0) / y_val + (kappa_val - mukappa - 1.0) / (y_val - 1.0);
                        }
                        if (mu_room != nullptr || kappa_room != nullptr) {
                              // const double log_y = std::log(y_val);
                              // const double log1m_y = stan::math::log1m(y_val);
                              // const double digamma_mukappa = stan::math::digamma(mukappa);
                              // const double digamma_kappa_mukappa = stan::math::digamma(kappa_val - mukappa);
                              // const double log_y = y_is_one_value ? log_y_of_a_scalar : std::log(y_val);
                              const double log_y = y_is_one_value ? log_y_of_a_scalar : place_of_log_y[i - s];
                              const double log1m_y = y_is_one_value ? log1m_y_of_a_scalar : stan::math::log1m(y_val);
                              const double digamma_mukappa
                                  = mukappa_is_one_value ? digamma_mukappa_of_scalars : stan::math::digamma(mukappa);
                              const double digamma_kappa_mukappa = mukappa_is_one_value
                                                                       ? digamma_kappa_mukappa_of_scalars
                                                                       : stan::math::digamma(kappa_val - mukappa);
                              if (mu_room != nullptr) {
                                    mu_room[i - s] = kappa_val * (digamma_kappa_mukappa - digamma_mukappa + log_y - log1m_y);
                              }
                              if (kappa_room != nullptr) {
                                    // kappa_room[i - s] = stan::math::digamma(kappa_val) + mu_val * (log_y - digamma_mukappa)
                                    //                     + (1.0 - mu_val) * (log1m_y - digamma_kappa_mukappa);
                                    kappa_room[i - s]
                                        = (kappa_r.is_a_column ? stan::math::digamma(kappa_val) : digamma_kappa_of_a_scalar)
                                          + mu_val * (log_y - digamma_mukappa) + (1.0 - mu_val) * (log1m_y - digamma_kappa_mukappa);
                              }
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
