#pragma once
//// gumbel_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gumbel_lpdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. The forward runs the value and each row's partials
//// chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than
//// min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD7: streaming vari node for gumbel_lpdf(y_const, mu_held, beta_scalar) over a pure-numbers held mu DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281638L, zero O(R) stores)
class node_of_streamed_gumbel_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double beta_val_;
      stan::math::vari* const beta_vi_;
      const double d_beta_;

      node_of_streamed_gumbel_lpdf_mu(const double value,
                                      const long mu_place,
                                      const long R,
                                      const long rows_of_a_chunk,
                                      const double* const y_ptr,
                                      const double y_scalar,
                                      const double beta_val,
                                      stan::math::vari* const beta_vi,
                                      const double d_beta)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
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
            const double inv_beta = 1.0 / beta_val_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (-(inv_beta * (-(y_v - mu_v) * inv_beta).exp() - inv_beta));
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (-(inv_beta * (-(y_scalar_ - mu_v) * inv_beta).exp() - inv_beta));
                                                   }
                                             });

      }

};

//// (cut SD14: streaming vari node for gumbel_lpdf(y_const, mu_scalar, beta_held) over a pure-numbers held beta DAG,
////  Task 20b: 8 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_gumbel_lpdf_beta final : public stan::math::vari {

public:
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_gumbel_lpdf_beta(const double value,
                                        const long beta_place,
                                        const long R,
                                        const long rows_of_a_chunk,
                                        const double* const y_ptr,
                                        const double y_scalar,
                                        const double mu_val,
                                        stan::math::vari* const mu_vi,
                                        const double d_mu)
          : stan::math::vari(value),
            beta_place_(beta_place),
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
            stream_pure_numbers_held_reverse(beta_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                   const auto inv_b = beta_v.inverse();
                                                   if (y_ptr_ != nullptr) {
                                                         const auto z = (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m) - mu_v) * inv_b;
                                                         const auto scaled_diff = inv_b * (-z).exp() - inv_b;
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (-z * scaled_diff - inv_b);
                                                   } else {
                                                         const auto z = (y_scalar_ - mu_v) * inv_b;
                                                         const auto scaled_diff = inv_b * (-z).exp() - inv_b;
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (-z * scaled_diff - inv_b);
                                                   }
                                             });

      }

};

//// (cut SD26: TH2 streaming vari node for gumbel_lpdf(y_const, mu_held, beta_held) over two pure-numbers held DAGs,
////  zero chain scratch, zero O(R) stores)
class node_of_streamed_gumbel_lpdf_mu_beta final : public stan::math::vari {

public:
      const long mu_place_;
      const long beta_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_gumbel_lpdf_mu_beta(const double value,
                                           const long mu_place,
                                           const long beta_place,
                                           const long R,
                                           const long rows_of_a_chunk,
                                           const double* const y_ptr,
                                           const double y_scalar)
          : stan::math::vari(value),
            mu_place_(mu_place),
            beta_place_(beta_place),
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
                                                      const double* const beta_vals,
                                                      double* const beta_adjs) {
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(mu_vals, m);
                  const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(beta_vals, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> mu_out(mu_adjs, m);
                  Eigen::Map<Eigen::Array<double, -1, 1>> beta_out(beta_adjs, m);
                  const auto inv_b = beta_v.inverse();
                  if (y_ptr != nullptr) {
                        const auto z = (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, m) - mu_v) * inv_b;
                        mu_out = seed * (inv_b - inv_b * (-z).exp());
                        beta_out = z * mu_out - seed * inv_b;
                  } else {
                        const auto z = (y_sc - mu_v) * inv_b;
                        mu_out = seed * (inv_b - inv_b * (-z).exp());
                        beta_out = z * mu_out - seed * inv_b;
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, beta_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_loc, T_scale> gumbel_lpdf_by_chunks(const T_y& y,
                                                               const T_loc& mu,
                                                               const T_scale& beta) {

      using stan::math::include_summand;
      using stan::math::inv;
      static constexpr const char* function = "gumbel_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, mu, beta));
      //// (cut SD7: Task 20b O(chunk_size) streaming path for gumbel_lpdf(y_const, mu_held, beta_scalar))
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
                  double* const work = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281638L>>(2 * chunk_cap).data();
                  double* const z_buf = work;
                  double* const exp_mz_buf = work + chunk_cap;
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
                  constexpr bool sd7_beta_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double beta_val = static_cast<double>(stan::math::value_of(beta));
                  stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd7_beta_has_vars) {
                              return beta.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd7_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta_vi);
                        }
                  }
                  const bool beta_ok = beta_val > 0.0;
                  const double inv_beta = beta_ok ? (1.0 / beta_val) : 0.0;
                  constexpr bool sd7_beta_summand = include_summand<propto, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_of_the_rows = 0.0;
                  double d_beta = 0.0;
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
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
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
                                                             }
                                                             every_row_checks = every_row_checks && y_ok && mu_ok;
                                                             if (!beta_ok || !y_ok || !mu_ok) return;
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> z(z_buf, m);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_mz(exp_mz_buf, m);
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   z = (y_sc - mu_v) * inv_beta;
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   z = (y_v - mu_v) * inv_beta;
                                                             }
                                                             exp_mz = (-z).exp();
                                                             sum_of_the_rows += sum_of_the_chunk(z + exp_mz, m);
                                                             if constexpr (sd7_beta_has_vars) {
                                                                   const auto scaled_diff = inv_beta * exp_mz - inv_beta;
                                                                   d_beta += sum_of_the_chunk(-z * scaled_diff - inv_beta, m);
                                                             }
                                                       })) {
                        if (!every_row_checks || !beta_ok) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              stan::math::check_positive(function, "Scale parameter", beta_val);
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        double logp = -sum_of_the_rows;
                        if constexpr (sd7_beta_summand) {
                              logp -= std::log(beta_val) * N;
                        }
                        return stan::math::var(new node_of_streamed_gumbel_lpdf_mu(logp, held_place, R, stream_chunk, y_ptr, y_sc, beta_val, beta_vi, d_beta));
                  }
            }
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(beta, R, held_place)) {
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
                  constexpr bool sd14_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd14_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd14_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  constexpr bool sd14_beta_summand = include_summand<propto, T_scale>::value;
                  double sum_of_the_rows = 0.0;
                  double sum_log_beta = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = true;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const exp_buf = sd14_mu_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(chunk_cap) : nullptr;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0L; k < m; k += 1L) {
                                                                   const double beta_k = vals[k];
                                                                   if ((beta_k > 0.0) == false) {
                                                                         chunk_ok = false;
                                                                         if (has_bad_beta == false) {
                                                                               has_bad_beta = true;
                                                                               first_bad_beta = beta_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (has_bad_y == false) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             if ((mu_ok == false) || (chunk_ok == false)) return;
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(vals, m);
                                                             const auto inv_b = beta_v.inverse();
                                                             if constexpr (sd7_y_is_scalar) {
                                                                   const auto z = (y_sc - mu_val) * inv_b;
                                                                   if constexpr (sd14_mu_has_vars) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> exp_mz(exp_buf, m);
                                                                         exp_mz = (-z).exp();
                                                                         sum_of_the_rows += (z + exp_mz).sum();
                                                                         d_mu += (inv_b - inv_b * exp_mz).sum();
                                                                   } else {
                                                                         sum_of_the_rows += (z + (-z).exp()).sum();
                                                                   }
                                                             } else {
                                                                   const auto z = (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, m) - mu_val) * inv_b;
                                                                   if constexpr (sd14_mu_has_vars) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> exp_mz(exp_buf, m);
                                                                         exp_mz = (-z).exp();
                                                                         sum_of_the_rows += (z + exp_mz).sum();
                                                                         d_mu += (inv_b - inv_b * exp_mz).sum();
                                                                   } else {
                                                                         sum_of_the_rows += (z + (-z).exp()).sum();
                                                                   }
                                                             }
                                                             if constexpr (sd14_beta_summand) {
                                                                   sum_log_beta += beta_v.log().sum();
                                                             }
                                                       })) {
                        if (!every_row_checks || !mu_ok) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              stan::math::check_finite(function, "Location parameter", mu_val);
                              if (has_bad_beta) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_beta);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        double logp = -sum_of_the_rows;
                        if constexpr (sd14_beta_summand) {
                              logp -= sum_log_beta;
                        }
                        return stan::math::var(new node_of_streamed_gumbel_lpdf_beta(logp, held_place, R, stream_chunk, y_ptr, y_sc, mu_val, mu_vi, d_mu));
                  }
            }
      } else if constexpr ((sd7_y_is_scalar || sd7_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD26: TH2 O(chunk_size) zero-scratch streaming path for gumbel_lpdf(y_const, mu_held, beta_held))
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
            long beta_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(beta, R, beta_place)
                && mu_place != beta_place) {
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
                  constexpr bool sd26_beta_summand = include_summand<propto, T_scale>::value;
                  double sum_of_the_rows = 0.0;
                  double sum_log_beta = 0.0;
                  bool every_row_checks = true;
                  bool has_inf_edge = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_beta = false;
                  double first_bad_beta = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const beta_vals) {
                        bool chunk_ok = true;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd7_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double b_k = beta_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_inf_edge = true;
                              }
                              if (!std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu) {
                                          has_bad_mu = true;
                                          first_bad_mu = mu_k;
                                    }
                              }
                              if (!(b_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_beta) {
                                          has_bad_beta = true;
                                          first_bad_beta = b_k;
                                    }
                              } else if (std::isinf(b_k)) {
                                    chunk_ok = false;
                                    has_inf_edge = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_mu || has_bad_beta) every_row_checks = false;
                              return;
                        }
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(mu_vals, m);
                        const Eigen::Map<const Eigen::Array<double, -1, 1>> beta_v(beta_vals, m);
                        if constexpr (sd7_y_is_scalar) {
                              const auto z = (y_sc - mu_v) / beta_v;
                              sum_of_the_rows += (z + (-z).exp()).sum();
                        } else {
                              const auto z = (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, m) - mu_v) / beta_v;
                              sum_of_the_rows += (z + (-z).exp()).sum();
                        }
                        if constexpr (sd26_beta_summand) {
                              sum_log_beta += beta_v.log().sum();
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, beta_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_beta) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_beta);
                              }
                        }
                        if (!has_inf_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
                                    return 0.0;
                              }
                              double logp = -sum_of_the_rows;
                              if constexpr (sd26_beta_summand) {
                                    logp -= sum_log_beta;
                              }
                              return stan::math::var(new node_of_streamed_gumbel_lpdf_mu_beta(logp,
                                                                                              mu_place,
                                                                                              beta_place,
                                                                                              R,
                                                                                              stream_chunk,
                                                                                              y_ptr,
                                                                                              y_sc));
                        }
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
      //// (operands 0, 1, 2: y, mu, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(beta, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool beta_takes_it_here = beta_has_vars && !(beta_o.is_a_column && beta_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool beta_summand = include_summand<propto, T_scale>::value;
      //// (a scalar beta: 1 / beta once, as Stan's inv(beta_val) of a scalar)
      const double inv_beta_of_a_scalar = beta_o.is_a_column ? 0.0 : inv(beta_o.number);
      double sum_of_the_rows = 0.0;
      double sum_log_beta = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, its rows zeroed where first
      ////  written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads
      ////  nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(beta_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : beta_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of gumbel_lpdf on each chunk, term for term: inv_beta = inv(beta_val) (of a scalar the
      ////  one number above), y_minus_mu_over_beta = (y_val - mu_val) inv_beta and exp_y_m_mu_over_beta =
      ////  exp(-y_minus_mu_over_beta) held in the one workspace of the chunks (Stan's to_ref), the sum of the two,
      ////  sum(log(beta_val)) of a column beta, scaled_diff = inv_beta exp_y_m_mu_over_beta - inv_beta and the partials
      ////  scaled_diff, -scaled_diff, -y_minus_mu_over_beta scaled_diff - inv_beta)
      constexpr bool beta_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_beta, w_y_minus_mu_over_beta, w_exp_y_m_mu_over_beta, w_scaled_diff;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto beta_val = values_of_the_chunk(beta_o, beta, s, n);
            //// (Stan's checks: y not NaN (equal to itself); mu finite; beta positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of(beta_val > 0.0);
            const auto inv_beta = [&]() {
                  if constexpr (beta_is_a_scalar) {
                        return inv_beta_of_a_scalar;
                  } else {
                        return w_inv_beta.hold(1.0 / beta_val, n);
                  }
            }();
            const auto y_minus_mu_over_beta = w_y_minus_mu_over_beta.hold((y_val - mu_val) * inv_beta, n);
            const auto exp_y_m_mu_over_beta = w_exp_y_m_mu_over_beta.hold(exp_of(-y_minus_mu_over_beta), n);
            sum_of_the_rows += sum_of_the_chunk(y_minus_mu_over_beta + exp_y_m_mu_over_beta, n);
            if constexpr (beta_summand && !beta_is_a_scalar) {
                  sum_log_beta += sum_of_the_chunk(log_of(beta_val), n);
            }
            if (y_takes_it_here || mu_takes_it_here || beta_takes_it_here) {
                  const auto scaled_diff = w_scaled_diff.hold(inv_beta * exp_y_m_mu_over_beta - inv_beta, n);
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, scaled_diff);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, -scaled_diff);
                  }
                  if (beta_takes_it_here) {
                        take_the_partials_of_the_chunk(beta_o, s, n, -y_minus_mu_over_beta * scaled_diff - inv_beta);
                  }
            }
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, Stan's: scaled_diff =
            ////  inv_beta exp_y_m_mu_over_beta - inv_beta; scaled_diff for y, -scaled_diff for mu, -y_minus_mu_over_beta
            ////  scaled_diff - inv_beta for beta)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  const auto scaled_diff = w_scaled_diff.hold(inv_beta * exp_y_m_mu_over_beta - inv_beta, n);
                  if (&c == &y_o) {
                        c.add_the_partials_of_the_rows(s, n, scaled_diff);
                  } else if (&c == &mu_o) {
                        c.add_the_partials_of_the_rows(s, n, -scaled_diff);
                  } else {
                        c.add_the_partials_of_the_rows(s, n, -y_minus_mu_over_beta * scaled_diff - inv_beta);
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double beta_i = beta_o.value(i);
                  //// (Stan's checks: y not NaN; mu finite; beta positive)
                  every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i) && beta_i > 0;
                  const double inv_beta_i = beta_o.is_a_column ? inv(beta_i) : inv_beta_of_a_scalar;
                  const double y_minus_mu_over_beta_i = (y_i - mu_i) * inv_beta_i;
                  const double exp_y_m_mu_over_beta_i = std::exp(-y_minus_mu_over_beta_i);
                  sum_of_the_rows += y_minus_mu_over_beta_i + exp_y_m_mu_over_beta_i;
                  if constexpr (beta_summand) {
                        if (beta_o.is_a_column) sum_log_beta += std::log(beta_i);
                  }
                  //// (Stan's partials: scaled_diff = exp(-(y - mu) / beta) / beta - 1 / beta; d/dy = scaled_diff,
                  ////  d/dmu = -scaled_diff, d/dbeta = -(y - mu) / beta scaled_diff - 1 / beta)
                  if constexpr (y_has_vars || mu_has_vars || beta_has_vars) {
                        const double scaled_diff_i = inv_beta_i * exp_y_m_mu_over_beta_i - inv_beta_i;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, scaled_diff_i);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, -scaled_diff_i);
                        }
                        if constexpr (beta_has_vars) {
                              beta_o.take_the_partial(i, -y_minus_mu_over_beta_i * scaled_diff_i - inv_beta_i);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(beta));
      }
      //// (Stan's own: no summand kept, the density is 0; gumbel_lpdf.hpp: if (!include_summand<propto, T_y, T_loc,
      ////  T_scale>::value) return 0.0)
      if constexpr (!include_summand<propto, T_y, T_loc, T_scale>::value) {
            return 0.0;
      }
      const double N = static_cast<double>(R);
      if constexpr (beta_summand) {
            if (!beta_o.is_a_column) sum_log_beta = std::log(beta_o.number) * N;
            //// (cut SN1gu, cdb946f3's 20:0x: stock's sum(log(beta)) * N / size(beta) (:81) for a column beta)
            if (beta_o.is_a_column) sum_log_beta = sum_log_beta * N / static_cast<double>(stan::math::size(beta));
      }
      double logp = -sum_of_the_rows;
      if constexpr (beta_summand) logp -= sum_log_beta;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of gumbel_lpdf, as the chunk loop above takes them: scaled_diff = inv_beta exp(-(y - mu)
            ////  inv_beta) - inv_beta for y, -scaled_diff for mu, -(y - mu) inv_beta scaled_diff - inv_beta for beta
            ////  (prim/prob/gumbel_lpdf.hpp :72-97); the operands' values read from their own records in the store, nothing
            ////  captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& beta_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const beta_room = rooms[2];
                  //// (cut NG1, NP1's form: each operand once a chunk, its one number or an Eigen Map of its plain values + s
                  ////  (AA1's place, set by its first value(s)); then Stan's own partials of the chunk as Eigen array
                  ////  expressions in stock's order (prim/prob/gumbel_lpdf.hpp): z = (y - mu) inv_beta, scaled_diff =
                  ////  inv_beta exp(-z) - inv_beta written once into the first room asked for, so exp runs once an element
                  ////  as stock's to_ref; mu's -scaled_diff and beta's -z scaled_diff - inv_beta read it from there, a
                  ////  room that holds it turned into its own partial last. A column with no plain values, or y and mu
                  ////  both single numbers, keeps the row loop below)
                  double* const room_of_scaled_diff = y_room != nullptr ? y_room : (mu_room != nullptr ? mu_room : beta_room);
                  bool the_chunk_is_done = false;
                  const auto view_of = [s, m](const operand_run_by_chunks& r, const auto& f) {
                        if (!r.is_a_column) {
                              f(r.value(s));
                              return;
                        }
                        (void)r.value(s);
                        if (r.plain_values != nullptr) f(Eigen::Map<const Eigen::Array<double, -1, 1>>(r.plain_values + s, m));
                  };
                  if (m > 0 && room_of_scaled_diff != nullptr) {
                        view_of(y_r, [&](const auto& y_v) {
                              view_of(mu_r, [&](const auto& mu_v) {
                                    view_of(beta_r, [&](const auto& beta_v) {
                                          if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v)>>::value
                                                          && std::is_arithmetic<std::decay_t<decltype(mu_v)>>::value)) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(room_of_scaled_diff, m);
                                                if constexpr (std::is_arithmetic<std::decay_t<decltype(beta_v)>>::value) {
                                                      //// (beta one number: inv_beta once, a double)
                                                      const double inv_beta = 1.0 / beta_v;
                                                      const auto z = (y_v - mu_v) * inv_beta;
                                                      scaled_diff = inv_beta * exp_of(-z) - inv_beta;
                                                      if (beta_room != nullptr && beta_room != room_of_scaled_diff) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -z * scaled_diff - inv_beta;
                                                      }
                                                      if (mu_room != nullptr && mu_room != room_of_scaled_diff) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = -scaled_diff;
                                                      }
                                                      if (beta_room == room_of_scaled_diff) scaled_diff = -z * scaled_diff - inv_beta;
                                                } else {
                                                      //// (beta a column: inv_beta the column's inverse, element by element)
                                                      const auto inv_beta = beta_v.inverse();
                                                      const auto z = (y_v - mu_v) * inv_beta;
                                                      scaled_diff = inv_beta * exp_of(-z) - inv_beta;
                                                      if (beta_room != nullptr && beta_room != room_of_scaled_diff) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(beta_room, m) = -z * scaled_diff - inv_beta;
                                                      }
                                                      if (mu_room != nullptr && mu_room != room_of_scaled_diff) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = -scaled_diff;
                                                      }
                                                      if (beta_room == room_of_scaled_diff) scaled_diff = -z * scaled_diff - inv_beta;
                                                }
                                                //// (mu's room holding scaled_diff, y asked for no room: mu's partial in place, last)
                                                if (mu_room == room_of_scaled_diff) scaled_diff = -scaled_diff;
                                                the_chunk_is_done = true;
                                          }
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double inv_beta = 1.0 / beta_r.value(n);
                        const double y_minus_mu_over_beta = (y_r.value(n) - mu_r.value(n)) * inv_beta;
                        const double scaled_diff = inv_beta * std::exp(-y_minus_mu_over_beta) - inv_beta;
                        if (y_room != nullptr) y_room[n - s] = scaled_diff;
                        if (mu_room != nullptr) mu_room[n - s] = -scaled_diff;
                        if (beta_room != nullptr) beta_room[n - s] = -y_minus_mu_over_beta * scaled_diff - inv_beta;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
