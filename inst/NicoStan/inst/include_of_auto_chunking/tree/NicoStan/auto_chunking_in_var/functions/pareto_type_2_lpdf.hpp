#pragma once
//// pareto_type_2_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/pareto_type_2_lpdf.hpp, term for term and in its order
//// (log1p_scaled_diff = log1p((y - mu) / lambda); log alpha, -log lambda, -(alpha + 1) log1p_scaled_diff; its
//// partials through inv_sum = 1 / (lambda + y - mu) and alpha_div_sum), written into the store of the evaluation made
//// once instead of the containers Stan makes. The forward runs the value and each row's partials chunk by chunk; the
//// one node's reverse adds the adjoint times the partials chunk by chunk. A scalar operand's log is taken once, as
//// Stan's broadcast takes it once. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD9: streaming vari node for pareto_type_2_lpdf(y_const, mu_scalar, lambda_scalar, alpha_held) over a
////  pure-numbers held alpha DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_type_2_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      const double lambda_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;
      stan::math::vari* const lambda_vi_;
      const double d_lambda_;

      node_of_streamed_pareto_type_2_lpdf_alpha(const double value,
                                                const long alpha_place,
                                                const long R,
                                                const long rows_of_a_chunk,
                                                const double* const y_ptr,
                                                const double y_scalar,
                                                const double mu_val,
                                                const double lambda_val,
                                                stan::math::vari* const mu_vi,
                                                const double d_mu,
                                                stan::math::vari* const lambda_vi,
                                                const double d_lambda)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_val_(mu_val),
            lambda_val_(lambda_val),
            mu_vi_(mu_vi),
            d_mu_(d_mu),
            lambda_vi_(lambda_vi),
            d_lambda_(d_lambda) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (mu_vi_ != nullptr) {
                  mu_vi_->adj_ += seed * d_mu_;
            }
            if (lambda_vi_ != nullptr) {
                  lambda_vi_->adj_ += seed * d_lambda_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double mu_v = mu_val_;
            const double lambda_v = lambda_val_;
            const double log1p_sc = y_ptr_ == nullptr ? std::log1p((y_scalar_ - mu_v) / lambda_v) : 0.0;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(vals, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         const auto log1p_scaled
                                                             = ((y_v - mu_v) / lambda_v).unaryExpr([](const double x) { return std::log1p(x); });
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (alpha_v.inverse() - log1p_scaled);
                                                   } else {
                                                         Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                             = seed * (alpha_v.inverse() - log1p_sc);
                                                   }
                                             });

      }

};

//// (cut SD19: streaming vari node for pareto_type_2_lpdf(y_const, mu_scalar, lambda_held, alpha_scalar) over a
////  pure-numbers held lambda DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_type_2_lpdf_lambda final : public stan::math::vari {

public:
      const long lambda_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      const double alpha_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_pareto_type_2_lpdf_lambda(const double value,
                                                 const long lambda_place,
                                                 const long R,
                                                 const long rows_of_a_chunk,
                                                 const double* const y_ptr,
                                                 const double y_scalar,
                                                 const double mu_val,
                                                 const double alpha_val,
                                                 stan::math::vari* const mu_vi,
                                                 const double d_mu,
                                                 stan::math::vari* const alpha_vi,
                                                 const double d_alpha)
          : stan::math::vari(value),
            lambda_place_(lambda_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_val_(mu_val),
            alpha_val_(alpha_val),
            mu_vi_(mu_vi),
            d_mu_(d_mu),
            alpha_vi_(alpha_vi),
            d_alpha_(d_alpha) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (mu_vi_ != nullptr) {
                  mu_vi_->adj_ += seed * d_mu_;
            }
            if (alpha_vi_ != nullptr) {
                  alpha_vi_->adj_ += seed * d_alpha_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double mu_v = mu_val_;
            const double alpha_v = alpha_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(lambda_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double lambda_k = vals[k];
                                                         const double diff = (y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc) - mu_v;
                                                         const double inv_sum = 1.0 / (lambda_k + diff);
                                                         adjs[k] = seed * ((alpha_v * inv_sum) * diff / lambda_k - inv_sum);
                                                   }
                                             });

      }

};

//// (cut SD21: streaming vari node for pareto_type_2_lpdf(y_const, mu_held, lambda_scalar, alpha_scalar) over a
////  pure-numbers held mu DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_type_2_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double lambda_val_;
      const double alpha_val_;
      stan::math::vari* const lambda_vi_;
      const double d_lambda_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_pareto_type_2_lpdf_mu(const double value,
                                             const long mu_place,
                                             const long R,
                                             const long rows_of_a_chunk,
                                             const double* const y_ptr,
                                             const double y_scalar,
                                             const double lambda_val,
                                             const double alpha_val,
                                             stan::math::vari* const lambda_vi,
                                             const double d_lambda,
                                             stan::math::vari* const alpha_vi,
                                             const double d_alpha)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            lambda_val_(lambda_val),
            alpha_val_(alpha_val),
            lambda_vi_(lambda_vi),
            d_lambda_(d_lambda),
            alpha_vi_(alpha_vi),
            d_alpha_(d_alpha) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (lambda_vi_ != nullptr) {
                  lambda_vi_->adj_ += seed * d_lambda_;
            }
            if (alpha_vi_ != nullptr) {
                  alpha_vi_->adj_ += seed * d_alpha_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double lambda_v = lambda_val_;
            const double alpha_v = alpha_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double inv_sum = 1.0 / (lambda_v + (y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc) - vals[k]);
                                                         adjs[k] = seed * (inv_sum + alpha_v * inv_sum);
                                                   }
                                             });

      }

};

//// (cut SD29: TH2 streaming vari node for pareto_type_2_lpdf(y_const, mu_scalar, lambda_held, alpha_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_type_2_lpdf_lambda_alpha final : public stan::math::vari {

public:
      const long lambda_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_pareto_type_2_lpdf_lambda_alpha(const double value,
                                                       const long lambda_place,
                                                       const long alpha_place,
                                                       const long R,
                                                       const long rows_of_a_chunk,
                                                       const double* const y_ptr,
                                                       const double y_scalar,
                                                       const double mu_val,
                                                       stan::math::vari* const mu_vi,
                                                       const double d_mu)
          : stan::math::vari(value),
            lambda_place_(lambda_place),
            alpha_place_(alpha_place),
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
                                                            const double* const lambda_vals,
                                                            double* const lambda_adjs,
                                                            const double* const alpha_vals,
                                                            double* const alpha_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double diff = (y_ptr != nullptr ? y_ptr[b + k] : y_sc) - mu_v;
                        const double lam_k = lambda_vals[k];
                        const double a_k = alpha_vals[k];
                        const double inv_sum = 1.0 / (lam_k + diff);
                        lambda_adjs[k] = seed * ((a_k * inv_sum) * diff / lam_k - inv_sum);
                        alpha_adjs[k] = seed * (1.0 / a_k - std::log1p(diff / lam_k));
                  }
            };
            stream_pure_numbers_two_held_reverse(lambda_place_, alpha_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD31: TH2 streaming vari node for pareto_type_2_lpdf(y_const, mu_held, lambda_held, alpha_scalar) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_type_2_lpdf_mu_lambda final : public stan::math::vari {

public:
      const long mu_place_;
      const long lambda_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_pareto_type_2_lpdf_mu_lambda(const double value,
                                                    const long mu_place,
                                                    const long lambda_place,
                                                    const long R,
                                                    const long rows_of_a_chunk,
                                                    const double* const y_ptr,
                                                    const double y_scalar,
                                                    const double alpha_val,
                                                    stan::math::vari* const alpha_vi,
                                                    const double d_alpha)
          : stan::math::vari(value),
            mu_place_(mu_place),
            lambda_place_(lambda_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            alpha_val_(alpha_val),
            alpha_vi_(alpha_vi),
            d_alpha_(d_alpha) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (alpha_vi_ != nullptr) {
                  alpha_vi_->adj_ += seed * d_alpha_;
            }
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const double alpha_v = alpha_val_;
            const auto on_chunk = [seed, y_ptr, y_sc, alpha_v](const long b,
                                                               const long m,
                                                               const double* const mu_vals,
                                                               double* const mu_adjs,
                                                               const double* const lambda_vals,
                                                               double* const lambda_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double diff = (y_ptr != nullptr ? y_ptr[b + k] : y_sc) - mu_vals[k];
                        const double lam_k = lambda_vals[k];
                        const double inv_sum = 1.0 / (lam_k + diff);
                        mu_adjs[k] = seed * ((alpha_v + 1.0) * inv_sum);
                        lambda_adjs[k] = seed * ((alpha_v * inv_sum) * diff / lam_k - inv_sum);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, lambda_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD32: TH2 streaming vari node for pareto_type_2_lpdf(y_const, mu_held, lambda_scalar, alpha_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_pareto_type_2_lpdf_mu_alpha final : public stan::math::vari {

public:
      const long mu_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double lambda_val_;
      stan::math::vari* const lambda_vi_;
      const double d_lambda_;

      node_of_streamed_pareto_type_2_lpdf_mu_alpha(const double value,
                                                   const long mu_place,
                                                   const long alpha_place,
                                                   const long R,
                                                   const long rows_of_a_chunk,
                                                   const double* const y_ptr,
                                                   const double y_scalar,
                                                   const double lambda_val,
                                                   stan::math::vari* const lambda_vi,
                                                   const double d_lambda)
          : stan::math::vari(value),
            mu_place_(mu_place),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            lambda_val_(lambda_val),
            lambda_vi_(lambda_vi),
            d_lambda_(d_lambda) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (lambda_vi_ != nullptr) {
                  lambda_vi_->adj_ += seed * d_lambda_;
            }
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const double lam_v = lambda_val_;
            const double inv_lam = 1.0 / lam_v;
            const auto on_chunk = [seed, y_ptr, y_sc, lam_v, inv_lam](const long b,
                                                                      const long m,
                                                                      const double* const mu_vals,
                                                                      double* const mu_adjs,
                                                                      const double* const alpha_vals,
                                                                      double* const alpha_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double diff = (y_ptr != nullptr ? y_ptr[b + k] : y_sc) - mu_vals[k];
                        const double a_k = alpha_vals[k];
                        const double inv_sum = 1.0 / (lam_v + diff);
                        mu_adjs[k] = seed * ((a_k + 1.0) * inv_sum);
                        alpha_adjs[k] = seed * (1.0 / a_k - std::log1p(diff * inv_lam));
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, alpha_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> pareto_type_2_lpdf_by_chunks(const T_y& y,
                                                                               const T_loc& mu,
                                                                               const T_scale& lambda,
                                                                               const T_shape& alpha) {

      using stan::math::include_summand;
      static constexpr const char* function = "pareto_type_2_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Scale parameter", lambda, "Shape parameter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, lambda, alpha));
      //// (cut SD9: Task 20b O(chunk_size) streaming path for pareto_type_2_lpdf(y_const, mu_scalar, lambda_scalar, alpha_held))
      constexpr bool sd9_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd9_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                    && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                    && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                    && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd9_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd9_lambda_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  const double lambda_val = static_cast<double>(stan::math::value_of(lambda));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd9_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const lambda_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd9_lambda_has_vars) {
                              return lambda.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd9_mu_has_vars || sd9_lambda_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              if constexpr (sd9_mu_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                              }
                              if constexpr (sd9_lambda_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), lambda_vi);
                              }
                        }
                  }
                  const bool lambda_ok = lambda_val > 0.0 && std::isfinite(lambda_val);
                  const double log_lambda = lambda_ok ? std::log(lambda_val) : 0.0;
                  const double log1p_sc = (sd9_y_is_scalar && lambda_ok && y_sc >= mu_val) ? std::log1p((y_sc - mu_val) / lambda_val) : 0.0;
                  const double inv_sum_sc = (sd9_y_is_scalar && lambda_ok && y_sc >= mu_val) ? (1.0 / (lambda_val + y_sc - mu_val)) : 0.0;
                  constexpr bool sd9_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd9_lambda_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd9_every_summand = include_summand<propto, T_y, T_loc, T_scale, T_shape>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_log_alpha = 0.0;
                  double sum_alpha_p1_log1p = 0.0;
                  double d_mu = 0.0;
                  double d_lambda = 0.0;
                  bool every_row_checks = lambda_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_v(vals, m);
                                                             const bool alpha_ok = ((alpha_v > 0.0) && (alpha_v < inf)).all();
                                                             if (!alpha_ok && !has_bad_alpha) {
                                                                   for (long k = 0; k < m; k++) {
                                                                         if (!(vals[k] > 0.0 && vals[k] < inf)) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd9_y_is_scalar) {
                                                                   y_ok = (y_sc >= mu_val);
                                                                   if (!y_ok && !has_bad_y) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v >= mu_val).all();
                                                                   if (!y_ok && !has_bad_y) {
                                                                         for (long k = 0; k < m; k++) {
                                                                               if (!(y_ptr[b + k] >= mu_val)) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             if (!y_ok || !lambda_ok || !alpha_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             if constexpr (sd9_alpha_summand) {
                                                                   sum_log_alpha += alpha_v.log().sum();
                                                             }
                                                             if constexpr (sd9_y_is_scalar) {
                                                                   if constexpr (sd9_every_summand) {
                                                                         sum_alpha_p1_log1p += ((alpha_v + 1.0) * log1p_sc).sum();
                                                                   }
                                                                   if constexpr (sd9_mu_has_vars) {
                                                                         d_mu += (inv_sum_sc + alpha_v * inv_sum_sc).sum();
                                                                   }
                                                                   if constexpr (sd9_lambda_has_vars) {
                                                                         d_lambda += ((alpha_v * inv_sum_sc) * (y_sc - mu_val) / lambda_val - inv_sum_sc).sum();
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   if constexpr (sd9_every_summand) {
                                                                         const auto log1p_v
                                                                             = ((y_v - mu_val) / lambda_val).unaryExpr([](const double x) { return std::log1p(x); });
                                                                         add_the_sum_of_the_chunk(sum_alpha_p1_log1p, (alpha_v + 1.0) * log1p_v, m);
                                                                   }
                                                                   if constexpr (sd9_mu_has_vars || sd9_lambda_has_vars) {
                                                                         const auto inv_sum = (lambda_val + y_v - mu_val).inverse();
                                                                         if constexpr (sd9_mu_has_vars) {
                                                                               d_mu += (inv_sum + alpha_v * inv_sum).sum();
                                                                         }
                                                                         if constexpr (sd9_lambda_has_vars) {
                                                                               d_lambda += ((alpha_v * inv_sum) * (y_v - mu_val) / lambda_val - inv_sum).sum();
                                                                         }
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_greater_or_equal(function, "Random variable", first_bad_y, mu_val);
                              }
                              if (!lambda_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", lambda_val);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                        }
                        double logp = 0.0;
                        if constexpr (sd9_alpha_summand) {
                              logp += sum_log_alpha;
                        }
                        if constexpr (sd9_lambda_summand) {
                              logp -= log_lambda * static_cast<double>(R);
                        }
                        if constexpr (sd9_every_summand) {
                              logp -= sum_alpha_p1_log1p;
                        }
                        return stan::math::var(new node_of_streamed_pareto_type_2_lpdf_alpha(logp,
                                                                                             held_place,
                                                                                             R,
                                                                                             stream_chunk,
                                                                                             y_ptr,
                                                                                             y_sc,
                                                                                             mu_val,
                                                                                             lambda_val,
                                                                                             mu_vi,
                                                                                             d_mu,
                                                                                             lambda_vi,
                                                                                             d_lambda));
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            const double mu_val = static_cast<double>(stan::math::value_of(mu));
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(mu_val) && can_stream_pure_numbers_held_operand(lambda, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd19_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd19_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd19_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd19_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd19_mu_has_vars || sd19_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd19_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                              if constexpr (sd19_alpha_has_vars) note_outer_ptr_if_chunk_open(st, alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double log_alpha = alpha_ok ? std::log(alpha_val) : 0.0;
                  const double inv_alpha = alpha_ok ? (1.0 / alpha_val) : 0.0;
                  constexpr bool sd19_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd19_lambda_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd19_every_summand = include_summand<propto, T_y, T_loc, T_scale, T_shape>::value;
                  double sum_log_lambda = 0.0;
                  double sum_log1p = 0.0;
                  double d_mu = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = true;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double lambda_k = vals[k];
                                                                   if (!(lambda_k > 0.0 && std::isfinite(lambda_k))) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_lambda) {
                                                                               has_bad_lambda = true;
                                                                               first_bad_lambda = lambda_k;
                                                                         }
                                                                   }
                                                                   const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (!(y_k >= mu_val)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok || !alpha_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             for (long k = 0; k < m; k++) {
                                                                   const double lambda_k = vals[k];
                                                                   const double diff = (sd9_y_is_scalar ? y_sc : y_ptr[b + k]) - mu_val;
                                                                   const double l1p = std::log1p(diff / lambda_k);
                                                                   if constexpr (sd19_lambda_summand) {
                                                                         sum_log_lambda += std::log(lambda_k);
                                                                   }
                                                                   if constexpr (sd19_every_summand) {
                                                                         sum_log1p += l1p;
                                                                   }
                                                                   if constexpr (sd19_mu_has_vars) {
                                                                         const double inv_sum = 1.0 / (lambda_k + diff);
                                                                         d_mu += inv_sum + alpha_val * inv_sum;
                                                                   }
                                                                   if constexpr (sd19_alpha_has_vars) {
                                                                         d_alpha += inv_alpha - l1p;
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_greater_or_equal(function, "Random variable", first_bad_y, mu_val);
                              }
                              if (has_bad_lambda) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_lambda);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                              return 0.0;
                        }
                        double logp = 0.0;
                        if constexpr (sd19_alpha_summand) {
                              logp += log_alpha * static_cast<double>(R);
                        }
                        if constexpr (sd19_lambda_summand) {
                              logp -= sum_log_lambda;
                        }
                        if constexpr (sd19_every_summand) {
                              logp -= (alpha_val + 1.0) * sum_log1p;
                        }
                        return stan::math::var(new node_of_streamed_pareto_type_2_lpdf_lambda(logp, held_place, R, stream_chunk, y_ptr, y_sc, mu_val, alpha_val, mu_vi, d_mu, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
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
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd21_lambda_has_vars = !stan::is_constant_all<T_scale>::value;
                  constexpr bool sd21_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double lambda_val = static_cast<double>(stan::math::value_of(lambda));
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const lambda_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_lambda_has_vars) {
                              return lambda.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd21_lambda_has_vars || sd21_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd21_lambda_has_vars) note_outer_ptr_if_chunk_open(st, lambda_vi);
                              if constexpr (sd21_alpha_has_vars) note_outer_ptr_if_chunk_open(st, alpha_vi);
                        }
                  }
                  const bool lambda_ok = lambda_val > 0.0 && std::isfinite(lambda_val);
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double inv_lambda = lambda_ok ? (1.0 / lambda_val) : 0.0;
                  const double log_lambda = lambda_ok ? std::log(lambda_val) : 0.0;
                  const double log_alpha = alpha_ok ? std::log(alpha_val) : 0.0;
                  const double inv_alpha = alpha_ok ? (1.0 / alpha_val) : 0.0;
                  constexpr bool sd21_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd21_lambda_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd21_every_summand = include_summand<propto, T_y, T_loc, T_scale, T_shape>::value;
                  double sum_log1p = 0.0;
                  double d_lambda = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = lambda_ok && alpha_ok;
                  bool has_bad_y_mu = false;
                  double first_bad_y = 0.0;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = lambda_ok && alpha_ok;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   const double mu_k = vals[k];
                                                                   if (!(y_k >= mu_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y_mu) {
                                                                               has_bad_y_mu = true;
                                                                               first_bad_y = y_k;
                                                                               first_bad_mu = mu_k;
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_log1p = 0.0;
                                                             double chunk_d_lambda = 0.0;
                                                             double chunk_d_alpha = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double diff = (y_ptr != nullptr ? y_ptr[b + k] : y_sc) - vals[k];
                                                                   const double log1p_sd = std::log1p(diff * inv_lambda);
                                                                   chunk_log1p += log1p_sd;
                                                                   if constexpr (sd21_lambda_has_vars) {
                                                                         const double inv_sum = 1.0 / (lambda_val + diff);
                                                                         chunk_d_lambda += (alpha_val * inv_sum) * diff * inv_lambda - inv_sum;
                                                                   }
                                                                   if constexpr (sd21_alpha_has_vars) {
                                                                         chunk_d_alpha += inv_alpha - log1p_sd;
                                                                   }
                                                             }
                                                             sum_log1p += chunk_log1p;
                                                             if constexpr (sd21_lambda_has_vars) d_lambda += chunk_d_lambda;
                                                             if constexpr (sd21_alpha_has_vars) d_alpha += chunk_d_alpha;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y_mu) {
                                    stan::math::check_greater_or_equal(function, "Random variable", first_bad_y, first_bad_mu);
                              }
                              if (!lambda_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", lambda_val);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              }
                        }
                        if constexpr (!sd21_every_summand) {
                              return 0.0;
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd21_alpha_summand) {
                              logp += log_alpha * N_rows;
                        }
                        if constexpr (sd21_lambda_summand) {
                              logp -= log_lambda * N_rows;
                        }
                        logp -= (alpha_val + 1.0) * sum_log1p;
                        return stan::math::var(new node_of_streamed_pareto_type_2_lpdf_mu(logp,
                                                                                          held_place,
                                                                                          R,
                                                                                          stream_chunk,
                                                                                          y_ptr,
                                                                                          y_sc,
                                                                                          lambda_val,
                                                                                          alpha_val,
                                                                                          lambda_vi,
                                                                                          d_lambda,
                                                                                          alpha_vi,
                                                                                          d_alpha));
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            //// (cut SD29: TH2 O(chunk_size) zero-scratch streaming path for pareto_type_2_lpdf(y_const, mu_scalar, lambda_held, alpha_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long lambda_place = -1;
            long alpha_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(lambda, R, lambda_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && lambda_place != alpha_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd29_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd29_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd29_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_inf = !std::isnan(mu_val) && !std::isfinite(mu_val);
                  constexpr bool sd29_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd29_lambda_summand = include_summand<propto, T_scale>::value;
                  double sum_log_alpha = 0.0;
                  double sum_log_lambda = 0.0;
                  double sum_ap1_log1p = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = true;
                  bool has_inf_edge = mu_inf;
                  bool has_bad_ge = false;
                  double first_bad_ge_y = 0.0;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const lambda_vals,
                                            const double* const alpha_vals) {
                        bool chunk_ok = !mu_inf;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double lam_k = lambda_vals[k];
                              const double a_k = alpha_vals[k];
                              if (!(y_k >= mu_val)) {
                                    chunk_ok = false;
                                    if (!has_bad_ge) {
                                          has_bad_ge = true;
                                          first_bad_ge_y = y_k;
                                    }
                              } else if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_inf_edge = true;
                              }
                              if (!(lam_k > 0.0 && std::isfinite(lam_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_lambda) {
                                          has_bad_lambda = true;
                                          first_bad_lambda = lam_k;
                                    }
                              }
                              if (!(a_k > 0.0 && std::isfinite(a_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_ge || has_bad_lambda || has_bad_alpha) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double diff = y_k - mu_val;
                              const double lam_k = lambda_vals[k];
                              const double a_k = alpha_vals[k];
                              if constexpr (sd29_alpha_summand) sum_log_alpha += std::log(a_k);
                              if constexpr (sd29_lambda_summand) sum_log_lambda += std::log(lam_k);
                              sum_ap1_log1p += (a_k + 1.0) * std::log1p(diff / lam_k);
                              if constexpr (sd29_mu_has_vars) {
                                    const double inv_sum = 1.0 / (lam_k + diff);
                                    d_mu += inv_sum + a_k * inv_sum;
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(lambda_place, alpha_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_ge) {
                                    stan::math::check_greater_or_equal(function, "Random variable", first_bad_ge_y, mu_val);
                              }
                              if (has_bad_lambda) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_lambda);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                        }
                        if (!has_inf_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                                    return 0.0;
                              }
                              double logp = 0.0;
                              if constexpr (sd29_alpha_summand) logp += sum_log_alpha;
                              if constexpr (sd29_lambda_summand) logp -= sum_log_lambda;
                              logp -= sum_ap1_log1p;
                              return stan::math::var(new node_of_streamed_pareto_type_2_lpdf_lambda_alpha(logp,
                                                                                                           lambda_place,
                                                                                                           alpha_place,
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
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            //// (cut SD31: TH2 O(chunk_size) zero-scratch streaming path for pareto_type_2_lpdf(y_const, mu_held, lambda_held, alpha_scalar))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long mu_place = -1;
            long lambda_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(lambda, R, lambda_place)
                && mu_place != lambda_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd31_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd31_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd31_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = alpha_val > 0.0 && std::isfinite(alpha_val);
                  const double log_alpha = alpha_ok ? std::log(alpha_val) : 0.0;
                  constexpr bool sd31_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd31_lambda_summand = include_summand<propto, T_scale>::value;
                  double sum_log_lambda = 0.0;
                  double sum_log1p = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool has_inf_edge = false;
                  bool has_bad_ge = false;
                  double first_bad_ge_y = 0.0;
                  double first_bad_ge_mu = 0.0;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const lambda_vals) {
                        bool chunk_ok = alpha_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double lam_k = lambda_vals[k];
                              if (!(y_k >= mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_ge) {
                                          has_bad_ge = true;
                                          first_bad_ge_y = y_k;
                                          first_bad_ge_mu = mu_k;
                                    }
                              } else if (!std::isfinite(y_k) || !std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    has_inf_edge = true;
                              }
                              if (!(lam_k > 0.0 && std::isfinite(lam_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_lambda) {
                                          has_bad_lambda = true;
                                          first_bad_lambda = lam_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_ge || has_bad_lambda || !alpha_ok) every_row_checks = false;
                              return;
                        }
                        double chunk_log_lam = 0.0;
                        double chunk_log1p = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double diff = y_k - mu_vals[k];
                              const double lam_k = lambda_vals[k];
                              chunk_log1p += std::log1p(diff / lam_k);
                              if constexpr (sd31_lambda_summand) {
                                    chunk_log_lam += std::log(lam_k);
                              }
                        }
                        sum_log1p += chunk_log1p;
                        if constexpr (sd31_lambda_summand) sum_log_lambda += chunk_log_lam;
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, lambda_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_ge) {
                                    stan::math::check_greater_or_equal(function, "Random variable", first_bad_ge_y, first_bad_ge_mu);
                              }
                              if (has_bad_lambda) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_lambda);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_positive_finite(function, "Shape parameter", alpha_val);
                              }
                        }
                        if (!has_inf_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd31_alpha_summand) logp += log_alpha * N_rows;
                              if constexpr (sd31_lambda_summand) logp -= sum_log_lambda;
                              logp -= (alpha_val + 1.0) * sum_log1p;
                              const double d_alpha = sd31_alpha_has_vars ? ((1.0 / alpha_val) * N_rows - sum_log1p) : 0.0;
                              return stan::math::var(new node_of_streamed_pareto_type_2_lpdf_mu_lambda(logp,
                                                                                                       mu_place,
                                                                                                       lambda_place,
                                                                                                       R,
                                                                                                       stream_chunk,
                                                                                                       y_ptr,
                                                                                                       y_sc,
                                                                                                       alpha_val,
                                                                                                       alpha_vi,
                                                                                                       d_alpha));
                        }
                  }
            }
      } else if constexpr ((sd9_y_is_scalar || sd9_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            //// (cut SD32: TH2 O(chunk_size) zero-scratch streaming path for pareto_type_2_lpdf(y_const, mu_held, lambda_scalar, alpha_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd9_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long mu_place = -1;
            long alpha_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && mu_place != alpha_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd9_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd9_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd32_lambda_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double lambda_val = static_cast<double>(stan::math::value_of(lambda));
                  stan::math::vari* const lambda_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd32_lambda_has_vars) {
                              return lambda.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd32_lambda_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), lambda_vi);
                        }
                  }
                  const bool lambda_ok = lambda_val > 0.0 && std::isfinite(lambda_val);
                  const double inv_lambda = lambda_ok ? (1.0 / lambda_val) : 0.0;
                  const double log_lambda = lambda_ok ? std::log(lambda_val) : 0.0;
                  constexpr bool sd32_alpha_summand = include_summand<propto, T_shape>::value;
                  constexpr bool sd32_lambda_summand = include_summand<propto, T_scale>::value;
                  double sum_log_alpha = 0.0;
                  double sum_ap1_log1p = 0.0;
                  double d_lambda = 0.0;
                  bool every_row_checks = lambda_ok;
                  bool has_inf_edge = false;
                  bool has_bad_ge = false;
                  double first_bad_ge_y = 0.0;
                  double first_bad_ge_mu = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const alpha_vals) {
                        bool chunk_ok = lambda_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double a_k = alpha_vals[k];
                              if (!(y_k >= mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_ge) {
                                          has_bad_ge = true;
                                          first_bad_ge_y = y_k;
                                          first_bad_ge_mu = mu_k;
                                    }
                              } else if (!std::isfinite(y_k) || !std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    has_inf_edge = true;
                              }
                              if (!(a_k > 0.0 && std::isfinite(a_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_ge || !lambda_ok || has_bad_alpha) every_row_checks = false;
                              return;
                        }
                        double chunk_log_a = 0.0;
                        double chunk_ap1 = 0.0;
                        double chunk_d_lam = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd9_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double diff = y_k - mu_vals[k];
                              const double a_k = alpha_vals[k];
                              chunk_ap1 += (a_k + 1.0) * std::log1p(diff * inv_lambda);
                              if constexpr (sd32_alpha_summand) {
                                    chunk_log_a += std::log(a_k);
                              }
                              if constexpr (sd32_lambda_has_vars) {
                                    const double inv_sum = 1.0 / (lambda_val + diff);
                                    chunk_d_lam += (a_k * inv_sum) * diff * inv_lambda - inv_sum;
                              }
                        }
                        sum_ap1_log1p += chunk_ap1;
                        if constexpr (sd32_alpha_summand) sum_log_alpha += chunk_log_a;
                        if constexpr (sd32_lambda_has_vars) d_lambda += chunk_d_lam;
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, alpha_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_ge) {
                                    stan::math::check_greater_or_equal(function, "Random variable", first_bad_ge_y, first_bad_ge_mu);
                              }
                              if (!lambda_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", lambda_val);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                              }
                        }
                        if (!has_inf_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd32_alpha_summand) logp += sum_log_alpha;
                              if constexpr (sd32_lambda_summand) logp -= log_lambda * N_rows;
                              logp -= sum_ap1_log1p;
                              return stan::math::var(new node_of_streamed_pareto_type_2_lpdf_mu_alpha(logp,
                                                                                                      mu_place,
                                                                                                      alpha_place,
                                                                                                      R,
                                                                                                      stream_chunk,
                                                                                                      y_ptr,
                                                                                                      y_sc,
                                                                                                      lambda_val,
                                                                                                      lambda_vi,
                                                                                                      d_lambda));
                        }
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>()
                                      + bytes_of_a_row_of<T_shape>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>() + number_column_copied_under_kind_3<T_shape>();
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, lambda, alpha)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(lambda, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& lambda_o = o[2];
      operand_run_by_chunks& alpha_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool lambda_takes_it_here = lambda_has_vars && !(lambda_o.is_a_column && lambda_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      constexpr bool alpha_summand = include_summand<propto, T_shape>::value;
      constexpr bool lambda_summand = include_summand<propto, T_scale>::value;
      constexpr bool every_operand_summand = include_summand<propto, T_y, T_loc, T_scale, T_shape>::value;
      //// (the log of a scalar operand, taken once: Stan takes it once and broadcasts it to every row)
      const double log_alpha_of_a_scalar = alpha_o.is_a_column ? 0.0 : std::log(alpha_o.number);
      const double log_lambda_of_a_scalar = lambda_o.is_a_column ? 0.0 : std::log(lambda_o.number);
      double logp = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(lambda_has_vars)
                                       + static_cast<int>(alpha_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (mu_has_vars ? mu_o : (lambda_has_vars ? lambda_o : alpha_o));
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of pareto_type_2_lpdf on each chunk, term for term: log1p_scaled_diff =
      ////  log1p((y_val - mu_val) / lambda_val) held in the one workspace of the chunks (Stan's to_ref),
      ////  sum(log(alpha_val)), sum(log(lambda_val)) (of a scalar, the one number above, once a row as Stan's
      ////  * N / size), sum((alpha_val + 1) log1p_scaled_diff), inv_sum = inv(lambda_val + y_val - mu_val),
      ////  alpha_div_sum = alpha_val inv_sum, deriv_1_2 = inv_sum + alpha_div_sum and the partials -deriv_1_2, deriv_1_2,
      ////  alpha_div_sum (y_val - mu_val) / lambda_val - inv_sum, inv(alpha_val) - log1p_scaled_diff; Stan's three
      ////  summands kept apart and added in Stan's order after the chunks)
      constexpr bool lambda_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      constexpr bool alpha_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_shape>>::value;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      double sum_log_alpha = 0.0;
      double sum_log_lambda = 0.0;
      double sum_alpha_plus_1_log1p_scaled_diff = 0.0;
      workspace_of_a_chunk w_log1p_scaled_diff, w_inv_sum, w_alpha_div_sum, w_deriv_1_2;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(lambda_o, lambda, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            //// (Stan's checks: y at least mu; lambda, alpha positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val >= mu_val)
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity))
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity));
            //// (cut SQ1j b: stock :62-63 holds log1p_scaled_diff only when alpha has vars (to_ref_if<shape>); else it is the
            ////  lazy log1p, worked out once a row inside the sum below and never held. Before, the hold always, kept)
            // const auto log1p_scaled_diff = w_log1p_scaled_diff.hold(log1p_of((y_val - mu_val) / lambda_val), n);
            const auto log1p_scaled_diff = [&]() {
                  if constexpr (alpha_has_vars) {
                        return w_log1p_scaled_diff.hold(log1p_of((y_val - mu_val) / lambda_val), n);
                  } else {
                        return log1p_of((y_val - mu_val) / lambda_val);
                  }
            }();
            if constexpr (alpha_summand) {
                  if constexpr (alpha_is_a_scalar) {
                        sum_log_alpha += sum_of_the_chunk(log_alpha_of_a_scalar, n);
                  } else {
                        sum_log_alpha += sum_of_the_chunk(log_of(alpha_val), n);
                  }
            }
            if constexpr (lambda_summand) {
                  if constexpr (lambda_is_a_scalar) {
                        sum_log_lambda += sum_of_the_chunk(log_lambda_of_a_scalar, n);
                  } else {
                        sum_log_lambda += sum_of_the_chunk(log_of(lambda_val), n);
                  }
            }
            if constexpr (every_operand_summand) {
                  //// (cut SQ1j: stock holds log1p_scaled_diff only when alpha has vars; else it is log1p's lazy lambda, with
                  ////  no packets, so its sum (:72) is sequential through every chunk)
                  if constexpr (alpha_has_vars) {
                        sum_alpha_plus_1_log1p_scaled_diff += sum_of_the_chunk((alpha_val + 1.0) * log1p_scaled_diff, n);
                  } else {
                        //// (cut SQ1j b: the lazy log1p_scaled_diff itself; before, log1p_of((y_val - mu_val) / lambda_val) again)
                        add_the_sum_of_the_chunk(sum_alpha_plus_1_log1p_scaled_diff, (alpha_val + 1.0) * log1p_scaled_diff, n);
                  }
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here || mu_takes_it_here || lambda_takes_it_here) {
                  const auto inv_sum = w_inv_sum.hold(1.0 / (lambda_val + y_val - mu_val), n);
                  const auto alpha_div_sum = w_alpha_div_sum.hold(alpha_val * inv_sum, n);
                  if (y_takes_it_here || mu_takes_it_here) {
                        const auto deriv_1_2 = w_deriv_1_2.hold(inv_sum + alpha_div_sum, n);
                        if (y_takes_it_here) {
                              take_the_partials_of_the_chunk(y_o, s, n, -deriv_1_2);
                        }
                        if (mu_takes_it_here) {
                              take_the_partials_of_the_chunk(mu_o, s, n, deriv_1_2);
                        }
                  }
                  if (lambda_takes_it_here) {
                        take_the_partials_of_the_chunk(lambda_o, s, n,
                                                       alpha_div_sum * (y_val - mu_val) / lambda_val - inv_sum);
                  }
            }
            if (alpha_takes_it_here) {
                  take_the_partials_of_the_chunk(alpha_o, s, n, 1.0 / alpha_val - log1p_scaled_diff);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's -deriv_1_2 for
            ////  y, deriv_1_2 for mu, alpha_div_sum (y - mu) / lambda - inv_sum for lambda, inv(alpha) - log1p_scaled_diff
            ////  for alpha)
            if (column_added_in_the_forward == &alpha_o) {
                  alpha_o.add_the_partials_of_the_rows(s, n, 1.0 / alpha_val - log1p_scaled_diff);
            } else if (column_added_in_the_forward != nullptr) {
                  const auto inv_sum = w_inv_sum.hold(1.0 / (lambda_val + y_val - mu_val), n);
                  const auto alpha_div_sum = w_alpha_div_sum.hold(alpha_val * inv_sum, n);
                  if (column_added_in_the_forward == &lambda_o) {
                        lambda_o.add_the_partials_of_the_rows(s, n, alpha_div_sum * (y_val - mu_val) / lambda_val - inv_sum);
                  } else {
                        const auto deriv_1_2 = w_deriv_1_2.hold(inv_sum + alpha_div_sum, n);
                        if (column_added_in_the_forward == &y_o) {
                              y_o.add_the_partials_of_the_rows(s, n, -deriv_1_2);
                        } else {
                              mu_o.add_the_partials_of_the_rows(s, n, deriv_1_2);
                        }
                  }
            }
      }
      //// (Stan's own log density, its terms in its order)
      //// (cut SN1pt2, cdb946f3's 20:0x: stock's sum(log(x)) * N / size(x), left to right (:69-74); a one-number
      ////  operand's sum is its one log, size 1; the terms before, kept)
      // if constexpr (alpha_summand) logp += sum_log_alpha;
      // if constexpr (lambda_summand) logp -= sum_log_lambda;
      if constexpr (alpha_summand) {
            const double S_alpha = alpha_o.is_a_column ? sum_log_alpha : log_alpha_of_a_scalar;
            logp += S_alpha * static_cast<double>(R) / static_cast<double>(stan::math::size(alpha));
      }
      if constexpr (lambda_summand) {
            const double S_lambda = lambda_o.is_a_column ? sum_log_lambda : log_lambda_of_a_scalar;
            logp -= S_lambda * static_cast<double>(R) / static_cast<double>(stan::math::size(lambda));
      }
      if constexpr (every_operand_summand) logp -= sum_alpha_plus_1_log1p_scaled_diff;
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(lambda_o, lambda, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_i = y_o.value(i);
                  const double mu_i = mu_o.value(i);
                  const double lambda_i = lambda_o.value(i);
                  const double alpha_i = alpha_o.value(i);
                  //// (Stan's checks: y at least mu; lambda, alpha positive finite)
                  every_row_checks = every_row_checks && y_i >= mu_i && std::isfinite(lambda_i) && lambda_i > 0
                      && std::isfinite(alpha_i) && alpha_i > 0;
                  const double log1p_scaled_diff = std::log1p((y_i - mu_i) / lambda_i);
                  //// (Stan's own log density, its terms in its order)
                  if constexpr (alpha_summand) {
                        logp += alpha_o.is_a_column ? std::log(alpha_i) : log_alpha_of_a_scalar;
                  }
                  if constexpr (lambda_summand) {
                        logp -= lambda_o.is_a_column ? std::log(lambda_i) : log_lambda_of_a_scalar;
                  }
                  if constexpr (every_operand_summand) {
                        logp -= (alpha_i + 1.0) * log1p_scaled_diff;
                  }
                  //// (Stan's partials)
                  if constexpr (y_has_vars || mu_has_vars || lambda_has_vars) {
                        const double inv_sum = 1.0 / (lambda_i + y_i - mu_i);
                        const double alpha_div_sum = alpha_i * inv_sum;
                        if constexpr (y_has_vars || mu_has_vars) {
                              const double deriv_1_2 = inv_sum + alpha_div_sum;
                              if constexpr (y_has_vars) {
                                    y_o.take_the_partial(i, -deriv_1_2);
                              }
                              if constexpr (mu_has_vars) {
                                    mu_o.take_the_partial(i, deriv_1_2);
                              }
                        }
                        if constexpr (lambda_has_vars) {
                              lambda_o.take_the_partial(i, alpha_div_sum * (y_i - mu_i) / lambda_i - inv_sum);
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, 1.0 / alpha_i - log1p_scaled_diff);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_greater_or_equal(function, "Random variable", stan::math::value_of(y),
                                               stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(lambda));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of pareto_type_2_lpdf, as the chunk loop above takes them (prim/prob/pareto_type_2_lpdf.hpp
            ////  :82-105): inv_sum = 1 / (lambda + y - mu), alpha_div_sum = alpha inv_sum, deriv_1_2 = inv_sum +
            ////  alpha_div_sum: -deriv_1_2 for y, deriv_1_2 for mu, alpha_div_sum (y - mu) / lambda - inv_sum for lambda,
            ////  1 / alpha - log1p((y - mu) / lambda) for alpha; the operands' values from their own records, nothing
            ////  captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& lambda_r = operands[2];
                  const operand_run_by_chunks& alpha_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const lambda_room = rooms[2];
                  double* const alpha_room = rooms[3];
                  //// (cut EX5j, LG1's form: each operand once a chunk, its number or a Map of its plain values + s, then
                  ////  stock's own expressions (prim/prob/pareto_type_2_lpdf.hpp :77-104) into the rooms, log1p through
                  ////  log1p_of as apply_scalar_unary. A column with no plain values keeps the loop below)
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
                                    view_of(lambda_r, [&](const auto& lambda_v) {
                                          view_of(alpha_r, [&](const auto& alpha_v) {
                                                if constexpr (!(std::is_arithmetic<std::decay_t<decltype(y_v + mu_v + lambda_v + alpha_v)>>::value)) {
                                                      const auto inv_sum = [&]() {
                                                            const auto lambda_plus_y_minus_mu = lambda_v + y_v - mu_v;
                                                            if constexpr (std::is_arithmetic<std::decay_t<decltype(lambda_plus_y_minus_mu)>>::value) {
                                                                  return 1.0 / static_cast<double>(lambda_plus_y_minus_mu);
                                                            } else {
                                                                  return lambda_plus_y_minus_mu.inverse();
                                                            }
                                                      }();
                                                      const auto alpha_div_sum = alpha_v * inv_sum;
                                                      if (y_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -(inv_sum + alpha_div_sum);
                                                      if (mu_room != nullptr) Eigen::Map<Eigen::Array<double, -1, 1>>(mu_room, m) = inv_sum + alpha_div_sum;
                                                      if (lambda_room != nullptr) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(lambda_room, m) = alpha_div_sum * (y_v - mu_v) / lambda_v - inv_sum;
                                                      }
                                                      if (alpha_room != nullptr) {
                                                            Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = [&]() {
                                                                  if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_v)>>::value) {
                                                                        return 1.0 / static_cast<double>(alpha_v);
                                                                  } else {
                                                                        return alpha_v.inverse();
                                                                  }
                                                            }() - log1p_of((y_v - mu_v) / lambda_v);
                                                      }
                                                      the_chunk_is_done = true;
                                                }
                                          });
                                    });
                              });
                        });
                  }
                  if (the_chunk_is_done) return;
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double mu_val = mu_r.value(n);
                        const double lambda_val = lambda_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double inv_sum = 1.0 / (lambda_val + y_val - mu_val);
                        const double alpha_div_sum = alpha_val * inv_sum;
                        const double deriv_1_2 = inv_sum + alpha_div_sum;
                        if (y_room != nullptr) y_room[n - s] = -deriv_1_2;
                        if (mu_room != nullptr) mu_room[n - s] = deriv_1_2;
                        if (lambda_room != nullptr) lambda_room[n - s] = alpha_div_sum * (y_val - mu_val) / lambda_val - inv_sum;
                        if (alpha_room != nullptr) alpha_room[n - s] = 1.0 / alpha_val - std::log1p((y_val - mu_val) / lambda_val);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
