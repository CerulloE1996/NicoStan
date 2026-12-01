#pragma once
//// skew_normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/skew_normal_lpdf.hpp, term for term and in its order (z = (y - mu) / sigma,
//// log(erfc(-alpha z / sqrt(2))), the summands of the log density and its partials), one row at a time, written into
//// the store of the evaluation made once instead of the containers Stan makes. The forward runs the value and each
//// row's partials chunk by chunk, the chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint
//// times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/erfc.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut SD10: streaming vari node for skew_normal_lpdf(y_const, mu_held, sigma_scalar, alpha_scalar) over a
////  pure-numbers held mu DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281643L
////  same size in forward & reverse, zero O(R) stores)
class node_of_streamed_skew_normal_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double inv_sigma_;
      const double alpha_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_skew_normal_lpdf_mu(const double value,
                                           const long mu_place,
                                           const long R,
                                           const long rows_of_a_chunk,
                                           const double* const y_ptr,
                                           const double y_scalar,
                                           const double inv_sigma,
                                           const double alpha_val,
                                           stan::math::vari* const sigma_vi,
                                           const double d_sigma,
                                           stan::math::vari* const alpha_vi,
                                           const double d_alpha)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            inv_sigma_(inv_sigma),
            alpha_val_(alpha_val),
            sigma_vi_(sigma_vi),
            d_sigma_(d_sigma),
            alpha_vi_(alpha_vi),
            d_alpha_(d_alpha) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (sigma_vi_ != nullptr) {
                  sigma_vi_->adj_ += seed * d_sigma_;
            }
            if (alpha_vi_ != nullptr) {
                  alpha_vi_->adj_ += seed * d_alpha_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const work
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281643L>>(3 * chunk_cap).data();
            double* const z_buf = work;
            double* const log_erfc_buf = work + chunk_cap;
            double* const deriv_logerf_buf = work + 2 * chunk_cap;
            const double inv_s = inv_sigma_;
            const double alpha_v = alpha_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_erfc_arr(log_erfc_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> deriv_logerf_arr(deriv_logerf_buf, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         z_arr = (y_v - mu_v) * inv_s;
                                                   } else {
                                                         z_arr = (y_sc - mu_v) * inv_s;
                                                   }
                                                   log_erfc_arr = (-alpha_v * z_arr * stan::math::INV_SQRT_TWO).unaryExpr([](const double x) { return stan::math::erfc(x); }).log();
                                                   deriv_logerf_arr = stan::math::SQRT_TWO_OVER_SQRT_PI * (-(alpha_v * z_arr * stan::math::INV_SQRT_TWO).square() - log_erfc_arr).exp();
                                                   Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * ((z_arr - deriv_logerf_arr * alpha_v) * inv_s);
                                             });

      }

};

//// (cut SD19: streaming vari node for skew_normal_lpdf(y_const, mu_scalar, sigma_held, alpha_scalar) over a
////  pure-numbers held sigma DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_normal_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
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

      node_of_streamed_skew_normal_lpdf_sigma(const double value,
                                              const long sigma_place,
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
            sigma_place_(sigma_place),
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
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double inv_s = 1.0 / vals[k];
                                                         const double z = ((y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc) - mu_v) * inv_s;
                                                         const double az = alpha_v * z * stan::math::INV_SQRT_TWO;
                                                         const double log_erfc = std::log(stan::math::erfc(-az));
                                                         const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                                                         adjs[k] = seed * (((z - deriv_logerf * alpha_v) * z - 1.0) * inv_s);
                                                   }
                                             });

      }

};

//// (cut SD20: streaming vari node for skew_normal_lpdf(y_const, mu_scalar, sigma_scalar, alpha_held) over a
////  pure-numbers held alpha DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_normal_lpdf_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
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

      node_of_streamed_skew_normal_lpdf_alpha(const double value,
                                              const long alpha_place,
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
            alpha_place_(alpha_place),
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
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double z = ((y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc) - mu_v) * inv_s;
                                                         const double az = vals[k] * z * stan::math::INV_SQRT_TWO;
                                                         const double log_erfc = std::log(stan::math::erfc(-az));
                                                         const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                                                         adjs[k] = seed * (deriv_logerf * z);
                                                   }
                                             });

      }

};

//// (cut SD29: TH2 streaming vari node for skew_normal_lpdf(y_const, mu_held, sigma_held, alpha_scalar) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_normal_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double alpha_val_;
      stan::math::vari* const alpha_vi_;
      const double d_alpha_;

      node_of_streamed_skew_normal_lpdf_mu_sigma(const double value,
                                                 const long mu_place,
                                                 const long sigma_place,
                                                 const long R,
                                                 const long rows_of_a_chunk,
                                                 const double* const y_ptr,
                                                 const double y_scalar,
                                                 const double alpha_val,
                                                 stan::math::vari* const alpha_vi,
                                                 const double d_alpha)
          : stan::math::vari(value),
            mu_place_(mu_place),
            sigma_place_(sigma_place),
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
                                                               const double* const sigma_vals,
                                                               double* const sigma_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double inv_s = 1.0 / sigma_vals[k];
                        const double z = (y_k - mu_vals[k]) * inv_s;
                        const double az = alpha_v * z * stan::math::INV_SQRT_TWO;
                        const double log_erfc = std::log(stan::math::erfc(-az));
                        const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                        const double term = z - deriv_logerf * alpha_v;
                        mu_adjs[k] = seed * (term * inv_s);
                        sigma_adjs[k] = seed * ((term * z - 1.0) * inv_s);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD31: TH2 streaming vari node for skew_normal_lpdf(y_const, mu_held, sigma_scalar, alpha_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_normal_lpdf_mu_alpha final : public stan::math::vari {

public:
      const long mu_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double inv_sigma_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_skew_normal_lpdf_mu_alpha(const double value,
                                                 const long mu_place,
                                                 const long alpha_place,
                                                 const long R,
                                                 const long rows_of_a_chunk,
                                                 const double* const y_ptr,
                                                 const double y_scalar,
                                                 const double inv_sigma,
                                                 stan::math::vari* const sigma_vi,
                                                 const double d_sigma)
          : stan::math::vari(value),
            mu_place_(mu_place),
            alpha_place_(alpha_place),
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
                                                             const double* const alpha_vals,
                                                             double* const alpha_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double z = (y_k - mu_vals[k]) * inv_s;
                        const double a_k = alpha_vals[k];
                        const double az = a_k * z * stan::math::INV_SQRT_TWO;
                        const double log_erfc = std::log(stan::math::erfc(-az));
                        const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                        mu_adjs[k] = seed * ((z - deriv_logerf * a_k) * inv_s);
                        alpha_adjs[k] = seed * (deriv_logerf * z);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, alpha_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD32: TH2 streaming vari node for skew_normal_lpdf(y_const, mu_scalar, sigma_held, alpha_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_skew_normal_lpdf_sigma_alpha final : public stan::math::vari {

public:
      const long sigma_place_;
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_skew_normal_lpdf_sigma_alpha(const double value,
                                                    const long sigma_place,
                                                    const long alpha_place,
                                                    const long R,
                                                    const long rows_of_a_chunk,
                                                    const double* const y_ptr,
                                                    const double y_scalar,
                                                    const double mu_val,
                                                    stan::math::vari* const mu_vi,
                                                    const double d_mu)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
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
                                                            const double* const sigma_vals,
                                                            double* const sigma_adjs,
                                                            const double* const alpha_vals,
                                                            double* const alpha_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double inv_s = 1.0 / sigma_vals[k];
                        const double z = (y_k - mu_v) * inv_s;
                        const double a_k = alpha_vals[k];
                        const double az = a_k * z * stan::math::INV_SQRT_TWO;
                        const double log_erfc = std::log(stan::math::erfc(-az));
                        const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                        sigma_adjs[k] = seed * (((z - deriv_logerf * a_k) * z - 1.0) * inv_s);
                        alpha_adjs[k] = seed * (deriv_logerf * z);
                  }
            };
            stream_pure_numbers_two_held_reverse(sigma_place_, alpha_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_shape>
stan::return_type_t<T_y, T_loc, T_scale, T_shape> skew_normal_lpdf_by_chunks(const T_y& y,
                                                                              const T_loc& mu,
                                                                              const T_scale& sigma,
                                                                              const T_shape& alpha) {

      using stan::math::erfc;
      using stan::math::include_summand;
      static constexpr const char* function = "skew_normal_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma, "Shape paramter", alpha);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, alpha));
      //// (cut SD10: Task 20b O(chunk_size) streaming path for skew_normal_lpdf(y_const, mu_held, sigma_scalar, alpha_scalar))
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
                    && stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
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
                  const long chunk_cap = std::min(R, stream_chunk);
                  double* const work
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281643L>>(3 * chunk_cap).data();
                  double* const z_buf = work;
                  double* const log_erfc_buf = work + chunk_cap;
                  double* const deriv_logerf_buf = work + 2 * chunk_cap;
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
                  constexpr bool sd10_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd10_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd10_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd10_sigma_has_vars || sd10_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              if constexpr (sd10_sigma_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                              }
                              if constexpr (sd10_alpha_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                              }
                        }
                  }
                  const bool alpha_ok = std::isfinite(alpha_val);
                  const bool sigma_ok = sigma_val > 0.0;
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  constexpr bool sd10_const_summand = include_summand<propto>::value;
                  constexpr bool sd10_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd10_y_mu_sigma_summand = include_summand<propto, T_y, T_loc, T_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_log_erfc = 0.0;
                  double sum_square_z = 0.0;
                  double d_sigma = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok && sigma_ok;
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
                                                             if constexpr (sd10_y_is_scalar) {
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
                                                             if (!y_ok || !mu_ok || !alpha_ok || !sigma_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> z_arr(z_buf, m);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_erfc_arr(log_erfc_buf, m);
                                                             if constexpr (sd10_y_is_scalar) {
                                                                   z_arr = (y_sc - mu_v) * inv_sigma;
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   z_arr = (y_v - mu_v) * inv_sigma;
                                                             }
                                                             log_erfc_arr = (-alpha_val * z_arr * stan::math::INV_SQRT_TWO).unaryExpr([](const double x) { return stan::math::erfc(x); }).log();
                                                             sum_log_erfc += log_erfc_arr.sum();
                                                             if constexpr (sd10_y_mu_sigma_summand) {
                                                                   sum_square_z += z_arr.square().sum();
                                                             }
                                                             if constexpr (sd10_sigma_has_vars || sd10_alpha_has_vars) {
                                                                   Eigen::Map<Eigen::Array<double, -1, 1>> deriv_logerf_arr(deriv_logerf_buf, m);
                                                                   deriv_logerf_arr = stan::math::SQRT_TWO_OVER_SQRT_PI * (-(alpha_val * z_arr * stan::math::INV_SQRT_TWO).square() - log_erfc_arr).exp();
                                                                   if constexpr (sd10_sigma_has_vars) {
                                                                         d_sigma += (((z_arr - deriv_logerf_arr * alpha_val) * z_arr - 1.0) * inv_sigma).sum();
                                                                   }
                                                                   if constexpr (sd10_alpha_has_vars) {
                                                                         d_alpha += (deriv_logerf_arr * z_arr).sum();
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (!alpha_ok) {
                                    stan::math::check_finite(function, "Shape parameter", alpha_val);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive(function, "Scale parameter", sigma_val);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = sum_log_erfc;
                        if constexpr (sd10_const_summand) {
                              logp -= stan::math::HALF_LOG_TWO_PI * N_rows;
                        }
                        if constexpr (sd10_sigma_summand) {
                              logp -= log_sigma * N_rows;
                        }
                        if constexpr (sd10_y_mu_sigma_summand) {
                              logp -= sum_square_z * 0.5;
                        }
                        return stan::math::var(new node_of_streamed_skew_normal_lpdf_mu(logp,
                                                                                        held_place,
                                                                                        R,
                                                                                        stream_chunk,
                                                                                        y_ptr,
                                                                                        y_sc,
                                                                                        inv_sigma,
                                                                                        alpha_val,
                                                                                        sigma_vi,
                                                                                        d_sigma,
                                                                                        alpha_vi,
                                                                                        d_alpha));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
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
                  constexpr bool sd19_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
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
                  const bool mu_ok = std::isfinite(mu_val);
                  const bool alpha_ok = std::isfinite(alpha_val);
                  constexpr bool sd19_const_summand = include_summand<propto>::value;
                  constexpr bool sd19_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd19_y_mu_sigma_summand = include_summand<propto, T_y, T_loc, T_scale>::value;
                  double sum_log_erfc = 0.0;
                  double sum_log_sigma = 0.0;
                  double sum_square_z = 0.0;
                  double d_mu = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = mu_ok && alpha_ok;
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
                                                                   if (!(sigma_k > 0.0)) {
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
                                                             if (!chunk_ok || !mu_ok || !alpha_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             for (long k = 0; k < m; k++) {
                                                                   const double sigma_k = vals[k];
                                                                   const double inv_s = 1.0 / sigma_k;
                                                                   const double z = ((sd10_y_is_scalar ? y_sc : y_ptr[b + k]) - mu_val) * inv_s;
                                                                   const double az = alpha_val * z * stan::math::INV_SQRT_TWO;
                                                                   const double log_erfc = std::log(erfc(-az));
                                                                   sum_log_erfc += log_erfc;
                                                                   if constexpr (sd19_sigma_summand) {
                                                                         sum_log_sigma += std::log(sigma_k);
                                                                   }
                                                                   if constexpr (sd19_y_mu_sigma_summand) {
                                                                         sum_square_z += z * z;
                                                                   }
                                                                   if constexpr (sd19_mu_has_vars || sd19_alpha_has_vars) {
                                                                         const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                                                                         if constexpr (sd19_mu_has_vars) {
                                                                               d_mu += (z - deriv_logerf * alpha_val) * inv_s;
                                                                         }
                                                                         if constexpr (sd19_alpha_has_vars) {
                                                                               d_alpha += deriv_logerf * z;
                                                                         }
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
                              if (!alpha_ok) {
                                    stan::math::check_finite(function, "Shape parameter", alpha_val);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                              return 0.0;
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = sum_log_erfc;
                        if constexpr (sd19_const_summand) {
                              logp -= stan::math::HALF_LOG_TWO_PI * N_rows;
                        }
                        if constexpr (sd19_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        if constexpr (sd19_y_mu_sigma_summand) {
                              logp -= sum_square_z * 0.5;
                        }
                        return stan::math::var(new node_of_streamed_skew_normal_lpdf_sigma(logp, held_place, R, stream_chunk, y_ptr, y_sc, mu_val, alpha_val, mu_vi, d_mu, alpha_vi, d_alpha));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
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
                  constexpr bool sd20_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd20_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd20_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd20_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd20_mu_has_vars || sd20_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd20_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                              if constexpr (sd20_sigma_has_vars) note_outer_ptr_if_chunk_open(st, sigma_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  const bool sigma_ok = sigma_val > 0.0;
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  constexpr bool sd20_const_summand = include_summand<propto>::value;
                  constexpr bool sd20_sigma_summand = include_summand<propto, T_scale>::value;
                  constexpr bool sd20_y_mu_sigma_summand = include_summand<propto, T_y, T_loc, T_scale>::value;
                  double sum_log_erfc = 0.0;
                  double sum_square_z = 0.0;
                  double d_mu = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = mu_ok && sigma_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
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
                                                                   const double a_k = vals[k];
                                                                   if (!std::isfinite(a_k)) {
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
                                                             double chunk_log_erfc = 0.0;
                                                             double chunk_sq_z = 0.0;
                                                             double chunk_d_mu = 0.0;
                                                             double chunk_d_sigma = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double z = ((y_ptr != nullptr ? y_ptr[b + k] : y_sc) - mu_val) * inv_sigma;
                                                                   const double a_k = vals[k];
                                                                   const double az = a_k * z * stan::math::INV_SQRT_TWO;
                                                                   const double log_erfc = std::log(erfc(-az));
                                                                   chunk_log_erfc += log_erfc;
                                                                   if constexpr (sd20_y_mu_sigma_summand) {
                                                                         chunk_sq_z += z * z;
                                                                   }
                                                                   if constexpr (sd20_mu_has_vars || sd20_sigma_has_vars) {
                                                                         const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                                                                         if constexpr (sd20_mu_has_vars) {
                                                                               chunk_d_mu += (z - deriv_logerf * a_k) * inv_sigma;
                                                                         }
                                                                         if constexpr (sd20_sigma_has_vars) {
                                                                               chunk_d_sigma += ((z - deriv_logerf * a_k) * z - 1.0) * inv_sigma;
                                                                         }
                                                                   }
                                                             }
                                                             sum_log_erfc += chunk_log_erfc;
                                                             if constexpr (sd20_y_mu_sigma_summand) sum_square_z += chunk_sq_z;
                                                             if constexpr (sd20_mu_has_vars) d_mu += chunk_d_mu;
                                                             if constexpr (sd20_sigma_has_vars) d_sigma += chunk_d_sigma;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive(function, "Scale parameter", sigma_val);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                              return 0.0;
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = sum_log_erfc;
                        if constexpr (sd20_const_summand) {
                              logp -= stan::math::HALF_LOG_TWO_PI * N_rows;
                        }
                        if constexpr (sd20_sigma_summand) {
                              logp -= log_sigma * N_rows;
                        }
                        if constexpr (sd20_y_mu_sigma_summand) {
                              logp -= sum_square_z * 0.5;
                        }
                        return stan::math::var(new node_of_streamed_skew_normal_lpdf_alpha(logp,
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
                           && stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            //// (cut SD29: TH2 O(chunk_size) zero-scratch streaming path for skew_normal_lpdf(y_const, mu_held, sigma_held, alpha_scalar))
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
                  constexpr bool sd29_alpha_has_vars = !stan::is_constant_all<T_shape>::value;
                  const double alpha_val = static_cast<double>(stan::math::value_of(alpha));
                  stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd29_alpha_has_vars) {
                              return alpha.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd29_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha_vi);
                        }
                  }
                  const bool alpha_ok = std::isfinite(alpha_val);
                  constexpr bool sd29_const_summand = include_summand<propto>::value;
                  constexpr bool sd29_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_log_erfc = 0.0;
                  double sum_log_sigma = 0.0;
                  double sum_sq_z = 0.0;
                  double d_alpha = 0.0;
                  bool every_row_checks = alpha_ok;
                  bool has_inf_edge = false;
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
                        bool chunk_ok = alpha_ok;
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
                                    has_inf_edge = true;
                              }
                              if (!std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu) {
                                          has_bad_mu = true;
                                          first_bad_mu = mu_k;
                                    }
                              }
                              if (!(s_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_sigma) {
                                          has_bad_sigma = true;
                                          first_bad_sigma = s_k;
                                    }
                              } else if (std::isinf(s_k)) {
                                    chunk_ok = false;
                                    has_inf_edge = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_mu || !alpha_ok || has_bad_sigma) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double z = (y_k - mu_vals[k]) / sigma_vals[k];
                              const double az = alpha_val * z * stan::math::INV_SQRT_TWO;
                              const double log_erfc = std::log(erfc(-az));
                              sum_log_erfc += log_erfc;
                              sum_sq_z += z * z;
                              if constexpr (sd29_sigma_summand) sum_log_sigma += std::log(sigma_vals[k]);
                              if constexpr (sd29_alpha_has_vars) {
                                    const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                                    d_alpha += deriv_logerf * z;
                              }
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
                              if (!alpha_ok) {
                                    stan::math::check_finite(function, "Shape parameter", alpha_val);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (!has_inf_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd29_const_summand) {
                                    logp -= 0.5 * stan::math::LOG_TWO_PI * N_rows;
                              }
                              if constexpr (sd29_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              logp += -0.5 * sum_sq_z + sum_log_erfc;
                              return stan::math::var(new node_of_streamed_skew_normal_lpdf_mu_sigma(logp,
                                                                                                    mu_place,
                                                                                                    sigma_place,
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
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            //// (cut SD31: TH2 O(chunk_size) zero-scratch streaming path for skew_normal_lpdf(y_const, mu_held, sigma_scalar, alpha_held))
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
            long alpha_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && mu_place != alpha_place) {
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
                  const bool sigma_pos = sigma_val > 0.0;
                  const bool sigma_inf = sigma_pos && !std::isfinite(sigma_val);
                  const double inv_sigma = (sigma_pos && !sigma_inf) ? (1.0 / sigma_val) : 0.0;
                  const double log_sigma = (sigma_pos && !sigma_inf) ? std::log(sigma_val) : 0.0;
                  constexpr bool sd31_const_summand = include_summand<propto>::value;
                  constexpr bool sd31_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_sq_z = 0.0;
                  double sum_log_erfc = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = sigma_pos;
                  bool has_inf_edge = sigma_inf;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const alpha_vals) {
                        bool chunk_ok = sigma_pos && !sigma_inf;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double a_k = alpha_vals[k];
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
                              if (!std::isfinite(a_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_mu || has_bad_alpha || !sigma_pos) every_row_checks = false;
                              return;
                        }
                        double chunk_sq_z = 0.0;
                        double chunk_log_erfc = 0.0;
                        double chunk_d_sigma = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double z = (y_k - mu_vals[k]) * inv_sigma;
                              const double a_k = alpha_vals[k];
                              const double az = a_k * z * stan::math::INV_SQRT_TWO;
                              const double log_erfc = std::log(erfc(-az));
                              chunk_sq_z += z * z;
                              chunk_log_erfc += log_erfc;
                              if constexpr (sd31_sigma_has_vars) {
                                    const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                                    chunk_d_sigma += ((z - deriv_logerf * a_k) * z - 1.0) * inv_sigma;
                              }
                        }
                        sum_sq_z += chunk_sq_z;
                        sum_log_erfc += chunk_log_erfc;
                        if constexpr (sd31_sigma_has_vars) d_sigma += chunk_d_sigma;
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, alpha_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (!sigma_pos) {
                                    stan::math::check_positive(function, "Scale parameter", sigma_val);
                              }
                        }
                        if (!has_inf_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd31_const_summand) {
                                    logp -= 0.5 * stan::math::LOG_TWO_PI * N_rows;
                              }
                              if constexpr (sd31_sigma_summand) {
                                    logp -= log_sigma * N_rows;
                              }
                              logp += -0.5 * sum_sq_z + sum_log_erfc;
                              return stan::math::var(new node_of_streamed_skew_normal_lpdf_mu_alpha(logp,
                                                                                                    mu_place,
                                                                                                    alpha_place,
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
                           && !stan::is_constant_all<T_shape>::value && !stan::is_stan_scalar<std::decay_t<T_shape>>::value) {
            //// (cut SD32: TH2 O(chunk_size) zero-scratch streaming path for skew_normal_lpdf(y_const, mu_scalar, sigma_held, alpha_held))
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
            long alpha_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place)
                && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && sigma_place != alpha_place) {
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
                  double sum_sq_z = 0.0;
                  double sum_log_erfc = 0.0;
                  double sum_log_sigma = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = mu_ok;
                  bool has_inf_edge = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const sigma_vals,
                                            const double* const alpha_vals) {
                        bool chunk_ok = mu_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double s_k = sigma_vals[k];
                              const double a_k = alpha_vals[k];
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
                              if (!std::isfinite(a_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_alpha) {
                                          has_bad_alpha = true;
                                          first_bad_alpha = a_k;
                                    }
                              }
                              if (!(s_k > 0.0)) {
                                    chunk_ok = false;
                                    if (!has_bad_sigma) {
                                          has_bad_sigma = true;
                                          first_bad_sigma = s_k;
                                    }
                              } else if (!std::isfinite(s_k)) {
                                    chunk_ok = false;
                                    has_inf_edge = true;
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || !mu_ok || has_bad_alpha || has_bad_sigma) every_row_checks = false;
                              return;
                        }
                        double chunk_sq_z = 0.0;
                        double chunk_log_erfc = 0.0;
                        double chunk_log_s = 0.0;
                        double chunk_d_mu = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double s_k = sigma_vals[k];
                              const double inv_s = 1.0 / s_k;
                              const double z = (y_k - mu_val) * inv_s;
                              const double a_k = alpha_vals[k];
                              const double az = a_k * z * stan::math::INV_SQRT_TWO;
                              const double log_erfc = std::log(erfc(-az));
                              chunk_sq_z += z * z;
                              chunk_log_erfc += log_erfc;
                              if constexpr (sd32_sigma_summand) {
                                    chunk_log_s += std::log(s_k);
                              }
                              if constexpr (sd32_mu_has_vars) {
                                    const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(az * az) - log_erfc);
                                    chunk_d_mu += (z - deriv_logerf * a_k) * inv_s;
                              }
                        }
                        sum_sq_z += chunk_sq_z;
                        sum_log_erfc += chunk_log_erfc;
                        if constexpr (sd32_sigma_summand) sum_log_sigma += chunk_log_s;
                        if constexpr (sd32_mu_has_vars) d_mu += chunk_d_mu;
                  };
                  if (stream_pure_numbers_two_held_forward(sigma_place, alpha_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_alpha) {
                                    stan::math::check_finite(function, "Shape parameter", first_bad_alpha);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (!has_inf_edge) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_shape>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd32_const_summand) {
                                    logp -= 0.5 * stan::math::LOG_TWO_PI * N_rows;
                              }
                              if constexpr (sd32_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              logp += -0.5 * sum_sq_z + sum_log_erfc;
                              return stan::math::var(new node_of_streamed_skew_normal_lpdf_sigma_alpha(logp,
                                                                                                       sigma_place,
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
      }
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_shape>());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>()
          + bytes_of_a_row_of<T_shape>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value);
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, sigma, alpha)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& alpha_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      //// (Stan's summands, each over the N rows: log(erfc(-alpha z / sqrt(2))), log(sigma) and z squared; Stan's
      ////  sum(...) * N / size(...) of a scalar is its sum over the N rows)
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool y_mu_sigma_summand = include_summand<propto, T_y, T_loc, T_scale>::value;
      double sum_log_erfc_alpha_z = 0.0;
      double sum_log_sigma = 0.0;
      double sum_square_z = 0.0;
      bool every_row_checks = true;
      //// (Stan's own Eigen body of skew_normal_lpdf on each chunk, term for term: inv_sigma = inv(sigma),
      ////  y_minus_mu_over_sigma = (y - mu) inv_sigma, log_erfc_alpha_z = log(erfc(-alpha z INV_SQRT_TWO)), the sums of
      ////  log_erfc_alpha_z, log(sigma) (a scalar's log once, times N after the chunks, as Stan's sum(...) N / size) and
      ////  square(z), sq, ex, deriv_logerf, deriv_y_loc and the partials; its to_ref intermediates held in the one
      ////  workspace of the chunks, taken once and reused for every chunk. Stan's erfc is its scalar erfc on each
      ////  element, as apply_scalar_unary runs it. A chunk that fails Stan's checks takes no maths, as Stan's checks
      ////  throw first)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_z, w_log_erfc_alpha_z, w_deriv_logerf, w_deriv_y_loc;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, n);
            //// (Stan's checks: y not nan, mu finite, alpha finite, sigma positive)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((alpha_val > -infinity) && (alpha_val < infinity))
                               && every_one_of(sigma_val > 0.0);
            if (!every_row_checks) continue;
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto y_minus_mu_over_sigma = w_z.hold((y_val - mu_val) * inv_sigma, n);
            const auto erfc_arg = -alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
            const auto log_erfc_alpha_z = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(erfc_arg)>>::value) {
                        return w_log_erfc_alpha_z.hold(log_of(stan::math::erfc(static_cast<double>(erfc_arg))), n);
                  } else {
                        return w_log_erfc_alpha_z.hold(log_of(erfc_arg.unaryExpr([](const double x) { return stan::math::erfc(x); })), n);
                  }
            }();
            sum_log_erfc_alpha_z += sum_of_the_chunk(log_erfc_alpha_z, n);
            if constexpr (sigma_summand) {
                  if (sigma_o.is_a_column) sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            if constexpr (y_mu_sigma_summand) {
                  sum_square_z += sum_of_the_chunk(y_minus_mu_over_sigma * y_minus_mu_over_sigma, n);
            }
            //// (Stan's partials)
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars || alpha_has_vars) {
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || alpha_takes_it_here) {
                        const auto alpha_z_over_sqrt_two = alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
                        //// (cut IL1m b: stock's to_ref_if (:87-91), the hold iff (y or mu) + sigma + alpha of vars count at
                        ////  least 2, else the lazy expression, so each consumer's exp is stock's: std::exp inside sigma's int
                        ////  line, the packet exp elsewhere. Before, the hold always, kept)
                        // const auto deriv_logerf = w_deriv_logerf.hold(stan::math::SQRT_TWO_OVER_SQRT_PI
                        //                                                   * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z),
                        //                                               n);
                        const auto deriv_logerf = [&]() {
                              if constexpr (static_cast<int>(y_has_vars || mu_has_vars) + static_cast<int>(sigma_has_vars) + static_cast<int>(alpha_has_vars) >= 2) {
                                    return w_deriv_logerf.hold(stan::math::SQRT_TWO_OVER_SQRT_PI
                                                                   * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z),
                                                               n);
                              } else {
                                    return stan::math::SQRT_TWO_OVER_SQRT_PI * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z);
                              }
                        }();
                        if constexpr (y_has_vars || mu_has_vars) {
                              if (y_takes_it_here || mu_takes_it_here) {
                                    const auto deriv_y_loc
                                        = w_deriv_y_loc.hold((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma, n);
                                    if constexpr (y_has_vars) {
                                          take_the_partials_of_the_chunk(y_o, s, n, -deriv_y_loc);
                                    }
                                    if constexpr (mu_has_vars) {
                                          take_the_partials_of_the_chunk(mu_o, s, n, deriv_y_loc);
                                    }
                              }
                        }
                        if constexpr (sigma_has_vars) {
                              //// (cut IL1m: stock's int 1 (:114), so a one-number sigma's sum has stock's flags)
                              take_the_partials_of_the_chunk(sigma_o, s, n,
                                                             ((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * y_minus_mu_over_sigma - 1) * inv_sigma);
                        }
                        if constexpr (alpha_has_vars) {
                              take_the_partials_of_the_chunk(alpha_o, s, n, deriv_logerf * y_minus_mu_over_sigma);
                        }
                  }
            }
      }
      //// (a scalar sigma's log, once, times N, as Stan's sum(log(sigma)) N / size(sigma))
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number) * static_cast<double>(R);
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_val = y_o.value(i);
                  const double mu_val = mu_o.value(i);
                  const double sigma_val = sigma_o.value(i);
                  const double alpha_val = alpha_o.value(i);
                  //// (Stan's checks: y not nan, mu finite, alpha finite, sigma positive; a row that fails one is not
                  ////  run, and Stan's own checks throw after the chunks)
                  if (std::isnan(y_val) || !std::isfinite(mu_val) || !std::isfinite(alpha_val) || !(sigma_val > 0)) {
                        every_row_checks = false;
                        continue;
                  }
                  const double inv_sigma = 1.0 / sigma_val;
                  const double y_minus_mu_over_sigma = (y_val - mu_val) * inv_sigma;
                  const double log_erfc_alpha_z = std::log(erfc(-alpha_val * y_minus_mu_over_sigma
                                                                * stan::math::INV_SQRT_TWO));
                  sum_log_erfc_alpha_z += log_erfc_alpha_z;
                  if constexpr (sigma_summand) {
                        sum_log_sigma += std::log(sigma_val);
                  }
                  if constexpr (y_mu_sigma_summand) {
                        sum_square_z += y_minus_mu_over_sigma * y_minus_mu_over_sigma;
                  }
                  //// (Stan's partials: deriv_logerf = SQRT_TWO_OVER_SQRT_PI exp(-(alpha z / sqrt(2))^2 - log_erfc);
                  ////  d/dy = -(z - deriv_logerf alpha) / sigma, d/dmu = (z - deriv_logerf alpha) / sigma,
                  ////  d/dsigma = ((z - deriv_logerf alpha) z - 1) / sigma, d/dalpha = deriv_logerf z)
                  const double alpha_z_over_sqrt_two = alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
                  const double sq = alpha_z_over_sqrt_two * alpha_z_over_sqrt_two;
                  const double ex = std::exp(-sq - log_erfc_alpha_z);
                  const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * ex;
                  if constexpr (y_has_vars || mu_has_vars) {
                        const double deriv_y_loc = (y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma;
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(i, -deriv_y_loc);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(i, deriv_y_loc);
                        }
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(
                            i, ((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * y_minus_mu_over_sigma - 1)
                                   * inv_sigma);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(i, deriv_logerf * y_minus_mu_over_sigma);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      double logp = sum_log_erfc_alpha_z;
      if constexpr (include_summand<propto>::value) {
            logp -= stan::math::HALF_LOG_TWO_PI * static_cast<double>(R);
      }
      //// (cut SN1sn: stock's sum(log(sigma)) * N / size(sigma) (:79) and sum(square(z)) * 0.5 * N / max_size(y, mu,
      ////  sigma) (:82), left to right; when y, mu and sigma are all one number stock's z is one value, (y - mu) *
      ////  inv(sigma), squared once. The lines before, kept)
      const double N_of_the_rows = static_cast<double>(R);
      if constexpr (sigma_summand) {
            // logp -= sum_log_sigma;
            logp -= sigma_o.is_a_column ? sum_log_sigma * N_of_the_rows / static_cast<double>(stan::math::size(sigma))
                                        : sum_log_sigma;
      }
      if constexpr (y_mu_sigma_summand) {
            // logp -= sum_square_z * 0.5;
            if (y_o.is_a_column || mu_o.is_a_column || sigma_o.is_a_column) {
                  logp -= sum_square_z * 0.5 * N_of_the_rows / static_cast<double>(stan::math::max_size(y, mu, sigma));
            } else {
                  const double z = (y_o.number - mu_o.number) * (1.0 / sigma_o.number);
                  logp -= z * z * 0.5 * N_of_the_rows;
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of skew_normal_lpdf, as the chunk loop above takes them (prim/prob/skew_normal_lpdf.hpp
            ////  :86-112), with z = (y - mu) / sigma and deriv_logerf = sqrt(2 / pi) exp(-(alpha z / sqrt 2)^2 - log
            ////  erfc(-alpha z / sqrt 2)): -(z - deriv_logerf alpha) / sigma for y, its negative for mu, ((z - deriv_logerf
            ////  alpha) z - 1) / sigma for sigma, deriv_logerf z for alpha; the operands' values from their own records,
            ////  nothing captured)
            //// (cut KL1snp: the lines run stock's to_ref sequence into the forward's own pieces, as CF1emn: inv_sigma,
            ////  y_minus_mu_over_sigma, log_erfc_alpha_z (std::log of std::erfc on each element, as stock's log of
            ////  apply_scalar_unary's erfc); deriv_logerf with Eigen's exp into log_erfc_alpha_z's piece (its last read);
            ////  then y, mu, sigma and alpha, in that order, each into its own room, a held column copied first into its own
            ////  room. The row loop of std::exp before, kept below, no longer reached)
            const auto lines = [piece_of_inv_sigma = w_inv_sigma, piece_of_z = w_z, piece_of_log_erfc_alpha_z = w_log_erfc_alpha_z](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const operand_run_by_chunks& alpha_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  double* const alpha_room = rooms[3];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr)
                                                   && (!alpha_is_held_here || alpha_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || sigma_room != nullptr || alpha_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("skew_normal_lpdf's lines with a held column and no room for its values", m);
                  }
                  if (m > 0 && a_room_is_asked) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) y_room[i] = y_r.value(s + i);
                        }
                        if (mu_is_held_here) {
                              for (long i = 0; i < m; i++) mu_room[i] = mu_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) sigma_room[i] = sigma_r.value(s + i);
                        }
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const double* const values_of_alpha = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("skew_normal_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& alpha_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val - mu_val + alpha_val * sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("skew_normal_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto y_minus_mu_over_sigma = into_its_piece(piece_of_z, (y_val - mu_val) * inv_sigma);
                                    const auto erfc_arg = -alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
                                    const auto log_erfc_alpha_z = [&]() {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(erfc_arg)>>::value) {
                                                return into_its_piece(piece_of_log_erfc_alpha_z, log_of(stan::math::erfc(static_cast<double>(erfc_arg))));
                                          } else {
                                                return into_its_piece(piece_of_log_erfc_alpha_z, log_of(erfc_arg.unaryExpr([](const double x) { return stan::math::erfc(x); })));
                                          }
                                    }();
                                    const auto alpha_z_over_sqrt_two = alpha_val * y_minus_mu_over_sigma * stan::math::INV_SQRT_TWO;
                                    const auto deriv_logerf = into_its_piece(piece_of_log_erfc_alpha_z, stan::math::SQRT_TWO_OVER_SQRT_PI * exp_of(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z));
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = -((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma);
                                    }
                                    if (mu_room != nullptr) {
                                          partials_of_a_chunk(mu_room, m) = (y_minus_mu_over_sigma - deriv_logerf * alpha_val) * inv_sigma;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = ((y_minus_mu_over_sigma - deriv_logerf * alpha_val) * y_minus_mu_over_sigma - 1.0) * inv_sigma;
                                    }
                                    if (alpha_room != nullptr) {
                                          partials_of_a_chunk(alpha_room, m) = deriv_logerf * y_minus_mu_over_sigma;
                                    }
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, array_of_a_chunk(values_of_alpha, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, alpha_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    with_alpha(y_val, mu_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    with_alpha(y_val, mu_val, sigma_r.value(s));
                              }
                        };
                        const auto with_mu = [&](const auto& y_val) {
                              if (mu_r.is_a_column) {
                                    with_sigma(y_val, array_of_a_chunk(values_of_mu, m));
                              } else {
                                    with_sigma(y_val, mu_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_mu(array_of_a_chunk(values_of_y, m));
                        } else {
                              with_mu(y_r.value(s));
                        }
                        return;
                  }
                  for (long n = s; n < s + 0; n++) {
                        const double alpha_dbl = alpha_r.value(n);
                        const double inv_sigma = 1.0 / sigma_r.value(n);
                        const double z = (y_r.value(n) - mu_r.value(n)) * inv_sigma;
                        const double log_erfc_alpha_z = std::log(std::erfc(-alpha_dbl * z * stan::math::INV_SQRT_TWO));
                        const double alpha_z_over_sqrt_two = alpha_dbl * z * stan::math::INV_SQRT_TWO;
                        const double deriv_logerf = stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(alpha_z_over_sqrt_two * alpha_z_over_sqrt_two) - log_erfc_alpha_z);
                        const double deriv_y_loc = (z - deriv_logerf * alpha_dbl) * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -deriv_y_loc;
                        if (mu_room != nullptr) mu_room[n - s] = deriv_y_loc;
                        if (sigma_room != nullptr) sigma_room[n - s] = ((z - deriv_logerf * alpha_dbl) * z - 1.0) * inv_sigma;
                        if (alpha_room != nullptr) alpha_room[n - s] = deriv_logerf * z;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
