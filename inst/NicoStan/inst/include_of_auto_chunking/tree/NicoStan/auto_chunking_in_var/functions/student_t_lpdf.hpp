#pragma once
//// student_t_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/student_t_lpdf.hpp, term for term and in its order (half_nu, the squared
//// scaled y over nu, log1p of it, the summands of the log density and its partials), written into the store of the
//// evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen expressions on the
//// chunk's view of the operands (values_of_the_chunk), lgamma and digamma Stan's scalar functions on each element as
//// apply_scalar_unary runs them, its to_ref intermediates held in the one workspace of the chunks, taken once and reused
//// for every chunk; a summand of scalars only is Stan's one value times N, as Stan's sum(...) * N / size(...), and the
//// digamma terms of a scalar nu are made once before the chunks. The forward runs chunk by chunk, the chunk the
//// calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut SD3: streaming vari node for student_t_lpdf(y_const, nu_scalar, mu_held, sigma_scalar) over a pure-numbers
////  held mu DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281632L, zero O(R) stores)
class node_of_streamed_student_t_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double nu_val_;
      const double sigma_val_;
      stan::math::vari* const nu_vi_;
      const double d_nu_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_student_t_lpdf_mu(const double value,
                                         const long mu_place,
                                         const long R,
                                         const long rows_of_a_chunk,
                                         const double* const y_ptr,
                                         const double y_scalar,
                                         const double nu_val,
                                         const double sigma_val,
                                         stan::math::vari* const nu_vi,
                                         const double d_nu,
                                         stan::math::vari* const sigma_vi,
                                         const double d_sigma)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            nu_val_(nu_val),
            sigma_val_(sigma_val),
            nu_vi_(nu_vi),
            d_nu_(d_nu),
            sigma_vi_(sigma_vi),
            d_sigma_(d_sigma) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (nu_vi_ != nullptr) {
                  nu_vi_->adj_ += seed * d_nu_;
            }
            if (sigma_vi_ != nullptr) {
                  sigma_vi_->adj_ += seed * d_sigma_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double nu_v = nu_val_;
            const double sigma_v = sigma_val_;
            const double inv_sigma = 1.0 / sigma_v;
            const double inv_nu = 1.0 / nu_v;
            const double nu_p1 = nu_v + 1.0;
            const double seed_scale = seed * nu_p1 * (inv_sigma * inv_sigma * inv_nu);
            const bool use_seed_scale = std::isfinite(seed_scale) && (seed_scale != 0.0);
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   if (y_ptr_ != nullptr) {
                                                         const double* const y_b = y_ptr_ + b;
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double diff = y_b[k] - vals[k];
                                                               const double scaled = diff * inv_sigma;
                                                               const double sq_over_nu = (scaled * scaled) * inv_nu;
                                                               if (std::isfinite(sq_over_nu)) {
                                                                     adjs[k] = use_seed_scale
                                                                                   ? ((seed_scale * diff) / (1.0 + sq_over_nu))
                                                                                   : (seed * nu_p1 * ((scaled * inv_sigma) * inv_nu) / (1.0 + sq_over_nu));
                                                               } else {
                                                                     adjs[k] = 0.0;
                                                               }
                                                         }
                                                   } else {
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double diff = y_scalar_ - vals[k];
                                                               const double scaled = diff * inv_sigma;
                                                               const double sq_over_nu = (scaled * scaled) * inv_nu;
                                                               if (std::isfinite(sq_over_nu)) {
                                                                     adjs[k] = use_seed_scale
                                                                                   ? ((seed_scale * diff) / (1.0 + sq_over_nu))
                                                                                   : (seed * nu_p1 * ((scaled * inv_sigma) * inv_nu) / (1.0 + sq_over_nu));
                                                               } else {
                                                                     adjs[k] = 0.0;
                                                               }
                                                         }
                                                   }
                                             });

      }

};

//// (cut SD14: streaming vari node for student_t_lpdf(y_const, nu_scalar, mu_scalar, sigma_held) over a pure-numbers
////  held sigma DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_student_t_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double nu_val_;
      const double mu_val_;
      stan::math::vari* const nu_vi_;
      const double d_nu_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_student_t_lpdf_sigma(const double value,
                                            const long sigma_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const double* const y_ptr,
                                            const double y_scalar,
                                            const double nu_val,
                                            const double mu_val,
                                            stan::math::vari* const nu_vi,
                                            const double d_nu,
                                            stan::math::vari* const mu_vi,
                                            const double d_mu)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            nu_val_(nu_val),
            mu_val_(mu_val),
            nu_vi_(nu_vi),
            d_nu_(d_nu),
            mu_vi_(mu_vi),
            d_mu_(d_mu) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (nu_vi_ != nullptr) {
                  nu_vi_->adj_ += seed * d_nu_;
            }
            if (mu_vi_ != nullptr) {
                  mu_vi_->adj_ += seed * d_mu_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double nu_v = nu_val_;
            const double inv_nu = 1.0 / nu_v;
            const double nu_p1 = nu_v + 1.0;
            const double mu_v = mu_val_;
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                         const double inv_s = 1.0 / vals[k];
                                                         const double diff = (y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_) - mu_v;
                                                         const double scaled = diff * inv_s;
                                                         const double sq_over_nu = (scaled * scaled) * inv_nu;
                                                         const double rep_deriv = nu_p1 * (1.0 - 1.0 / (1.0 + sq_over_nu)) - 1.0;
                                                         adjs[k] = seed * (rep_deriv * inv_s);
                                                   }
                                             });

      }

};

//// (cut SD22: streaming vari node for student_t_lpdf(y_const, nu_held, mu_scalar, sigma_scalar) over a pure-numbers
////  held nu DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_student_t_lpdf_nu final : public stan::math::vari {

public:
      const long nu_place_;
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

      node_of_streamed_student_t_lpdf_nu(const double value,
                                         const long nu_place,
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
            nu_place_(nu_place),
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
            stream_pure_numbers_held_reverse(nu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double nu_k = vals[k];
                                                         const double half_nu = 0.5 * nu_k;
                                                         const double scaled = ((y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc) - mu_v) * inv_s;
                                                         const double sq_over_nu = (scaled * scaled) / nu_k;
                                                         const double rep_deriv = (nu_k + 1.0) * sq_over_nu / (1.0 + sq_over_nu) - 1.0;
                                                         adjs[k] = seed * (0.5 * (stan::math::digamma(half_nu + 0.5) - stan::math::digamma(half_nu)
                                                                                  - stan::math::log1p(sq_over_nu) + rep_deriv / nu_k));
                                                   }
                                             });

      }

};

//// (cut SD27: TH2 streaming vari node for student_t_lpdf(y_const, nu_scalar, mu_held, sigma_held) over two pure-numbers
////  held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_student_t_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double nu_val_;
      stan::math::vari* const nu_vi_;
      const double d_nu_;

      node_of_streamed_student_t_lpdf_mu_sigma(const double value,
                                               const long mu_place,
                                               const long sigma_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const double* const y_ptr,
                                               const double y_scalar,
                                               const double nu_val,
                                               stan::math::vari* const nu_vi,
                                               const double d_nu)
          : stan::math::vari(value),
            mu_place_(mu_place),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            nu_val_(nu_val),
            nu_vi_(nu_vi),
            d_nu_(d_nu) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (nu_vi_ != nullptr) {
                  nu_vi_->adj_ += seed * d_nu_;
            }
            const double* const y_ptr = y_ptr_;
            const double y_sc = y_scalar_;
            const double nu_v = nu_val_;
            const double inv_nu = 1.0 / nu_v;
            const double nu_p1 = nu_v + 1.0;
            const auto on_chunk = [seed, y_ptr, y_sc, inv_nu, nu_p1](const long b,
                                                                     const long m,
                                                                     const double* const mu_vals,
                                                                     double* const mu_adjs,
                                                                     const double* const sigma_vals,
                                                                     double* const sigma_adjs) {
                  for (long k = 0L; k < m; k = k + 1L) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double diff = y_k - mu_vals[k];
                        const double inv_s = 1.0 / sigma_vals[k];
                        const double scaled = diff * inv_s;
                        const double sq_over_nu = (scaled * scaled) * inv_nu;
                        const double inv_denom = 1.0 / (1.0 + sq_over_nu);
                        const double frac = 1.0 - inv_denom;
                        mu_adjs[k] = std::isfinite(sq_over_nu)
                                         ? (seed * (nu_p1 * (scaled * inv_s * inv_nu) * inv_denom))
                                         : 0.0;
                        sigma_adjs[k] = seed * ((nu_p1 * frac - 1.0) * inv_s);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD30: TH2 streaming vari node for student_t_lpdf(y_const, nu_held, mu_held, sigma_scalar) over two pure-numbers
////  held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_student_t_lpdf_nu_mu final : public stan::math::vari {

public:
      const long nu_place_;
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double inv_sigma_;
      const double sigma_sq_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_student_t_lpdf_nu_mu(const double value,
                                            const long nu_place,
                                            const long mu_place,
                                            const long R,
                                            const long rows_of_a_chunk,
                                            const double* const y_ptr,
                                            const double y_scalar,
                                            const double inv_sigma,
                                            const double sigma_sq,
                                            stan::math::vari* const sigma_vi,
                                            const double d_sigma)
          : stan::math::vari(value),
            nu_place_(nu_place),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            inv_sigma_(inv_sigma),
            sigma_sq_(sigma_sq),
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
            const double s_sq = sigma_sq_;
            const auto on_chunk = [seed, y_ptr, y_sc, inv_s, s_sq](const long b,
                                                                   const long m,
                                                                   const double* const nu_vals,
                                                                   double* const nu_adjs,
                                                                   const double* const mu_vals,
                                                                   double* const mu_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double nu_k = nu_vals[k];
                        const double half_nu = 0.5 * nu_k;
                        const double diff = y_k - mu_vals[k];
                        const double scaled = diff * inv_s;
                        const double sq_over_nu = (scaled * scaled) / nu_k;
                        const double denom = 1.0 + sq_over_nu;
                        const double rep_deriv = (nu_k + 1.0) * sq_over_nu / denom - 1.0;
                        nu_adjs[k] = seed * (0.5 * (stan::math::digamma(half_nu + 0.5) - stan::math::digamma(half_nu)
                                                    - stan::math::log1p(sq_over_nu) + rep_deriv / nu_k));
                        mu_adjs[k] = seed * ((nu_k + 1.0) * diff / (denom * s_sq * nu_k));
                  }
            };
            stream_pure_numbers_two_held_reverse(nu_place_, mu_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD31: TH2 streaming vari node for student_t_lpdf(y_const, nu_held, mu_scalar, sigma_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_student_t_lpdf_nu_sigma final : public stan::math::vari {

public:
      const long nu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_student_t_lpdf_nu_sigma(const double value,
                                               const long nu_place,
                                               const long sigma_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const double* const y_ptr,
                                               const double y_scalar,
                                               const double mu_val,
                                               stan::math::vari* const mu_vi,
                                               const double d_mu)
          : stan::math::vari(value),
            nu_place_(nu_place),
            sigma_place_(sigma_place),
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
                                                            const double* const nu_vals,
                                                            double* const nu_adjs,
                                                            const double* const sigma_vals,
                                                            double* const sigma_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double nu_k = nu_vals[k];
                        const double half_nu = 0.5 * nu_k;
                        const double s_k = sigma_vals[k];
                        const double diff = y_k - mu_v;
                        const double scaled = diff / s_k;
                        const double sq_over_nu = (scaled * scaled) / nu_k;
                        const double denom = 1.0 + sq_over_nu;
                        const double rep_deriv = (nu_k + 1.0) * sq_over_nu / denom - 1.0;
                        nu_adjs[k] = seed * (0.5 * (stan::math::digamma(half_nu + 0.5) - stan::math::digamma(half_nu)
                                                    - stan::math::log1p(sq_over_nu) + rep_deriv / nu_k));
                        sigma_adjs[k] = seed * (rep_deriv / s_k);
                  }
            };
            stream_pure_numbers_two_held_reverse(nu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_lpdf_by_chunks(const T_y& y,
                                                                          const T_dof& nu,
                                                                          const T_loc& mu,
                                                                          const T_scale& sigma) {

      using stan::math::digamma;
      using stan::math::include_summand;
      using stan::math::lgamma;
      using stan::math::log1p;
      static constexpr const char* function = "student_t_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu,
                                         "Location parameter", mu, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, nu, mu, sigma));
      //// (cut SD3: Task 20b O(chunk_size) streaming path for student_t_lpdf(y_const, nu_scalar, mu_held, sigma_scalar))
      constexpr bool sd3_y_is_scalar = stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value;
      constexpr bool sd3_y_is_contig_double
          = std::is_same<std::decay_t<T_y>, std::vector<double>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value
            || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value;
      if constexpr ((sd3_y_is_scalar || sd3_y_is_contig_double)
                    && stan::is_stan_scalar<std::decay_t<T_dof>>::value
                    && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                    && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd3_y_is_scalar) {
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
                        if constexpr (sd3_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd3_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd3_nu_has_vars = !stan::is_constant_all<T_dof>::value;
                  constexpr bool sd3_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double nu_val = static_cast<double>(stan::math::value_of(nu));
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const nu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd3_nu_has_vars) {
                              return nu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd3_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd3_nu_has_vars || sd3_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd3_nu_has_vars) note_outer_ptr_if_chunk_open(st, nu_vi);
                              if constexpr (sd3_sigma_has_vars) note_outer_ptr_if_chunk_open(st, sigma_vi);
                        }
                  }
                  const bool nu_ok = nu_val > 0.0 && std::isfinite(nu_val);
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_nu = nu_ok ? (1.0 / nu_val) : 0.0;
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double half_nu = 0.5 * nu_val;
                  const double digamma_diff = (sd3_nu_has_vars && nu_ok) ? (digamma(half_nu + 0.5) - digamma(half_nu)) : 0.0;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_half_nu_log1p = 0.0;
                  double d_nu = 0.0;
                  double d_sigma = 0.0;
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
                                                             if ((mu_ok == false) && (has_bad_mu == false)) {
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         if (std::isfinite(vals[k]) == false) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             bool y_ok = true;
                                                             if constexpr (sd3_y_is_scalar) {
                                                                   y_ok = (y_sc == y_sc);
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         has_bad_y = true;
                                                                         first_bad_y = y_sc;
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   y_ok = (y_v == y_v).all();
                                                                   if ((y_ok == false) && (has_bad_y == false)) {
                                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                                               if (std::isnan(y_ptr[b + k])) {
                                                                                     has_bad_y = true;
                                                                                     first_bad_y = y_ptr[b + k];
                                                                                     break;
                                                                               }
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && y_ok && mu_ok;
                                                             if ((nu_ok == false) || (sigma_ok == false) || (y_ok == false) || (mu_ok == false)) return;
                                                             double sum_log1p = 0.0;
                                                             double sum_frac = 0.0;
                                                             if constexpr (sd3_y_is_scalar) {
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         const double scaled = (y_sc - vals[k]) * inv_sigma;
                                                                         const double sq_over_nu = (scaled * scaled) * inv_nu;
                                                                         sum_log1p += std::log1p(sq_over_nu);
                                                                         if constexpr (sd3_nu_has_vars || sd3_sigma_has_vars) {
                                                                               sum_frac += 1.0 - 1.0 / (1.0 + sq_over_nu);
                                                                         }
                                                                   }
                                                             } else {
                                                                   const double* const y_b = y_ptr + b;
                                                                   for (long k = 0L; k < m; k = k + 1L) {
                                                                         const double scaled = (y_b[k] - vals[k]) * inv_sigma;
                                                                         const double sq_over_nu = (scaled * scaled) * inv_nu;
                                                                         sum_log1p += std::log1p(sq_over_nu);
                                                                         if constexpr (sd3_nu_has_vars || sd3_sigma_has_vars) {
                                                                               sum_frac += 1.0 - 1.0 / (1.0 + sq_over_nu);
                                                                         }
                                                                   }
                                                             }
                                                             sum_half_nu_log1p += (half_nu + 0.5) * sum_log1p;
                                                             if constexpr (sd3_nu_has_vars || sd3_sigma_has_vars) {
                                                                   const double sum_rep_deriv = (nu_val + 1.0) * sum_frac - static_cast<double>(m);
                                                                   if constexpr (sd3_nu_has_vars) {
                                                                         d_nu += 0.5 * (digamma_diff * static_cast<double>(m) - sum_log1p + sum_rep_deriv * inv_nu);
                                                                   }
                                                                   if constexpr (sd3_sigma_has_vars) {
                                                                         d_sigma += sum_rep_deriv * inv_sigma;
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !nu_ok || !sigma_ok) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              stan::math::check_positive_finite(function, "Degrees of freedom parameter", nu_val);
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                        }
                        if constexpr (!include_summand<propto, T_y, T_dof, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        double logp = -sum_half_nu_log1p;
                        if constexpr (include_summand<propto>::value) {
                              logp -= stan::math::LOG_SQRT_PI * N;
                        }
                        if constexpr (include_summand<propto, T_dof>::value) {
                              logp += (lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_val)) * N;
                        }
                        if constexpr (include_summand<propto, T_scale>::value) {
                              logp -= std::log(sigma_val) * N;
                        }
                        return stan::math::var(new node_of_streamed_student_t_lpdf_mu(logp, held_place, R, stream_chunk, y_ptr, y_sc, nu_val, sigma_val, nu_vi, d_nu, sigma_vi, d_sigma));
                  }
            }
      } else if constexpr ((sd3_y_is_scalar || sd3_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_dof>>::value
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd3_y_is_scalar) {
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
                        if constexpr (sd3_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd3_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd14_nu_has_vars = !stan::is_constant_all<T_dof>::value;
                  constexpr bool sd14_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double nu_val = static_cast<double>(stan::math::value_of(nu));
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const nu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd14_nu_has_vars) {
                              return nu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd14_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd14_nu_has_vars || sd14_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd14_nu_has_vars) note_outer_ptr_if_chunk_open(st, nu_vi);
                              if constexpr (sd14_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                        }
                  }
                  const bool nu_ok = nu_val > 0.0 && std::isfinite(nu_val);
                  const bool mu_ok = std::isfinite(mu_val);
                  const double half_nu = 0.5 * nu_val;
                  const double digamma_diff = (sd14_nu_has_vars && nu_ok) ? (digamma(half_nu + 0.5) - digamma(half_nu)) : 0.0;
                  constexpr bool sd14_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_half_nu_log1p = 0.0;
                  double sum_log_sigma = 0.0;
                  double d_nu = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = true;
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
                                                                   const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                             }
                                                             every_row_checks = every_row_checks && chunk_ok;
                                                             if (!nu_ok || !mu_ok || !chunk_ok) return;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double sigma_k = vals[k];
                                                                   const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
                                                                   const double diff = y_k - mu_val;
                                                                   const double scaled = diff / sigma_k;
                                                                   const double sq_over_nu = (scaled * scaled) / nu_val;
                                                                   const double l1p = log1p(sq_over_nu);
                                                                   sum_half_nu_log1p += (half_nu + 0.5) * l1p;
                                                                   if constexpr (sd14_sigma_summand) {
                                                                         sum_log_sigma += std::log(sigma_k);
                                                                   }
                                                                   if constexpr (sd14_mu_has_vars) {
                                                                         d_mu += (nu_val + 1.0) * diff / ((1.0 + sq_over_nu) * (sigma_k * sigma_k) * nu_val);
                                                                   }
                                                                   if constexpr (sd14_nu_has_vars) {
                                                                         const double rep_deriv = (nu_val + 1.0) * sq_over_nu / (1.0 + sq_over_nu) - 1.0;
                                                                         d_nu += 0.5 * (digamma_diff - l1p + rep_deriv / nu_val);
                                                                   }
                                                             }
                                                       })) {
                        if (!every_row_checks || !nu_ok || !mu_ok) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              stan::math::check_positive_finite(function, "Degrees of freedom parameter", nu_val);
                              stan::math::check_finite(function, "Location parameter", mu_val);
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_dof, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        double logp = -sum_half_nu_log1p;
                        if constexpr (include_summand<propto>::value) {
                              logp -= stan::math::LOG_SQRT_PI * N;
                        }
                        if constexpr (include_summand<propto, T_dof>::value) {
                              logp += (lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_val)) * N;
                        }
                        if constexpr (sd14_sigma_summand) {
                              logp -= sum_log_sigma;
                        }
                        return stan::math::var(new node_of_streamed_student_t_lpdf_sigma(logp, held_place, R, stream_chunk, y_ptr, y_sc, nu_val, mu_val, nu_vi, d_nu, mu_vi, d_mu));
                  }
            }
      } else if constexpr ((sd3_y_is_scalar || sd3_y_is_contig_double)
                           && !stan::is_constant_all<T_dof>::value && !stan::is_stan_scalar<std::decay_t<T_dof>>::value
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd3_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(nu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd3_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd3_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd22_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd22_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd22_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd22_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd22_mu_has_vars || sd22_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd22_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                              if constexpr (sd22_sigma_has_vars) note_outer_ptr_if_chunk_open(st, sigma_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double sigma_sq = sigma_ok ? (sigma_val * sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  constexpr bool sd22_const_summand = include_summand<propto>::value;
                  constexpr bool sd22_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd22_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_half_nu_log1p = 0.0;
                  double sum_nu_norm = 0.0;
                  double d_mu = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = mu_ok && sigma_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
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
                                                                   const double nu_k = vals[k];
                                                                   if (!(std::isfinite(nu_k) && nu_k > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_nu) {
                                                                               has_bad_nu = true;
                                                                               first_bad_nu = nu_k;
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_half_nu_log1p = 0.0;
                                                             double chunk_nu_norm = 0.0;
                                                             double chunk_d_mu = 0.0;
                                                             double chunk_d_sigma = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double nu_k = vals[k];
                                                                   const double half_nu = 0.5 * nu_k;
                                                                   const double diff = (y_ptr != nullptr ? y_ptr[b + k] : y_sc) - mu_val;
                                                                   const double scaled = diff * inv_sigma;
                                                                   const double sq_over_nu = (scaled * scaled) / nu_k;
                                                                   const double l1p = log1p(sq_over_nu);
                                                                   chunk_half_nu_log1p += (half_nu + 0.5) * l1p;
                                                                   if constexpr (sd22_nu_summand) {
                                                                         chunk_nu_norm += lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_k);
                                                                   }
                                                                   if constexpr (sd22_mu_has_vars) {
                                                                         chunk_d_mu += (nu_k + 1.0) * diff / ((1.0 + sq_over_nu) * sigma_sq * nu_k);
                                                                   }
                                                                   if constexpr (sd22_sigma_has_vars) {
                                                                         const double rep_deriv = (nu_k + 1.0) * sq_over_nu / (1.0 + sq_over_nu) - 1.0;
                                                                         chunk_d_sigma += rep_deriv * inv_sigma;
                                                                   }
                                                             }
                                                             sum_half_nu_log1p += chunk_half_nu_log1p;
                                                             if constexpr (sd22_nu_summand) sum_nu_norm += chunk_nu_norm;
                                                             if constexpr (sd22_mu_has_vars) d_mu += chunk_d_mu;
                                                             if constexpr (sd22_sigma_has_vars) d_sigma += chunk_d_sigma;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_nu) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                        }
                        if constexpr (!include_summand<propto, T_y, T_dof, T_loc, T_scale>::value) {
                              return 0.0;
                        }
                        const double N = static_cast<double>(R);
                        double logp = -sum_half_nu_log1p;
                        if constexpr (sd22_const_summand) {
                              logp -= stan::math::LOG_SQRT_PI * N;
                        }
                        if constexpr (sd22_nu_summand) {
                              logp += sum_nu_norm;
                        }
                        if constexpr (sd22_sigma_summand) {
                              logp -= log_sigma * N;
                        }
                        return stan::math::var(new node_of_streamed_student_t_lpdf_nu(logp,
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
      } else if constexpr ((sd3_y_is_scalar || sd3_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_dof>>::value
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD27: TH2 O(chunk_size) zero-scratch streaming path for student_t_lpdf(y_const, nu_scalar, mu_held, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd3_y_is_scalar) {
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
                        if constexpr (sd3_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd3_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd27_nu_has_vars = !stan::is_constant_all<T_dof>::value;
                  const double nu_val = static_cast<double>(stan::math::value_of(nu));
                  stan::math::vari* const nu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd27_nu_has_vars) {
                              return nu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd27_nu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), nu_vi);
                        }
                  }
                  const bool nu_ok = nu_val > 0.0 && std::isfinite(nu_val);
                  constexpr bool sd27_const_summand = include_summand<propto>::value;
                  constexpr bool sd27_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd27_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_log1p = 0.0;
                  double sum_log_sigma = 0.0;
                  double sum_sq_over_1p = 0.0;
                  bool every_row_checks = nu_ok;
                  bool has_inf_y = false;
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
                        bool chunk_ok = nu_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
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
                                    has_inf_y = true;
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
                              if (has_bad_y || !nu_ok || has_bad_mu || has_bad_sigma) every_row_checks = false;
                              return;
                        }
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double scaled = (y_k - mu_vals[k]) / sigma_vals[k];
                              const double sq_over_nu = (scaled * scaled) / nu_val;
                              sum_log1p += std::log1p(sq_over_nu);
                              if constexpr (sd27_sigma_summand) {
                                    sum_log_sigma += std::log(sigma_vals[k]);
                              }
                              if constexpr (sd27_nu_has_vars) {
                                    sum_sq_over_1p += sq_over_nu / (1.0 + sq_over_nu);
                              }
                        }
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, sigma_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!nu_ok) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", nu_val);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (!has_inf_y) {
                              if constexpr (!include_summand<propto, T_y, T_dof, T_loc, T_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              const double half_nu = 0.5 * nu_val;
                              double logp = 0.0;
                              if constexpr (sd27_nu_summand) {
                                    logp += (lgamma(half_nu + 0.5) - lgamma(half_nu)) * N_rows;
                              }
                              if constexpr (sd27_const_summand) {
                                    logp -= 0.5 * std::log(stan::math::pi()) * N_rows;
                              }
                              if constexpr (sd27_nu_summand) {
                                    logp -= 0.5 * std::log(nu_val) * N_rows;
                              }
                              if constexpr (sd27_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              logp -= 0.5 * (nu_val + 1.0) * sum_log1p;
                              double d_nu = 0.0;
                              if constexpr (sd27_nu_has_vars) {
                                    d_nu = 0.5 * (digamma(half_nu + 0.5) - digamma(half_nu) - 1.0 / nu_val) * N_rows
                                           - 0.5 * sum_log1p + 0.5 * (nu_val + 1.0) / nu_val * sum_sq_over_1p;
                              }
                              return stan::math::var(new node_of_streamed_student_t_lpdf_mu_sigma(logp,
                                                                                                  mu_place,
                                                                                                  sigma_place,
                                                                                                  R,
                                                                                                  stream_chunk,
                                                                                                  y_ptr,
                                                                                                  y_sc,
                                                                                                  nu_val,
                                                                                                  nu_vi,
                                                                                                  d_nu));
                        }
                  }
            }
      } else if constexpr ((sd3_y_is_scalar || sd3_y_is_contig_double)
                           && !stan::is_constant_all<T_dof>::value && !stan::is_stan_scalar<std::decay_t<T_dof>>::value
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD30: TH2 O(chunk_size) zero-scratch streaming path for student_t_lpdf(y_const, nu_held, mu_held, sigma_scalar))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd3_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long nu_place = -1;
            long mu_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(nu, R, nu_place)
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && nu_place != mu_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd3_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd3_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd30_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd30_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd30_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double sigma_sq = sigma_ok ? (sigma_val * sigma_val) : 0.0;
                  const double log_sigma = sigma_ok ? std::log(sigma_val) : 0.0;
                  constexpr bool sd30_const_summand = include_summand<propto>::value;
                  constexpr bool sd30_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd30_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_half_nu_log1p = 0.0;
                  double sum_nu_norm = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = sigma_ok;
                  bool has_inf_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const nu_vals,
                                            const double* const mu_vals) {
                        bool chunk_ok = sigma_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double nu_k = nu_vals[k];
                              const double mu_k = mu_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_inf_y = true;
                              }
                              if (!(nu_k > 0.0 && std::isfinite(nu_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_nu) {
                                          has_bad_nu = true;
                                          first_bad_nu = nu_k;
                                    }
                              }
                              if (!std::isfinite(mu_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_mu) {
                                          has_bad_mu = true;
                                          first_bad_mu = mu_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_nu || has_bad_mu || !sigma_ok) every_row_checks = false;
                              return;
                        }
                        double chunk_half_nu_log1p = 0.0;
                        double chunk_nu_norm = 0.0;
                        double chunk_d_sigma = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double nu_k = nu_vals[k];
                              const double half_nu = 0.5 * nu_k;
                              const double diff = y_k - mu_vals[k];
                              const double scaled = diff * inv_sigma;
                              const double sq_over_nu = (scaled * scaled) / nu_k;
                              chunk_half_nu_log1p += (half_nu + 0.5) * log1p(sq_over_nu);
                              if constexpr (sd30_nu_summand) {
                                    chunk_nu_norm += lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_k);
                              }
                              if constexpr (sd30_sigma_has_vars) {
                                    const double rep_deriv = (nu_k + 1.0) * sq_over_nu / (1.0 + sq_over_nu) - 1.0;
                                    chunk_d_sigma += rep_deriv * inv_sigma;
                              }
                        }
                        sum_half_nu_log1p += chunk_half_nu_log1p;
                        if constexpr (sd30_nu_summand) sum_nu_norm += chunk_nu_norm;
                        if constexpr (sd30_sigma_has_vars) d_sigma += chunk_d_sigma;
                  };
                  if (stream_pure_numbers_two_held_forward(nu_place, mu_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_nu) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                        }
                        if (!has_inf_y) {
                              if constexpr (!include_summand<propto, T_y, T_dof, T_loc, T_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = -sum_half_nu_log1p;
                              if constexpr (sd30_const_summand) {
                                    logp -= stan::math::LOG_SQRT_PI * N_rows;
                              }
                              if constexpr (sd30_nu_summand) {
                                    logp += sum_nu_norm;
                              }
                              if constexpr (sd30_sigma_summand) {
                                    logp -= log_sigma * N_rows;
                              }
                              return stan::math::var(new node_of_streamed_student_t_lpdf_nu_mu(logp,
                                                                                               nu_place,
                                                                                               mu_place,
                                                                                               R,
                                                                                               stream_chunk,
                                                                                               y_ptr,
                                                                                               y_sc,
                                                                                               inv_sigma,
                                                                                               sigma_sq,
                                                                                               sigma_vi,
                                                                                               d_sigma));
                        }
                  }
            }
      } else if constexpr ((sd3_y_is_scalar || sd3_y_is_contig_double)
                           && !stan::is_constant_all<T_dof>::value && !stan::is_stan_scalar<std::decay_t<T_dof>>::value
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value) {
            //// (cut SD31: TH2 O(chunk_size) zero-scratch streaming path for student_t_lpdf(y_const, nu_held, mu_scalar, sigma_held))
            const bool y_persists = [&]() -> bool {
                  if constexpr (sd3_y_is_scalar) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R
                               && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long nu_place = -1;
            long sigma_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(nu, R, nu_place)
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place)
                && nu_place != sigma_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (sd3_y_is_scalar) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (sd3_y_is_scalar) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  constexpr bool sd31_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd31_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd31_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  constexpr bool sd31_const_summand = include_summand<propto>::value;
                  constexpr bool sd31_nu_summand = include_summand<propto, T_dof>::value;
                  constexpr bool sd31_sigma_summand = include_summand<propto, T_scale>::value;
                  double sum_half_nu_log1p = 0.0;
                  double sum_nu_norm = 0.0;
                  double sum_log_sigma = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = mu_ok;
                  bool has_inf_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const nu_vals,
                                            const double* const sigma_vals) {
                        bool chunk_ok = mu_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double nu_k = nu_vals[k];
                              const double s_k = sigma_vals[k];
                              if (std::isnan(y_k)) {
                                    chunk_ok = false;
                                    if (!has_bad_y) {
                                          has_bad_y = true;
                                          first_bad_y = y_k;
                                    }
                              } else if (!std::isfinite(y_k)) {
                                    chunk_ok = false;
                                    has_inf_y = true;
                              }
                              if (!(nu_k > 0.0 && std::isfinite(nu_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_nu) {
                                          has_bad_nu = true;
                                          first_bad_nu = nu_k;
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
                              if (has_bad_y || has_bad_nu || !mu_ok || has_bad_sigma) every_row_checks = false;
                              return;
                        }
                        double chunk_half_nu_log1p = 0.0;
                        double chunk_nu_norm = 0.0;
                        double chunk_log_sigma = 0.0;
                        double chunk_d_mu = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd3_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double nu_k = nu_vals[k];
                              const double half_nu = 0.5 * nu_k;
                              const double s_k = sigma_vals[k];
                              const double diff = y_k - mu_val;
                              const double scaled = diff / s_k;
                              const double sq_over_nu = (scaled * scaled) / nu_k;
                              chunk_half_nu_log1p += (half_nu + 0.5) * log1p(sq_over_nu);
                              if constexpr (sd31_nu_summand) {
                                    chunk_nu_norm += lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_k);
                              }
                              if constexpr (sd31_sigma_summand) {
                                    chunk_log_sigma += std::log(s_k);
                              }
                              if constexpr (sd31_mu_has_vars) {
                                    chunk_d_mu += (nu_k + 1.0) * diff / ((1.0 + sq_over_nu) * (s_k * s_k) * nu_k);
                              }
                        }
                        sum_half_nu_log1p += chunk_half_nu_log1p;
                        if constexpr (sd31_nu_summand) sum_nu_norm += chunk_nu_norm;
                        if constexpr (sd31_sigma_summand) sum_log_sigma += chunk_log_sigma;
                        if constexpr (sd31_mu_has_vars) d_mu += chunk_d_mu;
                  };
                  if (stream_pure_numbers_two_held_forward(nu_place, sigma_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_nu) {
                                    stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                        }
                        if (!has_inf_y) {
                              if constexpr (!include_summand<propto, T_y, T_dof, T_loc, T_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = -sum_half_nu_log1p;
                              if constexpr (sd31_const_summand) {
                                    logp -= stan::math::LOG_SQRT_PI * N_rows;
                              }
                              if constexpr (sd31_nu_summand) {
                                    logp += sum_nu_norm;
                              }
                              if constexpr (sd31_sigma_summand) {
                                    logp -= sum_log_sigma;
                              }
                              return stan::math::var(new node_of_streamed_student_t_lpdf_nu_sigma(logp,
                                                                                                  nu_place,
                                                                                                  sigma_place,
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
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_dof>>::value && !stan::is_constant_all<T_dof>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_dof>()
                                         + number_column_copied_under_kind_3<T_loc>() + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, nu, mu, sigma)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(nu, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& mu_o = o[2];
      operand_run_by_chunks& sigma_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool nu_takes_it_here = nu_has_vars && !(nu_o.is_a_column && nu_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      constexpr bool nu_summand = include_summand<propto, T_dof>::value;
      constexpr bool sigma_summand = include_summand<propto, T_scale>::value;
      constexpr bool nu_is_a_column = !stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      constexpr bool sigma_is_a_column = !stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      //// (nu's digamma terms of its partial, once for a scalar nu: Stan's one value)
      double digamma_difference_of_a_scalar_nu = 0.0;
      if constexpr (nu_has_vars) {
            if (!nu_o.is_a_column) {
                  const double half_nu = 0.5 * nu_o.number;
                  digamma_difference_of_a_scalar_nu = digamma(half_nu + 0.5) - digamma(half_nu);
            }
      }
      //// (Stan's square, lgamma and digamma of a number or of a chunk's array: square Eigen's own, as Stan's prim
      ////  square of an array; lgamma and digamma Stan's scalar functions on each element)
      double sum_half_nu_log1p = 0.0;
      double sum_nu_summand = 0.0;
      //// (Stan's three sums of the nu summand of a column nu: sum(lgamma(half_nu + 0.5)), sum(lgamma(half_nu)),
      ////  sum(log(nu)))
      double sum_lgamma_half_nu_plus_half = 0.0;
      double sum_lgamma_half_nu = 0.0;
      double sum_log_nu = 0.0;
      double sum_log_sigma = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the operand's
      ////  own test): they go into the block's gradient in the forward, chunk by chunk, its rows zeroed where first
      ////  written as every writer's are, then added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads
      ////  nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(nu_has_vars) + static_cast<int>(mu_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (nu_has_vars ? nu_o : (mu_has_vars ? mu_o : sigma_o));
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_half_nu, w_square_y_scaled_over_nu, w_log1p_val, w_deriv_y_mu, w_rep_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(nu_o, nu, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto nu_val = values_of_the_chunk(nu_o, nu, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y not nan, nu positive finite, mu finite, sigma positive finite (between the bounds, so
            ////  not nan); Stan's own checks throw after the chunks)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((nu_val > 0.0) && (nu_val < infinity))
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            const auto half_nu = w_half_nu.hold(0.5 * nu_val, n);
            const auto y_scaled = (y_val - mu_val) / sigma_val;
            const auto square_y_scaled_over_nu = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(y_scaled)>>::value) {
                        return w_square_y_scaled_over_nu.hold((y_scaled * y_scaled) / nu_val, n);
                  } else {
                        return w_square_y_scaled_over_nu.hold(y_scaled.square() / nu_val, n);
                  }
            }();
            //// (cut SQ1m, SQ1j b's form: stock holds log1p_val only when nu has vars (:103-104); else it is log1p's lazy
            ////  lambda, no packets, so -sum((half_nu + 0.5) log1p_val) (:107) is sequential through every chunk. Before,
            ////  the hold always and its packet sum, kept)
            const auto log1p_val = [&]() {
                  if constexpr (nu_has_vars) {
                        return w_log1p_val.hold(log1p_of(square_y_scaled_over_nu), n);
                  } else {
                        return log1p_of(square_y_scaled_over_nu);
                  }
            }();
            if constexpr (nu_has_vars) {
                  sum_half_nu_log1p += sum_of_the_chunk((half_nu + 0.5) * log1p_val, n);
            } else {
                  add_the_sum_of_the_chunk(sum_half_nu_log1p, (half_nu + 0.5) * log1p_val, n);
            }
            if constexpr (nu_summand && nu_is_a_column) {
                  //// (cut SQ1: stock's sum(lgamma(half_nu + 0.5)) and sum(lgamma(half_nu)) have no packets, each one
                  ////  sequential redux through every chunk; before, sum_of_the_chunk, kept)
                  add_the_sum_of_the_chunk(sum_lgamma_half_nu_plus_half, (half_nu + 0.5).unaryExpr([](const double x) { return stan::math::lgamma(x); }), n);
                  add_the_sum_of_the_chunk(sum_lgamma_half_nu, half_nu.unaryExpr([](const double x) { return stan::math::lgamma(x); }), n);
                  sum_log_nu += sum_of_the_chunk(log_of(nu_val), n);
            }
            if constexpr (sigma_summand && sigma_is_a_column) {
                  sum_log_sigma += sum_of_the_chunk(log_of(sigma_val), n);
            }
            //// (Stan's partials: d/dy = -(nu + 1)(y - mu) / ((1 + s / nu) sigma^2 nu), d/dmu its negative;
            ////  rep_deriv = (nu + 1)(s / nu) / (1 + s / nu) - 1, d/dnu = (digamma(nu / 2 + 1 / 2)
            ////  - digamma(nu / 2) - log1p(s / nu) + rep_deriv / nu) / 2, d/dsigma = rep_deriv / sigma)
            //// (cut IL1l: stock's to_ref_if conditions (:120-131) and its int 1s: deriv_y_mu held only when y and mu have
            ////  vars, rep_deriv only when nu and sigma have vars, else the lazy int expressions, which have no packets, so a
            ////  one-number operand's sum is sequential. Before, both held always with 1.0, kept)
            if (y_takes_it_here || mu_takes_it_here) {
                  const auto deriv_y_mu = [&]() {
                        if constexpr (y_has_vars && mu_has_vars) {
                              return w_deriv_y_mu.hold((nu_val + 1) * (y_val - mu_val) / ((1 + square_y_scaled_over_nu) * (sigma_val * sigma_val) * nu_val), n);
                        } else {
                              return (nu_val + 1) * (y_val - mu_val) / ((1 + square_y_scaled_over_nu) * (sigma_val * sigma_val) * nu_val);
                        }
                  }();
                  if (y_takes_it_here) {
                        take_the_partials_of_the_chunk(y_o, s, n, -deriv_y_mu);
                  }
                  if (mu_takes_it_here) {
                        take_the_partials_of_the_chunk(mu_o, s, n, deriv_y_mu);
                  }
            }
            if (nu_takes_it_here || sigma_takes_it_here) {
                  const auto rep_deriv = [&]() {
                        if constexpr (nu_has_vars && sigma_has_vars) {
                              return w_rep_deriv.hold((nu_val + 1) * square_y_scaled_over_nu / (1 + square_y_scaled_over_nu) - 1, n);
                        } else {
                              return (nu_val + 1) * square_y_scaled_over_nu / (1 + square_y_scaled_over_nu) - 1;
                        }
                  }();
                  if (nu_takes_it_here) {
                        if constexpr (nu_is_a_column) {
                              take_the_partials_of_the_chunk(nu_o, s, n,
                                                             0.5 * ((half_nu + 0.5).unaryExpr([](const double x) { return stan::math::digamma(x); }) - half_nu.unaryExpr([](const double x) { return stan::math::digamma(x); }) - log1p_val + rep_deriv / nu_val));
                        } else {
                              take_the_partials_of_the_chunk(nu_o, s, n,
                                                             0.5 * (digamma_difference_of_a_scalar_nu - log1p_val + rep_deriv / nu_val));
                        }
                  }
                  if (sigma_takes_it_here) {
                        take_the_partials_of_the_chunk(sigma_o, s, n, rep_deriv / sigma_val);
                  }
            }
            //// (cut FWP1: the one column's own partials of the chunk into the block's gradient, Stan's, from the arrays held
            ////  above: deriv_y_mu for y (negated) and mu; rep_deriv / sigma for sigma; 0.5 (digamma(half_nu + 0.5) -
            ////  digamma(half_nu) - log1p_val + rep_deriv / nu) for a column nu)
            if (column_added_in_the_forward != nullptr) {
                  operand_run_by_chunks& c = *column_added_in_the_forward;
                  //// (cut FWP1-FW: the rows assigned where first written in the gradient, else added)
                  if (&c == &y_o || &c == &mu_o) {
                        const auto deriv_y_mu = w_deriv_y_mu.hold((nu_val + 1.0) * (y_val - mu_val) / ((1.0 + square_y_scaled_over_nu) * (sigma_val * sigma_val) * nu_val), n);
                        if (&c == &y_o) {
                              c.add_the_partials_of_the_rows(s, n, -deriv_y_mu);
                        } else {
                              c.add_the_partials_of_the_rows(s, n, deriv_y_mu);
                        }
                  } else {
                        const auto rep_deriv = w_rep_deriv.hold((nu_val + 1.0) * square_y_scaled_over_nu / (1.0 + square_y_scaled_over_nu) - 1.0, n);
                        if (&c == &sigma_o) {
                              c.add_the_partials_of_the_rows(s, n, rep_deriv / sigma_val);
                        } else if constexpr (nu_is_a_column) {
                              c.add_the_partials_of_the_rows(s, n, 0.5 * ((half_nu + 0.5).unaryExpr([](const double x) { return stan::math::digamma(x); }) - half_nu.unaryExpr([](const double x) { return stan::math::digamma(x); }) - log1p_val + rep_deriv / nu_val));
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(nu_o, nu, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_val = y_o.value(i);
      //             const double nu_val = nu_o.value(i);
      //             const double mu_val = mu_o.value(i);
      //             const double sigma_val = sigma_o.value(i);
      //             if (std::isnan(y_val) || !(nu_val > 0) || !std::isfinite(nu_val) || !std::isfinite(mu_val)
      //                 || !(sigma_val > 0) || !std::isfinite(sigma_val)) {
      //                   every_row_checks = false;
      //                   continue;
      //             }
      //             const double half_nu = 0.5 * nu_val;
      //             const double y_scaled = (y_val - mu_val) / sigma_val;
      //             const double square_y_scaled = y_scaled * y_scaled;
      //             const double square_y_scaled_over_nu = square_y_scaled / nu_val;
      //             const double log1p_val = log1p(square_y_scaled_over_nu);
      //             sum_half_nu_log1p += (half_nu + 0.5) * log1p_val;
      //             if constexpr (nu_summand) {
      //                   if (nu_o.is_a_column) {
      //                         sum_nu_summand += lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_val);
      //                   }
      //             }
      //             if constexpr (sigma_summand) {
      //                   if (sigma_o.is_a_column) sum_log_sigma += std::log(sigma_val);
      //             }
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double square_sigma = sigma_val * sigma_val;
      //                   const double deriv_y_mu = (nu_val + 1) * (y_val - mu_val)
      //                                             / ((1 + square_y_scaled_over_nu) * square_sigma * nu_val);
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, -deriv_y_mu);
      //                   }
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, deriv_y_mu);
      //                   }
      //             }
      //             if constexpr (nu_has_vars || sigma_has_vars) {
      //                   const double rep_deriv
      //                       = (nu_val + 1) * square_y_scaled_over_nu / (1 + square_y_scaled_over_nu) - 1;
      //                   if constexpr (nu_has_vars) {
      //                         const double digamma_difference = nu_o.is_a_column
      //                                                               ? digamma(half_nu + 0.5) - digamma(half_nu)
      //                                                               : digamma_difference_of_a_scalar_nu;
      //                         nu_o.take_the_partial(i, 0.5 * (digamma_difference - log1p_val + rep_deriv / nu_val));
      //                   }
      //                   if constexpr (sigma_has_vars) {
      //                         sigma_o.take_the_partial(i, rep_deriv / sigma_val);
      //                   }
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      const double N = static_cast<double>(R);
      if constexpr (nu_summand) {
            if (!nu_o.is_a_column) {
                  const double half_nu = 0.5 * nu_o.number;
                  sum_nu_summand = (lgamma(half_nu + 0.5) - lgamma(half_nu) - 0.5 * std::log(nu_o.number)) * N;
            } else {
                  //// (Stan's (sum(lgamma(half_nu + 0.5)) - sum(lgamma(half_nu)) - 0.5 * sum(log(nu))) * N / size(nu))
                  sum_nu_summand = (sum_lgamma_half_nu_plus_half - sum_lgamma_half_nu - 0.5 * sum_log_nu) * N / N;
            }
      }
      if constexpr (sigma_summand) {
            if (!sigma_o.is_a_column) sum_log_sigma = std::log(sigma_o.number) * N;
      }
      double logp = -sum_half_nu_log1p;
      if constexpr (include_summand<propto>::value) {
            logp -= stan::math::LOG_SQRT_PI * N;
      }
      if constexpr (nu_summand) {
            logp += sum_nu_summand;
      }
      if constexpr (sigma_summand) {
            //// (cut SN1st, cdb946f3's 20:2x: stock's sum(log(sigma)) N / size(sigma) for a column (:116-117), left to right;
            ////  a one-number sigma's is already its log times N. The line before, kept)
            // logp -= sum_log_sigma;
            logp -= sigma_o.is_a_column ? sum_log_sigma * N / static_cast<double>(stan::math::size(sigma)) : sum_log_sigma;
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of student_t_lpdf, as the chunk loop above takes them, with s = ((y - mu) / sigma)^2 / nu:
            ////  deriv_y_mu = (nu + 1)(y - mu) / ((1 + s) sigma^2 nu), -deriv_y_mu for y and deriv_y_mu for mu;
            ////  rep_deriv = (nu + 1) s / (1 + s) - 1, (digamma(nu/2 + 1/2) - digamma(nu/2) - log1p(s) + rep_deriv / nu) / 2
            ////  for nu with a scalar nu's digamma difference once a chunk, rep_deriv / sigma for sigma
            ////  (prim/prob/student_t_lpdf.hpp :99-147); the operands' values read from their own records in the store,
            ////  nothing captured)
            const auto lines = [](const operand_run_by_chunks* operands,
                                  const long s,
                                  const long m,
                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& nu_r = operands[1];
                  const operand_run_by_chunks& mu_r = operands[2];
                  const operand_run_by_chunks& sigma_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const nu_room = rooms[1];
                  double* const mu_room = rooms[2];
                  double* const sigma_room = rooms[3];
                  const double digamma_difference_of_a_scalar_nu
                      = (nu_room != nullptr && !nu_r.is_a_column)
                            ? stan::math::digamma(0.5 * nu_r.value(s) + 0.5) - stan::math::digamma(0.5 * nu_r.value(s))
                            : 0.0;
                  for (long n = s; n < s + m; n++) {
                        const double y_dbl = y_r.value(n);
                        const double nu_dbl = nu_r.value(n);
                        const double mu_dbl = mu_r.value(n);
                        const double sigma_dbl = sigma_r.value(n);
                        const double y_minus_mu = y_dbl - mu_dbl;
                        const double square_y_scaled_over_nu = (y_minus_mu / sigma_dbl) * (y_minus_mu / sigma_dbl) / nu_dbl;
                        if (y_room != nullptr || mu_room != nullptr) {
                              const double deriv_y_mu = (nu_dbl + 1.0) * y_minus_mu
                                                        / ((1.0 + square_y_scaled_over_nu) * sigma_dbl * sigma_dbl * nu_dbl);
                              if (y_room != nullptr) y_room[n - s] = -deriv_y_mu;
                              if (mu_room != nullptr) mu_room[n - s] = deriv_y_mu;
                        }
                        if (nu_room != nullptr || sigma_room != nullptr) {
                              const double rep_deriv
                                  = (nu_dbl + 1.0) * square_y_scaled_over_nu / (1.0 + square_y_scaled_over_nu) - 1.0;
                              if (nu_room != nullptr) {
                                    const double half_nu = 0.5 * nu_dbl;
                                    const double digamma_difference
                                        = nu_r.is_a_column ? stan::math::digamma(half_nu + 0.5) - stan::math::digamma(half_nu)
                                                           : digamma_difference_of_a_scalar_nu;
                                    nu_room[n - s] = 0.5 * (digamma_difference - std::log1p(square_y_scaled_over_nu) + rep_deriv / nu_dbl);
                              }
                              if (sigma_room != nullptr) sigma_room[n - s] = rep_deriv / sigma_dbl;
                        }
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
