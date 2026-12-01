#pragma once
//// exp_mod_normal_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/exp_mod_normal_lpdf.hpp, term for term and in its order, written
//// into the store of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own Eigen
//// expressions (inv_sigma, sigma_sq, lambda_sigma_sq, mu_minus_y, inner_term, erfc_calc, the summands, deriv_logerfc and
//// the partials) on the chunk's view of the operands (values_of_the_chunk), its to_ref intermediates held in the one
//// workspace of the chunks, taken once and reused for every chunk; a scalar operand is a number in them, its terms one
//// number a chunk, never one a row. The forward runs the value and each row's partials chunk by chunk; the one node's
//// reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut SD10: streaming vari node for exp_mod_normal_lpdf(y_const, mu_held, sigma_scalar, lambda_scalar) over a
////  pure-numbers held mu DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, O(chunk_size) scratch 2811281644L
////  same size in forward & reverse, zero O(R) stores)
class node_of_streamed_exp_mod_normal_lpdf_mu final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_val_;
      const double lambda_val_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;
      stan::math::vari* const lambda_vi_;
      const double d_lambda_;

      node_of_streamed_exp_mod_normal_lpdf_mu(const double value,
                                              const long mu_place,
                                              const long R,
                                              const long rows_of_a_chunk,
                                              const double* const y_ptr,
                                              const double y_scalar,
                                              const double sigma_val,
                                              const double lambda_val,
                                              stan::math::vari* const sigma_vi,
                                              const double d_sigma,
                                              stan::math::vari* const lambda_vi,
                                              const double d_lambda)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_val_(sigma_val),
            lambda_val_(lambda_val),
            sigma_vi_(sigma_vi),
            d_sigma_(d_sigma),
            lambda_vi_(lambda_vi),
            d_lambda_(d_lambda) {}

      void chain() final {

            if (adj_ == 0.0) return;
            const double seed = adj_;
            if (sigma_vi_ != nullptr) {
                  sigma_vi_->adj_ += seed * d_sigma_;
            }
            if (lambda_vi_ != nullptr) {
                  lambda_vi_->adj_ += seed * d_lambda_;
            }
            namespace ac = ::nico::auto_chunking;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const work
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281644L>>(3 * chunk_cap).data();
            double* const inner_buf = work;
            double* const erfc_buf = work + chunk_cap;
            double* const deriv_buf = work + 2 * chunk_cap;
            const double inv_s = 1.0 / sigma_val_;
            const double lambda_v = lambda_val_;
            const double lambda_sigma_sq = lambda_v * sigma_val_ * sigma_val_;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_v(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> inner_arr(inner_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> erfc_arr(erfc_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> deriv_arr(deriv_buf, m);
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr_ + b, m);
                                                         inner_arr = (mu_v - y_v + lambda_sigma_sq) * stan::math::INV_SQRT_TWO * inv_s;
                                                   } else {
                                                         inner_arr = (mu_v - y_sc + lambda_sigma_sq) * stan::math::INV_SQRT_TWO * inv_s;
                                                   }
                                                   erfc_arr = inner_arr.unaryExpr([](const double x) { return std::erfc(x); });
                                                   deriv_arr = -stan::math::SQRT_TWO_OVER_SQRT_PI * (-inner_arr.square()).exp() / erfc_arr;
                                                   Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m) = seed * (lambda_v + deriv_arr * inv_s);
                                             });

      }

};

//// (cut SD20: streaming vari node for exp_mod_normal_lpdf(y_const, mu_scalar, sigma_held, lambda_scalar) over a
////  pure-numbers held sigma DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_exp_mod_normal_lpdf_sigma final : public stan::math::vari {

public:
      const long sigma_place_;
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

      node_of_streamed_exp_mod_normal_lpdf_sigma(const double value,
                                                 const long sigma_place,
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
            sigma_place_(sigma_place),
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
            const double lambda_sq = lambda_v * lambda_v;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double s_k = vals[k];
                                                         const double inv_s = 1.0 / s_k;
                                                         const double s_sq = s_k * s_k;
                                                         const double lambda_s_sq = lambda_v * s_sq;
                                                         const double mu_minus_y = mu_v - (y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc);
                                                         const double inner = (mu_minus_y + lambda_s_sq) * stan::math::INV_SQRT_TWO * inv_s;
                                                         const double erfc_v = std::erfc(inner);
                                                         const double deriv_logerfc = -stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                                                         adjs[k] = seed * (s_k * lambda_sq + deriv_logerfc * (lambda_v - mu_minus_y / s_sq));
                                                   }
                                             });

      }

};

//// (cut SD21: streaming vari node for exp_mod_normal_lpdf(y_const, mu_scalar, sigma_scalar, lambda_held) over a
////  pure-numbers held lambda DAG, Task 20b: 11 scalar/pointer fields on Stan's arena, zero chain scratch, zero O(R) stores)
class node_of_streamed_exp_mod_normal_lpdf_lambda final : public stan::math::vari {

public:
      const long lambda_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      const double sigma_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_exp_mod_normal_lpdf_lambda(const double value,
                                                  const long lambda_place,
                                                  const long R,
                                                  const long rows_of_a_chunk,
                                                  const double* const y_ptr,
                                                  const double y_scalar,
                                                  const double mu_val,
                                                  const double sigma_val,
                                                  stan::math::vari* const mu_vi,
                                                  const double d_mu,
                                                  stan::math::vari* const sigma_vi,
                                                  const double d_sigma)
          : stan::math::vari(value),
            lambda_place_(lambda_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_val_(mu_val),
            sigma_val_(sigma_val),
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
            const double sigma_v = sigma_val_;
            const double inv_s = 1.0 / sigma_v;
            const double sigma_sq = sigma_v * sigma_v;
            const double y_sc = y_scalar_;
            stream_pure_numbers_held_reverse(lambda_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double lam_k = vals[k];
                                                         const double lam_sigma_sq = lam_k * sigma_sq;
                                                         const double mu_minus_y = mu_v - (y_ptr_ != nullptr ? y_ptr_[b + k] : y_sc);
                                                         const double inner = (mu_minus_y + lam_sigma_sq) * stan::math::INV_SQRT_TWO * inv_s;
                                                         const double erfc_v = std::erfc(inner);
                                                         const double deriv_logerfc = -stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                                                         adjs[k] = seed * (1.0 / lam_k + lam_sigma_sq + mu_minus_y + deriv_logerfc * sigma_v);
                                                   }
                                             });

      }

};

//// (cut SD30: TH2 streaming vari node for exp_mod_normal_lpdf(y_const, mu_held, sigma_held, lambda_scalar) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_exp_mod_normal_lpdf_mu_sigma final : public stan::math::vari {

public:
      const long mu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double lambda_val_;
      stan::math::vari* const lambda_vi_;
      const double d_lambda_;

      node_of_streamed_exp_mod_normal_lpdf_mu_sigma(const double value,
                                                    const long mu_place,
                                                    const long sigma_place,
                                                    const long R,
                                                    const long rows_of_a_chunk,
                                                    const double* const y_ptr,
                                                    const double y_scalar,
                                                    const double lambda_val,
                                                    stan::math::vari* const lambda_vi,
                                                    const double d_lambda)
          : stan::math::vari(value),
            mu_place_(mu_place),
            sigma_place_(sigma_place),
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
            const double lam_sq = lam_v * lam_v;
            const auto on_chunk = [seed, y_ptr, y_sc, lam_v, lam_sq](const long b,
                                                                     const long m,
                                                                     const double* const mu_vals,
                                                                     double* const mu_adjs,
                                                                     const double* const sigma_vals,
                                                                     double* const sigma_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double mu_k = mu_vals[k];
                        const double s_k = sigma_vals[k];
                        const double inv_s = 1.0 / s_k;
                        const double s_sq = s_k * s_k;
                        const double lam_s_sq = lam_v * s_sq;
                        const double mu_m_y = mu_k - y_k;
                        const double inner = (mu_m_y + lam_s_sq) * stan::math::INV_SQRT_TWO * inv_s;
                        const double erfc_v = std::erfc(inner);
                        const double deriv_logerfc = -stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                        mu_adjs[k] = seed * (lam_v + deriv_logerfc * inv_s);
                        sigma_adjs[k] = seed * (s_k * lam_sq + deriv_logerfc * (lam_v - mu_m_y / s_sq));
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, sigma_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD32: TH2 streaming vari node for exp_mod_normal_lpdf(y_const, mu_held, sigma_scalar, lambda_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_exp_mod_normal_lpdf_mu_lambda final : public stan::math::vari {

public:
      const long mu_place_;
      const long lambda_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_val_;
      const double inv_sigma_;
      stan::math::vari* const sigma_vi_;
      const double d_sigma_;

      node_of_streamed_exp_mod_normal_lpdf_mu_lambda(const double value,
                                                     const long mu_place,
                                                     const long lambda_place,
                                                     const long R,
                                                     const long rows_of_a_chunk,
                                                     const double* const y_ptr,
                                                     const double y_scalar,
                                                     const double sigma_val,
                                                     const double inv_sigma,
                                                     stan::math::vari* const sigma_vi,
                                                     const double d_sigma)
          : stan::math::vari(value),
            mu_place_(mu_place),
            lambda_place_(lambda_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_val_(sigma_val),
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
            const double s_v = sigma_val_;
            const double inv_s = inv_sigma_;
            const double s_sq = s_v * s_v;
            const auto on_chunk = [seed, y_ptr, y_sc, s_v, inv_s, s_sq](const long b,
                                                                        const long m,
                                                                        const double* const mu_vals,
                                                                        double* const mu_adjs,
                                                                        const double* const lambda_vals,
                                                                        double* const lambda_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double mu_k = mu_vals[k];
                        const double lam_k = lambda_vals[k];
                        const double lam_s_sq = lam_k * s_sq;
                        const double mu_m_y = mu_k - y_k;
                        const double inner = (mu_m_y + lam_s_sq) * stan::math::INV_SQRT_TWO * inv_s;
                        const double erfc_v = std::erfc(inner);
                        const double deriv_logerfc = -stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                        mu_adjs[k] = seed * (lam_k + deriv_logerfc * inv_s);
                        lambda_adjs[k] = seed * (1.0 / lam_k + lam_s_sq + mu_m_y + deriv_logerfc * s_v);
                  }
            };
            stream_pure_numbers_two_held_reverse(mu_place_, lambda_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

//// (cut SD33: TH2 streaming vari node for exp_mod_normal_lpdf(y_const, mu_scalar, sigma_held, lambda_held) over two
////  pure-numbers held DAGs, zero chain scratch, zero O(R) stores)
class node_of_streamed_exp_mod_normal_lpdf_sigma_lambda final : public stan::math::vari {

public:
      const long sigma_place_;
      const long lambda_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_val_;
      stan::math::vari* const mu_vi_;
      const double d_mu_;

      node_of_streamed_exp_mod_normal_lpdf_sigma_lambda(const double value,
                                                        const long sigma_place,
                                                        const long lambda_place,
                                                        const long R,
                                                        const long rows_of_a_chunk,
                                                        const double* const y_ptr,
                                                        const double y_scalar,
                                                        const double mu_val,
                                                        stan::math::vari* const mu_vi,
                                                        const double d_mu)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            lambda_place_(lambda_place),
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
                                                            const double* const lambda_vals,
                                                            double* const lambda_adjs) {
                  for (long k = 0; k < m; k++) {
                        const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                        const double s_k = sigma_vals[k];
                        const double lam_k = lambda_vals[k];
                        const double inv_s = 1.0 / s_k;
                        const double s_sq = s_k * s_k;
                        const double lam_s_sq = lam_k * s_sq;
                        const double mu_m_y = mu_v - y_k;
                        const double inner = (mu_m_y + lam_s_sq) * stan::math::INV_SQRT_TWO * inv_s;
                        const double erfc_v = std::erfc(inner);
                        const double deriv_logerfc = -stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                        sigma_adjs[k] = seed * (s_k * (lam_k * lam_k) + deriv_logerfc * (lam_k - mu_m_y / s_sq));
                        lambda_adjs[k] = seed * (1.0 / lam_k + lam_s_sq + mu_m_y + deriv_logerfc * s_k);
                  }
            };
            stream_pure_numbers_two_held_reverse(sigma_place_, lambda_place_, R_, rows_of_a_chunk_, on_chunk);

      }

};

template <bool propto, typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
stan::return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_lpdf_by_chunks(const T_y& y,
                                                                                    const T_loc& mu,
                                                                                    const T_scale& sigma,
                                                                                    const T_inv_scale& lambda) {

      using stan::math::erfc;
      using stan::math::include_summand;
      using stan::math::inv;
      using stan::math::INV_SQRT_TWO;
      using stan::math::LOG_TWO;
      using stan::math::SQRT_TWO_OVER_SQRT_PI;
      using stan::math::square;
      static constexpr const char* function = "exp_mod_normal_lpdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma, "Inv_scale paramter", lambda);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, lambda));
      //// (cut SD10: Task 20b O(chunk_size) streaming path for exp_mod_normal_lpdf(y_const, mu_held, sigma_scalar, lambda_scalar))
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
                    && stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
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
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281644L>>(3 * chunk_cap).data();
                  double* const inner_buf = work;
                  double* const erfc_buf = work + chunk_cap;
                  double* const deriv_buf = work + 2 * chunk_cap;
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
                  constexpr bool sd10_lambda_has_vars = !stan::is_constant_all<T_inv_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  const double lambda_val = static_cast<double>(stan::math::value_of(lambda));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd10_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const lambda_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd10_lambda_has_vars) {
                              return lambda.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd10_sigma_has_vars || sd10_lambda_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              if constexpr (sd10_sigma_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                              }
                              if constexpr (sd10_lambda_has_vars) {
                                    note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), lambda_vi);
                              }
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const bool lambda_ok = lambda_val > 0.0 && std::isfinite(lambda_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double sigma_sq = sigma_ok ? (sigma_val * sigma_val) : 0.0;
                  const double inv_sigma_sq = sigma_ok ? (1.0 / sigma_sq) : 0.0;
                  const double lambda_sigma_sq = (sigma_ok && lambda_ok) ? (lambda_val * sigma_sq) : 0.0;
                  const double log_lambda = lambda_ok ? std::log(lambda_val) : 0.0;
                  const double inv_lambda = lambda_ok ? (1.0 / lambda_val) : 0.0;
                  constexpr bool sd10_const_summand = include_summand<propto>::value;
                  constexpr bool sd10_lambda_summand = include_summand<propto, T_inv_scale>::value;
                  constexpr double inf = std::numeric_limits<double>::infinity();
                  double sum_rows = 0.0;
                  double d_sigma = 0.0;
                  double d_lambda = 0.0;
                  bool every_row_checks = sigma_ok && lambda_ok;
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
                                                             if (!y_ok || !mu_ok || !sigma_ok || !lambda_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> inner_arr(inner_buf, m);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> erfc_arr(erfc_buf, m);
                                                             if constexpr (sd10_y_is_scalar) {
                                                                   inner_arr = (mu_v - y_sc + lambda_sigma_sq) * INV_SQRT_TWO * inv_sigma;
                                                                   erfc_arr = inner_arr.unaryExpr([](const double x) { return std::erfc(x); });
                                                                   sum_rows += (lambda_val * (mu_v - y_sc + 0.5 * lambda_sigma_sq) + erfc_arr.log()).sum();
                                                                   if constexpr (sd10_sigma_has_vars || sd10_lambda_has_vars) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> deriv_arr(deriv_buf, m);
                                                                         deriv_arr = -SQRT_TWO_OVER_SQRT_PI * (-inner_arr.square()).exp() / erfc_arr;
                                                                         if constexpr (sd10_sigma_has_vars) {
                                                                               d_sigma += (sigma_val * lambda_val * lambda_val + deriv_arr * (lambda_val - (mu_v - y_sc) * inv_sigma_sq)).sum();
                                                                         }
                                                                         if constexpr (sd10_lambda_has_vars) {
                                                                               d_lambda += (inv_lambda + lambda_sigma_sq + (mu_v - y_sc) + deriv_arr * sigma_val).sum();
                                                                         }
                                                                   }
                                                             } else {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_v(y_ptr + b, m);
                                                                   inner_arr = (mu_v - y_v + lambda_sigma_sq) * INV_SQRT_TWO * inv_sigma;
                                                                   erfc_arr = inner_arr.unaryExpr([](const double x) { return std::erfc(x); });
                                                                   sum_rows += (lambda_val * (mu_v - y_v + 0.5 * lambda_sigma_sq) + erfc_arr.log()).sum();
                                                                   if constexpr (sd10_sigma_has_vars || sd10_lambda_has_vars) {
                                                                         Eigen::Map<Eigen::Array<double, -1, 1>> deriv_arr(deriv_buf, m);
                                                                         deriv_arr = -SQRT_TWO_OVER_SQRT_PI * (-inner_arr.square()).exp() / erfc_arr;
                                                                         if constexpr (sd10_sigma_has_vars) {
                                                                               d_sigma += (sigma_val * lambda_val * lambda_val + deriv_arr * (lambda_val - (mu_v - y_v) * inv_sigma_sq)).sum();
                                                                         }
                                                                         if constexpr (sd10_lambda_has_vars) {
                                                                               d_lambda += (inv_lambda + lambda_sigma_sq + (mu_v - y_v) + deriv_arr * sigma_val).sum();
                                                                         }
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
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                              if (!lambda_ok) {
                                    stan::math::check_positive_finite(function, "Inv_scale parameter", lambda_val);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd10_const_summand) {
                              logp -= LOG_TWO * N_rows;
                        }
                        if constexpr (sd10_lambda_summand) {
                              logp += log_lambda * N_rows;
                        }
                        logp += sum_rows;
                        return stan::math::var(new node_of_streamed_exp_mod_normal_lpdf_mu(logp,
                                                                                           held_place,
                                                                                           R,
                                                                                           stream_chunk,
                                                                                           y_ptr,
                                                                                           y_sc,
                                                                                           sigma_val,
                                                                                           lambda_val,
                                                                                           sigma_vi,
                                                                                           d_sigma,
                                                                                           lambda_vi,
                                                                                           d_lambda));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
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
                  constexpr bool sd20_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd20_lambda_has_vars = !stan::is_constant_all<T_inv_scale>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  const double lambda_val = static_cast<double>(stan::math::value_of(lambda));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd20_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const lambda_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd20_lambda_has_vars) {
                              return lambda.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd20_mu_has_vars || sd20_lambda_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd20_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                              if constexpr (sd20_lambda_has_vars) note_outer_ptr_if_chunk_open(st, lambda_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  const bool lambda_ok = lambda_val > 0.0 && std::isfinite(lambda_val);
                  const double log_lambda = lambda_ok ? std::log(lambda_val) : 0.0;
                  const double inv_lambda = lambda_ok ? (1.0 / lambda_val) : 0.0;
                  constexpr bool sd20_const_summand = include_summand<propto>::value;
                  constexpr bool sd20_lambda_summand = include_summand<propto, T_inv_scale>::value;
                  double sum_rows = 0.0;
                  double d_mu = 0.0;
                  double d_lambda = 0.0;
                  bool every_row_checks = mu_ok && lambda_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long m, const double* const vals) {
                                                             bool chunk_ok = mu_ok && lambda_ok;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double y_k = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_k)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_y) {
                                                                               has_bad_y = true;
                                                                               first_bad_y = y_k;
                                                                         }
                                                                   }
                                                                   const double s_k = vals[k];
                                                                   if (!(std::isfinite(s_k) && s_k > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_sigma) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = s_k;
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_sum = 0.0;
                                                             double chunk_d_mu = 0.0;
                                                             double chunk_d_lambda = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double s_k = vals[k];
                                                                   const double inv_s = 1.0 / s_k;
                                                                   const double s_sq = s_k * s_k;
                                                                   const double lambda_s_sq = lambda_val * s_sq;
                                                                   const double mu_minus_y = mu_val - (y_ptr != nullptr ? y_ptr[b + k] : y_sc);
                                                                   const double inner = (mu_minus_y + lambda_s_sq) * INV_SQRT_TWO * inv_s;
                                                                   const double erfc_v = std::erfc(inner);
                                                                   chunk_sum += lambda_val * (mu_minus_y + 0.5 * lambda_s_sq) + std::log(erfc_v);
                                                                   if constexpr (sd20_mu_has_vars || sd20_lambda_has_vars) {
                                                                         const double deriv_logerfc = -SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                                                                         if constexpr (sd20_mu_has_vars) {
                                                                               chunk_d_mu += lambda_val + deriv_logerfc * inv_s;
                                                                         }
                                                                         if constexpr (sd20_lambda_has_vars) {
                                                                               chunk_d_lambda += inv_lambda + lambda_s_sq + mu_minus_y + deriv_logerfc * s_k;
                                                                         }
                                                                   }
                                                             }
                                                             sum_rows += chunk_sum;
                                                             if constexpr (sd20_mu_has_vars) d_mu += chunk_d_mu;
                                                             if constexpr (sd20_lambda_has_vars) d_lambda += chunk_d_lambda;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                              if (!lambda_ok) {
                                    stan::math::check_positive_finite(function, "Inv_scale parameter", lambda_val);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd20_const_summand) {
                              logp -= LOG_TWO * N_rows;
                        }
                        if constexpr (sd20_lambda_summand) {
                              logp += log_lambda * N_rows;
                        }
                        logp += sum_rows;
                        return stan::math::var(new node_of_streamed_exp_mod_normal_lpdf_sigma(logp,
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
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_inv_scale>::value && !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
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
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(lambda, R, held_place)) {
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
                  constexpr bool sd21_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  constexpr bool sd21_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd21_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd21_mu_has_vars || sd21_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              const ::nico::made_once_per_chain::state_of_a_chain& st = ::nico::made_once_per_chain::state_of_this_chain();
                              if constexpr (sd21_mu_has_vars) note_outer_ptr_if_chunk_open(st, mu_vi);
                              if constexpr (sd21_sigma_has_vars) note_outer_ptr_if_chunk_open(st, sigma_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double sigma_sq = sigma_ok ? (sigma_val * sigma_val) : 0.0;
                  const double inv_sigma_sq = sigma_ok ? (1.0 / sigma_sq) : 0.0;
                  constexpr bool sd21_const_summand = include_summand<propto>::value;
                  constexpr bool sd21_lambda_summand = include_summand<propto, T_inv_scale>::value;
                  double sum_rows = 0.0;
                  double sum_log_lambda = 0.0;
                  double d_mu = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = mu_ok && sigma_ok;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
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
                                                                   const double lam_k = vals[k];
                                                                   if (!(std::isfinite(lam_k) && lam_k > 0.0)) {
                                                                         chunk_ok = false;
                                                                         if (!has_bad_lambda) {
                                                                               has_bad_lambda = true;
                                                                               first_bad_lambda = lam_k;
                                                                         }
                                                                   }
                                                             }
                                                             if (!chunk_ok) {
                                                                   every_row_checks = false;
                                                                   return;
                                                             }
                                                             double chunk_sum = 0.0;
                                                             double chunk_log_lambda = 0.0;
                                                             double chunk_d_mu = 0.0;
                                                             double chunk_d_sigma = 0.0;
                                                             for (long k = 0; k < m; k++) {
                                                                   const double lam_k = vals[k];
                                                                   const double lam_sigma_sq = lam_k * sigma_sq;
                                                                   const double mu_minus_y = mu_val - (y_ptr != nullptr ? y_ptr[b + k] : y_sc);
                                                                   const double inner = (mu_minus_y + lam_sigma_sq) * INV_SQRT_TWO * inv_sigma;
                                                                   const double erfc_v = std::erfc(inner);
                                                                   if constexpr (sd21_lambda_summand) {
                                                                         chunk_log_lambda += std::log(lam_k);
                                                                   }
                                                                   chunk_sum += lam_k * (mu_minus_y + 0.5 * lam_sigma_sq) + std::log(erfc_v);
                                                                   if constexpr (sd21_mu_has_vars || sd21_sigma_has_vars) {
                                                                         const double deriv_logerfc = -SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                                                                         if constexpr (sd21_mu_has_vars) {
                                                                               chunk_d_mu += lam_k + deriv_logerfc * inv_sigma;
                                                                         }
                                                                         if constexpr (sd21_sigma_has_vars) {
                                                                               chunk_d_sigma += sigma_val * lam_k * lam_k + deriv_logerfc * (lam_k - mu_minus_y * inv_sigma_sq);
                                                                         }
                                                                   }
                                                             }
                                                             sum_rows += chunk_sum;
                                                             if constexpr (sd21_lambda_summand) sum_log_lambda += chunk_log_lambda;
                                                             if constexpr (sd21_mu_has_vars) d_mu += chunk_d_mu;
                                                             if constexpr (sd21_sigma_has_vars) d_sigma += chunk_d_sigma;
                                                       })) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                              if (has_bad_lambda) {
                                    stan::math::check_positive_finite(function, "Inv_scale parameter", first_bad_lambda);
                              }
                        }
                        const double N_rows = static_cast<double>(R);
                        double logp = 0.0;
                        if constexpr (sd21_const_summand) {
                              logp -= LOG_TWO * N_rows;
                        }
                        if constexpr (sd21_lambda_summand) {
                              logp += sum_log_lambda;
                        }
                        logp += sum_rows;
                        return stan::math::var(new node_of_streamed_exp_mod_normal_lpdf_lambda(logp,
                                                                                               held_place,
                                                                                               R,
                                                                                               stream_chunk,
                                                                                               y_ptr,
                                                                                               y_sc,
                                                                                               mu_val,
                                                                                               sigma_val,
                                                                                               mu_vi,
                                                                                               d_mu,
                                                                                               sigma_vi,
                                                                                               d_sigma));
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            //// (cut SD30: TH2 O(chunk_size) zero-scratch streaming path for exp_mod_normal_lpdf(y_const, mu_held, sigma_held, lambda_scalar))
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
                  constexpr bool sd30_lambda_has_vars = !stan::is_constant_all<T_inv_scale>::value;
                  const double lambda_val = static_cast<double>(stan::math::value_of(lambda));
                  stan::math::vari* const lambda_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd30_lambda_has_vars) {
                              return lambda.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd30_lambda_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), lambda_vi);
                        }
                  }
                  const bool lambda_ok = lambda_val > 0.0 && std::isfinite(lambda_val);
                  const double log_lambda = lambda_ok ? std::log(lambda_val) : 0.0;
                  const double inv_lambda = lambda_ok ? (1.0 / lambda_val) : 0.0;
                  constexpr bool sd30_const_summand = include_summand<propto>::value;
                  constexpr bool sd30_lambda_summand = include_summand<propto, T_inv_scale>::value;
                  double sum_rows = 0.0;
                  double d_lambda = 0.0;
                  bool every_row_checks = lambda_ok;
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
                        bool chunk_ok = lambda_ok;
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
                              if (has_bad_y || has_bad_mu || has_bad_sigma || !lambda_ok) every_row_checks = false;
                              return;
                        }
                        double chunk_rows = 0.0;
                        double chunk_d_lam = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double s_k = sigma_vals[k];
                              const double inv_s = 1.0 / s_k;
                              const double s_sq = s_k * s_k;
                              const double lam_s_sq = lambda_val * s_sq;
                              const double mu_m_y = mu_k - y_k;
                              const double inner = (mu_m_y + lam_s_sq) * INV_SQRT_TWO * inv_s;
                              const double erfc_v = std::erfc(inner);
                              chunk_rows += lambda_val * (mu_m_y + 0.5 * lam_s_sq) + std::log(erfc_v);
                              if constexpr (sd30_lambda_has_vars) {
                                    const double deriv_logerfc = -SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                                    chunk_d_lam += inv_lambda + lam_s_sq + mu_m_y + deriv_logerfc * s_k;
                              }
                        }
                        sum_rows += chunk_rows;
                        if constexpr (sd30_lambda_has_vars) d_lambda += chunk_d_lam;
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, sigma_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                              if (!lambda_ok) {
                                    stan::math::check_positive_finite(function, "Inv_scale parameter", lambda_val);
                              }
                        }
                        if (!has_inf_y) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_inv_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd30_const_summand) {
                                    logp -= LOG_TWO * N_rows;
                              }
                              if constexpr (sd30_lambda_summand) {
                                    logp += log_lambda * N_rows;
                              }
                              logp += sum_rows;
                              return stan::math::var(new node_of_streamed_exp_mod_normal_lpdf_mu_sigma(logp,
                                                                                                       mu_place,
                                                                                                       sigma_place,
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
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && !stan::is_constant_all<T_loc>::value && !stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_inv_scale>::value && !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            //// (cut SD32: TH2 O(chunk_size) zero-scratch streaming path for exp_mod_normal_lpdf(y_const, mu_held, sigma_scalar, lambda_held))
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
            long lambda_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(lambda, R, lambda_place)
                && mu_place != lambda_place) {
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
                  constexpr bool sd32_sigma_has_vars = !stan::is_constant_all<T_scale>::value;
                  const double sigma_val = static_cast<double>(stan::math::value_of(sigma));
                  stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd32_sigma_has_vars) {
                              return sigma.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd32_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma_vi);
                        }
                  }
                  const bool sigma_ok = sigma_val > 0.0 && std::isfinite(sigma_val);
                  const double inv_sigma = sigma_ok ? (1.0 / sigma_val) : 0.0;
                  const double sigma_sq = sigma_ok ? (sigma_val * sigma_val) : 0.0;
                  const double inv_sigma_sq = sigma_ok ? (1.0 / sigma_sq) : 0.0;
                  constexpr bool sd32_const_summand = include_summand<propto>::value;
                  constexpr bool sd32_lambda_summand = include_summand<propto, T_inv_scale>::value;
                  double sum_rows = 0.0;
                  double sum_log_lambda = 0.0;
                  double d_sigma = 0.0;
                  bool every_row_checks = sigma_ok;
                  bool has_inf_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const mu_vals,
                                            const double* const lambda_vals) {
                        bool chunk_ok = sigma_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double lam_k = lambda_vals[k];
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
                              if (!(lam_k > 0.0 && std::isfinite(lam_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_lambda) {
                                          has_bad_lambda = true;
                                          first_bad_lambda = lam_k;
                                    }
                              }
                        }
                        if (!chunk_ok) {
                              if (has_bad_y || has_bad_mu || !sigma_ok || has_bad_lambda) every_row_checks = false;
                              return;
                        }
                        double chunk_rows = 0.0;
                        double chunk_log_lam = 0.0;
                        double chunk_d_sigma = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double mu_k = mu_vals[k];
                              const double lam_k = lambda_vals[k];
                              const double lam_s_sq = lam_k * sigma_sq;
                              const double mu_m_y = mu_k - y_k;
                              const double inner = (mu_m_y + lam_s_sq) * INV_SQRT_TWO * inv_sigma;
                              const double erfc_v = std::erfc(inner);
                              chunk_rows += lam_k * (mu_m_y + 0.5 * lam_s_sq) + std::log(erfc_v);
                              if constexpr (sd32_lambda_summand) {
                                    chunk_log_lam += std::log(lam_k);
                              }
                              if constexpr (sd32_sigma_has_vars) {
                                    const double deriv_logerfc = -SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                                    chunk_d_sigma += sigma_val * (lam_k * lam_k) + deriv_logerfc * (lam_k - mu_m_y * inv_sigma_sq);
                              }
                        }
                        sum_rows += chunk_rows;
                        if constexpr (sd32_lambda_summand) sum_log_lambda += chunk_log_lam;
                        if constexpr (sd32_sigma_has_vars) d_sigma += chunk_d_sigma;
                  };
                  if (stream_pure_numbers_two_held_forward(mu_place, lambda_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (has_bad_mu) {
                                    stan::math::check_finite(function, "Location parameter", first_bad_mu);
                              }
                              if (!sigma_ok) {
                                    stan::math::check_positive_finite(function, "Scale parameter", sigma_val);
                              }
                              if (has_bad_lambda) {
                                    stan::math::check_positive_finite(function, "Inv_scale parameter", first_bad_lambda);
                              }
                        }
                        if (!has_inf_y) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_inv_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd32_const_summand) {
                                    logp -= LOG_TWO * N_rows;
                              }
                              if constexpr (sd32_lambda_summand) {
                                    logp += sum_log_lambda;
                              }
                              logp += sum_rows;
                              return stan::math::var(new node_of_streamed_exp_mod_normal_lpdf_mu_lambda(logp,
                                                                                                        mu_place,
                                                                                                        lambda_place,
                                                                                                        R,
                                                                                                        stream_chunk,
                                                                                                        y_ptr,
                                                                                                        y_sc,
                                                                                                        sigma_val,
                                                                                                        inv_sigma,
                                                                                                        sigma_vi,
                                                                                                        d_sigma));
                        }
                  }
            }
      } else if constexpr ((sd10_y_is_scalar || sd10_y_is_contig_double)
                           && stan::is_stan_scalar<std::decay_t<T_loc>>::value
                           && !stan::is_constant_all<T_scale>::value && !stan::is_stan_scalar<std::decay_t<T_scale>>::value
                           && !stan::is_constant_all<T_inv_scale>::value && !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value) {
            //// (cut SD33: TH2 O(chunk_size) zero-scratch streaming path for exp_mod_normal_lpdf(y_const, mu_scalar, sigma_held, lambda_held))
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
            long lambda_place = -1;
            if (R > 0 && y_persists
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place)
                && can_stream_pure_numbers_held_operand(lambda, R, lambda_place)
                && sigma_place != lambda_place) {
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
                  constexpr bool sd33_mu_has_vars = !stan::is_constant_all<T_loc>::value;
                  const double mu_val = static_cast<double>(stan::math::value_of(mu));
                  stan::math::vari* const mu_vi = [&]() -> stan::math::vari* {
                        if constexpr (sd33_mu_has_vars) {
                              return mu.vi_;
                        } else {
                              return nullptr;
                        }
                  }();
                  if constexpr (sd33_mu_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), mu_vi);
                        }
                  }
                  const bool mu_ok = std::isfinite(mu_val);
                  constexpr bool sd33_const_summand = include_summand<propto>::value;
                  constexpr bool sd33_lambda_summand = include_summand<propto, T_inv_scale>::value;
                  double sum_rows = 0.0;
                  double sum_log_lambda = 0.0;
                  double d_mu = 0.0;
                  bool every_row_checks = mu_ok;
                  bool has_inf_y = false;
                  bool has_bad_y = false;
                  double first_bad_y = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  bool has_bad_lambda = false;
                  double first_bad_lambda = 0.0;
                  const auto on_chunk = [&](const long b,
                                            const long m,
                                            const double* const sigma_vals,
                                            const double* const lambda_vals) {
                        bool chunk_ok = mu_ok;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double s_k = sigma_vals[k];
                              const double lam_k = lambda_vals[k];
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
                              if (!(s_k > 0.0 && std::isfinite(s_k))) {
                                    chunk_ok = false;
                                    if (!has_bad_sigma) {
                                          has_bad_sigma = true;
                                          first_bad_sigma = s_k;
                                    }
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
                              if (has_bad_y || !mu_ok || has_bad_sigma || has_bad_lambda) every_row_checks = false;
                              return;
                        }
                        double chunk_rows = 0.0;
                        double chunk_log_lam = 0.0;
                        double chunk_d_mu = 0.0;
                        for (long k = 0; k < m; k++) {
                              const double y_k = sd10_y_is_scalar ? y_sc : y_ptr[b + k];
                              const double s_k = sigma_vals[k];
                              const double lam_k = lambda_vals[k];
                              const double inv_s = 1.0 / s_k;
                              const double lam_s_sq = lam_k * (s_k * s_k);
                              const double mu_m_y = mu_val - y_k;
                              const double inner = (mu_m_y + lam_s_sq) * INV_SQRT_TWO * inv_s;
                              const double erfc_v = std::erfc(inner);
                              chunk_rows += lam_k * (mu_m_y + 0.5 * lam_s_sq) + std::log(erfc_v);
                              if constexpr (sd33_lambda_summand) {
                                    chunk_log_lam += std::log(lam_k);
                              }
                              if constexpr (sd33_mu_has_vars) {
                                    const double deriv_logerfc = -SQRT_TWO_OVER_SQRT_PI * std::exp(-(inner * inner)) / erfc_v;
                                    chunk_d_mu += lam_k + deriv_logerfc * inv_s;
                              }
                        }
                        sum_rows += chunk_rows;
                        if constexpr (sd33_lambda_summand) sum_log_lambda += chunk_log_lam;
                        if constexpr (sd33_mu_has_vars) d_mu += chunk_d_mu;
                  };
                  if (stream_pure_numbers_two_held_forward(sigma_place, lambda_place, R, stream_chunk, on_chunk)) {
                        if (!every_row_checks) {
                              if (has_bad_y) {
                                    stan::math::check_not_nan(function, "Random variable", first_bad_y);
                              }
                              if (!mu_ok) {
                                    stan::math::check_finite(function, "Location parameter", mu_val);
                              }
                              if (has_bad_sigma) {
                                    stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                              }
                              if (has_bad_lambda) {
                                    stan::math::check_positive_finite(function, "Inv_scale parameter", first_bad_lambda);
                              }
                        }
                        if (!has_inf_y) {
                              if constexpr (!include_summand<propto, T_y, T_loc, T_scale, T_inv_scale>::value) {
                                    return 0.0;
                              }
                              const double N_rows = static_cast<double>(R);
                              double logp = 0.0;
                              if constexpr (sd33_const_summand) {
                                    logp -= LOG_TWO * N_rows;
                              }
                              if constexpr (sd33_lambda_summand) {
                                    logp += sum_log_lambda;
                              }
                              logp += sum_rows;
                              return stan::math::var(new node_of_streamed_exp_mod_normal_lpdf_sigma_lambda(logp,
                                                                                                           sigma_place,
                                                                                                           lambda_place,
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
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && stan::is_constant_all<T_inv_scale>::value);
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2, 3: y, mu, sigma, lambda)
      operand_run_by_chunks o[4] = {operand_of(y, R, kind_of_the_partials), operand_of(mu, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials), operand_of(lambda, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      operand_run_by_chunks& lambda_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      constexpr bool lambda_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool mu_takes_it_here = mu_has_vars && !(mu_o.is_a_column && mu_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      const bool lambda_takes_it_here = lambda_has_vars && !(lambda_o.is_a_column && lambda_o.kind_of_the_partial == 3);
      //// (Stan's summands, each kept apart and added in Stan's order at the end; a summand of scalars only is Stan's
      ////  one value times N, as Stan's sum(...) * N / size(...))
      constexpr bool constant_summand = include_summand<propto>::value;
      constexpr bool lambda_summand = include_summand<propto, T_inv_scale>::value;
      constexpr bool lambda_is_a_column = !stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value;
      //// (a scalar sigma: 1 / sigma and sigma^2 once, as Stan's inv(sigma_val) and square(sigma_val) of a scalar)
      // const double inv_sigma_of_a_scalar = sigma_o.is_a_column ? 0.0 : inv(sigma_o.number);
      // const double sigma_sq_of_a_scalar = sigma_o.is_a_column ? 0.0 : square(sigma_o.number);
      //// (Stan's square and erfc of a number or of a chunk's array: square of an array is Eigen's square (Stan's prim
      ////  square); erfc is Stan's scalar erfc, std::erfc, on each element, as apply_scalar_unary runs it)
      double sum_log_lambda = 0.0;
      double sum_of_the_rows = 0.0;
      bool every_row_checks = true;
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_sigma_sq, w_lambda_sigma_sq, w_mu_minus_y, w_inner_term, w_erfc_calc,
          w_deriv_logerfc, w_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(mu_o, mu, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            fill_the_rows_of(lambda_o, lambda, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, n);
            //// (Stan's checks: y not NaN; mu finite; sigma positive finite; lambda positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity))
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity));
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto sigma_sq = w_sigma_sq.hold(sigma_val * sigma_val, n);
            const auto lambda_sigma_sq = w_lambda_sigma_sq.hold(lambda_val * sigma_sq, n);
            const auto mu_minus_y = w_mu_minus_y.hold(mu_val - y_val, n);
            const auto inner_term = w_inner_term.hold((mu_minus_y + lambda_sigma_sq) * INV_SQRT_TWO * inv_sigma, n);
            const auto erfc_calc = [&]() {
                  if constexpr (std::is_arithmetic<std::decay_t<decltype(inner_term)>>::value) {
                        return w_erfc_calc.hold(std::erfc(static_cast<double>(inner_term)), n);
                  } else {
                        return w_erfc_calc.hold(inner_term.unaryExpr([](const double x) { return std::erfc(x); }), n);
                  }
            }();
            if constexpr (lambda_summand && lambda_is_a_column) {
                  sum_log_lambda += sum_of_the_chunk(log_of(lambda_val), n);
            }
            sum_of_the_rows += sum_of_the_chunk(lambda_val * (mu_minus_y + 0.5 * lambda_sigma_sq) + log_of(erfc_calc), n);
            //// (Stan's partials: deriv_logerfc = -SQRT_TWO_OVER_SQRT_PI exp(-inner^2) / erfc(inner); d/dmu
            ////  = lambda + deriv_logerfc / sigma = -d/dy; d/dsigma = sigma lambda^2 + deriv_logerfc (lambda
            ////  - (mu - y) / sigma^2); d/dlambda = 1 / lambda + lambda sigma^2 + mu - y + deriv_logerfc sigma)
            if constexpr (y_has_vars || mu_has_vars || sigma_has_vars || lambda_has_vars) {
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || lambda_takes_it_here) {
                        const auto deriv_logerfc
                            = w_deriv_logerfc.hold(-SQRT_TWO_OVER_SQRT_PI * exp_of(-(inner_term * inner_term)) / erfc_calc, n);
                        if constexpr (y_has_vars || mu_has_vars) {
                              if (y_takes_it_here || mu_takes_it_here) {
                                    const auto deriv = w_deriv.hold(lambda_val + deriv_logerfc * inv_sigma, n);
                                    if constexpr (y_has_vars) {
                                          take_the_partials_of_the_chunk(y_o, s, n, -deriv);
                                    }
                                    if constexpr (mu_has_vars) {
                                          take_the_partials_of_the_chunk(mu_o, s, n, deriv);
                                    }
                              }
                        }
                        if constexpr (sigma_has_vars) {
                              take_the_partials_of_the_chunk(sigma_o, s, n,
                                                             sigma_val * (lambda_val * lambda_val) + deriv_logerfc * (lambda_val - mu_minus_y / sigma_sq));
                        }
                        if constexpr (lambda_has_vars) {
                              take_the_partials_of_the_chunk(lambda_o, s, n, 1.0 / lambda_val + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_val);
                        }
                  }
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(mu_o, mu, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       fill_the_rows_of(lambda_o, lambda, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double mu_i = mu_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             const double lambda_i = lambda_o.value(i);
      //             //// (Stan's checks: y not NaN; mu finite; sigma positive finite; lambda positive finite)
      //             every_row_checks = every_row_checks && !std::isnan(y_i) && std::isfinite(mu_i)
      //                 && std::isfinite(sigma_i) && sigma_i > 0 && std::isfinite(lambda_i) && lambda_i > 0;
      //             const double inv_sigma_i = sigma_o.is_a_column ? inv(sigma_i) : inv_sigma_of_a_scalar;
      //             const double sigma_sq_i = sigma_o.is_a_column ? square(sigma_i) : sigma_sq_of_a_scalar;
      //             const double lambda_sigma_sq_i = lambda_i * sigma_sq_i;
      //             const double mu_minus_y_i = mu_i - y_i;
      //             const double inner_term_i = (mu_minus_y_i + lambda_sigma_sq_i) * INV_SQRT_TWO * inv_sigma_i;
      //             const double erfc_calc_i = erfc(inner_term_i);
      //             if constexpr (lambda_summand) {
      //                   if (lambda_o.is_a_column) sum_log_lambda += std::log(lambda_i);
      //             }
      //             sum_of_the_rows += lambda_i * (mu_minus_y_i + 0.5 * lambda_sigma_sq_i) + std::log(erfc_calc_i);
      //             const double exp_m_sq_inner_term_i = std::exp(-square(inner_term_i));
      //             const double deriv_logerfc_i = -SQRT_TWO_OVER_SQRT_PI * exp_m_sq_inner_term_i / erfc_calc_i;
      //             if constexpr (y_has_vars || mu_has_vars) {
      //                   const double deriv_i = lambda_i + deriv_logerfc_i * inv_sigma_i;
      //                   if constexpr (y_has_vars) {
      //                         y_o.take_the_partial(i, -deriv_i);
      //                   }
      //                   if constexpr (mu_has_vars) {
      //                         mu_o.take_the_partial(i, deriv_i);
      //                   }
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i, sigma_i * square(lambda_i)
      //                                                   + deriv_logerfc_i * (lambda_i - mu_minus_y_i / sigma_sq_i));
      //             }
      //             if constexpr (lambda_has_vars) {
      //                   lambda_o.take_the_partial(i, inv(lambda_i) + lambda_sigma_sq_i + mu_minus_y_i
      //                                                    + deriv_logerfc_i * sigma_i);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_positive_finite(function, "Inv_scale parameter", stan::math::value_of(lambda));
      }
      const double N = static_cast<double>(R);
      if constexpr (lambda_summand) {
            if (!lambda_o.is_a_column) sum_log_lambda = std::log(lambda_o.number) * N;
      }
      double logp = 0.0;
      if constexpr (constant_summand) logp -= LOG_TWO * N;
      if constexpr (lambda_summand) {
            // logp += sum_log_lambda;
            //// (cut SN1em: stock's sum(log(lambda)) * N / size(lambda), :81, left to right; a one-number lambda's is
            ////  already its log times N, stock's * N / 1)
            logp += lambda_o.is_a_column ? sum_log_lambda * N / static_cast<double>(stan::math::size(lambda)) : sum_log_lambda;
      }
      logp += sum_of_the_rows;
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exp_mod_normal_lpdf, as the chunk loop above takes them (prim/prob/exp_mod_normal_lpdf.hpp
            ////  :92-113): deriv = lambda + deriv_logerfc / sigma, -deriv for y, deriv for mu, sigma lambda^2 + deriv_logerfc
            ////  (lambda - (mu - y) / sigma^2) for sigma, 1 / lambda + lambda sigma^2 + mu - y + deriv_logerfc sigma for
            ////  lambda; the operands' values from their own records, nothing captured)
            //// (cut KL1emnp: the lines run stock's to_ref sequence (:230-283) into the forward's own pieces, as CF1emn:
            ////  inv_sigma, sigma_sq, lambda_sigma_sq, mu_minus_y, inner_term, erfc_calc (Stan's std::erfc on each element);
            ////  deriv_logerfc with Eigen's exp into inner_term's piece (its last read); then y, mu, sigma (stock's sigma
            ////  square(lambda)) and lambda, in that order, each into its own room, a held column copied first into its own
            ////  room and a held sigma kept for lambda's line in erfc_calc's piece (no longer read). The row loop of
            ////  std::exp before, kept below, no longer reached)
            const auto lines = [piece_of_inv_sigma = w_inv_sigma, piece_of_sigma_sq = w_sigma_sq, piece_of_lambda_sigma_sq = w_lambda_sigma_sq, piece_of_mu_minus_y = w_mu_minus_y, piece_of_inner_term = w_inner_term, piece_of_erfc_calc = w_erfc_calc](const operand_run_by_chunks* operands,
                                                                                                             const long s,
                                                                                                             const long m,
                                                                                                             double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& mu_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  const operand_run_by_chunks& lambda_r = operands[3];
                  double* const y_room = rooms[0];
                  double* const mu_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  double* const lambda_room = rooms[3];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (mu_r.is_a_column && m > 0) (void)mu_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  if (lambda_r.is_a_column && m > 0) (void)lambda_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool mu_is_held_here = mu_r.is_a_column && mu_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool lambda_is_held_here = lambda_r.is_a_column && lambda_r.plain_values == nullptr;
                  const bool the_rooms_are_there = (!y_is_held_here || y_room != nullptr) && (!mu_is_held_here || mu_room != nullptr)
                                                   && (!sigma_is_held_here || sigma_room != nullptr)
                                                   && (!lambda_is_held_here || lambda_room != nullptr);
                  const bool a_room_is_asked = y_room != nullptr || mu_room != nullptr || sigma_room != nullptr || lambda_room != nullptr;
                  if (m > 0 && !the_rooms_are_there && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lpdf's lines with a held column and no room for its values", m);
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
                        if (lambda_is_held_here) {
                              for (long i = 0; i < m; i++) lambda_room[i] = lambda_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? y_room : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_mu = mu_is_held_here ? mu_room : mu_r.plain_values + (mu_r.is_a_column ? s : 0);
                        const double* const values_of_sigma = sigma_is_held_here ? sigma_room : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const double* const values_of_lambda = lambda_is_held_here ? lambda_room : lambda_r.plain_values + (lambda_r.is_a_column ? s : 0);
                        //// (stock's to_ref into the forward's piece of the same intermediate, as workspace_of_a_chunk::hold, with
                        ////  the piece made in the forward: a number stays a number; an array with no piece stops by name)
                        const auto into_its_piece = [m](const workspace_of_a_chunk& piece, const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e);
                              } else {
                                    if (piece.place == nullptr || piece.room < m) {
                                          ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lpdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& lambda_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val - mu_val + lambda_val * sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_lpdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto sigma_sq = into_its_piece(piece_of_sigma_sq, sigma_val * sigma_val);
                                    const auto lambda_sigma_sq = into_its_piece(piece_of_lambda_sigma_sq, lambda_val * sigma_sq);
                                    const auto mu_minus_y = into_its_piece(piece_of_mu_minus_y, mu_val - y_val);
                                    const auto inner_term = into_its_piece(piece_of_inner_term, (mu_minus_y + lambda_sigma_sq) * stan::math::INV_SQRT_TWO * inv_sigma);
                                    const auto erfc_calc = [&]() {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(inner_term)>>::value) {
                                                return into_its_piece(piece_of_erfc_calc, std::erfc(static_cast<double>(inner_term)));
                                          } else {
                                                return into_its_piece(piece_of_erfc_calc, inner_term.unaryExpr([](const double x) { return std::erfc(x); }));
                                          }
                                    }();
                                    const auto deriv_logerfc = into_its_piece(piece_of_inner_term, -stan::math::SQRT_TWO_OVER_SQRT_PI * exp_of(-(inner_term * inner_term)) / erfc_calc);
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = -(lambda_val + deriv_logerfc * inv_sigma);
                                    }
                                    if (mu_room != nullptr) {
                                          partials_of_a_chunk(mu_room, m) = lambda_val + deriv_logerfc * inv_sigma;
                                    }
                                    //// (a held sigma that lambda's line reads after sigma's line writes its room: kept first in
                                    ////  erfc_calc's piece, no longer read)
                                    const bool sigma_is_kept_apart = sigma_is_held_here && sigma_room != nullptr && lambda_room != nullptr;
                                    if constexpr (!std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                          if (sigma_is_kept_apart) partials_of_a_chunk(piece_of_erfc_calc.place, m) = sigma_val;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = sigma_val * (lambda_val * lambda_val) + deriv_logerfc * (lambda_val - mu_minus_y / sigma_sq);
                                    }
                                    if (lambda_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                                partials_of_a_chunk(lambda_room, m) = (1.0 / lambda_val) + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_val;
                                          } else {
                                                const array_of_a_chunk sigma_for_lambda(sigma_is_kept_apart ? piece_of_erfc_calc.place : sigma_val.data(), m);
                                                partials_of_a_chunk(lambda_room, m) = (1.0 / lambda_val) + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_for_lambda;
                                          }
                                    }
                              }
                        };
                        const auto with_lambda = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val) {
                              if (lambda_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, array_of_a_chunk(values_of_lambda, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, mu_val, sigma_val, lambda_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& mu_val) {
                              if (sigma_r.is_a_column) {
                                    with_lambda(y_val, mu_val, array_of_a_chunk(values_of_sigma, m));
                              } else {
                                    with_lambda(y_val, mu_val, sigma_r.value(s));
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
                        const double sigma_dbl = sigma_r.value(n);
                        const double lambda_dbl = lambda_r.value(n);
                        const double inv_sigma = 1.0 / sigma_dbl;
                        const double sigma_sq = sigma_dbl * sigma_dbl;
                        const double lambda_sigma_sq = lambda_dbl * sigma_sq;
                        const double mu_minus_y = mu_r.value(n) - y_r.value(n);
                        const double inner_term = (mu_minus_y + lambda_sigma_sq) * stan::math::INV_SQRT_TWO * inv_sigma;
                        const double erfc_calc = std::erfc(inner_term);
                        const double deriv_logerfc = -stan::math::SQRT_TWO_OVER_SQRT_PI * std::exp(-inner_term * inner_term) / erfc_calc;
                        const double deriv = lambda_dbl + deriv_logerfc * inv_sigma;
                        if (y_room != nullptr) y_room[n - s] = -deriv;
                        if (mu_room != nullptr) mu_room[n - s] = deriv;
                        if (sigma_room != nullptr) sigma_room[n - s] = sigma_dbl * lambda_dbl * lambda_dbl + deriv_logerfc * (lambda_dbl - mu_minus_y / sigma_sq);
                        if (lambda_room != nullptr) lambda_room[n - s] = 1.0 / lambda_dbl + lambda_sigma_sq + mu_minus_y + deriv_logerfc * sigma_dbl;
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(logp, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(logp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
