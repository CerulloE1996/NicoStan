#pragma once
//// weibull_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/weibull_lcdf.hpp, term for term (log(y), log(sigma), their difference,
//// log_pow_n = alpha (log y - log sigma), pow_n = exp(log_pow_n), the log cdf sum(log1m_exp(-pow_n)),
//// log_rep_deriv = log_pow_n - log_diff_exp(pow_n, 0), and the partials exp(log_rep_deriv + log alpha - log y),
//// -exp(log_rep_deriv + log alpha - log sigma), exp(log_rep_deriv) (log y - log sigma)), one row at a time, written
//// into the store of the evaluation made once instead of the containers Stan makes; Stan's minus infinity when a y
//// is 0. The forward runs chunk by chunk, the chunk the calculator's (chunk_size_of); the one node's reverse adds the
//// adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/log1m_exp.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut EX1 c: Task 20b streaming node of weibull_lcdf over a pure-numbers held sigma, the WB1 form
////  (weibull_lccdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of R. Alpha's partial, stock's
////  partials<1> = exp(log_rep_deriv) * log_y_div_sigma, summed in the forward; sigma's, stock's partials<2> =
////  -exp(log_rep_deriv + log(alpha_val) - log_sigma), worked out again in the reverse chunk by chunk, log_sigma and
////  log_pow_n in the chain's scratch of the forward (tag 2811281652L, the same size, so the same block), the
////  log_diff_exp term in the helper's adjs room)
class node_of_streamed_weibull_lcdf final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const alpha_vi_;
      const double alpha_value_;
      const double d_alpha_;

      node_of_streamed_weibull_lcdf(const double value,
                                    const long sigma_place,
                                    const long R,
                                    const long rows_of_a_chunk,
                                    const double* const y_ptr,
                                    const double y_scalar,
                                    stan::math::vari* const alpha_vi,
                                    const double alpha_value,
                                    const double d_alpha)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            alpha_vi_(alpha_vi),
            alpha_value_(alpha_value),
            d_alpha_(d_alpha) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            //// (guard 2: alpha's add before the seeded pass returns, so that pass sees it)
            if (alpha_vi_ != nullptr) alpha_vi_->adj_ += adj_ * d_alpha_;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double alpha = alpha_value_;
            const double log_alpha = std::log(alpha_value_);
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex1_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281652L>>(3 * chunk_cap).data();
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_sigma(ex1_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_pow_n(ex1_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> lde_then_adjs(adjs, m);
                                                   log_sigma = sigma_val.log();
                                                   //// (stock's log_pow_n = alpha_val * (log_y - log_sigma))
                                                   if (y_ptr_ != nullptr) {
                                                         log_pow_n = alpha * (Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m).log() - log_sigma);
                                                   } else {
                                                         log_pow_n = alpha * (std::log(y_scalar_) - log_sigma);
                                                   }
                                                   //// (stock's pow_n = exp(log_pow_n), then log_diff_exp(pow_n, 0.0) on each element)
                                                   lde_then_adjs = log_pow_n.exp();
                                                   lde_then_adjs = lde_then_adjs.unaryExpr([](const double x) { return stan::math::log_diff_exp(x, 0.0); });
                                                   //// (stock's log_rep_deriv = log_pow_n - that, + log(alpha_val), then -exp(... - log_sigma))
                                                   lde_then_adjs = seed * (-(((log_pow_n - lde_then_adjs) + log_alpha) - log_sigma).exp());
                                             });

      }

};

//// (cut EX1b: Task 20b streaming node of weibull_lcdf over a pure-numbers held alpha, the WB1 form: 8 scalar and pointer
////  fields on Stan's arena, nothing of R. Sigma's partial, stock's partials<2> = -exp(log_rep_deriv + log(alpha_val) -
////  log_sigma), summed in the forward; alpha's, stock's partials<1> = exp(log_rep_deriv) * log_y_div_sigma, worked out
////  again in the reverse chunk by chunk (prim/prob/weibull_lcdf.hpp), log_y_div_sigma and log_pow_n in the chain's
////  scratch (tag 2811281666L, the same size as the forward's, so the same block), the log_diff_exp term in the helper's
////  adjs room)
class node_of_streamed_weibull_lcdf_held_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const sigma_vi_;
      const double sigma_value_;
      const double d_sigma_;

      node_of_streamed_weibull_lcdf_held_alpha(const double value,
                                               const long alpha_place,
                                               const long R,
                                               const long rows_of_a_chunk,
                                               const double* const y_ptr,
                                               const double y_scalar,
                                               stan::math::vari* const sigma_vi,
                                               const double sigma_value,
                                               const double d_sigma)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_vi_(sigma_vi),
            sigma_value_(sigma_value),
            d_sigma_(d_sigma) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            //// (guard 2: sigma's add before the seeded pass returns, so that pass sees it)
            if (sigma_vi_ != nullptr) sigma_vi_->adj_ += adj_ * d_sigma_;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double log_sigma = std::log(sigma_value_);
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex1b_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281666L>>(3 * chunk_cap).data();
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_y_div_sigma(ex1b_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> log_pow_n(ex1b_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> lde_then_adjs(adjs, m);
                                                   //// (stock's log_y_div_sigma = log_y - log_sigma, log_pow_n = alpha_val * log_y_div_sigma)
                                                   if (y_ptr_ != nullptr) {
                                                         log_y_div_sigma = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m).log() - log_sigma;
                                                   } else {
                                                         log_y_div_sigma.setConstant(std::log(y_scalar_) - log_sigma);
                                                   }
                                                   log_pow_n = alpha_val * log_y_div_sigma;
                                                   //// (stock's pow_n = exp(log_pow_n), then log_diff_exp(pow_n, 0.0) on each element)
                                                   lde_then_adjs = log_pow_n.exp();
                                                   lde_then_adjs = lde_then_adjs.unaryExpr([](const double x) { return stan::math::log_diff_exp(x, 0.0); });
                                                   //// (stock's log_rep_deriv = log_pow_n - that, then partials<1> = exp(log_rep_deriv) * log_y_div_sigma)
                                                   lde_then_adjs = seed * ((log_pow_n - lde_then_adjs).exp() * log_y_div_sigma);
                                             });

      }

};

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_lcdf_by_chunks(const T_y& y,
                                                                  const T_shape& alpha,
                                                                  const T_scale& sigma) {

      using stan::math::log1m_exp;
      using stan::math::log_diff_exp;
      using std::exp;
      using std::log;
      static constexpr const char* function = "weibull_lcdf";
      const long R = static_cast<long>(stan::math::max_size(y, alpha, sigma));
      //// (cut EX1b: Task 20b streaming when alpha is a pure-numbers held DAG, y numbers that persist (guard 1), sigma a
      ////  scalar with an adjoint or a number; any other operands, a sigma out of bounds, or a stream the helper does not
      ////  take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_scale>>::value || stan::is_var<std::decay_t<T_scale>>::value)
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex1b_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex1b_sigma_has_vars = stan::is_var<std::decay_t<T_scale>>::value;
            const double sigma_dbl = stan::math::value_of(sigma);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex1b_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(sigma_dbl) && sigma_dbl > 0.0
                && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (three chunks of doubles, the reverse's size: log_y_div_sigma, pow_n and log_rep_deriv, each held apart
                  ////  as stock's to_ref)
                  double* const ex1b_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281666L>>(3 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex1b_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex1b_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: sigma's node noted when a chunk is open)
                  if constexpr (ex1b_sigma_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), sigma.vi_);
                        }
                  }
                  //// (stock's log_sigma = log(sigma_val), the one sigma)
                  const double log_sigma = std::log(sigma_dbl);
                  double cdf_log = 0.0;
                  double d_sigma = 0.0;
                  bool a_y_below_0 = false;
                  bool a_y_of_0 = false;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> alpha_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             const bool alpha_ok = (alpha_val > 0.0).all() && alpha_val.isFinite().all();
                                                             if (!alpha_ok && !has_bad_alpha) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] > 0.0 && std::isfinite(vals[k]))) {
                                                                               has_bad_alpha = true;
                                                                               first_bad_alpha = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_y_div_sigma(ex1b_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(ex1b_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_rep_deriv(ex1b_buf + 2 * chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   //// (stock: any y of 0 gives minus infinity, after the checks)
                                                                   if ((y_val == 0.0).any()) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_alpha || a_y_of_0) return;
                                                                   //// (stock's log_y_div_sigma = log_y - log_sigma)
                                                                   log_y_div_sigma = y_val.log() - log_sigma;
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (y_sc == 0.0) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_alpha || a_y_of_0) return;
                                                                   log_y_div_sigma.setConstant(std::log(y_sc) - log_sigma);
                                                             }
                                                             //// (stock's log_pow_n = alpha_val * log_y_div_sigma, pow_n = exp(log_pow_n), the value
                                                             ////  sum(log1m_exp(-pow_n)), stan::math::log1m_exp on each element as stock's vectorised call)
                                                             pow_n = (alpha_val * log_y_div_sigma).exp();
                                                             add_the_sum_of_the_chunk(cdf_log, (-pow_n).unaryExpr([](const double x) { return stan::math::log1m_exp(x); }), c);
                                                             if constexpr (ex1b_sigma_has_vars) {
                                                                   //// (stock's log_rep_deriv = log_pow_n - log_diff_exp(pow_n, 0.0), sigma's partial
                                                                   ////  -exp(log_rep_deriv + log(alpha_val) - log_sigma), summed for the one sigma)
                                                                   log_rep_deriv = pow_n.unaryExpr([](const double x) { return stan::math::log_diff_exp(x, 0.0); });
                                                                   log_rep_deriv = alpha_val * log_y_div_sigma - log_rep_deriv;
                                                                   add_the_sum_of_the_chunk(d_sigma, -((log_rep_deriv + alpha_val.log()) - log_sigma).exp(), c);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then alpha, then sigma (already in bounds here))
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        //// (stock: any y of 0 returns ops_partials.build(NEGATIVE_INFTY), every partial 0)
                        if (a_y_of_0) return stan::math::var(stan::math::NEGATIVE_INFTY);
                        stan::math::vari* const sigma_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex1b_sigma_has_vars) {
                                    return sigma.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_weibull_lcdf_held_alpha(cdf_log, held_place, R, stream_chunk, y_ptr, y_sc,
                                                                                           sigma_vi, sigma_dbl, d_sigma));
                  }
            }
      }
      //// (cut EX1 c: Task 20b streaming when sigma is a pure-numbers held DAG, y numbers that persist (guard 1), alpha a
      ////  scalar with an adjoint or a number; any other operands, an alpha out of bounds, or a stream the helper does
      ////  not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_shape>>::value || stan::is_var<std::decay_t<T_shape>>::value)
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex1_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex1_alpha_has_vars = stan::is_var<std::decay_t<T_shape>>::value;
            const double alpha_dbl = stan::math::value_of(alpha);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex1_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(alpha_dbl) && alpha_dbl > 0.0
                && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (three chunks of doubles: log_y_div_sigma, pow_n, log_rep_deriv, each held apart as stock's to_ref)
                  double* const ex1_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281652L>>(3 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex1_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex1_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: alpha's node noted when a chunk is open)
                  if constexpr (ex1_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha.vi_);
                        }
                  }
                  double cdf_log = 0.0;
                  double d_alpha = 0.0;
                  bool a_y_below_0 = false;
                  bool a_y_of_0 = false;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             const bool sigma_ok = (sigma_val > 0.0).all() && sigma_val.isFinite().all();
                                                             if (!sigma_ok && !has_bad_sigma) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] > 0.0 && std::isfinite(vals[k]))) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_y_div_sigma(ex1_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(ex1_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> log_rep_deriv(ex1_buf + 2 * chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   //// (stock: any y of 0 gives minus infinity, after the checks)
                                                                   if ((y_val == 0.0).any()) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma || a_y_of_0) return;
                                                                   //// (stock's log_y_div_sigma = log_y - log_sigma)
                                                                   log_y_div_sigma = y_val.log() - sigma_val.log();
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (y_sc == 0.0) a_y_of_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma || a_y_of_0) return;
                                                                   log_y_div_sigma = std::log(y_sc) - sigma_val.log();
                                                             }
                                                             //// (stock's log_pow_n = alpha_val * log_y_div_sigma, pow_n = exp(log_pow_n), the value
                                                             ////  sum(log1m_exp(-pow_n)), stan::math::log1m_exp on each element as stock's vectorised call)
                                                             pow_n = (alpha_dbl * log_y_div_sigma).exp();
                                                             add_the_sum_of_the_chunk(cdf_log, (-pow_n).unaryExpr([](const double x) { return stan::math::log1m_exp(x); }), c);
                                                             if constexpr (ex1_alpha_has_vars) {
                                                                   //// (stock's log_rep_deriv = log_pow_n - log_diff_exp(pow_n, 0.0), alpha's partial
                                                                   ////  exp(log_rep_deriv) * log_y_div_sigma, summed for the one alpha)
                                                                   log_rep_deriv = pow_n.unaryExpr([](const double x) { return stan::math::log_diff_exp(x, 0.0); });
                                                                   log_rep_deriv = alpha_dbl * log_y_div_sigma - log_rep_deriv;
                                                                   add_the_sum_of_the_chunk(d_alpha, log_rep_deriv.exp() * log_y_div_sigma, c);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then alpha (already in bounds here), then sigma)
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_sigma) stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                        //// (stock: any y of 0 returns ops_partials.build(NEGATIVE_INFTY), every partial 0)
                        if (a_y_of_0) return stan::math::var(stan::math::NEGATIVE_INFTY);
                        stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex1_alpha_has_vars) {
                                    return alpha.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_weibull_lcdf(cdf_log, held_place, R, stream_chunk, y_ptr, y_sc,
                                                                                alpha_vi, alpha_dbl, d_alpha));
                  }
            }
      }
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>());
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
      const int kind_of_the_partials
          = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
                ? 3 : 0;
      //// (operands 0, 1, 2: y, alpha, sigma)
      operand_run_by_chunks o[3] = {operand_of(y, R, kind_of_the_partials), operand_of(alpha, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& sigma_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a column of kind 3 takes no partial in the forward: the reverse works it out again, chunk by chunk; a scalar
      ////  keeps its sum here)
      const bool y_takes_it_here = y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3);
      const bool alpha_takes_it_here = alpha_has_vars && !(alpha_o.is_a_column && alpha_o.kind_of_the_partial == 3);
      const bool sigma_takes_it_here = sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3);
      double cdf_log = 0.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      //// (Stan's own Eigen body of weibull_lcdf on each chunk, term for term: log_y, log_sigma, log_y_div_sigma,
      ////  log_pow_n = alpha log_y_div_sigma, pow_n = exp(log_pow_n), log_rep_deriv = log_pow_n - log_diff_exp(pow_n,
      ////  0), log_deriv_y_sigma = log_rep_deriv + log(alpha), the partials and the sum of log1m_exp(-pow_n); its to_ref
      ////  intermediates held in the one workspace of the chunks, taken once and reused for every chunk. Stan's
      ////  log_diff_exp and log1m_exp are its scalar functions on each element, as Stan's vectorised calls run them. A
      ////  chunk after a failed check or a y of 0 takes no maths, as Stan throws or returns first)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_log_y, w_log_sigma, w_log_y_div_sigma, w_log_pow_n, w_pow_n, w_log_rep_deriv,
          w_log_deriv_y_sigma;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto alpha_val = values_of_the_chunk(alpha_o, alpha, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            //// (Stan's checks: y nonnegative, alpha positive finite, sigma positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0)
                               && every_one_of((alpha_val > 0.0) && (alpha_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity));
            if (!every_row_checks) continue;
            //// (Stan's minus infinity for a y of 0)
            a_y_is_zero = a_y_is_zero || any_one_of(y_val == 0.0);
            if (a_y_is_zero) continue;
            const auto log_y = w_log_y.hold(log_of(y_val), m);
            const auto log_sigma = w_log_sigma.hold(log_of(sigma_val), m);
            const auto log_y_div_sigma = w_log_y_div_sigma.hold(log_y - log_sigma, m);
            const auto log_pow_n = w_log_pow_n.hold(alpha_val * log_y_div_sigma, m);
            const auto pow_n = w_pow_n.hold(exp_of(log_pow_n), m);
            if constexpr (y_has_vars || alpha_has_vars || sigma_has_vars) {
                  if (y_takes_it_here || alpha_takes_it_here || sigma_takes_it_here) {
                        const auto log_rep_deriv = [&]() {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(pow_n)>>::value) {
                                    return w_log_rep_deriv.hold(log_pow_n - stan::math::log_diff_exp(static_cast<double>(pow_n), 0.0), m);
                              } else {
                                    return w_log_rep_deriv.hold(log_pow_n - pow_n.unaryExpr([](const double x) { return stan::math::log_diff_exp(x, 0.0); }), m);
                              }
                        }();
                        if constexpr (y_has_vars || sigma_has_vars) {
                              if (y_takes_it_here || sigma_takes_it_here) {
                                    const auto log_deriv_y_sigma = w_log_deriv_y_sigma.hold(log_rep_deriv + log_of(alpha_val), m);
                                    if constexpr (y_has_vars) {
                                          take_the_partials_of_the_chunk(y_o, s, m, exp_of(log_deriv_y_sigma - log_y));
                                    }
                                    if constexpr (sigma_has_vars) {
                                          take_the_partials_of_the_chunk(sigma_o, s, m, -exp_of(log_deriv_y_sigma - log_sigma));
                                    }
                              }
                        }
                        if constexpr (alpha_has_vars) {
                              take_the_partials_of_the_chunk(alpha_o, s, m, exp_of(log_rep_deriv) * log_y_div_sigma);
                        }
                  }
            }
            //// (cut SQ1: stock's sum(log1m_exp(-pow_n)) has no packets, one sequential redux through every chunk; before,
            ////  sum_of_the_chunk, kept)
            // cdf_log += sum_of_the_chunk(log1m_exp_of(-pow_n), m);
            add_the_sum_of_the_chunk(cdf_log, log1m_exp_of(-pow_n), m);
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(alpha_o, alpha, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double alpha_val = alpha_o.value(n);
                  const double sigma_val = sigma_o.value(n);
                  //// (Stan's checks: y nonnegative, alpha positive finite, sigma positive finite; a row that fails one
                  ////  is not run, and Stan's own checks throw after the chunks)
                  if (!(y_val >= 0) || !(alpha_val > 0) || !std::isfinite(alpha_val) || !(sigma_val > 0)
                      || !std::isfinite(sigma_val)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's minus infinity for a y of 0)
                  if (y_val == 0) {
                        a_y_is_zero = true;
                        continue;
                  }
                  const double log_y = log(y_val);
                  const double log_sigma = log(sigma_val);
                  const double log_y_div_sigma = log_y - log_sigma;
                  const double log_pow_n = alpha_val * log_y_div_sigma;
                  const double pow_n = exp(log_pow_n);
                  cdf_log += log1m_exp(-pow_n);
                  const double log_rep_deriv = log_pow_n - log_diff_exp(pow_n, 0.0);
                  if constexpr (y_has_vars || sigma_has_vars) {
                        const double log_deriv_y_sigma = log_rep_deriv + log(alpha_val);
                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, exp(log_deriv_y_sigma - log_y));
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(n, -exp(log_deriv_y_sigma - log_sigma));
                        }
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(n, exp(log_rep_deriv) * log_y_div_sigma);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_zero) {
            //// (Stan's explicit result: minus infinity, no gradient)
            return stan::math::var(stan::math::NEGATIVE_INFTY);
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of weibull_lcdf, as the chunk loop above takes them (prim/prob/weibull_lcdf.hpp :75-90):
            ////  exp(log_rep_deriv + log alpha - log y) for y, exp(log_rep_deriv) (log y - log sigma) for alpha,
            ////  -exp(log_rep_deriv + log alpha - log sigma) for sigma; the operands' values from their own records,
            ////  nothing captured)
            //// (cut KL1l: the lines keep the places of the forward's own pieces, chunk-long rooms of the evaluation's
            ////  store the forward is done with, and run stock's to_ref sequence in them)
            // const auto lines = [](const operand_run_by_chunks* operands,
            const auto lines = [room_of_log_y = w_log_y.place, room_of_log_sigma = w_log_sigma.place,
                                room_of_log_y_div_sigma = w_log_y_div_sigma.place, room_of_log_pow_n = w_log_pow_n.place,
                                room_of_pow_n = w_pow_n.place](const operand_run_by_chunks* operands,
                                                               const long s,
                                                               const long m,
                                                               double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut KL1l: stock's to_ref sequence (prim/prob/weibull_lcdf :69-73), each one assignment of its own
                  ////  into the forward's pieces: log(y_val), log(sigma_val), log_y - log_sigma, alpha_val * log_y_div_sigma,
                  ////  exp(log_pow_n); log_rep_deriv = log_pow_n - log_diff_exp(pow_n, 0) (:76) into log_pow_n's room,
                  ////  log_deriv_y_sigma = log_rep_deriv + log(alpha_val) (:79) into pow_n's; then the three lines into the
                  ////  rooms asked for (:80-89). A column with no plain values has its chunk's values copied first into the
                  ////  room its path consumes (y into log_y's piece, sigma into log_sigma's, alpha into alpha's room, which
                  ////  its line writes last). A one-number operand is its double, stock's scalar log)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  const bool alpha_is_held_here = alpha_r.is_a_column && alpha_r.plain_values == nullptr;
                  const bool every_value_can_be_read_on_the_chunk = (y_is_held_here == false || room_of_log_y != nullptr)
                                                                    && (sigma_is_held_here == false || room_of_log_sigma != nullptr)
                                                                    && (alpha_is_held_here == false || alpha_room != nullptr);
                  const bool every_piece_is_there = (!y_r.is_a_column || room_of_log_y != nullptr)
                                                    && (!sigma_r.is_a_column || room_of_log_sigma != nullptr)
                                                    && ((!y_r.is_a_column && !sigma_r.is_a_column) || room_of_log_y_div_sigma != nullptr)
                                                    && room_of_log_pow_n != nullptr && room_of_pow_n != nullptr;
                  if (m > 0 && every_value_can_be_read_on_the_chunk && every_piece_is_there) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_log_y[i] = y_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_log_sigma[i] = sigma_r.value(s + i);
                        }
                        if (alpha_is_held_here) {
                              for (long i = 0; i < m; i++) alpha_room[i] = alpha_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? room_of_log_y : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_sigma
                            = sigma_is_held_here ? room_of_log_sigma : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const double* const values_of_alpha
                            = alpha_is_held_here ? alpha_room : alpha_r.plain_values + (alpha_r.is_a_column ? s : 0);
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& sigma_val, const auto& alpha_val) {
                              const auto log_y = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val)>>::value) {
                                          return std::log(static_cast<double>(y_val));
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_y, m) = y_val.log();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_y, m);
                                    }
                              }();
                              const auto log_sigma = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                          return std::log(static_cast<double>(sigma_val));
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_sigma, m) = sigma_val.log();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_sigma, m);
                                    }
                              }();
                              const auto log_y_div_sigma = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(log_y - log_sigma)>>::value) {
                                          return log_y - log_sigma;
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_log_y_div_sigma, m) = log_y - log_sigma;
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_log_y_div_sigma, m);
                                    }
                              }();
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val * log_y_div_sigma)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("weibull_lcdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> log_pow_n(room_of_log_pow_n, m);
                                    Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(room_of_pow_n, m);
                                    log_pow_n = alpha_val * log_y_div_sigma;
                                    pow_n = log_pow_n.exp();
                                    //// (log_rep_deriv in log_pow_n's room, read element by element as it is written)
                                    log_pow_n = log_pow_n - pow_n.unaryExpr([](const double x) { return stan::math::log_diff_exp(x, 0.0); });
                                    const auto& log_rep_deriv = log_pow_n;
                                    if (y_room != nullptr || sigma_room != nullptr) {
                                          //// (log_deriv_y_sigma in pow_n's room, which log_rep_deriv no longer reads)
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value) {
                                                pow_n = log_rep_deriv + std::log(static_cast<double>(alpha_val));
                                          } else {
                                                pow_n = log_rep_deriv + alpha_val.log();
                                          }
                                          const auto& log_deriv_y_sigma = pow_n;
                                          if (y_room != nullptr) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = (log_deriv_y_sigma - log_y).exp();
                                          }
                                          if (sigma_room != nullptr) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = -(log_deriv_y_sigma - log_sigma).exp();
                                          }
                                    }
                                    if (alpha_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = log_rep_deriv.exp() * log_y_div_sigma;
                                    }
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val, const auto& sigma_val) {
                              if (alpha_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, sigma_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_alpha, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, sigma_val, alpha_r.value(s));
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val) {
                              if (sigma_r.is_a_column) {
                                    with_alpha(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_sigma, m));
                              } else {
                                    with_alpha(y_val, sigma_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_sigma(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_sigma(y_r.value(s));
                        }
                        return;
                  }
                  //// (KL1l d: a chunk the lines above cannot take, a held column with no room or a missing piece, stops by name)
                  if (m > 0) {
                        ::nico::auto_chunking::never_run_unchunked("weibull_lcdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(cdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
