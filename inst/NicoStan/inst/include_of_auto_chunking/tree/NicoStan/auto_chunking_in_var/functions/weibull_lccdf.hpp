#pragma once
//// weibull_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/weibull_lccdf.hpp, term for term (pow_n = (y / sigma)^alpha, the log ccdf
//// -sum(pow_n), y's -alpha / y pow_n, alpha's -log(y / sigma) pow_n, sigma's alpha / sigma pow_n), one row at a time,
//// written into the store of the evaluation made once instead of the containers Stan makes. The forward runs chunk by
//// chunk, the chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk
//// by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <cmath>
#include <limits>

namespace nico {
namespace chunked_functions {

//// (cut WB1: Task 20b streaming of weibull_lccdf over a pure-numbers held sigma DAG, y numbers, alpha a scalar with an
////  adjoint or a number: stock prim/prob/weibull_lccdf.hpp term for term; 8 scalar and pointer fields on the arena,
////  nothing of N. Alpha's partial, stock's partials<1> = -log(y / sigma) pow_n summed, is taken in the forward from the
////  same pow_n; sigma's, stock's partials<2> = alpha / sigma pow_n, in the reverse chunk by chunk)
class node_of_streamed_weibull_lccdf final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const alpha_vi_;
      const double alpha_value_;
      const double d_alpha_;

      node_of_streamed_weibull_lccdf(const double value,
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
            const double seed_alpha = seed * alpha;
            const bool use_seed_alpha = std::isfinite(seed_alpha) && (seed_alpha != 0.0);
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   if (y_ptr_ != nullptr) {
                                                         const double* const y_b = y_ptr_ + b;
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double inv_s = 1.0 / vals[k];
                                                               const double pow_k = std::pow(y_b[k] * inv_s, alpha);
                                                               adjs[k] = use_seed_alpha ? (seed_alpha * inv_s * pow_k)
                                                                                        : (seed * (alpha * inv_s * pow_k));
                                                         }
                                                   } else {
                                                         for (long k = 0L; k < m; k = k + 1L) {
                                                               const double inv_s = 1.0 / vals[k];
                                                               const double pow_k = std::pow(y_scalar_ * inv_s, alpha);
                                                               adjs[k] = use_seed_alpha ? (seed_alpha * inv_s * pow_k)
                                                                                        : (seed * (alpha * inv_s * pow_k));
                                                         }
                                                   }
                                             });

      }

};

//// (cut EX63: the streaming node of weibull_lccdf over two pure-numbers held columns, alpha and sigma, through TH2,
////  the EX43 form (beta_lcdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Stock's partials<1> =
////  -log(y / sigma) * pow_n and partials<2> = alpha / sigma * pow_n (prim/prob/weibull_lccdf.hpp), worked out again in
////  the reverse row by row)
class node_of_streamed_weibull_lccdf_two_held final : public stan::math::vari {

public:
      const long alpha_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_weibull_lccdf_two_held(const double value,
                                              const long alpha_place,
                                              const long sigma_place,
                                              const long R,
                                              const long rows_of_a_chunk,
                                              const double* const y_ptr,
                                              const double y_scalar)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            stream_pure_numbers_two_held_reverse(alpha_place_,
                                                 sigma_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const alpha_vals, double* const alpha_adjs,
                                                     const double* const sigma_vals, double* const sigma_adjs) {
                                                       for (long k = 0L; k < m; k = k + 1L) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             const double inv_s = 1.0 / sigma_vals[k];
                                                             const double ratio = y_dbl * inv_s;
                                                             const double pow_n = std::pow(ratio, alpha_vals[k]);
                                                             alpha_adjs[k] = seed * (-std::log(ratio) * pow_n);
                                                             sigma_adjs[k] = seed * (alpha_vals[k] * inv_s * pow_n);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> weibull_lccdf_by_chunks(const T_y& y,
                                                                   const T_shape& alpha,
                                                                   const T_scale& sigma) {

      using std::pow;
      static constexpr const char* function = "weibull_lccdf";
      const long R = static_cast<long>(stan::math::max_size(y, alpha, sigma));
      //// (cut EX63: TH2 streaming when alpha and sigma are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); WB1 below takes a held sigma with alpha a scalar; any other operands, or a stream the helper
      ////  does not take, take the paths below)
      if constexpr (std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex63_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex63_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long alpha_place = -1;
            long sigma_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(alpha, R, alpha_place)
                && can_stream_pure_numbers_held_operand(sigma, R, sigma_place) && alpha_place != sigma_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex63_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex63_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double sum_pow_n = 0.0;
                  bool a_y_negative = false;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_two_held_forward(alpha_place,
                                                           sigma_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const alpha_vals, const double* const sigma_vals) {
                                                                 //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl >= 0.0)) a_y_negative = true;
                                                                       if (!(alpha_vals[k] > 0.0 && std::isfinite(alpha_vals[k])) && !has_bad_alpha) {
                                                                             has_bad_alpha = true;
                                                                             first_bad_alpha = alpha_vals[k];
                                                                       }
                                                                       if (!(sigma_vals[k] > 0.0 && std::isfinite(sigma_vals[k])) && !has_bad_sigma) {
                                                                             has_bad_sigma = true;
                                                                             first_bad_sigma = sigma_vals[k];
                                                                       }
                                                                 }
                                                                 if (a_y_negative || has_bad_alpha || has_bad_sigma) return;
                                                                 //// (stock's sum(pow_n), row by row; ccdf_log is its negative)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       sum_pow_n += std::pow(y_dbl / sigma_vals[k], alpha_vals[k]);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, alpha, then sigma positive finite)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        if (has_bad_sigma) stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                        return stan::math::var(new node_of_streamed_weibull_lccdf_two_held(-sum_pow_n, alpha_place, sigma_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      //// (cut WB1: Task 20b streaming when sigma is a pure-numbers held DAG, y numbers that persist (guard 1), alpha a
      ////  scalar with an adjoint or a number; any other operands, or an alpha out of bounds, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_shape>>::value || stan::is_var<std::decay_t<T_shape>>::value)
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool wb1_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool wb1_alpha_has_vars = stan::is_var<std::decay_t<T_shape>>::value;
            const double alpha_dbl = stan::math::value_of(alpha);
            const bool y_persists = [&]() -> bool {
                  if constexpr (wb1_y_is_a_number) {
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
                  double* const pow_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281631L>>(chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (wb1_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (wb1_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: alpha's node noted when a chunk is open)
                  if constexpr (wb1_alpha_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), alpha.vi_);
                        }
                  }
                  double sum_of_pow = 0.0;
                  double d_alpha = 0.0;
                  bool a_y_below_0 = false;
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
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if ((y_val >= 0.0).all() == false) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma) return;
                                                                   //// (stock's pow_n = pow(y / sigma, alpha), std::pow of each element; fused sum_of_pow)
                                                                   const double* const y_b = y_ptr + b;
                                                                   double chunk_pow = 0.0;
                                                                   for (long k = 0L; k < c; k = k + 1L) {
                                                                         const double pow_k = std::pow(y_b[k] / vals[k], alpha_dbl);
                                                                         if constexpr (wb1_alpha_has_vars) pow_buf[k] = pow_k;
                                                                         chunk_pow += pow_k;
                                                                   }
                                                                   sum_of_pow += chunk_pow;
                                                                   if constexpr (wb1_alpha_has_vars) {
                                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> pow_n(pow_buf, c);
                                                                         d_alpha -= ((y_val / sigma_val).log() * pow_n).sum();
                                                                   }
                                                             } else {
                                                                   if ((y_sc >= 0.0) == false) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma) return;
                                                                   double chunk_pow = 0.0;
                                                                   for (long k = 0L; k < c; k = k + 1L) {
                                                                         const double pow_k = std::pow(y_sc / vals[k], alpha_dbl);
                                                                         if constexpr (wb1_alpha_has_vars) pow_buf[k] = pow_k;
                                                                         chunk_pow += pow_k;
                                                                   }
                                                                   sum_of_pow += chunk_pow;
                                                                   if constexpr (wb1_alpha_has_vars) {
                                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> pow_n(pow_buf, c);
                                                                         d_alpha -= ((y_sc / sigma_val).log() * pow_n).sum();
                                                                   }
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then alpha (already in bounds here), then sigma)
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_sigma) stan::math::check_positive_finite(function, "Scale parameter", first_bad_sigma);
                        stan::math::vari* const alpha_vi = [&]() -> stan::math::vari* {
                              if constexpr (wb1_alpha_has_vars) {
                                    return alpha.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_weibull_lccdf(-sum_of_pow, held_place, R, stream_chunk, y_ptr, y_sc,
                                                                                  alpha_vi, alpha_dbl, d_alpha));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>());
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_shape>>::value && !stan::is_constant_all<T_shape>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_shape>()
                                         + number_column_copied_under_kind_3<T_scale>();
      const int kind_of_the_partials
          = columns_of_vars > 2 && columns_of_vars > columns_of_numbers
                    && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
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
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      //// (cut FWP1-FW, normal_lpdf.hpp's form: one column of vars that can take its partials in the forward (the
      ////  operand's own test): they go into the block's gradient in the forward, chunk by chunk, assigned where first
      ////  written, else added; its multiple 1, so at adjoint 1 the reverse adds nothing and reads nothing)
      operand_run_by_chunks* column_added_in_the_forward = nullptr;
      constexpr int operands_of_vars = static_cast<int>(y_has_vars) + static_cast<int>(alpha_has_vars) + static_cast<int>(sigma_has_vars);
      if constexpr (operands_of_vars == 1) {
            operand_run_by_chunks& c = y_has_vars ? y_o : (alpha_has_vars ? alpha_o : sigma_o);
            if (c.can_take_its_partials_in_the_forward(kind_of_the_partials)) {
                  column_added_in_the_forward = &c;
                  c.multiple_of_the_partials_in_the_gradient = 1.0;
            }
      }
      //// (Stan's own Eigen body of weibull_lccdf on each chunk, term for term: pow_n = pow(y_val / sigma_val,
      ////  alpha_val), the log ccdf -sum(pow_n), the partials -alpha_val / y_val pow_n, -log(y_val / sigma_val) pow_n
      ////  and alpha_val / sigma_val pow_n; pow_n held in the one workspace of the chunks, taken once and reused for
      ////  every chunk)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_pow_n;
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
            const auto ratio = y_val / sigma_val;
            const auto pow_n = w_pow_n.hold([&]() {
                  constexpr bool r_num = std::is_arithmetic<std::decay_t<decltype(ratio)>>::value;
                  constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value;
                  if constexpr (r_num && a_num) {
                        return std::pow(static_cast<double>(ratio), static_cast<double>(alpha_val));
                  } else if constexpr (a_num) {
                        const double p = static_cast<double>(alpha_val);
                        return ratio.unaryExpr([p](const double x) { return std::pow(x, p); });
                  } else if constexpr (r_num) {
                        const double base = static_cast<double>(ratio);
                        return alpha_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                  } else {
                        return ratio.binaryExpr(alpha_val, [](const double x, const double p) { return std::pow(x, p); });
                  }
            }(), m);
            ccdf_log -= sum_of_the_chunk(pow_n, m);
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            if (y_takes_it_here) {
                  take_the_partials_of_the_chunk(y_o, s, m, -alpha_val / y_val * pow_n);
            }
            if (alpha_takes_it_here) {
                  take_the_partials_of_the_chunk(alpha_o, s, m, -log_of(y_val / sigma_val) * pow_n);
            }
            if (sigma_takes_it_here) {
                  take_the_partials_of_the_chunk(sigma_o, s, m, alpha_val / sigma_val * pow_n);
            }
            //// (cut FWP1-FW: the one column's own partials of the chunk into the block's gradient, Stan's lines above)
            if (column_added_in_the_forward == &y_o) {
                  y_o.add_the_partials_of_the_rows(s, m, -alpha_val / y_val * pow_n);
            } else if (column_added_in_the_forward == &alpha_o) {
                  alpha_o.add_the_partials_of_the_rows(s, m, -log_of(y_val / sigma_val) * pow_n);
            } else if (column_added_in_the_forward == &sigma_o) {
                  sigma_o.add_the_partials_of_the_rows(s, m, alpha_val / sigma_val * pow_n);
            }
      }
      //// (the loop of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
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
                  const double pow_n = pow(y_val / sigma_val, alpha_val);
                  ccdf_log -= pow_n;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(n, -alpha_val / y_val * pow_n);
                  }
                  if constexpr (alpha_has_vars) {
                        alpha_o.take_the_partial(n, -std::log(y_val / sigma_val) * pow_n);
                  }
                  if constexpr (sigma_has_vars) {
                        sigma_o.take_the_partial(n, alpha_val / sigma_val * pow_n);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of weibull_lccdf, as the chunk loop above takes them (prim/prob/weibull_lccdf.hpp
            ////  :65-76): pow_n = pow(y / sigma, alpha): -alpha / y pow_n for y, -log(y / sigma) pow_n for alpha, alpha /
            ////  sigma pow_n for sigma; the operands' values from their own records, nothing captured)
            //// (cut KL1lc, cdb946f3's KL1: the lines keep the place of the forward's own piece w_pow_n, a chunk-long
            ////  room of the evaluation's store the forward is done with, and run stock's to_ref pow_n in it)
            // const auto lines = [](const operand_run_by_chunks* operands,
            const auto lines = [room_of_pow_n = w_pow_n.place](const operand_run_by_chunks* operands,
                                                               const long s,
                                                               const long m,
                                                               double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& alpha_r = operands[1];
                  const operand_run_by_chunks& sigma_r = operands[2];
                  double* const y_room = rooms[0];
                  double* const alpha_room = rooms[1];
                  double* const sigma_room = rooms[2];
                  //// (cut KL1lc: stock's body on the chunk, :65-76. pow_n = pow(y_val / sigma_val, alpha_val) held, std::pow
                  ////  each as apply_scalar_binary; then each partial its own Eigen assignment: -alpha / y pow_n, -log(y /
                  ////  sigma) pow_n (Eigen's log of the array, std::log of two numbers), alpha / sigma pow_n. A one-number
                  ////  operand is its double)
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (alpha_r.is_a_column && m > 0) (void)alpha_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool every_value_is_plain = (!y_r.is_a_column || y_r.plain_values != nullptr)
                                                    && (!alpha_r.is_a_column || alpha_r.plain_values != nullptr)
                                                    && (!sigma_r.is_a_column || sigma_r.plain_values != nullptr);
                  if (m > 0 && every_value_is_plain && room_of_pow_n != nullptr) {
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& alpha_val, const auto& sigma_val) {
                              const auto ratio = y_val / sigma_val;
                              constexpr bool r_num = std::is_arithmetic<std::decay_t<decltype(ratio)>>::value;
                              constexpr bool a_num = std::is_arithmetic<std::decay_t<decltype(alpha_val)>>::value;
                              if constexpr (r_num && a_num) {
                                    ::nico::auto_chunking::never_run_unchunked("weibull_lccdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> pow_n(room_of_pow_n, m);
                                    if constexpr (a_num) {
                                          const double p = static_cast<double>(alpha_val);
                                          pow_n = ratio.unaryExpr([p](const double x) { return std::pow(x, p); });
                                    } else if constexpr (r_num) {
                                          const double base = static_cast<double>(ratio);
                                          pow_n = alpha_val.unaryExpr([base](const double x) { return std::pow(base, x); });
                                    } else {
                                          pow_n = ratio.binaryExpr(alpha_val, [](const double x, const double p) { return std::pow(x, p); });
                                    }
                                    if (y_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(y_room, m) = -alpha_val / y_val * pow_n;
                                    }
                                    if (alpha_room != nullptr) {
                                          if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val / sigma_val)>>::value) {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = -std::log(y_val / sigma_val) * pow_n;
                                          } else {
                                                Eigen::Map<Eigen::Array<double, -1, 1>>(alpha_room, m) = -(y_val / sigma_val).log() * pow_n;
                                          }
                                    }
                                    if (sigma_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = alpha_val / sigma_val * pow_n;
                                    }
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val, const auto& alpha_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, alpha_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(sigma_r.plain_values + s, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, alpha_val, sigma_r.value(s));
                              }
                        };
                        const auto with_alpha = [&](const auto& y_val) {
                              if (alpha_r.is_a_column) {
                                    with_sigma(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(alpha_r.plain_values + s, m));
                              } else {
                                    with_sigma(y_val, alpha_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_alpha(Eigen::Map<const Eigen::Array<double, -1, 1>>(y_r.plain_values + s, m));
                        } else {
                              with_alpha(y_r.value(s));
                        }
                        return;
                  }
                  //// (cut KL1lc b, KL1lpt b's form: with y or sigma a column and alpha's room asked for, each row's y / sigma
                  ////  goes into alpha's room and its pow_n into the forward's piece, then alpha's line -log(y / sigma) pow_n
                  ////  runs over the chunk with Eigen's log, as stock; the other lines are arithmetic, row by row)
                  const bool alpha_by_the_pieces = m > 0 && alpha_room != nullptr && (y_r.is_a_column || sigma_r.is_a_column)
                                                   && room_of_pow_n != nullptr;
                  for (long n = s; n < s + m; n++) {
                        const double y_val = y_r.value(n);
                        const double alpha_val = alpha_r.value(n);
                        const double sigma_val = sigma_r.value(n);
                        const double pow_n = std::pow(y_val / sigma_val, alpha_val);
                        if (y_room != nullptr) y_room[n - s] = -alpha_val / y_val * pow_n;
                        // if (alpha_room != nullptr) alpha_room[n - s] = -std::log(y_val / sigma_val) * pow_n;
                        if (alpha_by_the_pieces) {
                              alpha_room[n - s] = y_val / sigma_val;
                              room_of_pow_n[n - s] = pow_n;
                        } else if (alpha_room != nullptr) {
                              alpha_room[n - s] = -std::log(y_val / sigma_val) * pow_n;
                        }
                        if (sigma_room != nullptr) sigma_room[n - s] = alpha_val / sigma_val * pow_n;
                  }
                  if (alpha_by_the_pieces) {
                        Eigen::Map<Eigen::Array<double, -1, 1>> alpha_line(alpha_room, m);
                        alpha_line = -alpha_line.log() * Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_pow_n, m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<3, partial_lines_of_every_column_at_once<decltype(lines)>>(ccdf_log, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
