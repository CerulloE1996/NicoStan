#pragma once
//// inv_gamma_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/inv_gamma_cdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes. A cdf is a product over the rows, so the forward runs
//// two passes of the chunks (as dirichlet_lpdf): pass 1 Stan's checks, P = prod Pn and each row's dPn / Pn; pass 2 each
//// row's partial times P, as Stan's own last loops. The one node's reverse adds the adjoint times the partials chunk by
//// chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_gamma_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX61: the streaming node of inv_gamma_cdf over a pure-numbers held alpha, beta a scalar with an adjoint or a
////  number, EX60's form (lognormal_cdf.hpp): 9 scalar and pointer fields on Stan's arena, nothing of R. Beta's
////  partial, stock's += into the one partial then *= P, summed in the forward; alpha's, stock's partials<1>[n] +=
////  grad_reg_inc_gamma(...) / Pn then *= P (prim/prob/inv_gamma_cdf.hpp), worked out again in the reverse row by row;
////  a row with y == INFTY is skipped by stock (continue), its partial 0; P kept from the forward)
class node_of_streamed_inv_gamma_cdf_held_alpha final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      stan::math::vari* const beta_vi_;
      const double beta_value_;
      const double d_beta_;
      const double P_;

      node_of_streamed_inv_gamma_cdf_held_alpha(const double value,
                                                const long alpha_place,
                                                const long R,
                                                const long rows_of_a_chunk,
                                                const double* const y_ptr,
                                                const double y_scalar,
                                                stan::math::vari* const beta_vi,
                                                const double beta_value,
                                                const double d_beta)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            beta_vi_(beta_vi),
            beta_value_(beta_value),
            d_beta_(d_beta),
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            //// (guard 2: beta's add before the seeded pass returns, so that pass sees it)
            if (beta_vi_ != nullptr) beta_vi_->adj_ += adj_ * d_beta_;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double P = P_;
            const double beta_dbl = beta_value_;
            stream_pure_numbers_held_reverse(alpha_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         if (y_dbl == stan::math::INFTY) {
                                                               adjs[k] = 0.0;
                                                               continue;
                                                         }
                                                         const double y_inv_dbl = 1.0 / y_dbl;
                                                         const double alpha_dbl = vals[k];
                                                         const double Pn = stan::math::gamma_q(alpha_dbl, beta_dbl * y_inv_dbl);
                                                         adjs[k] = seed * ((stan::math::grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_inv_dbl, stan::math::tgamma(alpha_dbl),
                                                                                                           stan::math::digamma(alpha_dbl))
                                                                            / Pn)
                                                                           * P);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_shape, typename T_scale>
stan::return_type_t<T_y, T_shape, T_scale> inv_gamma_cdf_by_chunks(const T_y& y,
                                                                   const T_shape& alpha,
                                                                   const T_scale& beta) {

      using stan::math::digamma;
      using stan::math::gamma_q;
      using stan::math::grad_reg_inc_gamma;
      using stan::math::tgamma;
      using std::exp;
      using std::pow;
      static constexpr const char* function = "inv_gamma_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha, "Scale Parameter",
                                         beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut EX61: streaming when alpha is a pure-numbers held DAG, y numbers that persist (guard 1), beta a scalar
      ////  with an adjoint or a number; any other operands, a beta out of bounds, or a stream the helper does not take,
      ////  take the path below)
      if constexpr (std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_scale>>::value || stan::is_var<std::decay_t<T_scale>>::value)
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex61_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            constexpr bool ex61_beta_has_vars = stan::is_var<std::decay_t<T_scale>>::value;
            const double beta_dbl = stan::math::value_of(beta);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex61_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(beta_dbl) && beta_dbl > 0.0
                && can_stream_pure_numbers_held_operand(alpha, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex61_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex61_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (guard 2: beta's node noted when a chunk is open)
                  if constexpr (ex61_beta_has_vars) {
                        if (::nico::made_once_per_chain::this_thread_has_a_chain()
                            && (::nico::auto_chunking::c09_chunk_active_of_this_chain() & 1) != 0) {
                              note_outer_ptr_if_chunk_open(::nico::made_once_per_chain::state_of_this_chain(), beta.vi_);
                        }
                  }
                  double P = 1.0;
                  double sum_for_beta = 0.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool a_y_negative = false;
                  bool a_y_is_zero = false;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks and stock's early return on the chunk; a chunk that meets one is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (!(vals[k] > 0.0 && std::isfinite(vals[k])) && !has_bad_alpha) {
                                                                         has_bad_alpha = true;
                                                                         first_bad_alpha = vals[k];
                                                                   }
                                                                   if (!(y_dbl >= 0.0)) a_y_negative = true;
                                                                   if (y_dbl == 0) a_y_is_zero = true;
                                                             }
                                                             if (has_bad_alpha || a_y_negative || a_y_is_zero) return;
                                                             //// (stock's loop, row after row in its order: a y of INFTY skipped, else P *= Pn; beta's
                                                             ////  term of each row added for the one beta)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (y_dbl == stan::math::INFTY) continue;
                                                                   const double y_inv_dbl = 1.0 / y_dbl;
                                                                   const double alpha_dbl = vals[k];
                                                                   const double Pn = gamma_q(alpha_dbl, beta_dbl * y_inv_dbl);
                                                                   P *= Pn;
                                                                   if constexpr (ex61_beta_has_vars) {
                                                                         sum_for_beta += -y_inv_dbl * exp(-beta_dbl * y_inv_dbl) * pow(beta_dbl * y_inv_dbl, alpha_dbl - 1)
                                                                                         / tgamma(alpha_dbl) / Pn;
                                                                   }
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: alpha, beta (already in bounds here), then y non-negative)
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        //// (stock's early return, every partial 0: any y of 0 -> 0)
                        if (a_y_is_zero) return stan::math::var(0.0);
                        stan::math::vari* const beta_vi = [&]() -> stan::math::vari* {
                              if constexpr (ex61_beta_has_vars) {
                                    return beta.vi_;
                              } else {
                                    return nullptr;
                              }
                        }();
                        return stan::math::var(new node_of_streamed_inv_gamma_cdf_held_alpha(P, held_place, R, stream_chunk, y_ptr, y_sc, beta_vi,
                                                                                            beta_dbl, sum_for_beta * P));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's gamma_vec and digamma_vec of a scalar alpha: one value, made once)
      const bool alpha_is_a_good_scalar = !alpha_o.is_a_column && std::isfinite(alpha_o.number) && alpha_o.number > 0;
      const double gamma_of_the_scalar_alpha = (alpha_has_vars && alpha_is_a_good_scalar) ? tgamma(alpha_o.number) : 0.0;
      const double digamma_of_the_scalar_alpha
          = (alpha_has_vars && alpha_is_a_good_scalar) ? digamma(alpha_o.number) : 0.0;
      //// (pass 1, chunk by chunk: Stan's checks, P *= Pn in Stan's row order, and each row's dPn / Pn)
      double P = 1.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(alpha_o, alpha, s, n);
            fill_the_rows_of(beta_o, beta, s, n);
            for (long i = s; i < s + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double alpha_dbl = alpha_o.value(i);
                  const double beta_dbl = beta_o.value(i);
                  //// (Stan's checks: alpha, beta positive finite; y nonnegative; then any y == 0 returns 0)
                  const bool row_checks = std::isfinite(alpha_dbl) && alpha_dbl > 0 && std::isfinite(beta_dbl)
                      && beta_dbl > 0 && y_dbl >= 0;
                  every_row_checks = every_row_checks && row_checks;
                  a_y_is_zero = a_y_is_zero || y_dbl == 0;
                  //// (Stan: a y of INFTY is skipped, its partials 0; a row that fails, or y == 0, ends the call below)
                  if (!row_checks || y_dbl == 0 || y_dbl == stan::math::INFTY) {
                        if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, 0.0);
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double y_inv_dbl = 1.0 / y_dbl;
                  const double Pn = gamma_q(alpha_dbl, beta_dbl * y_inv_dbl);
                  P *= Pn;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, beta_dbl * y_inv_dbl * y_inv_dbl * exp(-beta_dbl * y_inv_dbl)
                                                    * pow(beta_dbl * y_inv_dbl, alpha_dbl - 1) / tgamma(alpha_dbl) / Pn);
                  }
                  if constexpr (alpha_has_vars) {
                        const double gamma_n = alpha_o.is_a_column ? tgamma(alpha_dbl) : gamma_of_the_scalar_alpha;
                        const double digamma_n = alpha_o.is_a_column ? digamma(alpha_dbl) : digamma_of_the_scalar_alpha;
                        alpha_o.take_the_partial(i, grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_inv_dbl, gamma_n, digamma_n)
                                                        / Pn);
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, -y_inv_dbl * exp(-beta_dbl * y_inv_dbl)
                                                       * pow(beta_dbl * y_inv_dbl, alpha_dbl - 1) / tgamma(alpha_dbl)
                                                       / Pn);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(beta));
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
      }
      if (a_y_is_zero) {
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials<k>[n] *= P; a scalar's sum once)
      //// (now the factor of the partials, applied in the reverse: no second pass over the store)
      times_every_partial(o, P);
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (int k = 0; k < 3; k++) {
      //             operand_run_by_chunks& ok = o[k];
      //             if (!ok.has_vars || !ok.is_a_column) continue;
      //             for (long i = s; i < e; i++) ok.partials[i] *= P;
      //       }
      // }
      // for (int k = 0; k < 3; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= P;
      // }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
