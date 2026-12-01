#pragma once
//// gamma_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/gamma_cdf.hpp, term for term and in its order, written into the store of
//// the evaluation made once instead of the containers Stan makes (its gamma_vec and digamma_vec of size(alpha) too). A
//// cdf is a product over the rows, so the forward runs two passes of the chunks, as dirichlet_lpdf and as Stan's own
//// two loops: pass 1 Stan's checks, the product P and each row's partial before the product; pass 2 each row's partial
//// times P. Stan's early return: a y of 0 anywhere returns 0 with every partial zero; a y of infinity leaves its row out.
//// The one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size)
//// is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gamma_cdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/tgamma.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX22: Task 20b streaming node of gamma_cdf over a pure-numbers held alpha, beta a number, the WB1 form
////  (weibull_lccdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Alpha's partial, stock's
////  partials<1>[n] -= grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_vec[n], digamma_vec[n]) / Pn, then *= P,
////  rows with y of INFTY skipped (prim/prob/gamma_cdf.hpp), the product P kept from the forward, worked out again in
////  the reverse row by row)
class node_of_streamed_gamma_cdf final : public stan::math::vari {

public:
      const long alpha_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double beta_value_;
      const double P_;

      node_of_streamed_gamma_cdf(const double value,
                                 const long alpha_place,
                                 const long R,
                                 const long rows_of_a_chunk,
                                 const double* const y_ptr,
                                 const double y_scalar,
                                 const double beta_value)
          : stan::math::vari(value),
            alpha_place_(alpha_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            beta_value_(beta_value),
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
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
                                                         const double alpha_dbl = vals[k];
                                                         const double Pn = stan::math::gamma_p(alpha_dbl, beta_dbl * y_dbl);
                                                         const double g = stan::math::grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, stan::math::tgamma(alpha_dbl), stan::math::digamma(alpha_dbl));
                                                         adjs[k] = seed * ((-(g / Pn)) * P);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_shape, typename T_inv_scale>
stan::return_type_t<T_y, T_shape, T_inv_scale> gamma_cdf_by_chunks(const T_y& y,
                                                                   const T_shape& alpha,
                                                                   const T_inv_scale& beta) {

      using std::exp;
      using std::pow;
      static constexpr const char* function = "gamma_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Shape parameter", alpha,
                                         "Inverse scale parameter", beta);
      const long R = static_cast<long>(stan::math::max_size(y, alpha, beta));
      //// (cut EX22: Task 20b streaming when alpha is a pure-numbers held DAG, beta a number in bounds and y numbers that
      ////  persist (guard 1): a beta with an adjoint needs P before its sum, so it takes the path below, as do any other
      ////  operands, or a stream the helper does not take)
      if constexpr (std::is_same<std::decay_t<T_shape>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_inv_scale>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex22_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double beta_dbl = static_cast<double>(beta);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex22_y_is_a_number) {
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
                        if constexpr (ex22_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex22_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double P = 1.0;
                  bool has_bad_alpha = false;
                  double first_bad_alpha = 0.0;
                  bool a_y_below_0 = false;
                  bool a_y_of_0 = false;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   if (!(vals[k] > 0.0 && std::isfinite(vals[k])) && !has_bad_alpha) {
                                                                         has_bad_alpha = true;
                                                                         first_bad_alpha = vals[k];
                                                                   }
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (!(y_dbl >= 0.0)) a_y_below_0 = true;
                                                                   if (y_dbl == 0) a_y_of_0 = true;
                                                             }
                                                             if (has_bad_alpha || a_y_below_0 || a_y_of_0) return;
                                                             //// (stock's loop, row after row in its order: rows with y of INFTY skipped, P *= Pn)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (y_dbl == stan::math::INFTY) continue;
                                                                   P *= stan::math::gamma_p(vals[k], beta_dbl * y_dbl);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: alpha, then beta (in bounds here), then y)
                        if (has_bad_alpha) stan::math::check_positive_finite(function, "Shape parameter", first_bad_alpha);
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        //// (stock: any y of 0 returns ops_partials.build(0.0), every partial 0)
                        if (a_y_of_0) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_gamma_cdf(P, held_place, R, stream_chunk, y_ptr, y_sc, beta_dbl));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_shape>()
          + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, alpha, beta)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(alpha, R), operand_of(beta, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& alpha_o = o[1];
      operand_run_by_chunks& beta_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_shape>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_inv_scale>::value;
      //// (a scalar alpha: Stan's gamma_vec[0] = tgamma(alpha), digamma_vec[0] = digamma(alpha) once; a column: each
      ////  row's own, the same numbers Stan's vectors hold)
      const double gamma_of_a_scalar = (alpha_has_vars && !alpha_o.is_a_column) ? stan::math::tgamma(alpha_o.number)
                                                                                : 0.0;
      const double digamma_of_a_scalar = (alpha_has_vars && !alpha_o.is_a_column) ? stan::math::digamma(alpha_o.number)
                                                                                  : 0.0;
      //// (pass 1, chunk by chunk: Stan's checks, alpha and beta positive finite, y nonnegative; P = prod(Pn), Pn =
      ////  gamma_p(alpha, beta y); each row's partial before the product)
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
                  every_row_checks = every_row_checks && std::isfinite(alpha_dbl) && alpha_dbl > 0
                      && std::isfinite(beta_dbl) && beta_dbl > 0 && y_dbl >= 0;
                  if (y_dbl == 0) a_y_is_zero = true;
                  if (y_dbl == 0 || y_dbl == stan::math::INFTY) {
                        //// (a y of infinity: Stan's continue, the row's partials stay zero; a y of 0: Stan returns
                        ////  before this loop, nothing of this row is read)
                        if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
                        if constexpr (alpha_has_vars) alpha_o.take_the_partial(i, 0.0);
                        if constexpr (beta_has_vars) beta_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  const double Pn = stan::math::gamma_p(alpha_dbl, beta_dbl * y_dbl);
                  P *= Pn;
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, beta_dbl * exp(-beta_dbl * y_dbl) * pow(beta_dbl * y_dbl, alpha_dbl - 1)
                                                    / stan::math::tgamma(alpha_dbl) / Pn);
                  }
                  if constexpr (alpha_has_vars) {
                        const double gamma_n = alpha_o.is_a_column ? stan::math::tgamma(alpha_dbl) : gamma_of_a_scalar;
                        const double digamma_n
                            = alpha_o.is_a_column ? stan::math::digamma(alpha_dbl) : digamma_of_a_scalar;
                        alpha_o.take_the_partial(
                            i, -(stan::math::grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_n, digamma_n) / Pn));
                  }
                  if constexpr (beta_has_vars) {
                        beta_o.take_the_partial(i, y_dbl * exp(-beta_dbl * y_dbl) * pow(beta_dbl * y_dbl, alpha_dbl - 1)
                                                       / stan::math::tgamma(alpha_dbl) / Pn);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive_finite(function, "Shape parameter", stan::math::value_of(alpha));
            stan::math::check_positive_finite(function, "Inverse scale parameter", stan::math::value_of(beta));
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
      }
      if (a_y_is_zero) {
            //// (Stan's explicit return: ops_partials.build(0.0), the value 0 and every partial zero)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: each row's partial times P; a scalar var's sum times P, as Stan's *= P)
      //// (now the factor of the partials, applied in the reverse: no second pass over the store)
      times_every_partial(o, P);
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long e = std::min(R, s + rows_of_a_chunk);
      //       for (int k = 0; k < 3; k++) {
      //             operand_run_by_chunks& o_k = o[k];
      //             if (!o_k.has_vars || !o_k.is_a_column) continue;
      //             for (long i = s; i < e; i++) o_k.partials[i] *= P;
      //       }
      // }
      // for (int k = 0; k < 3; k++) {
      //       if (o[k].has_vars && !o[k].is_a_column) o[k].partial_of_the_scalar *= P;
      // }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
