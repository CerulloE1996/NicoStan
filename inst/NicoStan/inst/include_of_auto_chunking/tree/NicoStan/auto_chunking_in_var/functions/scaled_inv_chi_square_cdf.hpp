#pragma once
//// scaled_inv_chi_square_cdf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/scaled_inv_chi_square_cdf.hpp, line
//// for line and in its order (half_nu, half_s2_overx, half_nu_s2_overx, Pn = gamma_q(half_nu, half_nu_s2_overx),
//// gamma_p_deriv; P the product of the rows' Pn; every partial divided by Pn and multiplied by P after the rows, as
//// Stan does), written into the store of the evaluation made once instead of the containers Stan makes. The product is
//// made up across the chunks and every partial is multiplied by it once after the last chunk. The one node's reverse
//// adds the adjoint times the partials chunk by chunk. A scalar nu's tgamma and digamma are taken once, as Stan takes
//// them once for each element of nu. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX66: the streaming node of scaled_inv_chi_square_cdf over two pure-numbers held columns, nu and s, through
////  TH2, EX64's form as a product (EX45, beta_cdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R.
////  Stock's partials<1>[n] and partials<2>[n] as in scaled_inv_chi_square_lcdf, then each *= P after the rows
////  (prim/prob/scaled_inv_chi_square_cdf.hpp); a row with y == INFTY is skipped by stock (continue), its partials 0;
////  P kept from the forward, the rest worked out again in the reverse row by row)
class node_of_streamed_scaled_inv_chi_square_cdf final : public stan::math::vari {

public:
      const long nu_place_;
      const long s_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double P_;

      node_of_streamed_scaled_inv_chi_square_cdf(const double value,
                                                 const long nu_place,
                                                 const long s_place,
                                                 const long R,
                                                 const long rows_of_a_chunk,
                                                 const double* const y_ptr,
                                                 const double y_scalar)
          : stan::math::vari(value),
            nu_place_(nu_place),
            s_place_(s_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            P_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double P = P_;
            stream_pure_numbers_two_held_reverse(nu_place_,
                                                 s_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const nu_vals, double* const nu_adjs,
                                                     const double* const s_vals, double* const s_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             if (y_dbl == stan::math::INFTY) {
                                                                   nu_adjs[k] = 0.0;
                                                                   s_adjs[k] = 0.0;
                                                                   continue;
                                                             }
                                                             const double y_inv_dbl = 1.0 / y_dbl;
                                                             const double half_nu_dbl = 0.5 * nu_vals[k];
                                                             const double s_dbl = s_vals[k];
                                                             const double half_s2_overx_dbl = 0.5 * s_dbl * s_dbl * y_inv_dbl;
                                                             const double half_nu_s2_overx_dbl = 2.0 * half_nu_dbl * half_s2_overx_dbl;
                                                             const double Pn = stan::math::gamma_q(half_nu_dbl, half_nu_s2_overx_dbl);
                                                             const double tgamma_half_nu = stan::math::tgamma(half_nu_dbl);
                                                             const double gamma_p_deriv = std::exp(-half_nu_s2_overx_dbl) * std::pow(half_nu_s2_overx_dbl, half_nu_dbl - 1) / tgamma_half_nu;
                                                             const double grad_nu = stan::math::grad_reg_inc_gamma(half_nu_dbl, half_nu_s2_overx_dbl, tgamma_half_nu, stan::math::digamma(half_nu_dbl));
                                                             nu_adjs[k] = seed * (((0.5 * grad_nu - half_s2_overx_dbl * gamma_p_deriv) / Pn) * P);
                                                             s_adjs[k] = seed * ((-2.0 * half_nu_dbl * s_dbl * y_inv_dbl * gamma_p_deriv / Pn) * P);
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> scaled_inv_chi_square_cdf_by_chunks(const T_y& y,
                                                                              const T_dof& nu,
                                                                              const T_scale& s) {

      static constexpr const char* function = "scaled_inv_chi_square_cdf";
      NICO_AGENT_2_ENTERED(function);
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu,
                                         "Scale parameter", s);
      const long R = static_cast<long>(stan::math::max_size(y, nu, s));
      //// (cut EX66: TH2 streaming when nu and s are both pure-numbers held DAGs (two places) and y numbers that persist
      ////  (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_dof>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex66_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex66_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long nu_place = -1;
            long s_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(nu, R, nu_place)
                && can_stream_pure_numbers_held_operand(s, R, s_place) && nu_place != s_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex66_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex66_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double P = 1.0;
                  bool a_y_negative = false;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  bool has_bad_s = false;
                  double first_bad_s = 0.0;
                  bool a_y_is_zero = false;
                  if (stream_pure_numbers_two_held_forward(nu_place,
                                                           s_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const nu_vals, const double* const s_vals) {
                                                                 //// (guard 3: Stan's checks and stock's early return on the chunk; a chunk that meets one is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl >= 0.0)) a_y_negative = true;
                                                                       if (!(nu_vals[k] > 0.0 && std::isfinite(nu_vals[k])) && !has_bad_nu) {
                                                                             has_bad_nu = true;
                                                                             first_bad_nu = nu_vals[k];
                                                                       }
                                                                       if (!(s_vals[k] > 0.0 && std::isfinite(s_vals[k])) && !has_bad_s) {
                                                                             has_bad_s = true;
                                                                             first_bad_s = s_vals[k];
                                                                       }
                                                                       if (y_dbl == 0) a_y_is_zero = true;
                                                                 }
                                                                 if (a_y_negative || has_bad_nu || has_bad_s || a_y_is_zero) return;
                                                                 //// (stock's loop, row after row in its order: a y of INFTY skipped, else P *= Pn)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (y_dbl == stan::math::INFTY) continue;
                                                                       const double half_nu_dbl = 0.5 * nu_vals[k];
                                                                       const double half_s2_overx_dbl = 0.5 * s_vals[k] * s_vals[k] * (1.0 / y_dbl);
                                                                       P *= stan::math::gamma_q(half_nu_dbl, 2.0 * half_nu_dbl * half_s2_overx_dbl);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y non-negative, nu, then s positive finite)
                        if (a_y_negative) stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
                        if (has_bad_nu) stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                        if (has_bad_s) stan::math::check_positive_finite(function, "Scale parameter", first_bad_s);
                        //// (stock's early return, every partial 0: any y of 0 -> 0)
                        if (a_y_is_zero) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_scaled_inv_chi_square_cdf(P, nu_place, s_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_scale>());
      //// (operands 0, 1, 2: y, nu, s)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(nu, R), operand_of(s, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& s_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool s_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (a scalar nu's tgamma and digamma of half nu, taken once)
      const double gamma_of_a_scalar
          = (nu_o.is_a_column || !nu_has_vars || !(std::isfinite(nu_o.number) && nu_o.number > 0)) ? 0.0 : stan::math::tgamma(0.5 * nu_o.number);
      const double digamma_of_a_scalar
          = (nu_o.is_a_column || !nu_has_vars || !(std::isfinite(nu_o.number) && nu_o.number > 0)) ? 0.0 : stan::math::digamma(0.5 * nu_o.number);
      //// (Stan's body is a loop over the rows, so the loop of one element at a time is kept; its terms of scalar operands
      ////  only are worked out once, here, before the chunks: a scalar nu's tgamma(half_nu) of gamma_p_deriv (Stan takes
      ////  it again for every row; the same number) and a scalar s's 0.5 s s of half_s2_overx, in Stan's order)
      constexpr bool nu_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      constexpr bool s_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_scale>>::value;
      const bool nu_of_a_scalar_checks = std::isfinite(nu_o.number) && nu_o.number > 0;
      const double tgamma_of_half_nu_of_a_scalar
          = (nu_is_a_scalar && nu_of_a_scalar_checks) ? stan::math::tgamma(0.5 * nu_o.number) : 0.0;
      const double half_s2_of_a_scalar = 0.5 * s_o.number * s_o.number;
      double P = 1.0;
      bool every_row_checks = true;
      //// (Stan's early return: a y equal to 0 gives 0, no gradient)
      bool a_y_equal_to_0 = false;
      for (long c = 0; c < R; c += rows_of_a_chunk) {
            const long n = std::min(R - c, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, c, n);
            fill_the_rows_of(nu_o, nu, c, n);
            fill_the_rows_of(s_o, s, c, n);
            for (long i = c; i < c + n; i++) {
                  const double y_dbl = y_o.value(i);
                  const double nu_dbl = nu_o.value(i);
                  const double s_dbl = s_o.value(i);
                  //// (Stan's checks: y nonnegative; nu, s positive finite)
                  //// (a row out of bounds is not computed: Stan's checks throw Stan's message after the rows)
                  const bool row_checks = y_dbl >= 0 && std::isfinite(nu_dbl) && nu_dbl > 0 && std::isfinite(s_dbl)
                      && s_dbl > 0;
                  every_row_checks = every_row_checks && row_checks;
                  if (!row_checks) continue;
                  if (y_dbl == 0) {
                        a_y_equal_to_0 = true;
                        continue;
                  }
                  if (y_dbl == stan::math::INFTY) {
                        //// (cut SK1, SC1's form: stock skips the row and its partials stay 0; the store of the partials
                        ////  is not zeroed, so the row's 0 is written here, or the reverse would read what an earlier
                        ////  carve left)
                        if constexpr (y_has_vars) y_o.take_the_partial(i, 0.0);
                        if constexpr (nu_has_vars) nu_o.take_the_partial(i, 0.0);
                        if constexpr (s_has_vars) s_o.take_the_partial(i, 0.0);
                        continue;
                  }
                  //// (Stan's own values, row n)
                  const double y_inv_dbl = 1.0 / y_dbl;
                  const double half_nu_dbl = 0.5 * nu_dbl;
                  // const double half_s2_overx_dbl = 0.5 * s_dbl * s_dbl * y_inv_dbl;
                  const double half_s2_overx_dbl
                      = (s_is_a_scalar ? half_s2_of_a_scalar : 0.5 * s_dbl * s_dbl) * y_inv_dbl;
                  const double half_nu_s2_overx_dbl = 2.0 * half_nu_dbl * half_s2_overx_dbl;
                  const double Pn = stan::math::gamma_q(half_nu_dbl, half_nu_s2_overx_dbl);
                  // const double gamma_p_deriv = std::exp(-half_nu_s2_overx_dbl)
                  //                              * std::pow(half_nu_s2_overx_dbl, half_nu_dbl - 1)
                  //                              / stan::math::tgamma(half_nu_dbl);
                  const double gamma_p_deriv
                      = std::exp(-half_nu_s2_overx_dbl) * std::pow(half_nu_s2_overx_dbl, half_nu_dbl - 1)
                        / (nu_is_a_scalar ? tgamma_of_half_nu_of_a_scalar : stan::math::tgamma(half_nu_dbl));
                  P *= Pn;
                  //// (Stan's partials, row n, before its multiplication by P)
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, half_nu_s2_overx_dbl * y_inv_dbl * gamma_p_deriv / Pn);
                  }
                  if constexpr (nu_has_vars) {
                        const double gamma_n
                            = nu_o.is_a_column ? stan::math::tgamma(half_nu_dbl) : gamma_of_a_scalar;
                        const double digamma_n
                            = nu_o.is_a_column ? stan::math::digamma(half_nu_dbl) : digamma_of_a_scalar;
                        nu_o.take_the_partial(i, (0.5
                                                      * stan::math::grad_reg_inc_gamma(half_nu_dbl,
                                                                                       half_nu_s2_overx_dbl,
                                                                                       gamma_n, digamma_n)
                                                  - half_s2_overx_dbl * gamma_p_deriv)
                                                     / Pn);
                  }
                  if constexpr (s_has_vars) {
                        s_o.take_the_partial(i, -2.0 * half_nu_dbl * s_dbl * y_inv_dbl * gamma_p_deriv / Pn);
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(s));
      }
      if (a_y_equal_to_0) {
            return stan::math::var(0.0);
      }
      //// (Stan's multiplication of every partial by P: a column's partials chunk by chunk in the store, a scalar's sum
      ////  once)
      for (int k = 0; k < 3; k++) {
            operand_run_by_chunks& ok = o[k];
            if (!ok.has_vars) continue;
            if (ok.is_a_column) {
                  //// (now the factor of its partials, applied in the reverse; no second pass over the store)
                  ok.factor_of_the_partials *= P;
                  // for (long c = 0; c < R; c += rows_of_a_chunk) {
                  //       const long e = std::min(R, c + rows_of_a_chunk);
                  //       for (long i = c; i < e; i++) ok.partials[i] *= P;
                  // }
            } else {
                  ok.partial_of_the_scalar *= P;
            }
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
