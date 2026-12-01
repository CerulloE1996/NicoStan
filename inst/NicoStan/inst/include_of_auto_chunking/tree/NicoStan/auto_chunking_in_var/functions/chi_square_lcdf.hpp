#pragma once
//// chi_square_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/chi_square_lcdf.hpp (its stock body), in its order, written into the store
//// of the evaluation made once, with Stan's gamma_vec and digamma_vec of a row worked out in that row (one number for a
//// nu of size 1) instead of Stan's containers. The forward runs the value and each row's partials chunk by chunk; the
//// one node's reverse adds the adjoint times the partials chunk by chunk. Stan's return at the first y at +infinity
//// (0, with the partials of the rows before it) is kept: the rows from it on take partial 0 and no maths. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/chi_square_lcdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/gamma_p.hpp>
#include <stan/math/prim/fun/grad_reg_inc_gamma.hpp>
#include <stan/math/prim/fun/tgamma.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX28: Task 20b streaming node of chi_square_lcdf over a pure-numbers held nu, the WB1 form (weibull_lccdf.hpp):
////  6 scalar and pointer fields on Stan's arena, nothing of R. Nu's partial, stock's partials<1>[n] -= 0.5 *
////  grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_vec[n], digamma_vec[n]) / Pn (prim/prob/chi_square_lcdf.hpp);
////  at the first row with y of INFTY stock returns build(0.0), the rows before it keeping their partial (stop_row_, R
////  when none); worked out again in the reverse row by row)
class node_of_streamed_chi_square_lcdf final : public stan::math::vari {

public:
      const long nu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const long stop_row_;

      node_of_streamed_chi_square_lcdf(const double value,
                                       const long nu_place,
                                       const long R,
                                       const long rows_of_a_chunk,
                                       const double* const y_ptr,
                                       const double y_scalar,
                                       const long stop_row)
          : stan::math::vari(value),
            nu_place_(nu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            stop_row_(stop_row) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            stream_pure_numbers_held_reverse(nu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         if (b + k >= stop_row_) {
                                                               adjs[k] = 0.0;
                                                               continue;
                                                         }
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         const double alpha_dbl = vals[k] * 0.5;
                                                         const double beta_dbl = 0.5;
                                                         const double Pn = stan::math::gamma_p(alpha_dbl, beta_dbl * y_dbl);
                                                         adjs[k] = seed * (-(0.5 * stan::math::grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, stan::math::tgamma(alpha_dbl), stan::math::digamma(alpha_dbl)) / Pn));
                                                   }
                                             });

      }

};

template <typename T_y, typename T_dof>
stan::return_type_t<T_y, T_dof> chi_square_lcdf_by_chunks(const T_y& y,
                                                          const T_dof& nu) {

      using stan::math::digamma;
      using stan::math::gamma_p;
      using stan::math::grad_reg_inc_gamma;
      using stan::math::tgamma;
      using std::exp;
      using std::log;
      using std::pow;
      static constexpr const char* function = "chi_square_lcdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu);
      const long R = static_cast<long>(stan::math::max_size(y, nu));
      //// (cut EX28: Task 20b streaming when nu is a pure-numbers held DAG and y numbers that persist (guard 1); any
      ////  other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_dof>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex28_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex28_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(nu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex28_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex28_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double P = 0.0;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  bool a_y_is_nan = false;
                  bool a_y_below_0 = false;
                  bool a_y_of_0 = false;
                  bool a_y_of_infinity = false;
                  long first_infinity = R;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   if (!(vals[k] > 0.0 && std::isfinite(vals[k])) && !has_bad_nu) {
                                                                         has_bad_nu = true;
                                                                         first_bad_nu = vals[k];
                                                                   }
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_dbl)) a_y_is_nan = true;
                                                                   if (y_dbl < 0.0) a_y_below_0 = true;
                                                                   if (y_dbl == 0) a_y_of_0 = true;
                                                                   if (y_dbl == stan::math::INFTY && !a_y_of_infinity) {
                                                                         a_y_of_infinity = true;
                                                                         first_infinity = b + k;
                                                                   }
                                                             }
                                                             if (has_bad_nu || a_y_is_nan || a_y_below_0 || a_y_of_0 || a_y_of_infinity) return;
                                                             //// (stock's loop, row after row in its order: cdf_log += log(Pn), Pn = gamma_p(nu / 2, y / 2))
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   P += std::log(stan::math::gamma_p(vals[k] * 0.5, 0.5 * y_dbl));
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y not NaN, y nonnegative, then nu positive finite)
                        if (a_y_is_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_nu) stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                        //// (stock: any y of 0 returns ops_partials.build(negative_infinity()), every partial 0)
                        if (a_y_of_0) return stan::math::var(stan::math::NEGATIVE_INFTY);
                        //// (stock: the first row with y of INFTY returns ops_partials.build(0.0), the rows before it keeping
                        ////  their partial)
                        if (a_y_of_infinity) {
                              return stan::math::var(new node_of_streamed_chi_square_lcdf(0.0, held_place, R, stream_chunk, y_ptr, y_sc, first_infinity));
                        }
                        return stan::math::var(new node_of_streamed_chi_square_lcdf(P, held_place, R, stream_chunk, y_ptr, y_sc, R));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1: y, nu)
      operand_run_by_chunks o[2] = {operand_of(y, R), operand_of(nu, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      //// (Stan's gamma_vec and digamma_vec of a nu of size 1: one number each, made once when nu passes Stan's check)
      const bool nu_is_a_number = !nu_o.is_a_column;
      const bool nu_number_checks = std::isfinite(nu_o.number) && nu_o.number > 0;
      const double gamma_once = (nu_has_vars && nu_is_a_number && nu_number_checks) ? tgamma(nu_o.number * 0.5) : 0.0;
      const double digamma_once
          = (nu_has_vars && nu_is_a_number && nu_number_checks) ? digamma(nu_o.number * 0.5) : 0.0;
      double cdf_log = 0.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      bool stopped_at_y_at_infinity = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(nu_o, nu, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_dbl = y_o.value(n);
                  const double nu_dbl = nu_o.value(n);
                  //// (Stan's checks: y not NaN; y nonnegative; nu positive finite. Stan's first loop: a y at 0 returns
                  ////  -infinity)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && y_dbl >= 0 && std::isfinite(nu_dbl)
                      && nu_dbl > 0;
                  a_y_is_zero = a_y_is_zero || y_dbl == 0;
                  double partial_y = 0.0;
                  double partial_nu = 0.0;
                  if (every_row_checks && !a_y_is_zero && !stopped_at_y_at_infinity) {
                        if (y_dbl == stan::math::INFTY) {
                              //// (Stan's return of 0 here, with the partials of the rows before)
                              stopped_at_y_at_infinity = true;
                        } else {
                              const double alpha_dbl = nu_dbl * 0.5;
                              const double beta_dbl = 0.5;
                              const double Pn = gamma_p(alpha_dbl, beta_dbl * y_dbl);
                              cdf_log += log(Pn);
                              if constexpr (y_has_vars) {
                                    partial_y = beta_dbl * exp(-beta_dbl * y_dbl)
                                        * pow(beta_dbl * y_dbl, alpha_dbl - 1) / tgamma(alpha_dbl) / Pn;
                              }
                              if constexpr (nu_has_vars) {
                                    const double gamma_n = nu_is_a_number ? gamma_once : tgamma(alpha_dbl);
                                    const double digamma_n = nu_is_a_number ? digamma_once : digamma(alpha_dbl);
                                    partial_nu = -(0.5
                                                   * grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_n,
                                                                        digamma_n)
                                                   / Pn);
                              }
                        }
                  }
                  if constexpr (y_has_vars) y_o.take_the_partial(n, partial_y);
                  if constexpr (nu_has_vars) nu_o.take_the_partial(n, partial_nu);
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
      }
      if (a_y_is_zero) {
            //// (Stan's explicit return for a y at 0: -infinity, its gradient 0)
            return stan::math::var(stan::math::negative_infinity());
      }
      const double value = stopped_at_y_at_infinity ? 0.0 : cdf_log;
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(value, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
