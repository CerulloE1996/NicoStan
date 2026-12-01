#pragma once
//// chi_square_cdf, chunk by chunk (the cdf design: two passes over the chunks, as dirichlet_lpdf; his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/chi_square_cdf.hpp (its stock body), in
//// its order. Pass 1, chunk by chunk: Stan's checks, its return for a y at 0, the product cdf and each row's partial
//// before cdf (Stan's partials[n] += / -= ...) into the store of the evaluation made once, with Stan's gamma_vec and
//// digamma_vec of a row worked out in that row (one number for a nu of size 1) instead of Stan's containers; pass 2,
//// chunk by chunk: each row's partial times cdf, Stan's last loops. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/chi_square_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX24: Task 20b streaming node of chi_square_cdf over a pure-numbers held nu, the WB1 form (weibull_lccdf.hpp):
////  6 scalar and pointer fields on Stan's arena, nothing of R. Nu's partial, stock's partials<1>[n] -= 0.5 *
////  grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_vec[n], digamma_vec[n]) / Pn, then *= cdf, alpha_dbl = nu * 0.5,
////  beta_dbl = 0.5, rows with y of INFTY skipped (prim/prob/chi_square_cdf.hpp), the product cdf kept from the forward,
////  worked out again in the reverse row by row)
class node_of_streamed_chi_square_cdf final : public stan::math::vari {

public:
      const long nu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double cdf_;

      node_of_streamed_chi_square_cdf(const double value,
                                      const long nu_place,
                                      const long R,
                                      const long rows_of_a_chunk,
                                      const double* const y_ptr,
                                      const double y_scalar)
          : stan::math::vari(value),
            nu_place_(nu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double cdf = cdf_;
            stream_pure_numbers_held_reverse(nu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   for (long k = 0; k < m; k++) {
                                                         const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                         if (y_dbl == stan::math::INFTY) {
                                                               adjs[k] = 0.0;
                                                               continue;
                                                         }
                                                         const double alpha_dbl = vals[k] * 0.5;
                                                         const double beta_dbl = 0.5;
                                                         const double Pn = stan::math::gamma_p(alpha_dbl, beta_dbl * y_dbl);
                                                         const double g = stan::math::grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, stan::math::tgamma(alpha_dbl), stan::math::digamma(alpha_dbl));
                                                         adjs[k] = seed * ((-(0.5 * g / Pn)) * cdf);
                                                   }
                                             });

      }

};

template <typename T_y, typename T_dof>
stan::return_type_t<T_y, T_dof> chi_square_cdf_by_chunks(const T_y& y,
                                                         const T_dof& nu) {

      using stan::math::digamma;
      using stan::math::gamma_p;
      using stan::math::grad_reg_inc_gamma;
      using stan::math::tgamma;
      using std::exp;
      using std::pow;
      static constexpr const char* function = "chi_square_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Degrees of freedom parameter", nu);
      const long R = static_cast<long>(stan::math::max_size(y, nu));
      //// (cut EX24: Task 20b streaming when nu is a pure-numbers held DAG and y numbers that persist (guard 1); any other
      ////  operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_dof>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex24_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex24_y_is_a_number) {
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
                        if constexpr (ex24_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex24_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf = 1.0;
                  bool a_y_of_nan = false;
                  bool a_y_below_0 = false;
                  bool a_y_of_0 = false;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_dbl)) a_y_of_nan = true;
                                                                   if (y_dbl < 0.0) a_y_below_0 = true;
                                                                   if (y_dbl == 0) a_y_of_0 = true;
                                                                   if (!(vals[k] > 0.0 && std::isfinite(vals[k])) && !has_bad_nu) {
                                                                         has_bad_nu = true;
                                                                         first_bad_nu = vals[k];
                                                                   }
                                                             }
                                                             if (a_y_of_nan || a_y_below_0 || has_bad_nu || a_y_of_0) return;
                                                             //// (stock's loop, row after row in its order: rows with y of INFTY skipped, cdf *= Pn)
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (y_dbl == stan::math::INFTY) continue;
                                                                   cdf *= stan::math::gamma_p(vals[k] * 0.5, 0.5 * y_dbl);
                                                             }
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y not NaN, y nonnegative, then nu)
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_nu) stan::math::check_positive_finite(function, "Degrees of freedom parameter", first_bad_nu);
                        //// (stock: any y of 0 returns ops_partials.build(0.0), every partial 0)
                        if (a_y_of_0) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_chi_square_cdf(cdf, held_place, R, stream_chunk, y_ptr, y_sc));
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
      //// (scalar or column chosen at compile time, as stock's VectorBuilder size is: no test for each row)
      // const bool nu_is_a_number = !nu_o.is_a_column;
      constexpr bool nu_is_a_number = stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      const bool nu_number_checks = std::isfinite(nu_o.number) && nu_o.number > 0;
      const double gamma_once = (nu_has_vars && nu_is_a_number && nu_number_checks) ? tgamma(nu_o.number * 0.5) : 0.0;
      const double digamma_once
          = (nu_has_vars && nu_is_a_number && nu_number_checks) ? digamma(nu_o.number * 0.5) : 0.0;
      //// (pass 1, chunk by chunk)
      double cdf = 1.0;
      bool every_row_checks = true;
      bool a_y_is_zero = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(nu_o, nu, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_dbl = y_o.value(n);
                  const double nu_dbl = nu_o.value(n);
                  //// (Stan's checks: y not NaN; y nonnegative; nu positive finite. Stan's first loop: a y at 0 returns
                  ////  0)
                  every_row_checks = every_row_checks && !std::isnan(y_dbl) && y_dbl >= 0 && std::isfinite(nu_dbl)
                      && nu_dbl > 0;
                  a_y_is_zero = a_y_is_zero || y_dbl == 0;
                  double partial_y = 0.0;
                  double partial_nu = 0.0;
                  //// (a y at +infinity: Stan's continue, its partials 0)
                  if (every_row_checks && !a_y_is_zero && !(y_dbl == stan::math::INFTY)) {
                        const double alpha_dbl = nu_dbl * 0.5;
                        const double beta_dbl = 0.5;
                        const double Pn = gamma_p(alpha_dbl, beta_dbl * y_dbl);
                        cdf *= Pn;
                        if constexpr (y_has_vars) {
                              partial_y = beta_dbl * exp(-beta_dbl * y_dbl) * pow(beta_dbl * y_dbl, alpha_dbl - 1)
                                  / tgamma(alpha_dbl) / Pn;
                        }
                        if constexpr (nu_has_vars) {
                              const double gamma_n = nu_is_a_number ? gamma_once : tgamma(alpha_dbl);
                              const double digamma_n = nu_is_a_number ? digamma_once : digamma(alpha_dbl);
                              partial_nu = -(0.5 * grad_reg_inc_gamma(alpha_dbl, beta_dbl * y_dbl, gamma_n, digamma_n)
                                             / Pn);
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
            //// (Stan's explicit return for a y at 0: 0, its gradient 0)
            return stan::math::var(0.0);
      }
      //// (pass 2, chunk by chunk: Stan's partials[n] *= cdf, for each operand of vars)
      for (int k = 0; k < 2; k++) {
            operand_run_by_chunks& ok = o[k];
            if (!ok.has_vars) continue;
            //// (a column's partials times cdf in the reverse, through its factor: no second pass over the store)
            ok.multiply_every_partial_by(cdf);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
