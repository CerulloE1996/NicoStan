#pragma once
//// student_t_lcdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/student_t_lcdf.hpp, its own lines and order for each row (t, q, r, J, the
//// incomplete beta of its two branches, log(Pn) and the row's partials through grad_reg_inc_beta), Stan's explicit
//// results for extreme values kept (a y of minus infinity: minus infinity, no gradient; a y of plus infinity: the row
//// left out), written into the store of the evaluation made once instead of Stan's partials and its digamma vectors
//// (digamma(nu / 2), digamma(nu / 2 + 1 / 2) of each row, once for a scalar nu). The forward runs chunk by chunk, the
//// chunk the calculator's (chunk_size_of); the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/fun/beta.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/grad_reg_inc_beta.hpp>
#include <stan/math/prim/fun/inc_beta.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

//// (cut EX69: the streaming node of student_t_lcdf over two pure-numbers held columns, nu and sigma, through TH2, mu a
////  number, the EX43 form (beta_lcdf.hpp): 7 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  partials<1>[n] and partials<3>[n] of its two branches (prim/prob/student_t_lcdf.hpp), term for term, worked out
////  again in the reverse row by row; a row with y == INFTY is skipped by stock (continue), its partials 0)
class node_of_streamed_student_t_lcdf final : public stan::math::vari {

public:
      const long nu_place_;
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double mu_;

      node_of_streamed_student_t_lcdf(const double value,
                                      const long nu_place,
                                      const long sigma_place,
                                      const long R,
                                      const long rows_of_a_chunk,
                                      const double* const y_ptr,
                                      const double y_scalar,
                                      const double mu)
          : stan::math::vari(value),
            nu_place_(nu_place),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            mu_(mu) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double mu_dbl = mu_;
            const double digammaHalf = stan::math::digamma(0.5);
            stream_pure_numbers_two_held_reverse(nu_place_,
                                                 sigma_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const nu_vals, double* const nu_adjs,
                                                     const double* const sigma_vals, double* const sigma_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             if (y_dbl == stan::math::INFTY) {
                                                                   nu_adjs[k] = 0.0;
                                                                   sigma_adjs[k] = 0.0;
                                                                   continue;
                                                             }
                                                             const double nu_dbl = nu_vals[k];
                                                             const double sigma_inv = 1.0 / sigma_vals[k];
                                                             const double t = (y_dbl - mu_dbl) * sigma_inv;
                                                             const double q = nu_dbl / (t * t);
                                                             const double r = 1.0 / (1.0 + q);
                                                             const double J = 2 * r * r * q / t;
                                                             const double betaNuHalf = stan::math::beta(0.5, 0.5 * nu_dbl);
                                                             const double digammaNu = stan::math::digamma(0.5 * nu_dbl);
                                                             const double digammaNuPlusHalf = stan::math::digamma(0.5 + 0.5 * nu_dbl);
                                                             double zJacobian = t > 0 ? -0.5 : 0.5;
                                                             double g1 = 0;
                                                             double g2 = 0;
                                                             if (q < 2) {
                                                                   const double z = stan::math::inc_beta(0.5 * nu_dbl, 0.5, 1.0 - r);
                                                                   const double Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;
                                                                   const double d_ibeta = std::pow(r, -0.5) * std::pow(1.0 - r, 0.5 * nu_dbl - 1) / betaNuHalf;
                                                                   stan::math::grad_reg_inc_beta(g1, g2, 0.5 * nu_dbl, 0.5, 1.0 - r, digammaNu, digammaHalf, digammaNuPlusHalf, betaNuHalf);
                                                                   nu_adjs[k] = seed * (zJacobian * (d_ibeta * (r / t) * (r / t) + 0.5 * g1) / Pn);
                                                                   sigma_adjs[k] = seed * (zJacobian * d_ibeta * J * sigma_inv * t / Pn);
                                                             } else {
                                                                   const double z = 1.0 - stan::math::inc_beta(0.5, 0.5 * nu_dbl, r);
                                                                   zJacobian *= -1;
                                                                   const double Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;
                                                                   const double d_ibeta = std::pow(1.0 - r, 0.5 * nu_dbl - 1) * std::pow(r, -0.5) / betaNuHalf;
                                                                   stan::math::grad_reg_inc_beta(g1, g2, 0.5, 0.5 * nu_dbl, r, digammaHalf, digammaNu, digammaNuPlusHalf, betaNuHalf);
                                                                   nu_adjs[k] = seed * (zJacobian * (-d_ibeta * (r / t) * (r / t) + 0.5 * g2) / Pn);
                                                                   sigma_adjs[k] = seed * (-zJacobian * d_ibeta * J * sigma_inv * t / Pn);
                                                             }
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_dof, typename T_loc, typename T_scale>
stan::return_type_t<T_y, T_dof, T_loc, T_scale> student_t_lcdf_by_chunks(const T_y& y,
                                                                          const T_dof& nu,
                                                                          const T_loc& mu,
                                                                          const T_scale& sigma) {

      //// (cut EX69: TH2 streaming when nu and sigma are both pure-numbers held DAGs (two places), mu a number and y
      ////  numbers that persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_dof>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_loc>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            static constexpr const char* ex69_function = "student_t_lcdf";
            const long ex69_R = static_cast<long>(stan::math::max_size(y, nu, mu, sigma));
            constexpr bool ex69_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex69_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == ex69_R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long nu_place = -1;
            long sigma_place = -1;
            const double mu_dbl = static_cast<double>(mu);
            if (ex69_R > 0 && y_persists && can_stream_pure_numbers_held_operand(nu, ex69_R, nu_place)
                && can_stream_pure_numbers_held_operand(sigma, ex69_R, sigma_place) && nu_place != sigma_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(ex69_R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex69_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex69_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double P = 0.0;
                  bool a_y_is_nan = false;
                  bool has_bad_nu = false;
                  double first_bad_nu = 0.0;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  bool a_y_is_minus_inf = false;
                  if (stream_pure_numbers_two_held_forward(nu_place,
                                                           sigma_place,
                                                           ex69_R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const nu_vals, const double* const sigma_vals) {
                                                                 //// (guard 3: Stan's checks and stock's early return on the chunk; a chunk that meets one is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (std::isnan(y_dbl)) a_y_is_nan = true;
                                                                       if (!(nu_vals[k] > 0.0 && std::isfinite(nu_vals[k])) && !has_bad_nu) {
                                                                             has_bad_nu = true;
                                                                             first_bad_nu = nu_vals[k];
                                                                       }
                                                                       if (!(sigma_vals[k] > 0.0 && std::isfinite(sigma_vals[k])) && !has_bad_sigma) {
                                                                             has_bad_sigma = true;
                                                                             first_bad_sigma = sigma_vals[k];
                                                                       }
                                                                       if (y_dbl == stan::math::NEGATIVE_INFTY) a_y_is_minus_inf = true;
                                                                 }
                                                                 if (a_y_is_nan || has_bad_nu || has_bad_sigma || !std::isfinite(mu_dbl) || a_y_is_minus_inf) return;
                                                                 //// (stock's loop, row after row in its order: a y of INFTY skipped, else P += log(Pn) of its branch)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (y_dbl == stan::math::INFTY) continue;
                                                                       const double nu_dbl = nu_vals[k];
                                                                       const double t = (y_dbl - mu_dbl) * (1.0 / sigma_vals[k]);
                                                                       const double q = nu_dbl / (t * t);
                                                                       const double r = 1.0 / (1.0 + q);
                                                                       const double z = q < 2 ? stan::math::inc_beta(0.5 * nu_dbl, 0.5, 1.0 - r) : 1.0 - stan::math::inc_beta(0.5, 0.5 * nu_dbl, r);
                                                                       P += std::log(t > 0 ? 1.0 - 0.5 * z : 0.5 * z);
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: y not NaN, nu positive finite, mu finite, sigma positive finite)
                        if (a_y_is_nan) stan::math::check_not_nan(ex69_function, "Random variable", stan::math::value_of(y));
                        if (has_bad_nu) stan::math::check_positive_finite(ex69_function, "Degrees of freedom parameter", first_bad_nu);
                        stan::math::check_finite(ex69_function, "Location parameter", mu_dbl);
                        if (has_bad_sigma) stan::math::check_positive_finite(ex69_function, "Scale parameter", first_bad_sigma);
                        //// (stock's early return, every partial 0: any y of NEGATIVE_INFTY -> negative infinity)
                        if (a_y_is_minus_inf) return stan::math::var(stan::math::negative_infinity());
                        return stan::math::var(new node_of_streamed_student_t_lcdf(P, nu_place, sigma_place, ex69_R, stream_chunk, y_ptr, y_sc, mu_dbl));
                  }
            }
      }

      using T_partials_return = double;
      using stan::math::beta;
      using stan::math::digamma;
      using stan::math::grad_reg_inc_beta;
      using stan::math::inc_beta;
      using std::log;
      using std::pow;
      static constexpr const char* function = "student_t_lcdf";
      const long R = static_cast<long>(stan::math::max_size(y, nu, mu, sigma));
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_dof>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_scale>());
      //// (operands 0, 1, 2, 3: y, nu, mu, sigma)
      operand_run_by_chunks o[4] = {operand_of(y, R), operand_of(nu, R), operand_of(mu, R), operand_of(sigma, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& mu_o = o[2];
      operand_run_by_chunks& sigma_o = o[3];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's digammas: digamma(1 / 2) once; digamma(nu / 2) and digamma(1 / 2 + nu / 2) once for a scalar nu)
      T_partials_return digammaHalf = 0;
      T_partials_return digammaNu_of_a_scalar_nu = 0;
      T_partials_return digammaNuPlusHalf_of_a_scalar_nu = 0;
      //// (scalar or column chosen at compile time, as stock's VectorBuilder size is: no test for each row)
      constexpr bool nu_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_dof>>::value;
      if constexpr (nu_has_vars) {
            digammaHalf = digamma(0.5);
            // if (!nu_o.is_a_column) {
            if constexpr (nu_is_a_scalar) {
                  digammaNu_of_a_scalar_nu = digamma(0.5 * nu_o.number);
                  digammaNuPlusHalf_of_a_scalar_nu = digamma(0.5 + 0.5 * nu_o.number);
            }
      }
      T_partials_return P(0.0);
      bool every_row_checks = true;
      bool a_y_is_minus_infinity = false;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(nu_o, nu, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            for (long n = s; n < s + m; n++) {
                  const T_partials_return y_dbl = y_o.value(n);
                  const T_partials_return nu_dbl = nu_o.value(n);
                  const T_partials_return mu_dbl = mu_o.value(n);
                  const T_partials_return sigma_dbl = sigma_o.value(n);
                  //// (Stan's checks: y not nan, nu positive finite, mu finite, sigma positive finite; a row that fails
                  ////  one is not run, and Stan's own checks throw after the chunks)
                  if (std::isnan(y_dbl) || !(nu_dbl > 0) || !std::isfinite(nu_dbl) || !std::isfinite(mu_dbl)
                      || !(sigma_dbl > 0) || !std::isfinite(sigma_dbl)) {
                        every_row_checks = false;
                        continue;
                  }
                  //// (Stan's explicit results for extreme values)
                  if (y_dbl == stan::math::NEGATIVE_INFTY) {
                        a_y_is_minus_infinity = true;
                        continue;
                  }
                  if (y_dbl == stan::math::INFTY) {
                        //// (a row Stan leaves out: its partial is Stan's zero in each column of vars)
                        for (int k = 0; k < 4; k++) {
                              if (o[k].has_vars && o[k].is_a_column) o[k].partials[n] = 0.0;
                        }
                        continue;
                  }

                  const T_partials_return sigma_inv = 1.0 / sigma_dbl;
                  const T_partials_return t = (y_dbl - mu_dbl) * sigma_inv;
                  const T_partials_return q = nu_dbl / (t * t);
                  const T_partials_return r = 1.0 / (1.0 + q);
                  const T_partials_return J = 2 * r * r * q / t;
                  const T_partials_return betaNuHalf = beta(0.5, 0.5 * nu_dbl);
                  T_partials_return zJacobian = t > 0 ? -0.5 : 0.5;

                  if (q < 2) {
                        T_partials_return z = inc_beta(0.5 * nu_dbl, (T_partials_return)0.5, 1.0 - r);
                        const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;
                        const T_partials_return d_ibeta = pow(r, -0.5) * pow(1.0 - r, 0.5 * nu_dbl - 1) / betaNuHalf;

                        P += log(Pn);

                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, -zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (nu_has_vars) {
                              T_partials_return g1 = 0;
                              T_partials_return g2 = 0;
                              // const T_partials_return digammaNu
                              //     = nu_o.is_a_column ? digamma(0.5 * nu_dbl) : digammaNu_of_a_scalar_nu;
                              // const T_partials_return digammaNuPlusHalf
                              //     = nu_o.is_a_column ? digamma(0.5 + 0.5 * nu_dbl) : digammaNuPlusHalf_of_a_scalar_nu;
                              const T_partials_return digammaNu
                                  = nu_is_a_scalar ? digammaNu_of_a_scalar_nu : digamma(0.5 * nu_dbl);
                              const T_partials_return digammaNuPlusHalf
                                  = nu_is_a_scalar ? digammaNuPlusHalf_of_a_scalar_nu : digamma(0.5 + 0.5 * nu_dbl);
                              grad_reg_inc_beta(g1, g2, 0.5 * nu_dbl, (T_partials_return)0.5, 1.0 - r, digammaNu,
                                                digammaHalf, digammaNuPlusHalf, betaNuHalf);
                              nu_o.take_the_partial(n, zJacobian * (d_ibeta * (r / t) * (r / t) + 0.5 * g1) / Pn);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(n, zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(n, zJacobian * d_ibeta * J * sigma_inv * t / Pn);
                        }
                  } else {
                        T_partials_return z = 1.0 - inc_beta((T_partials_return)0.5, 0.5 * nu_dbl, r);
                        zJacobian *= -1;

                        const T_partials_return Pn = t > 0 ? 1.0 - 0.5 * z : 0.5 * z;

                        T_partials_return d_ibeta = pow(1.0 - r, 0.5 * nu_dbl - 1) * pow(r, -0.5) / betaNuHalf;

                        P += log(Pn);

                        if constexpr (y_has_vars) {
                              y_o.take_the_partial(n, zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (nu_has_vars) {
                              T_partials_return g1 = 0;
                              T_partials_return g2 = 0;
                              // const T_partials_return digammaNu
                              //     = nu_o.is_a_column ? digamma(0.5 * nu_dbl) : digammaNu_of_a_scalar_nu;
                              // const T_partials_return digammaNuPlusHalf
                              //     = nu_o.is_a_column ? digamma(0.5 + 0.5 * nu_dbl) : digammaNuPlusHalf_of_a_scalar_nu;
                              const T_partials_return digammaNu
                                  = nu_is_a_scalar ? digammaNu_of_a_scalar_nu : digamma(0.5 * nu_dbl);
                              const T_partials_return digammaNuPlusHalf
                                  = nu_is_a_scalar ? digammaNuPlusHalf_of_a_scalar_nu : digamma(0.5 + 0.5 * nu_dbl);
                              grad_reg_inc_beta(g1, g2, (T_partials_return)0.5, 0.5 * nu_dbl, r, digammaHalf, digammaNu,
                                                digammaNuPlusHalf, betaNuHalf);
                              nu_o.take_the_partial(n, zJacobian * (-d_ibeta * (r / t) * (r / t) + 0.5 * g2) / Pn);
                        }
                        if constexpr (mu_has_vars) {
                              mu_o.take_the_partial(n, -zJacobian * d_ibeta * J * sigma_inv / Pn);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(n, -zJacobian * d_ibeta * J * sigma_inv * t / Pn);
                        }
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive_finite(function, "Degrees of freedom parameter", stan::math::value_of(nu));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
      }
      if (a_y_is_minus_infinity) {
            //// (Stan's explicit result: minus infinity, its gradient zero)
            return stan::math::var(stan::math::negative_infinity());
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(P, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
