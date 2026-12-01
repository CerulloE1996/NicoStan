#pragma once
//// exp_mod_normal_cdf, chunk by chunk (the cdf design: two passes over the chunks, as dirichlet_lpdf; his BayesMVP
//// pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/exp_mod_normal_cdf.hpp (its
//// stock body), row for row and in its order, instead of the whole arrays Stan makes. Pass 1, chunk by chunk: Stan's
//// checks, its return for a y at -infinity, and the product cdf of each row's cdf_n; pass 2, chunk by chunk: each
//// row's partials, Stan's cdf * (...) / cdf_n (which need cdf first), into the store of the evaluation made once; an
//// operand of size 1 takes the sum of its rows, as Stan's broadcast. Nothing bigger than min(50, chunk_size) is made.
//// (now one pass: Stan's own Eigen body on each chunk, each partial written without its factor cdf, the product of
//// all the rows known only after them, and that factor put on in the reverse, as weibull_cdf.hpp does)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/exp_mod_normal_cdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX12: Task 20b streaming node of exp_mod_normal_cdf over a pure-numbers held mu, sigma and lambda numbers, the
////  WB1 form (weibull_lccdf.hpp): 8 scalar and pointer fields on Stan's arena, nothing of R. Mu's partial, stock's
////  partials<1> = -cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n (prim/prob/exp_mod_normal_cdf.hpp), the product cdf kept
////  from the forward, worked out again in the reverse chunk by chunk, its terms in the chain's scratch of the forward
////  (tag 2811281664L, the same size, so the same block))
class node_of_streamed_exp_mod_normal_cdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double sigma_value_;
      const double lambda_value_;
      const double cdf_;

      node_of_streamed_exp_mod_normal_cdf(const double value,
                                          const long mu_place,
                                          const long R,
                                          const long rows_of_a_chunk,
                                          const double* const y_ptr,
                                          const double y_scalar,
                                          const double sigma_value,
                                          const double lambda_value)
          : stan::math::vari(value),
            mu_place_(mu_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            sigma_value_(sigma_value),
            lambda_value_(lambda_value),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double cdf = cdf_;
            const double lambda_dbl = lambda_value_;
            const double inv_sigma = stan::math::inv(sigma_value_);
            const double v = lambda_value_ * sigma_value_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex12_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281664L>>(6 * chunk_cap).data();
            stream_pure_numbers_held_reverse(mu_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> diff(ex12_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex12_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff_diff(ex12_buf + 2 * chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> erf_calc(ex12_buf + 3 * chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_term(ex12_buf + 4 * chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> cdf_n(ex12_buf + 5 * chunk_cap, m);
                                                   if (y_ptr_ != nullptr) {
                                                         diff = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr_ + b, m) - mu_val;
                                                   } else {
                                                         diff = y_scalar_ - mu_val;
                                                   }
                                                   scaled_diff = diff * stan::math::INV_SQRT_TWO * inv_sigma;
                                                   scaled_diff_diff = scaled_diff - v * stan::math::INV_SQRT_TWO;
                                                   erf_calc = scaled_diff_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                   erf_calc = 0.5 * (1 + erf_calc);
                                                   exp_term = (0.5 * (v * v) - lambda_dbl * diff).exp();
                                                   cdf_n = scaled_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                   cdf_n = 0.5 + 0.5 * cdf_n - exp_term * erf_calc;
                                                   //// (stock's -(cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n))
                                                   Eigen::Map<Eigen::Array<double, -1, 1>>(adjs, m)
                                                       = seed * (-(cdf * (lambda_dbl * exp_term * erf_calc - stan::math::INV_SQRT_TWO_PI * exp_term * (-scaled_diff_diff.square()).exp() * inv_sigma + stan::math::INV_SQRT_TWO_PI * (-scaled_diff.square()).exp() * inv_sigma) / cdf_n));
                                             });

      }

};

template <typename T_y, typename T_loc, typename T_scale, typename T_inv_scale>
stan::return_type_t<T_y, T_loc, T_scale, T_inv_scale> exp_mod_normal_cdf_by_chunks(const T_y& y,
                                                                                   const T_loc& mu,
                                                                                   const T_scale& sigma,
                                                                                   const T_inv_scale& lambda) {

      using stan::math::erf;
      using stan::math::exp;
      using stan::math::inv;
      using stan::math::INV_SQRT_TWO;
      using stan::math::INV_SQRT_TWO_PI;
      using stan::math::SQRT_TWO;
      using stan::math::square;
      static constexpr const char* function = "exp_mod_normal_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu, "Scale parameter",
                                         sigma, "Inv_scale paramter", lambda);
      const long R = static_cast<long>(stan::math::max_size(y, mu, sigma, lambda));
      //// (cut EX12: Task 20b streaming when mu is a pure-numbers held DAG, sigma and lambda numbers in bounds and y numbers
      ////  that persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_arithmetic<std::decay_t<T_scale>>::value && std::is_arithmetic<std::decay_t<T_inv_scale>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex12_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const double sigma_dbl = static_cast<double>(sigma);
            const double lambda_dbl = static_cast<double>(lambda);
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex12_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && std::isfinite(sigma_dbl) && sigma_dbl > 0.0 && std::isfinite(lambda_dbl) && lambda_dbl > 0.0
                && can_stream_pure_numbers_held_operand(mu, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (six chunks of doubles: diff, scaled_diff, scaled_diff_diff, erf_calc, exp_term, cdf_n, each held apart as
                  ////  stock's to_ref)
                  double* const ex12_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281664L>>(6 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex12_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex12_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  //// (stock's inv_sigma = inv(sigma_val), v = lambda_val * sigma_val)
                  const double inv_sigma = stan::math::inv(sigma_dbl);
                  const double v = lambda_dbl * sigma_dbl;
                  double cdf = 1.0;
                  bool a_y_of_nan = false;
                  bool a_y_of_minus_infinity = false;
                  bool has_bad_mu = false;
                  double first_bad_mu = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> mu_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_mu && !mu_val.isFinite().all()) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!std::isfinite(vals[k])) {
                                                                               has_bad_mu = true;
                                                                               first_bad_mu = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             for (long k = 0; k < c; k++) {
                                                                   const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                   if (std::isnan(y_dbl)) a_y_of_nan = true;
                                                                   if (y_dbl == stan::math::NEGATIVE_INFTY) a_y_of_minus_infinity = true;
                                                             }
                                                             if (a_y_of_nan || has_bad_mu || a_y_of_minus_infinity) return;
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> diff(ex12_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff(ex12_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> scaled_diff_diff(ex12_buf + 2 * chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> erf_calc(ex12_buf + 3 * chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_term(ex12_buf + 4 * chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> cdf_n(ex12_buf + 5 * chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   diff = Eigen::Map<const Eigen::Array<double, -1, 1>>(y_ptr + b, c) - mu_val;
                                                             } else {
                                                                   diff = y_sc - mu_val;
                                                             }
                                                             //// (stock's body: scaled_diff, scaled_diff_diff, erf_calc, exp_term, cdf_n, cdf the product of
                                                             ////  cdf_n chunk by chunk as exponential_cdf.hpp :73)
                                                             scaled_diff = diff * stan::math::INV_SQRT_TWO * inv_sigma;
                                                             scaled_diff_diff = scaled_diff - v * stan::math::INV_SQRT_TWO;
                                                             erf_calc = scaled_diff_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                             erf_calc = 0.5 * (1 + erf_calc);
                                                             exp_term = (0.5 * (v * v) - lambda_dbl * diff).exp();
                                                             cdf_n = scaled_diff.unaryExpr([](const double x) { return stan::math::erf(x); });
                                                             cdf_n = 0.5 + 0.5 * cdf_n - exp_term * erf_calc;
                                                             cdf *= cdf_n.prod();
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then mu, then sigma and lambda (already in bounds here))
                        if (a_y_of_nan) stan::math::check_not_nan(function, "Random variable", y);
                        if (has_bad_mu) stan::math::check_finite(function, "Location parameter", first_bad_mu);
                        //// (stock: any y of NEGATIVE_INFTY returns ops_partials.build(0.0), every partial 0)
                        if (a_y_of_minus_infinity) return stan::math::var(0.0);
                        return stan::math::var(new node_of_streamed_exp_mod_normal_cdf(cdf, held_place, R, stream_chunk, y_ptr, y_sc, sigma_dbl, lambda_dbl));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>()
          + bytes_of_a_row_of<T_scale>() + bytes_of_a_row_of<T_inv_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (kind 3 for the columns of vars when the partials room of N would exceed a chunk: the reverse works the
      ////  chunk's partials out again from the values and nothing N-sized is written; as inv_gamma_lpdf.hpp :34-46)
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_loc>>::value && !stan::is_constant_all<T_loc>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_inv_scale>>::value && !stan::is_constant_all<T_inv_scale>::value);
      //// (cut KD1: only the columns of numbers kind 3 copies; stanc's data column is read in place)
      constexpr int columns_of_numbers = number_column_copied_under_kind_3<T_y>() + number_column_copied_under_kind_3<T_loc>()
                                         + number_column_copied_under_kind_3<T_scale>() + number_column_copied_under_kind_3<T_inv_scale>();
      //// (cut CF1emn, as CF1e: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse once
      ////  cdf is known; the test before was columns_of_vars > columns_of_numbers && R sizeof(double) > rows_of_a_chunk
      ////  bytes_of_a_row ? 3 : 0)
      (void)columns_of_numbers;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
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
      //// (pass 1, chunk by chunk: Stan's checks, its return for a y at -infinity, and the product cdf)
      double cdf = 1.0;
      bool every_row_checks = true;
      bool a_y_is_minus_infinity = false;
      //// (Stan's erf of a chunk: std::erf on each element, as Stan's erf_fun runs it through apply_scalar_unary; a
      ////  number takes std::erf)
      auto erf_of_the_chunk = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::erf(static_cast<double>(e));
            } else {
                  return e.unaryExpr([](const double x) { return std::erf(x); });
            }
      };
      //// (Stan's own Eigen body of exp_mod_normal_cdf on each chunk, term for term: inv_sigma, diff, v, scaled_diff,
      ////  scaled_diff_diff, erf_calc, exp_term and cdf_n held in the one workspace of the chunks (Stan's to_ref), cdf
      ////  the product of cdf_n; then exp_term_2, deriv_1, deriv_2, deriv_3 and the partials, each without its factor
      ////  cdf, put on in the reverse (times_every_partial); a scalar operand's terms are numbers)
      constexpr double infinity = std::numeric_limits<double>::infinity();
      workspace_of_a_chunk w_inv_sigma, w_diff, w_v, w_scaled_diff, w_scaled_diff_diff, w_erf_calc, w_exp_term, w_cdf_n;
      workspace_of_a_chunk w_exp_term_2, w_deriv_1, w_deriv_2, w_deriv_3, w_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            fill_the_rows_of(lambda_o, lambda, s, m);
            const auto y_val = values_of_the_chunk(y_o, y, s, m);
            const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
            const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, m);
            //// (Stan's checks: y not NaN (equal to itself); mu finite; sigma and lambda positive finite)
            every_row_checks = every_row_checks && every_one_of(y_val == y_val)
                               && every_one_of((mu_val > -infinity) && (mu_val < infinity))
                               && every_one_of((sigma_val > 0.0) && (sigma_val < infinity))
                               && every_one_of((lambda_val > 0.0) && (lambda_val < infinity));
            a_y_is_minus_infinity = a_y_is_minus_infinity || any_one_of(y_val == stan::math::NEGATIVE_INFTY);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
            const auto diff = w_diff.hold(y_val - mu_val, m);
            const auto v = w_v.hold(lambda_val * sigma_val, m);
            const auto scaled_diff = w_scaled_diff.hold(diff * INV_SQRT_TWO * inv_sigma, m);
            const auto scaled_diff_diff = w_scaled_diff_diff.hold(scaled_diff - v * INV_SQRT_TWO, m);
            const auto erf_calc = w_erf_calc.hold(0.5 * (1.0 + erf_of_the_chunk(scaled_diff_diff)), m);
            const auto exp_term = w_exp_term.hold(exp_of(0.5 * (v * v) - lambda_val * diff), m);
            const auto cdf_n = w_cdf_n.hold(0.5 + 0.5 * erf_of_the_chunk(scaled_diff) - exp_term * erf_calc, m);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(cdf_n)>>::value) {
                  cdf *= std::pow(cdf_n, static_cast<double>(m));
            } else {
                  cdf *= cdf_n.prod();
            }
            //// (Stan's partials, only for an operand that takes its partial here: a column of kind 3 takes them in the
            ////  reverse, from the lines below)
            //// (cut CF1emn: no partial here, as cdf is not known yet; the one-number operands after the chunks, every
            ////  column in the reverse. Under kind 3 stock's deriv_1 is held, so the lines have its room. The block before,
            ////  kept, never compiled)
            if (kind_of_the_partials == 3) {
                  (void)w_deriv_1.hold(lambda_val * exp_term * erf_calc, m);
            }
            (void)y_takes_it_here;
            (void)mu_takes_it_here;
            (void)sigma_takes_it_here;
            (void)lambda_takes_it_here;
#if 0
            if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here || lambda_takes_it_here) {
                  const auto exp_term_2 = w_exp_term_2.hold(exp_of(-(scaled_diff_diff * scaled_diff_diff)), m);
                  if (y_takes_it_here || mu_takes_it_here || sigma_takes_it_here) {
                        const auto deriv_1 = w_deriv_1.hold(lambda_val * exp_term * erf_calc, m);
                        const auto deriv_2 = w_deriv_2.hold(INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma, m);
                        const auto deriv_3
                            = w_deriv_3.hold(INV_SQRT_TWO_PI * exp_of(-(scaled_diff * scaled_diff)) * inv_sigma, m);
                        if (y_takes_it_here || mu_takes_it_here) {
                              //// (Stan's deriv = cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n, its cdf put on in the
                              ////  reverse)
                              const auto deriv = w_deriv.hold((deriv_1 - deriv_2 + deriv_3) / cdf_n, m);
                              if (y_takes_it_here) take_the_partials_of_the_chunk(y_o, s, m, deriv);
                              if (mu_takes_it_here) take_the_partials_of_the_chunk(mu_o, s, m, -deriv);
                        }
                        if (sigma_takes_it_here) {
                              take_the_partials_of_the_chunk(
                                  sigma_o, s, m,
                                  -((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO) / cdf_n);
                        }
                  }
                  if (lambda_takes_it_here) {
                        take_the_partials_of_the_chunk(
                            lambda_o, s, m,
                            exp_term * (INV_SQRT_TWO_PI * sigma_val * exp_term_2 - (v * sigma_val - diff) * erf_calc)
                                / cdf_n);
                  }
            }
#endif  //// (end of the forward's partials before cut CF1emn)
      }
      //// (the passes of one element at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(sigma_o, sigma, s, m);
            fill_the_rows_of(lambda_o, lambda, s, m);
            for (long n = s; n < s + m; n++) {
                  const double y_val = y_o.value(n);
                  const double mu_val = mu_o.value(n);
                  const double sigma_val = sigma_o.value(n);
                  const double lambda_val = lambda_o.value(n);
                  //// (Stan's checks: y not NaN; mu finite; sigma and lambda positive finite)
                  every_row_checks = every_row_checks && !std::isnan(y_val) && std::isfinite(mu_val)
                      && std::isfinite(sigma_val) && sigma_val > 0 && std::isfinite(lambda_val) && lambda_val > 0;
                  a_y_is_minus_infinity = a_y_is_minus_infinity || y_val == stan::math::NEGATIVE_INFTY;
                  if (every_row_checks && !a_y_is_minus_infinity) {
                        const double inv_sigma = inv(sigma_val);
                        const double diff = y_val - mu_val;
                        const double v = lambda_val * sigma_val;
                        const double scaled_diff = diff * INV_SQRT_TWO * inv_sigma;
                        const double scaled_diff_diff = scaled_diff - v * INV_SQRT_TWO;
                        const double erf_calc = 0.5 * (1 + erf(scaled_diff_diff));
                        const double exp_term = exp(0.5 * square(v) - lambda_val * diff);
                        const double cdf_n = 0.5 + 0.5 * erf(scaled_diff) - exp_term * erf_calc;
                        cdf *= cdf_n;
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_not_nan(function, "Random variable", stan::math::value_of(y));
            stan::math::check_finite(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_positive_finite(function, "Scale parameter", stan::math::value_of(sigma));
            stan::math::check_positive_finite(function, "Inv_scale parameter", stan::math::value_of(lambda));
      }
      if (a_y_is_minus_infinity) {
            //// (Stan's explicit return for a y at -infinity: 0, its gradient 0)
            return stan::math::var(0.0);
      }
      //// (the factor cdf of every partial, applied in the reverse: no second pass over the store)
      //// (cut CF1emn, as CF1e: no factor on any partial. A one-number operand with vars takes stock's line with cdf
      ////  inside (prim/prob/exp_mod_normal_cdf.hpp :256-322), summed as stock's broadcast does, in a second pass of the
      ////  chunks on the forward's own pieces; every column of vars is of kind 3, its line in the reverse below. The
      ////  factor put on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool mu_is_one_number = mu_has_vars && !mu_o.is_a_column;
      const bool sigma_is_one_number = sigma_has_vars && !sigma_o.is_a_column;
      const bool lambda_is_one_number = lambda_has_vars && !lambda_o.is_a_column;
      if (y_is_one_number || mu_is_one_number || sigma_is_one_number || lambda_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, m);
                  fill_the_rows_of(mu_o, mu, s, m);
                  fill_the_rows_of(sigma_o, sigma, s, m);
                  fill_the_rows_of(lambda_o, lambda, s, m);
                  const auto y_val = values_of_the_chunk(y_o, y, s, m);
                  const auto mu_val = values_of_the_chunk(mu_o, mu, s, m);
                  const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
                  const auto lambda_val = values_of_the_chunk(lambda_o, lambda, s, m);
                  const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
                  const auto diff = w_diff.hold(y_val - mu_val, m);
                  const auto v = w_v.hold(lambda_val * sigma_val, m);
                  const auto scaled_diff = w_scaled_diff.hold(diff * INV_SQRT_TWO * inv_sigma, m);
                  const auto scaled_diff_diff = w_scaled_diff_diff.hold(scaled_diff - v * INV_SQRT_TWO, m);
                  const auto erf_calc = w_erf_calc.hold(0.5 * (1.0 + erf_of_the_chunk(scaled_diff_diff)), m);
                  const auto exp_term = w_exp_term.hold(exp_of(0.5 * (v * v) - lambda_val * diff), m);
                  const auto cdf_n = w_cdf_n.hold(0.5 + 0.5 * erf_of_the_chunk(scaled_diff) - exp_term * erf_calc, m);
                  const auto exp_term_2 = w_exp_term_2.hold(exp_of(-(scaled_diff_diff * scaled_diff_diff)), m);
                  if (y_is_one_number || mu_is_one_number || sigma_is_one_number) {
                        const auto deriv_1 = w_deriv_1.hold(lambda_val * exp_term * erf_calc, m);
                        const auto deriv_2 = w_deriv_2.hold(INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma, m);
                        const auto deriv_3
                            = w_deriv_3.hold(INV_SQRT_TWO_PI * exp_of(-(scaled_diff * scaled_diff)) * inv_sigma, m);
                        if (y_is_one_number || mu_is_one_number) {
                              const auto deriv = w_deriv.hold(cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n, m);
                              if (y_is_one_number) y_o.partial_of_the_scalar += sum_of_the_chunk(deriv, m);
                              if (mu_is_one_number) mu_o.partial_of_the_scalar += sum_of_the_chunk(-deriv, m);
                        }
                        if (sigma_is_one_number) {
                              sigma_o.partial_of_the_scalar
                                  += sum_of_the_chunk(-cdf * ((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO)
                                                          / cdf_n,
                                                      m);
                        }
                  }
                  if (lambda_is_one_number) {
                        lambda_o.partial_of_the_scalar
                            += sum_of_the_chunk(cdf * exp_term
                                                    * (INV_SQRT_TWO_PI * sigma_val * exp_term_2 - (v * sigma_val - diff) * erf_calc)
                                                    / cdf_n,
                                                m);
                  }
            }
      }
      //// (pass 2, chunk by chunk: Stan's partials of each row, which need cdf; kept, it no longer runs)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long e = std::min(R, s + rows_of_a_chunk);
            for (long n = s; n < e; n++) {
                  const double y_val = y_o.value(n);
                  const double mu_val = mu_o.value(n);
                  const double sigma_val = sigma_o.value(n);
                  const double lambda_val = lambda_o.value(n);
                  const double inv_sigma = inv(sigma_val);
                  const double diff = y_val - mu_val;
                  const double v = lambda_val * sigma_val;
                  const double scaled_diff = diff * INV_SQRT_TWO * inv_sigma;
                  const double scaled_diff_diff = scaled_diff - v * INV_SQRT_TWO;
                  const double erf_calc = 0.5 * (1 + erf(scaled_diff_diff));
                  const double exp_term = exp(0.5 * square(v) - lambda_val * diff);
                  const double cdf_n = 0.5 + 0.5 * erf(scaled_diff) - exp_term * erf_calc;
                  const double exp_term_2 = exp(-square(scaled_diff_diff));
                  if constexpr (y_has_vars || mu_has_vars || sigma_has_vars) {
                        const double deriv_1 = lambda_val * exp_term * erf_calc;
                        const double deriv_2 = INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                        const double sq_scaled_diff = square(scaled_diff);
                        const double exp_m_sq_scaled_diff = exp(-sq_scaled_diff);
                        const double deriv_3 = INV_SQRT_TWO_PI * exp_m_sq_scaled_diff * inv_sigma;
                        if constexpr (y_has_vars || mu_has_vars) {
                              const double deriv = cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n;
                              if constexpr (y_has_vars) y_o.take_the_partial(n, deriv);
                              if constexpr (mu_has_vars) mu_o.take_the_partial(n, -deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              sigma_o.take_the_partial(
                                  n,
                                  -cdf * ((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * SQRT_TWO)
                                      / cdf_n);
                        }
                  }
                  if constexpr (lambda_has_vars) {
                        lambda_o.take_the_partial(n,
                                                  cdf * exp_term
                                                      * (INV_SQRT_TWO_PI * sigma_val * exp_term_2
                                                         - (v * sigma_val - diff) * erf_calc)
                                                      / cdf_n);
                  }
            }
      }
      if (kind_of_the_partials == 3) {
            //// (Stan's partials of exp_mod_normal_cdf before the product (prim/prob/exp_mod_normal_cdf.hpp :80-125), as the
            ////  chunk loop above takes them: inv_sigma, diff = y - mu, v = lambda sigma, scaled_diff = diff / (sigma
            ////  sqrt 2), scaled_diff_diff = scaled_diff - v / sqrt 2, erf_calc = (1 + erf(scaled_diff_diff)) / 2,
            ////  exp_term = exp(v^2 / 2 - lambda diff), cdf_n, exp_term_2 = exp(-scaled_diff_diff^2), deriv_1 = lambda
            ////  exp_term erf_calc, deriv_2 = exp_term exp_term_2 inv_sigma / sqrt(2 pi), deriv_3 = exp(-scaled_diff^2)
            ////  inv_sigma / sqrt(2 pi): (deriv_1 - deriv_2 + deriv_3) / cdf_n for y, its negative for mu, -((deriv_1 -
            ////  deriv_2) v + (deriv_3 - deriv_2) scaled_diff sqrt 2) / cdf_n for sigma, exp_term (sigma exp_term_2 /
            ////  sqrt(2 pi) - (v sigma - diff) erf_calc) / cdf_n for lambda; the product cdf is each column's
            ////  factor_of_the_partials (above), applied by the reverse; the operands' values from their own records)
            //// (cut CF1emn, KL1emn: the lines keep cdf, one number, and run stock's to_ref sequence (:256-322), each one
            ////  assignment of its own, into the forward's own pieces (Eigen's packet exp, Stan's std::erf on each element):
            ////  inv_sigma, diff, v, scaled_diff, scaled_diff_diff, erf_calc, exp_term, cdf_n, deriv_1; exp_term_2 into
            ////  scaled_diff_diff's piece (its last read); deriv_2 and deriv_3 stock's lazy expressions. Then y's cdf
            ////  (deriv_1 - deriv_2 + deriv_3) / cdf_n, mu's its negative, lambda's cdf exp_term (INV_SQRT_TWO_PI sigma
            ////  exp_term_2 - (v sigma - diff) erf_calc) / cdf_n and sigma's -cdf ((deriv_1 - deriv_2) v + (deriv_3 -
            ////  deriv_2) scaled_diff SQRT_TWO) / cdf_n, in that order, each into its own room. A held column is copied
            ////  first into its own room: y and mu are read only by diff, lambda last by deriv_1 (held before any room is
            ////  written), sigma last by lambda's line. The row loop of std::exp before, gone)
            const auto lines = [cdf, erf_of_the_chunk, piece_of_inv_sigma = w_inv_sigma, piece_of_diff = w_diff, piece_of_v = w_v, piece_of_scaled_diff = w_scaled_diff, piece_of_scaled_diff_diff = w_scaled_diff_diff, piece_of_erf_calc = w_erf_calc, piece_of_exp_term = w_exp_term, piece_of_cdf_n = w_cdf_n, piece_of_deriv_1 = w_deriv_1](const operand_run_by_chunks* operands,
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
                  if (m > 0 && the_rooms_are_there && a_room_is_asked) {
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
                                          ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_cdf's lines with no piece of the forward for an intermediate", m);
                                    }
                                    partials_of_a_chunk held(piece.place, m);
                                    held = e;
                                    return array_of_a_chunk(piece.place, m);
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& mu_val, const auto& sigma_val, const auto& lambda_val) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(y_val - mu_val + lambda_val * sigma_val)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_cdf's lines with every operand a number", m);
                              } else {
                                    const auto inv_sigma = into_its_piece(piece_of_inv_sigma, 1.0 / sigma_val);
                                    const auto diff = into_its_piece(piece_of_diff, y_val - mu_val);
                                    const auto v = into_its_piece(piece_of_v, lambda_val * sigma_val);
                                    const auto scaled_diff = into_its_piece(piece_of_scaled_diff, diff * stan::math::INV_SQRT_TWO * inv_sigma);
                                    const auto scaled_diff_diff = into_its_piece(piece_of_scaled_diff_diff, scaled_diff - v * stan::math::INV_SQRT_TWO);
                                    const auto erf_calc = into_its_piece(piece_of_erf_calc, 0.5 * (1.0 + erf_of_the_chunk(scaled_diff_diff)));
                                    const auto exp_term = into_its_piece(piece_of_exp_term, exp_of(0.5 * (v * v) - lambda_val * diff));
                                    const auto cdf_n = into_its_piece(piece_of_cdf_n, 0.5 + 0.5 * erf_of_the_chunk(scaled_diff) - exp_term * erf_calc);
                                    const auto deriv_1 = into_its_piece(piece_of_deriv_1, lambda_val * exp_term * erf_calc);
                                    const auto exp_term_2 = into_its_piece(piece_of_scaled_diff_diff, exp_of(-(scaled_diff_diff * scaled_diff_diff)));
                                    const auto deriv_2 = stan::math::INV_SQRT_TWO_PI * exp_term * exp_term_2 * inv_sigma;
                                    const auto deriv_3 = stan::math::INV_SQRT_TWO_PI * exp_of(-(scaled_diff * scaled_diff)) * inv_sigma;
                                    if (y_room != nullptr) {
                                          partials_of_a_chunk(y_room, m) = cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n;
                                    }
                                    if (mu_room != nullptr) {
                                          partials_of_a_chunk(mu_room, m) = -(cdf * (deriv_1 - deriv_2 + deriv_3) / cdf_n);
                                    }
                                    if (lambda_room != nullptr) {
                                          partials_of_a_chunk(lambda_room, m) = cdf * exp_term * (stan::math::INV_SQRT_TWO_PI * sigma_val * exp_term_2 - (v * sigma_val - diff) * erf_calc) / cdf_n;
                                    }
                                    if (sigma_room != nullptr) {
                                          partials_of_a_chunk(sigma_room, m) = -cdf * ((deriv_1 - deriv_2) * v + (deriv_3 - deriv_2) * scaled_diff * stan::math::SQRT_TWO) / cdf_n;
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
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name)
                  if (m > 0 && a_room_is_asked) {
                        ::nico::auto_chunking::never_run_unchunked("exp_mod_normal_cdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<4, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<4>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
