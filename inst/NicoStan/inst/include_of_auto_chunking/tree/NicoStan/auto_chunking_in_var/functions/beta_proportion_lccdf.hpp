#pragma once
//// beta_proportion_lccdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/beta_proportion_lccdf.hpp (its stock body), term for term and in
//// its order, written into the store of the evaluation made once. A sum over the rows: the forward runs the value and
//// each row's partials chunk by chunk; the one node's reverse adds the adjoint times the partials chunk by chunk.
//// Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/beta_proportion_lccdf_declared.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX47: the streaming node of beta_proportion_lccdf over two pure-numbers held columns, mu and kappa, through
////  TH2, EX46's form (beta_proportion_lcdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Stock's
////  partials<1>[n] -= kappa * (g1 - g2) * inv_Pn and partials<2>[n] -= (g1 * mu + g2 * (1 - mu)) * inv_Pn with
////  Pn = 1 - inc_beta (prim/prob/beta_proportion_lccdf.hpp), worked out again in the reverse row by row)
class node_of_streamed_beta_proportion_lccdf final : public stan::math::vari {

public:
      const long mu_place_;
      const long kappa_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;

      node_of_streamed_beta_proportion_lccdf(const double value,
                                             const long mu_place,
                                             const long kappa_place,
                                             const long R,
                                             const long rows_of_a_chunk,
                                             const double* const y_ptr,
                                             const double y_scalar)
          : stan::math::vari(value),
            mu_place_(mu_place),
            kappa_place_(kappa_place),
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
            stream_pure_numbers_two_held_reverse(mu_place_,
                                                 kappa_place_,
                                                 R_,
                                                 rows_of_a_chunk_,
                                                 [&](const long b, const long m, const double* const mu_vals, double* const mu_adjs,
                                                     const double* const kappa_vals, double* const kappa_adjs) {
                                                       for (long k = 0; k < m; k++) {
                                                             const double y_dbl = y_ptr_ != nullptr ? y_ptr_[b + k] : y_scalar_;
                                                             const double mu_dbl = mu_vals[k];
                                                             const double kappa_dbl = kappa_vals[k];
                                                             const double mukappa_dbl = mu_dbl * kappa_dbl;
                                                             const double kappa_mukappa_dbl = kappa_dbl - mukappa_dbl;
                                                             const double betafunc_dbl = stan::math::beta(mukappa_dbl, kappa_mukappa_dbl);
                                                             const double inv_Pn = stan::math::inv(1 - stan::math::inc_beta(mukappa_dbl, kappa_mukappa_dbl, y_dbl));
                                                             double g1 = 0;
                                                             double g2 = 0;
                                                             stan::math::grad_reg_inc_beta(g1, g2, mukappa_dbl, kappa_mukappa_dbl, y_dbl, stan::math::digamma(mukappa_dbl),
                                                                                           stan::math::digamma(kappa_mukappa_dbl), stan::math::digamma(kappa_dbl), betafunc_dbl);
                                                             mu_adjs[k] = seed * (-(kappa_dbl * (g1 - g2) * inv_Pn));
                                                             kappa_adjs[k] = seed * (-((g1 * mu_dbl + g2 * (1 - mu_dbl)) * inv_Pn));
                                                       }
                                                 });

      }

};

template <typename T_y, typename T_loc, typename T_prec>
stan::return_type_t<T_y, T_loc, T_prec> beta_proportion_lccdf_by_chunks(const T_y& y,
                                                                        const T_loc& mu,
                                                                        const T_prec& kappa) {

      using stan::math::digamma;
      using stan::math::grad_reg_inc_beta;
      using stan::math::inc_beta;
      using stan::math::inv;
      using std::log;
      using std::pow;
      static constexpr const char* function = "beta_proportion_lccdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Location parameter", mu,
                                         "Precision parameter", kappa);
      const long R = static_cast<long>(stan::math::max_size(y, mu, kappa));
      //// (cut EX47: TH2 streaming when mu and kappa are both pure-numbers held DAGs (two places) and y numbers that
      ////  persist (guard 1); any other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_loc>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && std::is_same<std::decay_t<T_prec>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex47_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex47_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long mu_place = -1;
            long kappa_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(mu, R, mu_place)
                && can_stream_pure_numbers_held_operand(kappa, R, kappa_place) && mu_place != kappa_place) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex47_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex47_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double ccdf_log = 0.0;
                  bool has_mu_not_positive = false;
                  double first_mu_not_positive = 0.0;
                  bool has_mu_not_below_1 = false;
                  double first_mu_not_below_1 = 0.0;
                  bool has_bad_kappa = false;
                  double first_bad_kappa = 0.0;
                  bool a_y_out_of_0_1 = false;
                  if (stream_pure_numbers_two_held_forward(mu_place,
                                                           kappa_place,
                                                           R,
                                                           stream_chunk,
                                                           [&](const long b, const long c, const double* const mu_vals, const double* const kappa_vals) {
                                                                 //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                                 for (long k = 0; k < c; k++) {
                                                                       if (!(mu_vals[k] > 0.0) && !has_mu_not_positive) {
                                                                             has_mu_not_positive = true;
                                                                             first_mu_not_positive = mu_vals[k];
                                                                       }
                                                                       if (!(mu_vals[k] < 1.0) && !has_mu_not_below_1) {
                                                                             has_mu_not_below_1 = true;
                                                                             first_mu_not_below_1 = mu_vals[k];
                                                                       }
                                                                       if (!(kappa_vals[k] > 0.0 && std::isfinite(kappa_vals[k])) && !has_bad_kappa) {
                                                                             has_bad_kappa = true;
                                                                             first_bad_kappa = kappa_vals[k];
                                                                       }
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       if (!(y_dbl >= 0.0 && y_dbl <= 1.0)) a_y_out_of_0_1 = true;
                                                                 }
                                                                 if (has_mu_not_positive || has_mu_not_below_1 || has_bad_kappa || a_y_out_of_0_1) return;
                                                                 //// (stock's loop, row after row in its order: ccdf_log += log(Pn), Pn = 1 - inc_beta)
                                                                 for (long k = 0; k < c; k++) {
                                                                       const double y_dbl = y_ptr != nullptr ? y_ptr[b + k] : y_sc;
                                                                       const double mukappa_dbl = mu_vals[k] * kappa_vals[k];
                                                                       ccdf_log += log(1 - stan::math::inc_beta(mukappa_dbl, kappa_vals[k] - mukappa_dbl, y_dbl));
                                                                 }
                                                           })) {
                        //// (guard 3: Stan's checks in stock's order: mu positive, mu below 1, kappa, then y in [0, 1])
                        if (has_mu_not_positive) stan::math::check_positive(function, "Location parameter", first_mu_not_positive);
                        if (has_mu_not_below_1) stan::math::check_less(function, "Location parameter", first_mu_not_below_1, 1.0);
                        if (has_bad_kappa) stan::math::check_positive_finite(function, "Precision parameter", first_bad_kappa);
                        if (a_y_out_of_0_1) stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0.0, 1.0);
                        return stan::math::var(new node_of_streamed_beta_proportion_lccdf(ccdf_log, mu_place, kappa_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_loc>() + bytes_of_a_row_of<T_prec>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (operands 0, 1, 2: y, mu, kappa)
      operand_run_by_chunks o[3] = {operand_of(y, R), operand_of(mu, R), operand_of(kappa, R)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& mu_o = o[1];
      operand_run_by_chunks& kappa_o = o[2];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool mu_has_vars = !stan::is_constant_all<T_loc>::value;
      constexpr bool kappa_has_vars = !stan::is_constant_all<T_prec>::value;
      constexpr bool mu_kappa_have_vars = mu_has_vars || kappa_has_vars;
      //// (Stan's digamma_mukappa, digamma_kappa_mukappa and digamma_kappa: one value when the operands are numbers,
      ////  one a row otherwise)
      //// (scalar or column chosen at compile time, as stock's VectorBuilder sizes are: no test for each row)
      // const bool mu_kappa_numbers = !mu_o.is_a_column && !kappa_o.is_a_column;
      constexpr bool kappa_is_a_scalar = stan::is_stan_scalar<std::decay_t<T_prec>>::value;
      constexpr bool mu_kappa_numbers = stan::is_stan_scalar<std::decay_t<T_loc>>::value && kappa_is_a_scalar;
      const double digamma_mukappa_of_the_numbers
          = (mu_kappa_have_vars && mu_kappa_numbers) ? digamma(mu_o.number * kappa_o.number) : 0.0;
      const double digamma_kappa_mukappa_of_the_numbers
          = (mu_kappa_have_vars && mu_kappa_numbers) ? digamma(kappa_o.number - mu_o.number * kappa_o.number) : 0.0;
      // const double digamma_kappa_of_the_number
      //     = (mu_kappa_have_vars && !kappa_o.is_a_column) ? digamma(kappa_o.number) : 0.0;
      const double digamma_kappa_of_the_number
          = (mu_kappa_have_vars && kappa_is_a_scalar) ? digamma(kappa_o.number) : 0.0;
      //// (chunk by chunk: Stan's checks, mu in (0, 1), kappa positive finite, y in [0, 1]; ccdf_log += log(Pn) with
      ////  Pn = 1 - inc_beta; and each row's partials, Stan's -= written as the partial's negative)
      double ccdf_log = 0.0;
      bool every_row_checks = true;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long m = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, m);
            fill_the_rows_of(mu_o, mu, s, m);
            fill_the_rows_of(kappa_o, kappa, s, m);
            for (long i = s; i < s + m; i++) {
                  const double y_dbl = y_o.value(i);
                  const double mu_dbl = mu_o.value(i);
                  const double kappa_dbl = kappa_o.value(i);
                  if (!(mu_dbl > 0 && mu_dbl < 1.0 && std::isfinite(kappa_dbl) && kappa_dbl > 0 && y_dbl >= 0.0
                        && y_dbl <= 1.0)) {
                        every_row_checks = false;
                  }
                  if (!every_row_checks) continue;
                  const double mukappa_dbl = mu_dbl * kappa_dbl;
                  const double kappa_mukappa_dbl = kappa_dbl - mukappa_dbl;
                  const double betafunc_dbl = stan::math::beta(mukappa_dbl, kappa_mukappa_dbl);
                  const double Pn = 1 - inc_beta(mukappa_dbl, kappa_mukappa_dbl, y_dbl);
                  ccdf_log += log(Pn);
                  const double inv_Pn = inv(Pn);
                  if constexpr (y_has_vars) {
                        y_o.take_the_partial(i, -(pow(1 - y_dbl, kappa_mukappa_dbl - 1) * pow(y_dbl, mukappa_dbl - 1)
                                                  * inv_Pn / betafunc_dbl));
                  }
                  double g1 = 0;
                  double g2 = 0;
                  if constexpr (mu_kappa_have_vars) {
                        const double digamma_mukappa
                            = mu_kappa_numbers ? digamma_mukappa_of_the_numbers : digamma(mukappa_dbl);
                        const double digamma_kappa_mukappa
                            = mu_kappa_numbers ? digamma_kappa_mukappa_of_the_numbers : digamma(kappa_mukappa_dbl);
                        // const double digamma_kappa = kappa_o.is_a_column ? digamma(kappa_dbl) : digamma_kappa_of_the_number;
                        const double digamma_kappa = kappa_is_a_scalar ? digamma_kappa_of_the_number : digamma(kappa_dbl);
                        grad_reg_inc_beta(g1, g2, mukappa_dbl, kappa_mukappa_dbl, y_dbl, digamma_mukappa,
                                          digamma_kappa_mukappa, digamma_kappa, betafunc_dbl);
                  }
                  if constexpr (mu_has_vars) mu_o.take_the_partial(i, -(kappa_dbl * (g1 - g2) * inv_Pn));
                  if constexpr (kappa_has_vars) {
                        kappa_o.take_the_partial(i, -((g1 * mu_dbl + g2 * (1 - mu_dbl)) * inv_Pn));
                  }
            }
      }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_positive(function, "Location parameter", stan::math::value_of(mu));
            stan::math::check_less(function, "Location parameter", stan::math::value_of(mu), 1.0);
            stan::math::check_positive_finite(function, "Precision parameter", stan::math::value_of(kappa));
            stan::math::check_bounded(function, "Random variable", stan::math::value_of(y), 0.0, 1.0);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(ccdf_log, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
