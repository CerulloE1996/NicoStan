#pragma once
//// categorical_logit_glm_lpmf, chunk by chunk (the one density design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own maths of stan/math/prim/prob/categorical_logit_glm_lpmf.hpp, term
//// for term and in its order, row by row: lin = x * beta + alpha' (C classes), lin_max its largest, exp_lin =
//// exp(lin - lin_max), inv_sum_exp_lin = 1 / sum(exp_lin); the value sum(log(inv_sum_exp_lin)) - sum(lin_max)
//// + sum(lin[y]); the partials d/dalpha = colsum(neg_softmax_lin) + the count of each class, d/dbeta =
//// x' * neg_softmax_lin + the rows of x added to the column of their class, neg_softmax_lin = exp_lin *
//// -inv_sum_exp_lin. x is data, read in place (x(i, j) = x.data()[i + j * rows]), never stored. The forward runs the
//// value and the partials chunk by chunk; alpha (C) and beta (K x C, no more than min(50, chunk_size) in all) keep
//// their partials summed over the rows, as a scalar's, in the store of the evaluation; a row's C numbers too. Nothing
//// bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/small_operands_of_a_glm.hpp>
#include <stan/math/prim/fun/scalar_seq_view.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_x, typename T_alpha, typename T_beta>
stan::return_type_t<T_x, T_alpha, T_beta> categorical_logit_glm_lpmf_by_chunks(const T_y& y,
                                                                               const T_x& x,
                                                                               const T_alpha& alpha,
                                                                               const T_beta& beta) {

      static constexpr const char* function = "categorical_logit_glm_lpmf";
      const long R = static_cast<long>(x.rows());
      const long K = static_cast<long>(x.cols());
      const long C = static_cast<long>(beta.cols());
      //// (Stan's checks, in Stan's order)
      stan::math::check_consistent_size(function, "Vector of dependent variables", y, R);
      stan::math::check_consistent_size(function, "Intercept vector", alpha, C);
      stan::math::check_size_match(function, "x.cols()", K, "beta.rows()", beta.rows());
      if (stan::math::size_zero(y) || C == 1) {
            return 0;
      }
      stan::math::check_bounded(function, "categorical outcome out of support", y, 1, C);
      constexpr bool alpha_has_vars = !stan::is_constant_all<T_alpha>::value;
      constexpr bool beta_has_vars = !stan::is_constant_all<T_beta>::value;
      constexpr long bytes_of_y = stan::is_stan_scalar<T_y>::value ? 0 : static_cast<long>(sizeof(int));
      const long bytes_of_a_row = 8 * K + bytes_of_y;
      //// (cut MW1: rows of x, K numbers each, so the calculator's bytes of one chunk over the bytes of one row; a chunk
      ////  list given for R keeps its own boundaries in the calculator itself)
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      const long KC = K * C;
      //// (alpha's C values, beta's K x C values (column-major, beta(k, c) at k + c * K), a row's lin and exp_lin, and
      ////  the sums of the partials, Stan's two parts apart, all in the store of the evaluation)
      double* const alpha_values = ::nico::auto_chunking::numbers_of_the_evaluation(C);
      double* const beta_values = ::nico::auto_chunking::numbers_of_the_evaluation(KC);
      double* const lin = ::nico::auto_chunking::numbers_of_the_evaluation(C);
      double* const exp_lin = ::nico::auto_chunking::numbers_of_the_evaluation(C);
      double* const sums_of_neg_softmax_of_alpha = ::nico::auto_chunking::numbers_of_the_evaluation(C);
      double* const counts_of_the_classes = ::nico::auto_chunking::numbers_of_the_evaluation(C);
      double* const sums_of_neg_softmax_of_beta = ::nico::auto_chunking::numbers_of_the_evaluation(KC);
      double* const sums_of_x_of_beta = ::nico::auto_chunking::numbers_of_the_evaluation(KC);
      {
            const auto* const a = alpha.data();
            for (long c = 0; c < C; c++) alpha_values[c] = number_of(a[c]);
            const auto* const b = beta.data();
            for (long j = 0; j < KC; j++) beta_values[j] = number_of(b[j]);
      }
      for (long c = 0; c < C; c++) {
            sums_of_neg_softmax_of_alpha[c] = 0.0;
            counts_of_the_classes[c] = 0.0;
      }
      for (long j = 0; j < KC; j++) {
            sums_of_neg_softmax_of_beta[j] = 0.0;
            sums_of_x_of_beta[j] = 0.0;
      }
      const double* const x_values = x.data();
      stan::scalar_seq_view<T_y> y_seq(y);
      double sum_of_log_inv_sum_exp_lin = 0.0;
      double sum_of_lin_max = 0.0;
      double sum_of_lin_of_y = 0.0;
      //// (Stan's own Eigen body of categorical_logit_glm_lpmf on each chunk of rows, term for term: lin = (x beta)
      ////  .rowwise() + alpha', lin_max = lin.rowwise().maxCoeff(), exp_lin = exp(lin.colwise() - lin_max),
      ////  inv_sum_exp_lin = 1 / exp_lin.rowwise().sum(); the value log(inv_sum_exp_lin).sum() - lin_max.sum() and
      ////  lin(i, y_i - 1) for each row (Stan's own loop); neg_softmax_lin = exp_lin.colwise() * -inv_sum_exp_lin, made in
      ////  exp_lin's own place; alpha's partials its colwise().sum() plus the count of each class, beta's x' neg_softmax_lin
      ////  plus each row of x added to the column of its class (Stan's own loop). The chunk's rows of x are mapped where
      ////  they are (x(i, k) at i + k R); lin and exp_lin (a chunk of rows by C) and lin_max and inv_sum_exp_lin (a chunk
      ////  of rows) are held in the one workspace of the chunks, taken once at the first chunk and reused for every
      ////  chunk. The products are Eigen's coefficient-based (lazy) products, written straight into their places: Eigen's
      ////  blocked product takes its own buffers, which may be bigger than min(50, chunk_size))
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> beta_val(beta_values, K, C);
      const Eigen::Map<const Eigen::Array<double, 1, -1>> alpha_val_vec(alpha_values, C);
      Eigen::Map<Eigen::Array<double, 1, -1>> alpha_partials_of_neg_softmax(sums_of_neg_softmax_of_alpha, C);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> beta_partials_of_neg_softmax(sums_of_neg_softmax_of_beta, K, C);
      workspace_of_a_chunk w_lin, w_exp_lin, w_lin_max, w_inv_sum_exp_lin;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            //// (the workspace of lin and exp_lin, a chunk of rows by C each, taken at the first chunk)
            if (w_lin.room < n * C) {
                  w_lin.place = ::nico::auto_chunking::numbers_of_the_evaluation(n * C);
                  w_lin.room = n * C;
            }
            if (w_exp_lin.room < n * C) {
                  w_exp_lin.place = ::nico::auto_chunking::numbers_of_the_evaluation(n * C);
                  w_exp_lin.room = n * C;
            }
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> x_val(
                x_values + s, n, K, Eigen::OuterStride<>(R));
            Eigen::Map<Eigen::Array<double, -1, -1>> lin(w_lin.place, n, C);
            Eigen::Map<Eigen::Array<double, -1, -1>> exp_lin(w_exp_lin.place, n, C);
            //// (cut CG2: standard Eigen blocked BLAS3 GEMM instead of scalar lazyProduct; old lazyProduct kept in else)
            constexpr bool cg2_blocked_gemm = true;
            if constexpr (cg2_blocked_gemm) {
                  lin.matrix().noalias() = x_val * beta_val;
            } else {
                  lin.matrix().noalias() = x_val.lazyProduct(beta_val);
            }
            lin.rowwise() += alpha_val_vec;
            const auto lin_max = w_lin_max.hold(lin.rowwise().maxCoeff(), n);
            exp_lin = (lin.colwise() - lin_max).exp();
            const auto inv_sum_exp_lin = w_inv_sum_exp_lin.hold(1.0 / exp_lin.rowwise().sum(), n);
            sum_of_log_inv_sum_exp_lin += log_of(inv_sum_exp_lin).sum();
            sum_of_lin_max += lin_max.sum();
            for (long i = 0; i < n; i++) {
                  const long y_i = static_cast<long>(y_seq[s + i]) - 1;
                  sum_of_lin_of_y += lin(i, y_i);
                  if constexpr (alpha_has_vars) {
                        counts_of_the_classes[y_i] += 1;
                  }
                  //// (cut CG1: moved below, k outside and i inside; before, kept:)
                  // if constexpr (beta_has_vars) {
                  //       for (long k = 0; k < K; k++) sums_of_x_of_beta[k + y_i * K] += x_values[s + i + k * R];
                  // }
            }
            //// (cut CG1: stock's beta_derivative.col(y_i - 1) += x_val.row(i), column by column: each column's run of the
            ////  chunk's rows read in place, the terms of every (k, class) sum added in the same order of i as before)
            if constexpr (beta_has_vars) {
                  for (long k = 0; k < K; k++) {
                        const double* const x_column = x_values + s + k * R;
                        double* const sums_of_column_k = sums_of_x_of_beta + k;
                        for (long i = 0; i < n; i++) {
                              sums_of_column_k[(static_cast<long>(y_seq[s + i]) - 1) * K] += x_column[i];
                        }
                  }
            }
            if constexpr (alpha_has_vars || beta_has_vars) {
                  //// (neg_softmax_lin = exp_lin.colwise() * -inv_sum_exp_lin, in exp_lin's place: times inv_sum_exp_lin,
                  ////  then its sign changed, the same numbers)
                  exp_lin.colwise() *= inv_sum_exp_lin;
                  exp_lin = -exp_lin;
                  if constexpr (alpha_has_vars) {
                        alpha_partials_of_neg_softmax += exp_lin.colwise().sum();
                  }
                  if constexpr (beta_has_vars) {
                        if constexpr (cg2_blocked_gemm) {
                              beta_partials_of_neg_softmax.noalias() += x_val.transpose() * exp_lin.matrix();
                        } else {
                              beta_partials_of_neg_softmax.noalias() += x_val.transpose().lazyProduct(exp_lin.matrix());
                        }
                  }
            }
      }
      //// (the loop of one row at a time this body replaces, kept)
      for (long s = 0; s < 0; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long i = s; i < s + n; i++) {
                  //// (Stan's lin = (x * beta).rowwise() + alpha', lin_max = lin.rowwise().maxCoeff())
                  for (long c = 0; c < C; c++) {
                        double xbeta_ic = 0.0;
                        for (long k = 0; k < K; k++) xbeta_ic += x_values[i + k * R] * beta_values[k + c * K];
                        lin[c] = xbeta_ic + alpha_values[c];
                  }
                  double lin_max_i = lin[0];
                  for (long c = 1; c < C; c++) {
                        if (lin[c] > lin_max_i) lin_max_i = lin[c];
                  }
                  //// (Stan's exp_lin = exp(lin - lin_max), inv_sum_exp_lin = 1 / exp_lin.rowwise().sum())
                  double sum_exp_lin_i = 0.0;
                  for (long c = 0; c < C; c++) {
                        exp_lin[c] = std::exp(lin[c] - lin_max_i);
                        sum_exp_lin_i += exp_lin[c];
                  }
                  const double inv_sum_exp_lin_i = 1 / sum_exp_lin_i;
                  const long y_i = static_cast<long>(y_seq[i]) - 1;
                  //// (Stan's logp = log(inv_sum_exp_lin).sum() - lin_max.sum(), then + lin(i, y_i - 1) for each row)
                  sum_of_log_inv_sum_exp_lin += std::log(inv_sum_exp_lin_i);
                  sum_of_lin_max += lin_max_i;
                  sum_of_lin_of_y += lin[y_i];
                  if constexpr (alpha_has_vars || beta_has_vars) {
                        for (long c = 0; c < C; c++) {
                              //// (Stan's neg_softmax_lin = exp_lin.colwise() * -inv_sum_exp_lin)
                              const double neg_softmax_ic = exp_lin[c] * -inv_sum_exp_lin_i;
                              if constexpr (alpha_has_vars) {
                                    sums_of_neg_softmax_of_alpha[c] += neg_softmax_ic;
                              }
                              if constexpr (beta_has_vars) {
                                    for (long k = 0; k < K; k++) {
                                          sums_of_neg_softmax_of_beta[k + c * K] += x_values[i + k * R] * neg_softmax_ic;
                                    }
                              }
                        }
                        if constexpr (alpha_has_vars) {
                              counts_of_the_classes[y_i] += 1;
                        }
                        if constexpr (beta_has_vars) {
                              for (long k = 0; k < K; k++) sums_of_x_of_beta[k + y_i * K] += x_values[i + k * R];
                        }
                  }
            }
      }
      double logp = sum_of_log_inv_sum_exp_lin - sum_of_lin_max;
      logp += sum_of_lin_of_y;
      if (!std::isfinite(logp)) {
            //// (Stan's checks of the weights, the intercept and x)
            stan::math::check_finite(function, "Weight vector", beta);
            stan::math::check_finite(function, "Intercept", alpha);
            stan::math::check_finite(function, "Matrix of independent variables", x);
      }
      //// (the small operands: alpha's C vars, then beta's K x C, each with the sum of its rows' partials)
      const long n_alpha = alpha_has_vars ? C : 0;
      const long n_beta = beta_has_vars ? KC : 0;
      return the_node_with_its_small_operands(logp, nullptr, 0, n_alpha + n_beta, [&](const long j) -> operand_run_by_chunks {
            if constexpr (alpha_has_vars) {
                  if (j < n_alpha) {
                        return a_var_with_the_sum_of_its_partials(alpha.data()[j].vi_,
                                                                  sums_of_neg_softmax_of_alpha[j] + counts_of_the_classes[j]);
                  }
            }
            if constexpr (beta_has_vars) {
                  const long b = j - n_alpha;
                  return a_var_with_the_sum_of_its_partials(beta.data()[b].vi_,
                                                            sums_of_neg_softmax_of_beta[b] + sums_of_x_of_beta[b]);
            }
            return operand_run_by_chunks();
      }, R, rows_of_a_chunk);

}

}  // namespace chunked_functions
}  // namespace nico
