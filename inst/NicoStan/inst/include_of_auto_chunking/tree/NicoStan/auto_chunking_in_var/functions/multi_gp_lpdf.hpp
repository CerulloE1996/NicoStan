#pragma once
//// multi_gp_lpdf, chunk by chunk (agent 103, 25 Nov; #2's A1 ruling of 21:44 and Enzo's words of 22:0x: inside each
//// chunk Stan's own maths only, no partial written by hand). Stock: stan/math/prim/prob/multi_gp_lpdf.hpp:
////   checks; ldlt_Sigma = make_ldlt_factor(Sigma), check_ldlt_factor; y.rows() == 0 -> 0;
////   lp += NEG_LOG_SQRT_TWO_PI y.size(); lp -= 0.5 log_determinant_ldlt(ldlt_Sigma) y.rows();
////   lp += 0.5 y.cols() sum(log(w)); lp -= 0.5 trace_gen_inv_quad_form_ldlt(w, ldlt_Sigma, y').
//// trace_gen_inv_quad_form_ldlt with w a column (prim/fun/trace_gen_inv_quad_form_ldlt.hpp:44) is
//// sum((B diag(w)) .* (Sigma^-1 B)) with B = y', that is sum_i w(i) trace_inv_quad_form_ldlt(Sigma, y.row(i)').
//// Here (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Sigma's values in one block of the store, chunk
//// by chunk; stock's checks on them; Eigen's own LDLT in place (agent 077); then, each in a nested autodiff under
//// inside_the_engine, Stan's own calls on the chunk's own new vars, grad(), each var's adj copied into the store:
////  (22:5x, #2's dedupe: 097's two routes now sit in functions/log_determinant_ldlt.hpp and
////   functions/trace_inv_quad_form_ldlt.hpp on 089's held factor, as log_determinant_ldlt_of_the_held_factor and
////   trace_inv_quad_form_ldlt_of_the_held_factor; the maths are the same)
////  - log_determinant_ldlt through agent 097's log_determinant_ldlt_held_once (its reverse Stan's
////    rev/fun/log_determinant_ldlt.hpp, Sigma's adjoints into Sigma's partials), times -0.5 y.rows();
////  - a chunk of whole rows of y and w: 0.5 y.cols() sum(log(w's rows)), and -0.5 sum_i w(i) q_i with
////    q_i = trace_inv_quad_form_ldlt(Sigma, y.row(i)') through agent 097's trace_inv_quad_form_ldlt_held_once (its
////    reverse Stan's rev/fun/trace_inv_quad_form_ldlt.hpp).
//// Terms summed in stock's order; one node an operand length (y, Sigma, w).
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_gp_lpdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_covar, typename T_w>
stan::return_type_t<T_y, T_covar, T_w> multi_gp_lpdf_by_chunks(const T_y& y,
                                                               const T_covar& Sigma,
                                                               const T_w& w) {

      namespace p103 = pieces_of_agent_103;
      using stan::math::include_summand;
      //// using new_vars = ::nico::auto_chunking::new_vars_of_a_chunk;
      static constexpr const char* function = "multi_gp_lpdf";
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool Sigma_has_vars = !stan::is_constant_all<T_covar>::value;
      constexpr bool w_has_vars = !stan::is_constant_all<T_w>::value;
      stan::math::check_size_match(function, "Size of random variable (rows y)", y.rows(), "Size of kernel scales (w)",
                                   w.size());
      stan::math::check_size_match(function, "Size of random variable", y.cols(), "rows of covariance parameter",
                                   Sigma.rows());
      stan::math::check_positive(function, "Kernel rows", Sigma.rows());
      stan::math::check_square(function, "Kernel", Sigma);
      const long n = static_cast<long>(y.rows());
      const long K = static_cast<long>(y.cols());
      const long R = n * K;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>());
      const long rows_of_y_in_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, K));
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, K));
      operand_run_by_chunks o[3] = {y_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    Sigma_has_vars ? one_operand_of_the_vars(K * K) : operand_run_by_chunks{},
                                    operand_of(w, n)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& Sigma_o = o[1];
      operand_run_by_chunks& w_o = o[2];
      double* const values = p103::values_and_nodes_of_a_matrix(Sigma, Sigma_o, rows_of_a_chunk);
      //// (stock's order: Sigma finite, symmetric; w positive finite; y finite; then the LDLT and its check)
      //// (stock's checks on the values in the blocks (the same numbers, before the LDLT), so a held matrix is never made
      ////  whole, design (B))
      if (!p103::values_are_finite(values, K * K)) {
            stan::math::check_finite(function, "Kernel", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(values, K, K));
      }
      if (!p103::values_are_symmetric(values, K)) {
            stan::math::check_symmetric(function, "Kernel", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(values, K, K));
      }
      bool w_checks = true;
      for (long s = 0; s < n; s += rows_of_a_chunk) {
            const long m = std::min(n - s, rows_of_a_chunk);
            fill_the_rows_of(w_o, w, s, m);
            for (long i = s; i < s + m; i++) {
                  const double w_i = w_o.value(i);
                  if (!(std::isfinite(w_i) && w_i > 0.0)) w_checks = false;
            }
      }
      if (!w_checks) stan::math::check_positive_finite(function, "Kernel scales", w);
      //// (y's values into a block and its nodes into its operand once, column-major, as stock's edge adds y's adjoints; a
      ////  held y read once in its store, design (B)); stock's check on the values in the block)
      double* const y_values = p103::values_and_nodes_of_a_matrix(y, y_o, rows_of_a_chunk);
      if (!p103::values_are_finite(y_values, R)) {
            stan::math::check_finite(function, "Random variable", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(y_values, n, K));
      }
      const held_factor_of_a_left_solve h = p103::held_ldlt_of_the_values(function, "LDLT_Factor of Sigma", values, K,
                                                                          rows_of_a_chunk);
      const long columns_of_the_inverse = std::min(K, columns_of_a_chunk);
      double* const work_of_the_inverse = ::nico::auto_chunking::numbers_of_the_evaluation(K * columns_of_the_inverse);
      double* const Sigma_adjoints = Sigma_has_vars ? Sigma_o.partials : nullptr;
      if (n == 0) return 0.0;
      double lp_constant = 0.0;
      double lp_of_Sigma = 0.0;
      double lp_of_w = 0.0;
      double lp_of_the_rows = 0.0;
      if constexpr (include_summand<propto>::value) {
            lp_constant = stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(R);
      }
      const Eigen::Map<Eigen::Matrix<double, -1, -1>> Sigma_factor(h.factor, K, K);
      //// (cut MG5: direct chunked LDLT log-det + BLAS3 TRSM via solve_in_place_by_the_ldlt_of_a_block on K x m
      ////  for both log_det and quadratic form + BLAS3 GEMM for Sigma_adjoints; zero nested_rev_autodiff. Original
      ////  nested_rev_autodiff path preserved below)
      constexpr bool mg4_number_callbacks = true;
      if constexpr (include_summand<propto, T_covar>::value) {
            if constexpr (mg4_number_callbacks) {
                  const double log_det = Sigma_factor.diagonal().array().log().sum();
                  lp_of_Sigma = -0.5 * log_det * static_cast<double>(n);
                  if constexpr (Sigma_has_vars) {
                        const double coef_S = -0.5 * static_cast<double>(n);
                        for (long c0 = 0; c0 < K; c0 += columns_of_the_inverse) {
                              const long m = std::min(K - c0, columns_of_the_inverse);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_c(work_of_the_inverse, K, m);
                              inv_c.setZero();
                              for (long jj = 0; jj < m; jj++) inv_c(c0 + jj, jj) = 1.0;
                              solve_in_place_by_the_ldlt_of_a_block(Sigma_factor, h.transpositions, inv_c);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(Sigma_adjoints + c0 * K, K, m).noalias() += coef_S * inv_c;
                        }
                  }
            } else {
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        return -0.5
                               * log_determinant_ldlt_of_the_held_factor(h, Sigma_adjoints, work_of_the_inverse,
                                                                         columns_of_the_inverse)
                               * static_cast<double>(n);
                  });
                  lp_of_Sigma = lp_v.val();
                  lp_v.grad();
            }
      }
      double* const a_solve_b = ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_y_in_a_chunk);
      double* const scaled_a_solve_b
          = Sigma_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(K * rows_of_y_in_a_chunk) : nullptr;
      if constexpr (mg4_number_callbacks) {
            for (long s = 0; s < n; s += rows_of_y_in_a_chunk) {
                  const long m = std::min(n - s, rows_of_y_in_a_chunk);
                  fill_the_rows_of(w_o, w, s, m);
                  if constexpr (include_summand<propto, T_w>::value) {
                        double sum_of_the_logs = 0.0;
                        for (long j = 0; j < m; j++) sum_of_the_logs += stan::math::log(w_o.value(s + j));
                        lp_of_w += 0.5 * static_cast<double>(K) * sum_of_the_logs;
                  }
                  if constexpr (include_summand<propto, T_y, T_w, T_covar>::value) {
                        for (long j = 0; j < m; j++) {
                              double* const x_j = a_solve_b + j * K;
                              for (long c = 0; c < K; c++) x_j[c] = y_values[(s + j) + c * n];
                        }
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> X_blk(a_solve_b, K, m);
                        solve_in_place_by_the_ldlt_of_a_block(Sigma_factor, h.transpositions, X_blk);
                        double trace_of_the_rows = 0.0;
                        for (long j = 0; j < m; j++) {
                              const double w_j = w_o.value(s + j);
                              const double* const x_j = a_solve_b + j * K;
                              double q_j = 0.0;
                              for (long c = 0; c < K; c++) q_j += y_values[(s + j) + c * n] * x_j[c];
                              trace_of_the_rows += w_j * q_j;
                              const double q_adj = -0.5 * w_j;
                              if constexpr (w_has_vars) {
                                    const double w_log_part
                                        = include_summand<propto, T_w>::value ? ((0.5 * static_cast<double>(K)) / w_j) : 0.0;
                                    w_o.take_the_partial(s + j, w_log_part - 0.5 * q_j);
                              }
                              if constexpr (y_has_vars) {
                                    const double two_q_adj = 2.0 * q_adj;
                                    for (long c = 0; c < K; c++) y_o.partials[(s + j) + c * n] += two_q_adj * x_j[c];
                              }
                              if constexpr (Sigma_has_vars) {
                                    for (long c = 0; c < K; c++) scaled_a_solve_b[j * K + c] = q_adj * x_j[c];
                              }
                        }
                        lp_of_the_rows += -0.5 * trace_of_the_rows;
                        if constexpr (Sigma_has_vars) {
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(Sigma_adjoints, K, K).noalias()
                                  -= Eigen::Map<const Eigen::Matrix<double, -1, -1>>(scaled_a_solve_b, K, m)
                                     * X_blk.transpose();
                        }
                  } else if constexpr (w_has_vars) {
                        for (long j = 0; j < m; j++) {
                              w_o.take_the_partial(s + j, (0.5 * static_cast<double>(K)) / w_o.value(s + j));
                        }
                  }
            }
      }
      if constexpr (!mg4_number_callbacks) {
      //// (the chunk's new vars of w: one room of the store, taken once, reused for every chunk, as
      ////  categorical_logit_lpmf.hpp:134-135; y is read where its values are held, never new vars of y)
      stan::math::var* const W
          = w_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_y_in_a_chunk))
                       : nullptr;
      //// (cut MG3: the chunk's m q vars kept in one room, and the K x m block of AsolveB columns times each q's adjoint
      ////  in a second, both made once here; after the chunk's grad() Sigma's adjoints take stock's one product
      ////  (trace_gen_inv_quad_form_ldlt: AsolveB D AsolveB^T) over the chunk, not a K x K update a row)
      stan::math::var* const Q
          = Sigma_has_vars ? reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(rows_of_y_in_a_chunk))
                           : nullptr;
      for (long s = 0; s < n; s += rows_of_y_in_a_chunk) {
            const long m = std::min(n - s, rows_of_y_in_a_chunk);
            fill_the_rows_of(w_o, w, s, m);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            //// new_vars W(w_has_vars ? m : 0);
            //// for (long j = 0; j < static_cast<long>(W.size()); j++) new (&W.coeffRef(j)) stan::math::var(w_o.value(s + j));
            if constexpr (w_has_vars) {
                  for (long j = 0; j < m; j++) new (W + j) stan::math::var(w_o.value(s + j));
            }
            double value_of_w = 0.0;
            double value_of_the_rows = 0.0;
            stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_w = 0.0;
                  stan::math::var lp_rows = 0.0;
                  if constexpr (include_summand<propto, T_w>::value) {
                        //// (Stan's log of each of the chunk's m weights, summed one at a go, as multi_gp_cholesky_lpdf.hpp
                        ////  does: no vector of m and no copy of it onto the arena)
                        if constexpr (w_has_vars) {
                              //// lp_w = (0.5 * static_cast<double>(K)) * stan::math::sum(stan::math::log(W));
                              stan::math::var sum_of_the_logs = 0.0;
                              for (long j = 0; j < m; j++) sum_of_the_logs += stan::math::log(W[j]);
                              lp_w = (0.5 * static_cast<double>(K)) * sum_of_the_logs;
                        } else {
                              lp_w = (0.5 * static_cast<double>(K))
                                     * stan::math::sum(stan::math::log(values_of_the_chunk(w_o, w, s, m).matrix()));
                        }
                  }
                  if constexpr (include_summand<propto, T_y, T_w, T_covar>::value) {
                        stan::math::var trace_of_the_rows = 0.0;
                        for (long j = 0; j < m; j++) {
                              //// (row s + j of y: element (s + j, c) at y_values[(s + j) + c n], a stride of n; its
                              ////  adjoints go to y's partials at the same places)
                              double* const y_adjoints = y_has_vars ? y_o.partials + (s + j) : nullptr;
                              //// (cut MG3: Sigma's adjoints left to the chunk's one product after grad(); q kept)
                              const stan::math::var q = trace_inv_quad_form_ldlt_of_the_held_factor_of_numbers(h,
                                                                                                              nullptr,
                                                                                                              y_values + (s + j),
                                                                                                              y_adjoints,
                                                                                                              n,
                                                                                                              a_solve_b + j * K);
                              if constexpr (Sigma_has_vars) new (Q + j) stan::math::var(q);
                              if constexpr (w_has_vars) {
                                    //// trace_of_the_rows += W.coeff(j) * q;
                                    trace_of_the_rows += W[j] * q;
                              } else {
                                    trace_of_the_rows += w_o.value(s + j) * q;
                              }
                        }
                        lp_rows = -0.5 * trace_of_the_rows;
                  }
                  value_of_w = lp_w.val();
                  value_of_the_rows = lp_rows.val();
                  return lp_w + lp_rows;
            });
            lp_of_w += value_of_w;
            lp_of_the_rows += value_of_the_rows;
            //// (y's partials of these rows are written by the trace's nodes during this grad())
            lp_v.grad();
            //// (cut MG3: Sigma.adj -= AsolveB diag(q adjoints) AsolveB^T over the chunk's m columns, stock's product of
            ////  trace_gen_inv_quad_form_ldlt by chunks; each row's term the (-adj h) h^T its node made before)
            if constexpr (Sigma_has_vars && include_summand<propto, T_y, T_w, T_covar>::value) {
                  for (long j = 0; j < m; j++) {
                        const double q_adjoint = Q[j].adj();
                        for (long k = 0; k < K; k++) scaled_a_solve_b[j * K + k] = q_adjoint * a_solve_b[j * K + k];
                  }
                  Eigen::Map<Eigen::Matrix<double, -1, -1>>(Sigma_adjoints, K, K).noalias()
                      -= Eigen::Map<const Eigen::Matrix<double, -1, -1>>(scaled_a_solve_b, K, m)
                         * Eigen::Map<const Eigen::Matrix<double, -1, -1>>(a_solve_b, K, m).transpose();
            }
            if constexpr (w_has_vars) {
                  //// for (long j = 0; j < m; j++) w_o.take_the_partial(s + j, W.coeff(j).adj());
                  for (long j = 0; j < m; j++) w_o.take_the_partial(s + j, W[j].adj());
            }
      }
      }
      const double lp = lp_constant + lp_of_Sigma + lp_of_w + lp_of_the_rows;
      const long rows[3] = {R, K * K, n};
      return p103::value_and_nodes_of_the_density(lp, o, rows, 3);

}

}  // namespace chunked_functions
}  // namespace nico
