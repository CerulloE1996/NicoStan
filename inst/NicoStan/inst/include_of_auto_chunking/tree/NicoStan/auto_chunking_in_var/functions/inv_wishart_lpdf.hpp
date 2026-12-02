#pragma once
//// inv_wishart_lpdf, chunk by chunk (agent 103, 25 Nov; #2's A1 ruling of 21:44 and Enzo's words of 22:0x: inside each
//// chunk Stan's own maths only, no partial written by hand). Stock: stan/math/prim/prob/inv_wishart_lpdf.hpp:
////   checks (sizes, square, nu > k - 1, W and S symmetric, their LDLT factors);
////   lp -= lmgamma(k, nu / 2); lp += nu / 2 log_determinant_ldlt(ldlt_S); lp -= (nu + k + 1) / 2 log_determinant_ldlt(ldlt_W);
////   lp -= 0.5 trace(mdivide_left_ldlt(ldlt_W, S)); lp -= nu k HALF_LOG_TWO (each when not dropped).
//// Here (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): W's and S's values each in one block of the store,
//// chunk by chunk; stock's checks on them; Eigen's own LDLT of each in place (agent 077's ldlt_in_place_of_a_block);
//// then, each in a nested autodiff under inside_the_engine, Stan's own calls on the chunk's own new vars, grad(), each
//// var's adj copied into the operand store:
////  - nu a var of its own: stock's lmgamma, the two log_determinant_ldlt terms through agent 097's
////    log_determinant_ldlt_held_once (reverse: Stan's rev/fun/log_determinant_ldlt.hpp, the adjoints of W and S into
////    their partials), and - nu k HALF_LOG_TWO;
////  - a chunk of S's columns as new vars: X = mdivide_left_ldlt(ldlt_W, the columns) through agent 097's
////    mdivide_left_ldlt_of_a_block_held_once (reverse: Stan's rev/fun/mdivide_left_ldlt.hpp, W's adjoints into W's
////    partials), the chunk's part of trace(X) (X's rows of the chunk's columns), times -0.5.
//// Terms summed in stock's order; one node an operand length (W, S, nu).
//// (22:5x, #2's dedupe: 097's routes now sit on 089's held factor, as log_determinant_ldlt_of_the_held_factor
////  (functions/log_determinant_ldlt.hpp) and mdivide_left_ldlt_of_a_block_of_the_held_factor (089's
////  functions/solve_of_a_column_through_a_factor_held_once.hpp); the maths are the same)
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inv_wishart_lpdf_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> inv_wishart_lpdf_by_chunks(const T_y& W,
                                                                    const T_dof& nu,
                                                                    const T_scale& S) {

      namespace p103 = pieces_of_agent_103;
      using stan::math::include_summand;
      static constexpr const char* function = "inv_wishart_lpdf";
      constexpr bool W_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool S_has_vars = !stan::is_constant_all<T_scale>::value;
      using nu_t = std::conditional_t<nu_has_vars, stan::math::var, double>;
      stan::math::check_size_match(function, "Rows of random variable", W.rows(), "columns of scale parameter",
                                   S.rows());
      stan::math::check_square(function, "random variable", W);
      stan::math::check_square(function, "scale parameter", S);
      const long k = static_cast<long>(S.rows());
      stan::math::check_greater(function, "Degrees of freedom parameter", nu, k - 1);
      const long R = k * k;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>());
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, k));
      operand_run_by_chunks o[3] = {W_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    S_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    operand_of(nu, 1)};
      operand_run_by_chunks& W_o = o[0];
      operand_run_by_chunks& S_o = o[1];
      operand_run_by_chunks& nu_o = o[2];
      double* const W_values = p103::values_and_nodes_of_a_matrix(W, W_o, rows_of_a_chunk);
      double* const S_values = p103::values_and_nodes_of_a_matrix(S, S_o, rows_of_a_chunk);
      //// (stock's checks on the values in the blocks (the same numbers, before the LDLTs), so a held W or S is never made
      ////  whole, design (B))
      if (!p103::values_are_symmetric(W_values, k)) {
            stan::math::check_symmetric(function, "random variable", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(W_values, k, k));
      }
      if (!p103::values_are_symmetric(S_values, k)) {
            stan::math::check_symmetric(function, "scale parameter", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(S_values, k, k));
      }
      const held_factor_of_a_left_solve hW = p103::held_ldlt_of_the_values(
          function, "LDLT_Factor of random variable", W_values, k, rows_of_a_chunk);
      const held_factor_of_a_left_solve hS = p103::held_ldlt_of_the_values(
          function, "LDLT_Factor of scale parameter", S_values, k, rows_of_a_chunk);
      //// (the working numbers of the held routes, one block of the store: K x columns for A^-1's columns, and
      ////  2 K x columns for mdivide_left_ldlt's adjB and res)
      const long columns_of_the_work = std::min(k, columns_of_a_chunk);
      double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(2 * k * columns_of_the_work);
      double* const W_adjoints = W_has_vars ? W_o.partials : nullptr;
      double* const S_adjoints = S_has_vars ? S_o.partials : nullptr;
      const double nu_val = stan::math::value_of(nu);
      double t_lmgamma = 0.0;
      double t_of_S = 0.0;
      double t_of_W = 0.0;
      double t_of_the_trace = 0.0;
      double t_of_nu = 0.0;
      double d_nu = 0.0;
      //// (cut IWS3: Stan's rev/fun/lmgamma.hpp:18-21 + rev/fun/log_determinant_ldlt.hpp:33-36 +
      ////  rev/fun/mdivide_left_ldlt.hpp:46-49 + rev/fun/trace.hpp:29 callbacks on doubles using BLAS3 TRSM
      ////  (solve_in_place_by_the_ldlt_of_a_block on k x m) + BLAS3 GEMM, sharing W^{-1} between log_det and trace;
      ////  zero nested_rev_autodiff. Original nested_rev_autodiff path preserved in else)
      constexpr bool iws3_number_callbacks = true;
      if constexpr (iws3_number_callbacks) {
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> W_factor(hW.factor, k, k);
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> S_factor(hS.factor, k, k);
            if constexpr (include_summand<propto, T_dof>::value) {
                  t_lmgamma = -stan::math::lmgamma(static_cast<int>(k), 0.5 * nu_val);
                  if constexpr (nu_has_vars) {
                        double deriv = 0.0;
                        for (int i = 1; i < static_cast<int>(k) + 1; i++) {
                              deriv += stan::math::digamma(0.5 * nu_val + (1.0 - i) / 2.0);
                        }
                        d_nu -= 0.5 * deriv;
                  }
            }
            if constexpr (include_summand<propto, T_dof, T_scale>::value) {
                  const double log_det_S = S_factor.diagonal().array().log().sum();
                  t_of_S = 0.5 * nu_val * log_det_S;
                  if constexpr (nu_has_vars) d_nu += 0.5 * log_det_S;
                  if constexpr (S_has_vars) {
                        const double coef_S = 0.5 * nu_val;
                        for (long c0 = 0; c0 < k; c0 += columns_of_the_work) {
                              const long m = std::min(k - c0, columns_of_the_work);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_blk(work, k, m);
                              inv_blk.setZero();
                              for (long j = 0; j < m; j++) inv_blk(c0 + j, j) = 1.0;
                              solve_in_place_by_the_ldlt_of_a_block(S_factor, hS.transpositions, inv_blk);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(S_adjoints + c0 * k, k, m).noalias() += coef_S * inv_blk;
                        }
                  }
            }
            if constexpr (include_summand<propto, T_y, T_dof, T_scale>::value) {
                  const double log_det_W = W_factor.diagonal().array().log().sum();
                  t_of_W = -(0.5 * (nu_val + static_cast<double>(k) + 1.0) * log_det_W);
                  if constexpr (nu_has_vars) d_nu -= 0.5 * log_det_W;
                  if constexpr (W_has_vars && !include_summand<propto, T_y, T_scale>::value) {
                        const double coef_W = -0.5 * (nu_val + static_cast<double>(k) + 1.0);
                        for (long c0 = 0; c0 < k; c0 += columns_of_the_work) {
                              const long m = std::min(k - c0, columns_of_the_work);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_blk(work, k, m);
                              inv_blk.setZero();
                              for (long j = 0; j < m; j++) inv_blk(c0 + j, j) = 1.0;
                              solve_in_place_by_the_ldlt_of_a_block(W_factor, hW.transpositions, inv_blk);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(W_adjoints + c0 * k, k, m).noalias() += coef_W * inv_blk;
                        }
                  }
            }
            if constexpr (include_summand<propto, T_dof, T_scale>::value) {
                  t_of_nu = -(nu_val * static_cast<double>(k) * stan::math::HALF_LOG_TWO);
                  if constexpr (nu_has_vars) d_nu -= static_cast<double>(k) * stan::math::HALF_LOG_TWO;
            }
            if constexpr (include_summand<propto, T_y, T_scale>::value) {
                  double* const res_buf = work;
                  double* const adj_b_buf = work + k * columns_of_the_work;
                  for (long c0 = 0; c0 < k; c0 += columns_of_the_work) {
                        const long m = std::min(k - c0, columns_of_the_work);
                        for (long j = 0; j < m; j++) {
                              double* const res_col = res_buf + j * k;
                              for (long i = 0; i < k; i++) {
                                    res_col[i] = S_o.reads_the_block ? S_o.block_values[i + (c0 + j) * k]
                                                                     : stan::math::value_of(S.coeff(i, c0 + j));
                              }
                        }
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> res_mat(res_buf, k, m);
                        solve_in_place_by_the_ldlt_of_a_block(W_factor, hW.transpositions, res_mat);
                        double trace_of_the_chunk = 0.0;
                        for (long j = 0; j < m; j++) trace_of_the_chunk += res_buf[j * k + (c0 + j)];
                        t_of_the_trace += -0.5 * trace_of_the_chunk;
                        if constexpr (W_has_vars || S_has_vars) {
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> adj_mat(adj_b_buf, k, m);
                              adj_mat.setZero();
                              for (long j = 0; j < m; j++) adj_mat(c0 + j, j) = -0.5;
                              solve_in_place_by_the_ldlt_of_a_block(W_factor, hW.transpositions, adj_mat);
                              if constexpr (S_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(S_o.partials + c0 * k, k, m).noalias() += adj_mat;
                              }
                              if constexpr (W_has_vars) {
                                    if constexpr (include_summand<propto, T_y, T_dof, T_scale>::value) {
                                          Eigen::Map<Eigen::Matrix<double, -1, -1>>(W_adjoints + c0 * k, k, m).noalias()
                                              += (nu_val + static_cast<double>(k) + 1.0) * adj_mat;
                                    }
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(W_adjoints, k, k).noalias()
                                        -= adj_mat * res_mat.transpose();
                              }
                        }
                  }
            }
      } else {
      {
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            nu_t nu_v = nu_val;
            stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var a = 0.0;
                  stan::math::var b = 0.0;
                  stan::math::var c = 0.0;
                  stan::math::var e = 0.0;
                  if constexpr (include_summand<propto, T_dof>::value) {
                        a = -stan::math::lmgamma(static_cast<int>(k), 0.5 * nu_v);
                  }
                  if constexpr (include_summand<propto, T_dof, T_scale>::value) {
                        b = 0.5 * nu_v * log_determinant_ldlt_of_the_held_factor(hS, S_adjoints, work, columns_of_the_work);
                  }
                  if constexpr (include_summand<propto, T_y, T_dof, T_scale>::value) {
                        c = -(0.5 * (nu_v + static_cast<double>(k) + 1.0)
                              * log_determinant_ldlt_of_the_held_factor(hW, W_adjoints, work, columns_of_the_work));
                  }
                  if constexpr (include_summand<propto, T_dof, T_scale>::value) {
                        e = -(nu_v * static_cast<double>(k) * stan::math::HALF_LOG_TWO);
                  }
                  t_lmgamma = a.val();
                  t_of_S = b.val();
                  t_of_W = c.val();
                  t_of_nu = e.val();
                  return a + b + c + e;
            });
            lp_v.grad();
            if constexpr (nu_has_vars) d_nu += nu_v.adj();
      }
      if constexpr (include_summand<propto, T_y, T_scale>::value) {
                  double* const B_values = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
                  double* const B_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
                  stan::math::var* const x_room = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk));
                  for (long c0 = 0; c0 < k; c0 += columns_of_a_chunk) {
                        const long m = std::min(k - c0, columns_of_a_chunk);
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        for (long j = 0; j < m; j++) {
                              for (long i = 0; i < k; i++) {
                                    const double S_ij = S_o.reads_the_block ? S_o.block_values[i + (c0 + j) * k]
                                                                            : stan::math::value_of(S.coeff(i, c0 + j));
                                    B_values[j * k + i] = S_ij;
                              }
                        }
                        stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                              const stan::math::var* const X = mdivide_left_ldlt_of_a_block_of_numbers_of_the_held_factor(hW, W_adjoints, B_values, S_has_vars ? B_adjoints : nullptr, m, work, x_room);
                              stan::math::var trace_of_the_chunk = 0.0;
                              for (long j = 0; j < m; j++) trace_of_the_chunk += X[j * k + (c0 + j)];
                              return -(0.5 * trace_of_the_chunk);
                        });
                        t_of_the_trace += lp_v.val();
                        lp_v.grad();
                        if constexpr (S_has_vars) {
                              for (long j = 0; j < m; j++) {
                                    for (long i = 0; i < k; i++) S_o.partials[i + (c0 + j) * k] += B_adjoints[j * k + i];
                              }
                        }
                  }
      }
      }
      if constexpr (nu_has_vars) nu_o.take_the_partial(0, d_nu);
      const double lp = t_lmgamma + t_of_S + t_of_W + t_of_the_trace + t_of_nu;
      const long rows[3] = {R, R, 1};
      return p103::value_and_nodes_of_the_density(lp, o, rows, 3);

}

}  // namespace chunked_functions
}  // namespace nico
