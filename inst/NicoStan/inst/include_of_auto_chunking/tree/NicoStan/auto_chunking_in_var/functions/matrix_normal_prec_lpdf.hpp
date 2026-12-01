#pragma once
//// matrix_normal_prec_lpdf, chunk by chunk (agent 103, 25 Nov; #2's A1 ruling of 21:44 and Enzo's words of 22:0x:
//// inside each chunk Stan's own maths only, no partial written by hand). Stock: stan/math/prim/prob/
//// matrix_normal_prec_lpdf.hpp (y and Mu N x P, Sigma N x N, D P x P):
////   checks; lp += NEG_LOG_SQRT_TWO_PI P N; lp += log_determinant_ldlt(ldlt_Sigma) (0.5 N);
////   lp += log_determinant_ldlt(ldlt_D) (0.5 P); lp -= 0.5 trace_gen_quad_form(D, Sigma, subtract(y, Mu)).
//// trace_gen_quad_form(D, A, B) = trace(D B' A B) = sum over blocks I, J of A's rows and columns and blocks Pb, Qb of
//// D's rows and columns of trace(D[Pb, Qb] B[I, Qb]' A[I, J] B[J, Pb]); each term reads only its own four blocks.
//// Here (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562): Sigma's and D's values each in one block of the
//// store, chunk by chunk; stock's checks on them; Eigen's own LDLT of each in place (agent 077); then, each in a nested
//// autodiff under inside_the_engine, Stan's own calls on the chunk's own new vars, grad(), each var's adj added into
//// the operand store:
////  (22:5x, #2's dedupe: 097's route now sits in functions/log_determinant_ldlt.hpp on 089's held factor, as
////   log_determinant_ldlt_of_the_held_factor; the maths are the same)
////  - the two log determinants through agent 097's log_determinant_ldlt_held_once (reverse: Stan's
////    rev/fun/log_determinant_ldlt.hpp), times 0.5 N and 0.5 P;
////  - the trace (cut MN5): stock's trace_gen_quad_form(D, Sigma, subtract(y, Mu)) of rev/fun/trace_gen_quad_form.hpp,
////    by column blocks whose width comes from the calculator's chunk length (trace_forms_by_blocks::columns_of_a_block);
////    its forward and stock's computeAdjoints (:45-60), each room of the store taken once before the blocks.
//// Terms summed in stock's order; one node an operand length (y, Mu, Sigma, D).
#include <NicoStan/auto_chunking_in_var/functions/lkj_corr_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_normal_prec_lpdf_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/trace_gen_quad_form.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/prim/fun/trace.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_Mu, typename T_Sigma, typename T_D>
stan::return_type_t<T_y, T_Mu, T_Sigma, T_D> matrix_normal_prec_lpdf_by_chunks(const T_y& y,
                                                                               const T_Mu& Mu,
                                                                               const T_Sigma& Sigma,
                                                                               const T_D& D) {

      namespace p103 = pieces_of_agent_103;
      using stan::math::include_summand;
      static constexpr const char* function = "matrix_normal_prec_lpdf";
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool Mu_has_vars = !stan::is_constant_all<T_Mu>::value;
      constexpr bool Sigma_has_vars = !stan::is_constant_all<T_Sigma>::value;
      constexpr bool D_has_vars = !stan::is_constant_all<T_D>::value;
      using y_t = std::conditional_t<y_has_vars, stan::math::var, double>;
      using Mu_t = std::conditional_t<Mu_has_vars, stan::math::var, double>;
      using Sigma_t = std::conditional_t<Sigma_has_vars, stan::math::var, double>;
      using D_t = std::conditional_t<D_has_vars, stan::math::var, double>;
      const long N = static_cast<long>(y.rows());
      const long P = static_cast<long>(y.cols());
      const long total = N * N + 2 * N * P + P * P;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(total, bytes_of_a_row_of<T_y>());
      operand_run_by_chunks o[4] = {y_has_vars ? one_operand_of_the_vars(N * P) : operand_run_by_chunks{},
                                    Mu_has_vars ? one_operand_of_the_vars(N * P) : operand_run_by_chunks{},
                                    Sigma_has_vars ? one_operand_of_the_vars(N * N) : operand_run_by_chunks{},
                                    D_has_vars ? one_operand_of_the_vars(P * P) : operand_run_by_chunks{}};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& Mu_o = o[1];
      operand_run_by_chunks& Sigma_o = o[2];
      operand_run_by_chunks& D_o = o[3];
      //// (stock's checks in stock's order: Sigma, its LDLT; D, its LDLT; the sizes; Mu and y finite)
      stan::math::check_positive(function, "Sigma rows", Sigma.rows());
      stan::math::check_square(function, "Sigma", Sigma);
      double* const Sigma_values = p103::values_and_nodes_of_a_matrix(Sigma, Sigma_o, rows_of_a_chunk);
      const long NS = static_cast<long>(Sigma.rows());
      //// (stock's checks on the values in the blocks (the same numbers, before the LDLTs), so a held matrix is never made
      ////  whole, design (B))
      if (!p103::values_are_finite(Sigma_values, NS * NS)) {
            stan::math::check_finite(function, "Sigma", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(Sigma_values, NS, NS));
      }
      if (!p103::values_are_symmetric(Sigma_values, NS)) {
            stan::math::check_symmetric(function, "Sigma", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(Sigma_values, NS, NS));
      }
      const long cS = std::max(1L, rows_of_a_chunk / std::max(1L, NS));
      const held_factor_of_a_left_solve hS
          = p103::held_ldlt_of_the_values(function, "LDLT_Factor of Sigma", Sigma_values, NS, rows_of_a_chunk);
      const long columns_of_S = std::min(NS, cS);
      double* const work_of_S = ::nico::auto_chunking::numbers_of_the_evaluation(NS * columns_of_S);
      stan::math::check_positive(function, "D rows", D.rows());
      stan::math::check_square(function, "D", D);
      double* const D_values = p103::values_and_nodes_of_a_matrix(D, D_o, rows_of_a_chunk);
      const long ND = static_cast<long>(D.rows());
      if (!p103::values_are_finite(D_values, ND * ND)) {
            stan::math::check_finite(function, "D", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(D_values, ND, ND));
      }
      if (!p103::values_are_symmetric(D_values, ND)) {
            stan::math::check_symmetric(function, "D", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(D_values, ND, ND));
      }
      const long cD = std::max(1L, rows_of_a_chunk / std::max(1L, ND));
      const held_factor_of_a_left_solve hD
          = p103::held_ldlt_of_the_values(function, "LDLT_Factor of D", D_values, ND, rows_of_a_chunk);
      const long columns_of_D = std::min(ND, cD);
      double* const work_of_D = ::nico::auto_chunking::numbers_of_the_evaluation(ND * columns_of_D);
      stan::math::check_size_match(function, "Rows of random variable", y.rows(), "Rows of location parameter",
                                   Mu.rows());
      stan::math::check_size_match(function, "Columns of random variable", y.cols(), "Columns of location parameter",
                                   Mu.cols());
      stan::math::check_size_match(function, "Rows of random variable", y.rows(), "Rows of Sigma", Sigma.rows());
      stan::math::check_size_match(function, "Columns of random variable", y.cols(), "Rows of D", D.rows());
      //// (Mu and y: their nodes into their operands, partials zeroed, chunk by chunk; their values checked in place)
      double* const Mu_values = p103::values_and_nodes_of_a_matrix(Mu, Mu_o, rows_of_a_chunk);
      if (!p103::values_are_finite(Mu_values, N * P)) {
            stan::math::check_finite(function, "Location parameter", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(Mu_values, N, P));
      }
      double* const y_values = p103::values_and_nodes_of_a_matrix(y, y_o, rows_of_a_chunk);
      if (!p103::values_are_finite(y_values, N * P)) {
            stan::math::check_finite(function, "Random variable", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(y_values, N, P));
      }
      double lp_constant = 0.0;
      double lp_of_Sigma = 0.0;
      double lp_of_D = 0.0;
      double lp_of_the_trace = 0.0;
      if constexpr (include_summand<propto>::value) {
            lp_constant = stan::math::NEG_LOG_SQRT_TWO_PI * static_cast<double>(P) * static_cast<double>(N);
      }
      if constexpr (include_summand<propto, T_Sigma>::value) {
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  return log_determinant_ldlt_of_the_held_factor(hS, Sigma_has_vars ? Sigma_o.partials : nullptr,
                                                                 work_of_S, columns_of_S)
                         * (0.5 * static_cast<double>(N));
            });
            lp_of_Sigma = lp_v.val();
            lp_v.grad();
      }
      if constexpr (include_summand<propto, T_D>::value) {
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  return log_determinant_ldlt_of_the_held_factor(hD, D_has_vars ? D_o.partials : nullptr, work_of_D,
                                                                 columns_of_D)
                         * (0.5 * static_cast<double>(P));
            });
            lp_of_D = lp_v.val();
            lp_v.grad();
      }
      //// (cut MN5, cdb946f3's design: stock's lp -= 0.5 trace_gen_quad_form(D, Sigma, subtract(y, Mu)), the
      ////  Eigen-of-vars overload of stock rev/fun/trace_gen_quad_form.hpp. Forward: B = y - Mu, stock subtract's values,
      ////  then stock prim's (B D^T).cwiseProduct(Sigma B).sum(), by column blocks. Partials: stock's computeAdjoints
      ////  (:45-60) with the trace's adjoint -0.5 per unit of lp: B.adj = Sigma (B D) + (Sigma^T B) D^T, to y (+) and Mu
      ////  (-) as stock subtract's reverse; Sigma.adj = B (B D)^T; D.adj = B^T (Sigma^T B). Each room of the store taken
      ////  once before the column blocks; the one node multiplies the partials by its adjoint)
      if constexpr (include_summand<propto, T_y, T_Mu, T_Sigma, T_D>::value) {
            namespace tb = trace_forms_by_blocks;
            const long columns = tb::columns_of_a_block(rows_of_a_chunk, std::max(N, P));
            const long working = std::max(1L, std::max(N, P) * columns);
            double* const B_values = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, N * P));
            ::nico::auto_chunking::for_each_chunk(N * P, [&](const long s, const long len) {
                  for (long k = s; k < s + len; k++) B_values[k] = y_values[k] - Mu_values[k];
            });
            double* const work_1 = ::nico::auto_chunking::numbers_of_the_evaluation(working);
            double* const work_2 = ::nico::auto_chunking::numbers_of_the_evaluation(working);
            const tb::const_block_t Sigma_v(Sigma_values, N, N);
            const tb::const_block_t D_v(D_values, P, P);
            const tb::const_block_t B_v(B_values, N, P);
            //// (stock prim: (B D^T).cwiseProduct(A B).sum(), the column blocks in order)
            double trace_value = 0.0;
            for (long c0 = 0; c0 < P; c0 += columns) {
                  const long m = std::min(P - c0, columns);
                  tb::block_t BDT(work_1, N, m);
                  tb::block_t AB(work_2, N, m);
                  block_of_B_times_D<true>(B_v, D_v, BDT, c0, m);
                  AB.noalias() = Sigma_v * B_v.middleCols(c0, m);
                  trace_value += BDT.cwiseProduct(AB).sum();
            }
            lp_of_the_trace = -(0.5 * trace_value);
            if constexpr (y_has_vars || Mu_has_vars || Sigma_has_vars || D_has_vars) {
                  //// (stock: AtB = A^T B, once)
                  double* const AtB_values = ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, N * P));
                  tb::block_t AtB(AtB_values, N, P);
                  for (long c0 = 0; c0 < P; c0 += columns) {
                        const long m = std::min(P - c0, columns);
                        AtB.middleCols(c0, m).noalias() = Sigma_v.transpose() * B_v.middleCols(c0, m);
                  }
                  double* const Sigma_sum = Sigma_has_vars ? ::nico::auto_chunking::numbers_of_the_evaluation(std::max(1L, N * N)) : nullptr;
                  if constexpr (Sigma_has_vars) {
                        tb::zeros_by_chunks(Sigma_sum, N * N, rows_of_a_chunk);
                  }
                  for (long c0 = 0; c0 < P; c0 += columns) {
                        const long m = std::min(P - c0, columns);
                        //// (stock: BD = B D, its block of columns)
                        tb::block_t BD(work_1, N, m);
                        BD.noalias() = B_v * D_v.middleCols(c0, m);
                        if constexpr (y_has_vars || Mu_has_vars) {
                              //// (stock: B.adj += adj (A BD + AtB D^T), its block of columns; subtract's reverse to y and Mu)
                              tb::block_t W(work_2, N, m);
                              W.noalias() = Sigma_v * BD;
                              W.noalias() += AtB * D_v.middleRows(c0, m).transpose();
                              for (long j = 0; j < m; j++) {
                                    for (long i = 0; i < N; i++) {
                                          const long k = i + (c0 + j) * N;
                                          if constexpr (y_has_vars) y_o.partials[k] += -0.5 * W(i, j);
                                          if constexpr (Mu_has_vars) Mu_o.partials[k] -= -0.5 * W(i, j);
                                    }
                              }
                        }
                        if constexpr (Sigma_has_vars) {
                              //// (stock: A.adj += adj (B BD^T), summed over the blocks, added once below)
                              tb::block_t S_sum(Sigma_sum, N, N);
                              S_sum.noalias() += B_v.middleCols(c0, m) * BD.transpose();
                        }
                        if constexpr (D_has_vars) {
                              //// (stock: D.adj += adj (B^T AtB), its block of columns)
                              tb::block_t W(work_2, P, m);
                              W.noalias() = B_v.transpose() * AtB.middleCols(c0, m);
                              for (long j = 0; j < m; j++) {
                                    for (long i = 0; i < P; i++) D_o.partials[i + (c0 + j) * P] += -0.5 * W(i, j);
                              }
                        }
                  }
                  if constexpr (Sigma_has_vars) {
                        ::nico::auto_chunking::for_each_chunk(N * N, [&](const long s, const long len) {
                              for (long k = s; k < s + len; k++) Sigma_o.partials[k] += -0.5 * Sigma_sum[k];
                        });
                  }
            }
      }
      const double lp = lp_constant + lp_of_Sigma + lp_of_D + lp_of_the_trace;
      const long rows[4] = {N * P, N * P, N * N, P * P};
      return p103::value_and_nodes_of_the_density(lp, o, rows, 4);

}

}  // namespace chunked_functions
}  // namespace nico
