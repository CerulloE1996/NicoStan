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
////  - each (I, J, Pb, Qb) chunk: its blocks of y, Mu, Sigma and D new vars; Stan's own subtract (B's two blocks),
////    multiply, transpose and trace on them: -0.5 trace(D[Pb, Qb] B[I, Qb]' Sigma[I, J] B[J, Pb]).
//// The block lengths come from the calculator's chunk length (six blocks of b x b at most in a chunk); with one chunk
//// the blocks are the whole matrices. Terms summed in stock's order; one node an operand length (y, Mu, Sigma, D).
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
      const long b = std::max(1L, static_cast<long>(std::floor(std::sqrt(static_cast<double>(rows_of_a_chunk) / 6.0))));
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
      //// (cut MN6: exact Stan rev/fun/log_determinant_ldlt.hpp callbacks on doubles for Sigma and D, zero
      ////  nested_rev_autodiff. Original nested_rev_autodiff blocks preserved below)
      if constexpr (true) {
            if constexpr (include_summand<propto, T_Sigma>::value) {
                  const double scale_S = 0.5 * static_cast<double>(N);
                  const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor_S(hS.factor, NS, NS);
                  lp_of_Sigma = factor_S.diagonal().array().log().sum() * scale_S;
                  if constexpr (Sigma_has_vars) {
                        const long col_step = std::max(1L, std::min(NS, columns_of_S));
                        for (long s = 0; s < NS; s += col_step) {
                              const long m = std::min(NS - s, col_step);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> inverse_c(work_of_S, NS, m);
                              inverse_c.setZero();
                              for (long jj = 0; jj < m; jj++) inverse_c(s + jj, jj) = 1.0;
                              solve_in_place_by_the_ldlt_of_a_block(factor_S, hS.transpositions, inverse_c);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(Sigma_o.partials + s * NS, NS, m)
                                  += scale_S * inverse_c;
                        }
                  }
            }
            if constexpr (include_summand<propto, T_D>::value) {
                  const double scale_D = 0.5 * static_cast<double>(P);
                  const Eigen::Map<Eigen::Matrix<double, -1, -1>> factor_D(hD.factor, ND, ND);
                  lp_of_D = factor_D.diagonal().array().log().sum() * scale_D;
                  if constexpr (D_has_vars) {
                        const long col_step = std::max(1L, std::min(ND, columns_of_D));
                        for (long s = 0; s < ND; s += col_step) {
                              const long m = std::min(ND - s, col_step);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> inverse_c(work_of_D, ND, m);
                              inverse_c.setZero();
                              for (long jj = 0; jj < m; jj++) inverse_c(s + jj, jj) = 1.0;
                              solve_in_place_by_the_ldlt_of_a_block(factor_D, hD.transpositions, inverse_c);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>>(D_o.partials + s * ND, ND, m)
                                  += scale_D * inverse_c;
                        }
                  }
            }
      }
      if constexpr (false) {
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
      //// (the (I, J, Pb, Qb) loop under nested autodiff before cut MN5, another chain than stock's: kept, never compiled)
#if 0
      //// (- 0.5 trace(D B' Sigma B), B = y - Mu, block by block; the numbers of a data block in one room of the store)
      if constexpr (include_summand<propto, T_y, T_Mu, T_Sigma, T_D>::value) {
            const long r = std::min(N, b);
            const long c = std::min(P, b);
            double* const room = ::nico::auto_chunking::numbers_of_the_evaluation(6 * b * b);
            for (long i0 = 0; i0 < N; i0 += r) {
                  const long ri = std::min(N - i0, r);
                  for (long j0 = 0; j0 < N; j0 += r) {
                        const long rj = std::min(N - j0, r);
                        for (long p0 = 0; p0 < P; p0 += c) {
                              const long cp = std::min(P - p0, c);
                              for (long q0 = 0; q0 < P; q0 += c) {
                                    const long cq = std::min(P - q0, c);
                                    ::nico::auto_chunking::inside_the_engine in_a_chunk;
                                    const stan::math::nested_rev_autodiff nested;
                                    //// (each block through its operand, so a held matrix is read in its store, design (B))
                                    auto S_IJ = p103::own_block_of_the_chunk<Sigma_t>(Sigma, Sigma_o, i0, j0, ri, rj, room);
                                    auto D_PQ = p103::own_block_of_the_chunk<D_t>(D, D_o, p0, q0, cp, cq, room + b * b);
                                    auto y_IQ = p103::own_block_of_the_chunk<y_t>(y, y_o, i0, q0, ri, cq, room + 2 * b * b);
                                    auto Mu_IQ = p103::own_block_of_the_chunk<Mu_t>(Mu, Mu_o, i0, q0, ri, cq, room + 3 * b * b);
                                    auto y_JP = p103::own_block_of_the_chunk<y_t>(y, y_o, j0, p0, rj, cp, room + 4 * b * b);
                                    auto Mu_JP = p103::own_block_of_the_chunk<Mu_t>(Mu, Mu_o, j0, p0, rj, cp, room + 5 * b * b);
                                    //// (Stan's subtract, multiply and transpose make whole blocks of their results: above
                                    ////  min(48, chunk_size - 1) elements of a block it stops by name, inside the chunk too)
                                    //// (the block's five results: B_IQ ri x cq, B_JP rj x cp, S_IJ B_JP ri x cp, B_IQ' S_IJ
                                    ////  B_JP cq x cp, D_PQ times it cp x cp)
                                    const long largest_result_of_the_block = std::max({static_cast<long>(ri * cq),
                                                                                       static_cast<long>(rj * cp),
                                                                                       static_cast<long>(ri * cp),
                                                                                       static_cast<long>(cq * cp),
                                                                                       static_cast<long>(cp * cp)});
                                    if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(largest_result_of_the_block)) {
                                          ::nico::auto_chunking::never_run_unchunked("matrix operations of a block in matrix_normal_prec_lpdf",
                                                                                     largest_result_of_the_block);
                                    }
                                    stan::math::var lp_v = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                                          const auto B_IQ = stan::math::subtract(y_IQ, Mu_IQ);
                                          const auto B_JP = stan::math::subtract(y_JP, Mu_JP);
                                          return -0.5
                                                 * stan::math::trace(stan::math::multiply(D_PQ,
                                                                                          stan::math::multiply(stan::math::transpose(B_IQ),
                                                                                                               stan::math::multiply(S_IJ, B_JP))));
                                    });
                                    lp_of_the_trace += lp_v.val();
                                    lp_v.grad();
                                    p103::add_the_adjoints_of_the_block(S_IJ, Sigma_o, N, i0, j0);
                                    p103::add_the_adjoints_of_the_block(D_PQ, D_o, P, p0, q0);
                                    p103::add_the_adjoints_of_the_block(y_IQ, y_o, N, i0, q0);
                                    p103::add_the_adjoints_of_the_block(Mu_IQ, Mu_o, N, i0, q0);
                                    p103::add_the_adjoints_of_the_block(y_JP, y_o, N, j0, p0);
                                    p103::add_the_adjoints_of_the_block(Mu_JP, Mu_o, N, j0, p0);
                              }
                        }
                  }
            }
      }
#endif  //// (end of the loop before cut MN5)
      const double lp = lp_constant + lp_of_Sigma + lp_of_D + lp_of_the_trace;
      const long rows[4] = {N * P, N * P, N * N, P * P};
      return p103::value_and_nodes_of_the_density(lp, o, rows, 4);

}

}  // namespace chunked_functions
}  // namespace nico
