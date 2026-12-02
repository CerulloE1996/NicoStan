#pragma once
//// wishart_cholesky_lpdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp
//// 527-562): Stan's own maths of stan/math/prim/prob/wishart_cholesky_lpdf.hpp, term for term and in its order:
//// lp = k LOG_TWO (1 - nu / 2) - lmgamma(k, nu / 2) (when nu is not dropped), then L_SinvL_Y = mdivide_left_tri<Lower>
//// (L_S, L_Y), dot_LSinvLY = sum over rows i of dot_self(L_SinvL_Y.row(i).head(i + 1)), linspaced_rv(i) = nu - 1 - i,
//// lp += -0.5 dot_LSinvLY + dot_product(linspaced_rv, log(diag(L_Y))) - nu sum(log(diag(L_S))). The k x k numbers of
//// L_SinvL_Y (X) and of the adjoint G = L_S^-T tril(X) sit in the store of the evaluation made once; the columns run
//// chunk by chunk (the calculator's chunk length over the k k elements, whole columns). The partials are Stan's
//// reverse of that body: L_Y gets -G and (nu - 1 - i) / L_Y(i, i) on the diagonal; L_S gets the lower triangle of
//// G X^T (mdivide_left_tri's adjoint of its lower triangle) and -nu / L_S(i, i) on the diagonal; nu gets
//// -k LOG_TWO / 2 - (1 / 2) sum_j digamma(nu / 2 + (1 - j) / 2) and sum log(diag(L_Y)) - sum log(diag(L_S)). The
//// one node's reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is
//// made outside the store of the evaluation.
////
//// REWRITTEN 25 Nov (agent 022; #2's ruling, #3's QC): the derived partials above are gone. Stock's own calls run on
//// each block of columns of L_Y (the calculator's chunk length over the k k elements, whole columns): in one nested
//// autodiff, as the engine runs Stan's own body (operations_piece_09.hpp:2040-2052), the block's columns of L_Y are
//// new vars of the chunk (the engine's new_vars_of_a_chunk), X = mdivide_left_tri<Lower>(L_S, block) through the block
//// route that reads L_S held once in the store (functions/mdivide_left_tri.hpp, agent 089's held factor), then stock's
//// dot_self of each column's lower part, log of the block's diagonal of L_Y against linspaced_rv (nu - 1 - i), and
//// their sum; lp_block.grad() gives the block's partials of L_Y, nu and (through the block route's reverse) L_S. The
//// terms read once, k LOG_TWO (1 - nu / 2) - lmgamma(k, nu / 2) and - nu sum(log(diag(L_S))), run the same way in
//// their own nested autodiff on nu and L_S's diagonal. Each block's working numbers (k m) are one block of the store
//// reused by every column block. The one node's reverse adds the adjoint times the partials chunk by chunk.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multi_normal_cholesky_lpdf.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri.hpp>
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/lmgamma.hpp>
#include <stan/math/prim/fun/digamma.hpp>
#include <cmath>

namespace nico {
namespace chunked_functions {

template <bool propto, typename T_y, typename T_dof, typename T_scale>
stan::return_type_t<T_y, T_dof, T_scale> wishart_cholesky_lpdf_by_chunks(const T_y& L_Y,
                                                                         const T_dof& nu,
                                                                         const T_scale& L_S) {

      using stan::math::include_summand;
      using stan::math::LOG_TWO;
      static constexpr const char* function = "wishart_cholesky_lpdf";
      const long k = static_cast<long>(L_Y.rows());
      stan::math::check_greater(function, "Degrees of freedom parameter", nu, k - 1);
      stan::math::check_square(function, "Cholesky random variable", L_Y);
      stan::math::check_square(function, "Cholesky scale parameter", L_S);
      stan::math::check_size_match(function, "side length of random variable", L_Y.rows(),
                                   "side length of scale parameter", L_S.rows());
      constexpr bool L_Y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool nu_has_vars = !stan::is_constant_all<T_dof>::value;
      constexpr bool L_S_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (L_Y or L_S held by the engine in columns or rows (a cholesky_factor_cov parameter): read once as its own
      ////  operand in block mode, never made whole by .coeff() (a_held_matrix_read_as_its_own_operand,
      ////  multi_normal_cholesky_lpdf.hpp:88-118, as lkj_corr_lpdf.hpp:66 reads one); element (i, j) at i + j k of that
      ////  read's values, and that operand takes the place of the matrix's own below)
      operand_run_by_chunks L_Y_held;
      operand_run_by_chunks L_S_held;
      const bool L_Y_is_held = a_held_matrix_read_as_its_own_operand(L_Y, L_Y_held);
      const bool L_S_is_held = a_held_matrix_read_as_its_own_operand(L_S, L_S_held);
      const auto y_of = [&](const long i, const long j) -> double {
            return L_Y_is_held ? L_Y_held.block_values[i + j * k] : stan::math::value_of(L_Y.coeff(i, j));
      };
      const auto s_of = [&](const long i, const long j) -> double {
            return L_S_is_held ? L_S_held.block_values[i + j * k] : stan::math::value_of(L_S.coeff(i, j));
      };
      //// (Stan's check_cholesky_factor of each, on the values in place: zero above the diagonal, a positive diagonal)
      bool every_element_checks = true;
      for (long j = 0; j < k && every_element_checks; j++) {
            for (long i = 0; i < j; i++) {
                  if (y_of(i, j) != 0.0 || s_of(i, j) != 0.0) {
                        every_element_checks = false;
                        break;
                  }
            }
            if (!(y_of(j, j) > 0.0) || !(s_of(j, j) > 0.0)) every_element_checks = false;
      }
      if (!every_element_checks) {
            //// (Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_cholesky_factor(function, "Cholesky random variable", L_Y);
            stan::math::check_cholesky_factor(function, "Cholesky scale matrix", L_S);
      }
      const double nu_val = stan::math::value_of(nu);
      const long R = k * k;
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>();
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row);
      //// (whole columns in a chunk: the calculator's chunk length over the elements, at least one column)
      const long columns_of_a_chunk = std::max(1L, rows_of_a_chunk / std::max(1L, k));
      //// (operands 0, 1, 2: L_Y's k k vars, column by column; nu; L_S's k k vars)
      operand_run_by_chunks o[3] = {L_Y_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{},
                                    operand_of(nu, R),
                                    L_S_has_vars ? one_operand_of_the_vars(R) : operand_run_by_chunks{}};
      operand_run_by_chunks& L_Y_o = o[0];
      operand_run_by_chunks& nu_o = o[1];
      operand_run_by_chunks& L_S_o = o[2];
      //// (a held matrix's own operand in the place of its operand of nodes, read and added through its block)
      if (L_Y_is_held) L_Y_o = L_Y_held;
      if (L_S_is_held) L_S_o = L_S_held;
      //// (L_S held once in the store, agent 089's held factor; its nodes and its partials from 0, chunk by chunk)
      held_factor_of_a_left_solve f;
      f.K = k;
      f.rows_of_a_chunk = rows_of_a_chunk;
      //// (cut WCS1: L_S of numbers is read where it is, as MG1 (multi_gp_cholesky_lpdf.hpp): the route's gate admits
      ////  for numbers only a plain matrix or a Map of one (prim/prob/wishart_cholesky_lpdf.hpp :53-60), so its k k
      ////  values are L_S.data() column-major, and the factor is only read after; before, they were copied into the
      ////  store each gradient, kept. L_S of vars keeps the copy)
      // f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(R);
      if constexpr (L_S_has_vars) {
            f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(R);
      } else {
            f.factor = const_cast<double*>(L_S.data());
      }
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            for (long e = s; e < s + n; e++) {
                  const long i = e % k;
                  const long j = e / k;
                  // f.factor[e] = s_of(i, j);
                  if constexpr (L_S_has_vars) f.factor[e] = s_of(i, j);
                  if constexpr (L_S_has_vars) {
                        if (!L_S_is_held) L_S_o.nodes[e] = L_S.coeff(i, j).vi_;
                        L_S_o.partials[e] = 0.0;
                  }
                  if constexpr (L_Y_has_vars) {
                        if (!L_Y_is_held) L_Y_o.nodes[e] = L_Y.coeff(i, j).vi_;
                  }
            }
      }
      double* const a_adjoints = L_S_has_vars ? L_S_o.partials : nullptr;
      using nu_t = std::conditional_t<nu_has_vars, stan::math::var, double>;
      double lp = 0.0;
      double d_nu = 0.0;
      //// (cut WSC1: pure-A1 Stan rev/fun lmgamma+digamma+log on diagonals + BLAS3 TRSM forward/reverse + BLAS3 GEMM
      ////  for L_S_o.partials (strict upper triangle zeroed once after the column loop); zero nested_rev_autodiff.
      ////  Original nested_rev_autodiff path preserved below)
      constexpr bool wsc1_number_callbacks = true;
      if constexpr (wsc1_number_callbacks) {
            if constexpr (include_summand<propto, T_dof>::value) {
                  lp += static_cast<double>(k) * LOG_TWO * (1.0 - 0.5 * nu_val);
                  double lmgamma_val = static_cast<double>(k) * static_cast<double>(k - 1) * stan::math::LOG_PI_OVER_FOUR;
                  double d_lmgamma = 0.0;
                  for (long j = 1; j <= k; j++) {
                        const double arg = 0.5 * nu_val + 0.5 * static_cast<double>(1 - j);
                        lmgamma_val += stan::math::lgamma(arg);
                        if constexpr (nu_has_vars) d_lmgamma += stan::math::digamma(arg);
                  }
                  lp += -lmgamma_val;
                  if constexpr (nu_has_vars) {
                        d_nu += -0.5 * static_cast<double>(k) * LOG_TWO - 0.5 * d_lmgamma;
                  }
            }
            if constexpr (include_summand<propto, T_dof, T_scale, T_y>::value) {
                  double sum_log_s = 0.0;
                  for (long i = 0; i < k; i++) {
                        const double s_ii = s_of(i, i);
                        sum_log_s += stan::math::log(s_ii);
                        if constexpr (L_S_has_vars) L_S_o.partials[i + i * k] += -nu_val / s_ii;
                  }
                  lp += -nu_val * sum_log_s;
                  if constexpr (nu_has_vars) d_nu += -sum_log_s;
                  double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
                  double* const Y_adjoints
                      = (L_Y_has_vars || L_S_has_vars) ? ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk) : nullptr;
                  const Eigen::Map<const Eigen::Matrix<double, -1, -1>> L_S_mat(f.factor, k, k);
                  for (long c0 = 0; c0 < k; c0 += columns_of_a_chunk) {
                        const long m = std::min(k - c0, columns_of_a_chunk);
                        for (long j = 0; j < m; j++) {
                              for (long i = 0; i < k; i++) work[j * k + i] = y_of(i, c0 + j);
                        }
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> X_mat(work, k, m);
                        L_S_mat.template triangularView<Eigen::Lower>().solveInPlace(X_mat);
                        double dot_LSinvLY = 0.0;
                        double diagonal_term = 0.0;
                        for (long j = 0; j < m; j++) {
                              const long c = c0 + j;
                              if constexpr (L_Y_has_vars || L_S_has_vars) {
                                    for (long e = 0; e < c; e++) Y_adjoints[j * k + e] = 0.0;
                              }
                              for (long e = c; e < k; e++) {
                                    const double x_ej = work[j * k + e];
                                    dot_LSinvLY += x_ej * x_ej;
                                    if constexpr (L_Y_has_vars || L_S_has_vars) Y_adjoints[j * k + e] = -x_ej;
                              }
                              const double y_cc = y_of(c, c);
                              const double log_y_cc = stan::math::log(y_cc);
                              diagonal_term += (nu_val - 1.0 - static_cast<double>(c)) * log_y_cc;
                              if constexpr (nu_has_vars) d_nu += log_y_cc;
                        }
                        lp += -0.5 * dot_LSinvLY + diagonal_term;
                        if constexpr (L_Y_has_vars || L_S_has_vars) {
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> G_mat(Y_adjoints, k, m);
                              L_S_mat.template triangularView<Eigen::Lower>().transpose().solveInPlace(G_mat);
                              if constexpr (L_Y_has_vars) {
                                    for (long j = 0; j < m; j++) {
                                          const long c = c0 + j;
                                          for (long i = 0; i < k; i++) L_Y_o.partials[c * k + i] = Y_adjoints[j * k + i];
                                          L_Y_o.partials[c * k + c] += (nu_val - 1.0 - static_cast<double>(c)) / y_of(c, c);
                                    }
                              }
                              if constexpr (L_S_has_vars) {
                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>(a_adjoints, k, k).noalias()
                                        -= G_mat * X_mat.transpose();
                              }
                        }
                  }
                  if constexpr (L_S_has_vars) {
                        for (long j = 0; j < k; j++) {
                              for (long i = 0; i < j; i++) a_adjoints[i + j * k] = 0.0;
                        }
                  }
            }
            if constexpr (nu_has_vars) {
                  nu_o.take_the_partial(0, d_nu);
            }
            return stan::math::var(new node_of_a_function_run_by_chunks<3>(lp, o, R, rows_of_a_chunk));
      }
      //// (Stan's first block, and - nu sum(log(diag(L_S))), on nu and L_S's diagonal as new vars of their own)
      {
            //// (inside the chunk: Stan's own calls below run Stan's own body and never stop, #2 22:0x; the engine's
            ////  guard, operations_piece_00.hpp:2271-2288)
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            nu_t nu_v = nu_val;
            //// (L_S's k diagonal vars: one room of the store, as categorical_logit_lpmf.hpp:134-135)
            stan::math::var* const s_diagonal
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(k));
            for (long i = 0; i < k; i++) new (s_diagonal + i) stan::math::var(s_of(i, i));
            stan::math::var lp_once = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                  stan::math::var lp_v = 0.0;
                  if constexpr (include_summand<propto, T_dof>::value) {
                        lp_v += k * LOG_TWO * (1 - 0.5 * nu_v);
                        lp_v += -stan::math::lmgamma(static_cast<int>(k), 0.5 * nu_v);
                  }
                  if constexpr (include_summand<propto, T_dof, T_scale, T_y>::value) {
                        //// (Stan's log of each of the k diagonal elements, summed one at a time as
                        ////  inv_wishart_cholesky_lpdf.hpp does: no vector of k and no copy of it onto the arena)
                        stan::math::var sum_of_the_logs = 0.0;
                        for (long i = 0; i < k; i++) sum_of_the_logs += stan::math::log(s_diagonal[i]);
                        lp_v += -nu_v * sum_of_the_logs;
                  }
                  return lp_v;
            });
            lp += lp_once.val();
            lp_once.grad();
            if constexpr (nu_has_vars) d_nu += nu_v.adj();
            if constexpr (L_S_has_vars) {
                  for (long i = 0; i < k; i++) L_S_o.partials[i + i * k] += s_diagonal[i].adj();
            }
      }
      //// (Stan's second block, the columns of L_Y block by block: X = mdivide_left_tri<Lower>(L_S, block), stock's
      ////  dot_self of each column's lower part, and linspaced_rv (nu - 1 - i) against log of the block's diagonal)
      if constexpr (include_summand<propto, T_dof, T_scale, T_y>::value) {
            double* const work = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
            //// (the block's numbers of L_Y and their adjoints, the vars of the block's diagonal, and the vars of X: one room
            ////  of the store each, taken once, reused for every block, as categorical_logit_lpmf.hpp:134-135; the solve reads
            ////  L_Y's block as the numbers it is, and only the diagonal, which Stan's log also reads, is made as vars)
            double* const Y_values = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
            double* const Y_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk);
            double* const Y_adjoints_or_none = L_Y_has_vars ? Y_adjoints : nullptr;
            stan::math::var* const Y_diagonal
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(columns_of_a_chunk));
            stan::math::var* const x_room
                = reinterpret_cast<stan::math::var*>(::nico::auto_chunking::numbers_of_the_evaluation(k * columns_of_a_chunk));
            for (long c0 = 0; c0 < k; c0 += columns_of_a_chunk) {
                  const long m = std::min(k - c0, columns_of_a_chunk);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  nu_t nu_v = nu_val;
                  for (long j = 0; j < m; j++) {
                        for (long i = 0; i < k; i++) Y_values[j * k + i] = y_of(i, c0 + j);
                        new (Y_diagonal + j) stan::math::var(Y_values[j * k + (c0 + j)]);
                  }
                  stan::math::var lp_block = ::nico::chunked_var::stans_own_body([&]() -> stan::math::var {
                        const stan::math::var* const X = mdivide_left_tri_low_of_a_block_of_numbers_held_once(f, a_adjoints, Y_values, Y_adjoints_or_none, 1, k, m, work, x_room);
                        stan::math::var dot_LSinvLY = 0.0;
                        stan::math::var diagonal_term = 0.0;
                        //// (Stan's dot_self of each column's k - c lower elements: Stan's dot_self on pieces of a fixed 48
                        ////  elements when a chunk holds more than 48, its copy of each onto the arena of that fixed size, and
                        ////  Stan's square of each element left over, one at a go, the parts added)
                        const bool pieces_of_48 = ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48;
                        for (long j = 0; j < m; j++) {
                              const long c = c0 + j;
                              long e = c;
                              if (pieces_of_48) {
                                    for (; e + 48 <= k; e += 48) {
                                          dot_LSinvLY += stan::math::dot_self(Eigen::Map<const Eigen::Matrix<stan::math::var_value<double>, 48, 1>>(X + j * k + e));
                                    }
                              }
                              for (; e < k; e++) dot_LSinvLY += stan::math::square(X[j * k + e]);
                              diagonal_term += (nu_v - 1 - c) * stan::math::log(Y_diagonal[j]);
                        }
                        return -0.5 * dot_LSinvLY + diagonal_term;
                  });
                  lp += lp_block.val();
                  lp_block.grad();
                  if constexpr (nu_has_vars) d_nu += nu_v.adj();
                  //// (Y's adjoint from its two readers: the solve's, in the room, and on the diagonal the one Stan's log gives
                  ////  each diagonal element)
                  if constexpr (L_Y_has_vars) {
                        for (long j = 0; j < m; j++) {
                              for (long i = 0; i < k; i++) L_Y_o.partials[(c0 + j) * k + i] = Y_adjoints[j * k + i];
                              L_Y_o.partials[(c0 + j) * k + (c0 + j)] += Y_diagonal[j].adj();
                        }
                  }
            }
      }
      if constexpr (nu_has_vars) {
            nu_o.take_the_partial(0, d_nu);
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<3>(lp, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
