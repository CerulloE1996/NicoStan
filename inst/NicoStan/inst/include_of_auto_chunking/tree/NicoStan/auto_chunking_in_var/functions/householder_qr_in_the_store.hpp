#pragma once
//// Eigen's own Householder QR steps, the ones Stan's own bodies of qr, qr_Q, qr_R, qr_thin and qr_thin_Q run through
//// Eigen::HouseholderQR (HouseholderQR::computeInPlace, HouseholderQR.h:416: householder_qr_inplace_blocked::run with a
//// block of 48 columns), and the ones JacobiSVD's preconditioner runs (householderQ().applyThisOnTheLeft / evalTo,
//// HouseholderSequence.h 286-413), run over views (Eigen::Map) of the store of the evaluation made once
//// (numbers_of_the_evaluation; his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562), not over matrices of their own:
//// the matrix being factored, the Householder vectors (below its diagonal), their coefficients, Eigen's triangular factor
//// T of a block of 48 reflectors (at most 48 x 48), Eigen's V^T A and T V^T A (48 x the calculator's chunk of columns),
//// and Eigen's one row of work. Eigen's apply_block_householder_on_the_left (BlockHouseholder.h 85-106) is run one
//// chunk of columns of the trailing matrix at a time (each column of A - V T V^T A reads only its own column of A), in
//// Eigen's order of the blocks. The scalar is a number (JacobiSVD's preconditioner, on values) or a stan::math::var
//// (Stan's own prim bodies of the qr functions, whose reverse is Stan's own tape of these same operations). Eigen's own
//// products keep their own cache-sized blocking buffers.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stochastic_column_constrain.hpp>
//// (result_over_two_stores and zeros_in_the_store, for the results of the one node; nested autodiff for its reverse)
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
//// (cut VS1c: VS1a's sum_of_products_rounded_apart and result_of_eval_gevv, stan::math::var's redux and Stan's gevv)
#include <NicoStan/auto_chunking_in_var/functions/inverse_spd.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#include <new>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (Eigen's own block of Householder reflectors: HouseholderQR.h:416 passes 48 to householder_qr_inplace_blocked::run;
////  HouseholderSequence.h:501, enum { BlockSize = 48 })
constexpr long block_of_eigens_householder_steps = 48;

//// (n elements, numbers or vars, in the store of the evaluation; a var takes one number's place, its one node pointer)
template <typename S>
inline S* elements_in_the_store(const long n) {

      static_assert(sizeof(S) == sizeof(double), "one element takes one number's place");
      double* const numbers = ::nico::auto_chunking::numbers_of_the_evaluation(n > 0 ? n : 1L);
      S* const elements = reinterpret_cast<S*>(numbers);
      if constexpr (!std::is_same<S, double>::value) {
            for (long k = 0; k < n; k++) new (elements + k) S();
      }
      return elements;

}

//// (Eigen's own pieces of work of the Householder steps, taken once for a call from the store of the evaluation)
template <typename S>
struct householder_workspace_in_the_store {

      S* T = nullptr;
      S* V_adjoint_times_A = nullptr;
      S* T_times_V_adjoint_times_A = nullptr;
      S* row = nullptr;
      long columns_of_a_chunk = 1;

};
template <typename S>
inline householder_workspace_in_the_store<S> householder_workspace_of(const long widest,
                                                                      const long columns_of_a_chunk) {

      constexpr long b = block_of_eigens_householder_steps;
      householder_workspace_in_the_store<S> w;
      w.columns_of_a_chunk = std::max(1L, columns_of_a_chunk);
      w.T = elements_in_the_store<S>(b * b);
      w.V_adjoint_times_A = elements_in_the_store<S>(b * w.columns_of_a_chunk);
      w.T_times_V_adjoint_times_A = elements_in_the_store<S>(b * w.columns_of_a_chunk);
      w.row = elements_in_the_store<S>(widest);
      return w;

}

//// (cut VS1c: the steps Stan's prim qr bodies run through Eigen 3.4 on stan::math::var, in its arithmetic on numbers.
////  Stock 2.6.2 has no rev qr, so HouseholderQR runs on var: a redux is s = p_0 then s = s + p_j, each node rounded
////  apart, and a GEMV goes through Stan's RowMajor general_matrix_vector_product, one gevv_vvv_vari an entry, whose
////  value is alpha times eval_gevv's own result = 0; result += v1 v2)

//// (Stan's gevv value of one GEMV entry with alpha = 1, eval_gevv's statements as VS1a writes them, compiled with the
////  build's own flags as stock's are; noinline, so it is never folded into a function compiled with contraction off)
__attribute__((noinline)) inline double gevv_value_as_stock_on_vars(const double* v1,
                                                                   const long stride1,
                                                                   const double* v2,
                                                                   const long stride2,
                                                                   const long length) {

      return 1.0 * result_of_eval_gevv(v1, stride1, v2, stride2, length);

}

#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
//// (cut VS1c: makeHouseholderInPlace of n numbers at x, stride 1 (Householder.h 62-90): tailSqNorm is var's redux of
////  abs2 = x x over the tail, 0 for n = 1; a real scalar's abs2(imag(c0)) is 0; beta = sqrt(abs2(c0) + tailSqNorm),
////  negated for c0 >= 0; essential = tail / (c0 - beta); tau = (beta - c0) / beta. x keeps c0 at [0] and the
////  essential part after it)
__attribute__((noinline)) inline void householder_made_in_place_as_stock_on_vars(double* x,
                                                                                const long n,
                                                                                double& tau,
                                                                                double& beta) {

      const double tailSqNorm = (n == 1) ? 0.0 : sum_of_products_rounded_apart(x + 1, 1, x + 1, 1, n - 1);
      const double c0 = x[0];
      const double tol = (std::numeric_limits<double>::min)();
      if (tailSqNorm <= tol) {
            tau = 0.0;
            beta = c0;
            for (long i = 1; i < n; i++) x[i] = 0.0;
      } else {
            const double abs2_of_c0 = c0 * c0;
            beta = std::sqrt(abs2_of_c0 + tailSqNorm);
            if (c0 >= 0.0) beta = -beta;
            const double divisor = c0 - beta;
            for (long i = 1; i < n; i++) x[i] = x[i] / divisor;
            tau = (beta - c0) / beta;
      }

}

//// (cut VS1c: applyHouseholderOnTheLeft (Householder.h 112-131) on a rows x cols corner D, column stride ld, with the
////  essential part e (rows - 1 numbers, stride 1) and tau, tmp its workspace of cols numbers. tmp = e^T bottom is a
////  GemvProduct into zeros: with one column Eigen's dot fallback, dst += alpha dot, rounded apart; else Stan's gevv for
////  each column. Then tmp += row(0); row(0) -= tau tmp; bottom -= tau e tmp, Eigen's outer product a column at a time,
////  column j -= tmp_j (tau e))
__attribute__((noinline)) inline void householder_applied_on_the_left_as_stock_on_vars(double* D,
                                                                                      const long ld,
                                                                                      const long rows,
                                                                                      const long cols,
                                                                                      const double* e,
                                                                                      const double tau,
                                                                                      double* tmp) {

      if (rows == 1) {
            const double factor = 1.0 - tau;
            for (long j = 0; j < cols; j++) D[j * ld] = D[j * ld] * factor;
      } else if (tau != 0.0) {
            if (cols == 1) {
                  const double dot = sum_of_products_rounded_apart(e, 1, D + 1, 1, rows - 1);
                  tmp[0] = 0.0 + 1.0 * dot;
            } else {
                  for (long j = 0; j < cols; j++) {
                        tmp[j] = 0.0 + gevv_value_as_stock_on_vars(D + 1 + j * ld, 1, e, 1, rows - 1);
                  }
            }
            for (long j = 0; j < cols; j++) tmp[j] = tmp[j] + D[j * ld];
            for (long j = 0; j < cols; j++) {
                  const double p = tau * tmp[j];
                  D[j * ld] = D[j * ld] - p;
            }
            for (long j = 0; j < cols; j++) {
                  for (long i = 0; i < rows - 1; i++) {
                        const double tau_e = tau * e[i];
                        const double p = tmp[j] * tau_e;
                        D[1 + i + j * ld] = D[1 + i + j * ld] - p;
                  }
            }
      }

}

//// (cut VS1c: householder_qr_inplace_unblocked (HouseholderQR.h 267-298) on a rows x cols panel P, column stride ld:
////  for k from 0, makeHouseholderInPlace of column k's tail, P(k, k) = beta, then applyHouseholderOnTheLeft of the
////  bottom right corner with column k's essential part, its workspace tempData + k + 1)
//// (cut VS1d: kept_states, when not nullptr, takes before each step k its trailing (rows - k) x (cols - k) block,
////  column-major with leading dimension rows - k, one step after another, for the reverse's literal partials)
__attribute__((noinline)) inline void householder_qr_unblocked_as_stock_on_vars(double* P,
                                                                                const long ld,
                                                                                const long rows,
                                                                                const long cols,
                                                                                double* hCoeffs,
                                                                                double* tempData,
                                                                                double* kept_states,
                                                                                const long keep_every) {

      const long size = std::min(rows, cols);
      long offset_of_the_step = 0;
      for (long k = 0; k < size; k++) {
            const long remainingRows = rows - k;
            const long remainingCols = cols - k - 1;
            //// (cut VS1e: kept only before every keep_every-th step, the checkpoints)
            if (kept_states != nullptr && (k % keep_every) == 0) {
                  for (long j = 0; j <= remainingCols; j++) {
                        for (long i = 0; i < remainingRows; i++) {
                              kept_states[offset_of_the_step + i + j * remainingRows] = P[(k + i) + (k + j) * ld];
                        }
                  }
                  offset_of_the_step += remainingRows * (remainingCols + 1);
            }
            double beta = 0.0;
            householder_made_in_place_as_stock_on_vars(P + k + k * ld, remainingRows, hCoeffs[k], beta);
            P[k + k * ld] = beta;
            householder_applied_on_the_left_as_stock_on_vars(P + k + (k + 1) * ld, ld, remainingRows, remainingCols,
                                                             P + (k + 1) + k * ld, hCoeffs[k], tempData + k + 1);
      }

}
#pragma GCC pop_options

//// (cut VS1c (b1): Stan's gevv value of one GEMV entry with a stan::math::var alpha: alpha's value times eval_gevv's own
////  result, on the build's own flags; noinline, as gevv_value_as_stock_on_vars)
__attribute__((noinline)) inline double gevv_value_with_alpha_as_stock_on_vars(const double alpha,
                                                                              const double* v1,
                                                                              const long stride1,
                                                                              const double* v2,
                                                                              const long stride2,
                                                                              const long length) {

      return alpha * result_of_eval_gevv(v1, stride1, v2, stride2, length);

}

#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
//// (cut VS1c (b1): make_block_householder_triangular_factor (BlockHouseholder.h 50-79) on stan::math::var arithmetic,
////  T row-major nb x nb, V the block's vectors (rowsV x nb, column stride ldV), h their coefficients. Row i's
////  -h_i v^T UnitLower(B) runs as trmv_selector<UnitUpper, RowMajor> on B^T against (-h_i) v, into zeros, with
////  actualAlpha = (1 1) (-h_i): its panels of EIGEN_TUNE_TRIANGULAR_PANEL_WIDTH, in each res_ii += alpha (B^T's row
////  .* v).sum() and the unit diagonal's res_ii += alpha v_ii, then Stan's RowMajor GEMV for the rest of the panel's rows
////  (TriangularMatrixVector.h 100-160). Then z = T(i, j), T(i, j) = z T(j, j), T(i, l) += z T(j, l); T(i, i) = h_i)
//// (cut VS1c (b3): row i's trmv of the triangular factor, res its rt numbers, as its own function, so the reverse
////  makes the same numbers again)
__attribute__((noinline)) inline void trmv_row_of_the_triangular_factor_as_stock_on_vars(double* res,
                                                                                       const double* V,
                                                                                       const long ldV,
                                                                                       const long rowsV,
                                                                                       const long nb,
                                                                                       const double* h,
                                                                                       const long i) {

      constexpr long PanelWidth = static_cast<long>(EIGEN_TUNE_TRIANGULAR_PANEL_WIDTH);
      const long rs = rowsV - i - 1;
      const long rt = nb - i - 1;
      for (long t = 0; t < rt; t++) res[t] = 0.0;
      const double minus_h = -h[i];
      const double actual_alpha = (1.0 * 1.0) * minus_h;
      const double* const v = V + (i + 1) + i * ldV;
      const double* const B = V + (i + 1) + (i + 1) * ldV;
      const long diagSize = std::min(rt, rs);
      const long cols = rs;
      for (long pi = 0; pi < diagSize; pi += PanelWidth) {
            const long width = std::min(PanelWidth, diagSize - pi);
            for (long k = 0; k < width; k++) {
                  const long ii = pi + k;
                  const long s = ii + 1;
                  const long r = width - k - 1;
                  if (r > 0) {
                        const double sum = sum_of_products_rounded_apart(B + s + ii * ldV, 1, v + s, 1, r);
                        const double m = actual_alpha * sum;
                        res[ii] = res[ii] + m;
                  }
                  const double m_of_the_diagonal = actual_alpha * v[ii];
                  res[ii] = res[ii] + m_of_the_diagonal;
            }
            const long r = cols - pi - width;
            if (r > 0) {
                  const long s = pi + width;
                  for (long t = 0; t < width; t++) {
                        res[pi + t] = res[pi + t]
                                      + gevv_value_with_alpha_as_stock_on_vars(actual_alpha, B + s + (pi + t) * ldV, 1, v + s, 1, r);
                  }
            }
      }

}

__attribute__((noinline)) inline void block_householder_triangular_factor_as_stock_on_vars(double* T,
                                                                                         const double* V,
                                                                                         const long ldV,
                                                                                         const long rowsV,
                                                                                         const long nb,
                                                                                         const double* h) {

      for (long i = nb - 1; i >= 0; i--) {
            const long rt = nb - i - 1;
            if (rt > 0) {
                  trmv_row_of_the_triangular_factor_as_stock_on_vars(T + i * nb + (i + 1), V, ldV, rowsV, nb, h, i);
                  for (long j = nb - 1; j > i; j--) {
                        const double z = T[i * nb + j];
                        T[i * nb + j] = z * T[j * nb + j];
                        for (long l = j + 1; l < nb; l++) {
                              const double p = z * T[j * nb + l];
                              T[i * nb + l] = T[i * nb + l] + p;
                        }
                  }
            }
            T[i * nb + i] = h[i];
      }

}

//// (cut VS1c (b2): one gebp call of a triangular product on stan::math::var arithmetic (VS1b's reading of
////  GeneralBlockPanelKernel.h on stan::math::var): the call's rows [r0, r0 + m) of res (column stride ldR), the chunk's
////  n columns, each entry's C from 0 over the call's depth, lhs_of(r, d) times rhs's row d0 + d (column stride ldB);
////  the call's odd last row, in a group of four of stock's columns, takes even d in C and odd d in D over depth & ~7,
////  then C + D, then the rest; then res = C alpha + res)
template <typename LhsOf>
__attribute__((noinline)) inline void gebp_call_of_a_triangular_product_as_stock_on_vars(double* res,
                                                                                        const long ldR,
                                                                                        const long r0,
                                                                                        const long m,
                                                                                        const double* rhs,
                                                                                        const long ldB,
                                                                                        const long d0,
                                                                                        const long depth,
                                                                                        const long n,
                                                                                        const long first_column,
                                                                                        const long columns_in_groups,
                                                                                        const LhsOf& lhs_of,
                                                                                        const double alpha) {

      for (long t = 0; t < n; t++) {
            const bool in_a_group = (first_column + t) < columns_in_groups;
            const double* const b = rhs + d0 + t * ldB;
            for (long i = 0; i < m; i++) {
                  const long r = r0 + i;
                  const bool two_accumulators = in_a_group && ((m % 2) == 1) && (i == m - 1);
                  double c = 0.0;
                  long k = 0;
                  if (two_accumulators) {
                        const long peeled = depth & ~7L;
                        double d = 0.0;
                        for (; k < peeled; k += 2) {
                              const double p0 = lhs_of(r, k) * b[k];
                              c = p0 + c;
                              const double p1 = lhs_of(r, k + 1) * b[k + 1];
                              d = p1 + d;
                        }
                        c = c + d;
                  }
                  for (; k < depth; k++) {
                        const double p = lhs_of(r, k) * b[k];
                        c = p + c;
                  }
                  const double scaled = c * alpha;
                  res[r + t * ldR] = scaled + res[r + t * ldR];
            }
      }

}

//// (cut VS1c (b2): product_triangular_matrix_matrix<LhsIsTriangular, res ColMajor> (TriangularMatrixMatrix.h 100-235)
////  on stan::math::var arithmetic: res (rows x the chunk's n columns, column stride ldR) += alpha tri(L) rhs, L(i, k) =
////  L[i lhs_row_stride + k lhs_col_stride]. The blocking is the selector's (stripedRows, stripedCols, stripedDepth) by
////  Eigen's own computeProductBlockingSizes on stan::math::var; then its kc blocks, the upper's k2 adjustment, its
////  panels of min(2 max(mr, nr), kc, mc) with the triangular buffer (the diagonal 1 or L's, the strict triangle L's,
////  the rest an exact 0), a gebp of the panel's rows on the buffer and of its target rows on L, then the rectangular
////  gebp mc rows at a time; each gebp as stock's. first_column and total_cols give each column its place in stock's
////  whole call)
template <bool IsLower, bool UnitDiag>
__attribute__((noinline)) inline void triangular_times_dense_as_stock_on_vars(const double* L,
                                                                            const long lhs_row_stride,
                                                                            const long lhs_col_stride,
                                                                            const long rows_of_the_call,
                                                                            const long depth_of_the_call,
                                                                            const double* rhs,
                                                                            const long ldB,
                                                                            double* res,
                                                                            const long ldR,
                                                                            const long n,
                                                                            const long first_column,
                                                                            const long total_cols,
                                                                            const double alpha) {

      constexpr long SmallPanelWidth = 2 * small_panel_width_of_eigen_on_vars;
      const long diagSize = std::min(rows_of_the_call, depth_of_the_call);
      const long rows = IsLower ? rows_of_the_call : diagSize;
      const long depth = IsLower ? diagSize : depth_of_the_call;
      long kc = 1;
      long mc = 1;
      blocking_of_a_solve_of_eigen_on_vars(depth, rows, total_cols, kc, mc);
      const long columns_in_groups = (total_cols / 4) * 4;
      const long panelWidth = std::min(SmallPanelWidth, std::min(kc, mc));
      const auto lhs = [L, lhs_row_stride, lhs_col_stride](const long i, const long k) {
            return L[i * lhs_row_stride + k * lhs_col_stride];
      };
      for (long k2 = IsLower ? depth : 0; IsLower ? k2 > 0 : k2 < depth; k2 = IsLower ? k2 - kc : k2 + kc) {
            long actual_kc = std::min(IsLower ? k2 : depth - k2, kc);
            const long actual_k2 = IsLower ? k2 - actual_kc : k2;
            if ((!IsLower) && (k2 < rows) && (k2 + actual_kc > rows)) {
                  actual_kc = rows - k2;
                  k2 = k2 + actual_kc - kc;
            }
            if (IsLower || actual_k2 < rows) {
                  for (long k1 = 0; k1 < actual_kc; k1 += panelWidth) {
                        const long width = std::min(actual_kc - k1, panelWidth);
                        const long lengthTarget = IsLower ? actual_kc - k1 - width : k1;
                        const long startBlock = actual_k2 + k1;
                        const auto buffer_of = [&lhs, startBlock](const long r, const long d) {
                              const long i = r - startBlock;
                              if (i == d) return UnitDiag ? 1.0 : lhs(startBlock + i, startBlock + d);
                              const bool inside = IsLower ? (i > d) : (i < d);
                              return inside ? lhs(startBlock + i, startBlock + d) : 0.0;
                        };
                        gebp_call_of_a_triangular_product_as_stock_on_vars(res, ldR, startBlock, width, rhs, ldB, startBlock, width,
                                                                           n, first_column, columns_in_groups, buffer_of, alpha);
                        if (lengthTarget > 0) {
                              const long startTarget = IsLower ? actual_k2 + k1 + width : actual_k2;
                              const auto target_of = [&lhs, startBlock](const long r, const long d) {
                                    return lhs(r, startBlock + d);
                              };
                              gebp_call_of_a_triangular_product_as_stock_on_vars(res, ldR, startTarget, lengthTarget, rhs, ldB,
                                                                                 startBlock, width, n, first_column,
                                                                                 columns_in_groups, target_of, alpha);
                        }
                  }
            }
            const long start = IsLower ? k2 : 0;
            const long end = IsLower ? rows : std::min(actual_k2, rows);
            const auto block_of = [&lhs, actual_k2](const long r, const long d) {
                  return lhs(r, actual_k2 + d);
            };
            for (long i2 = start; i2 < end; i2 += mc) {
                  const long actual_mc = std::min(i2 + mc, end) - i2;
                  gebp_call_of_a_triangular_product_as_stock_on_vars(res, ldR, i2, actual_mc, rhs, ldB, actual_k2, actual_kc, n,
                                                                     first_column, columns_in_groups, block_of, alpha);
            }
      }

}
#pragma GCC pop_options

//// (cut VS1c (b3): the j-th kc block of product_triangular_matrix_matrix's own sequence, the upper's adjustment
////  included, found by walking the sequence from its start: the block's k2 after the adjustment, actual_kc and
////  actual_k2; false past the last block)
template <bool IsLower>
inline bool kc_block_of_a_triangular_product(const long j,
                                             const long rows,
                                             const long depth,
                                             const long kc,
                                             long& k2_of_the_block,
                                             long& actual_kc_of_the_block,
                                             long& actual_k2_of_the_block) {

      long index = 0;
      for (long k2 = IsLower ? depth : 0; IsLower ? k2 > 0 : k2 < depth; k2 = IsLower ? k2 - kc : k2 + kc) {
            long actual_kc = std::min(IsLower ? k2 : depth - k2, kc);
            const long actual_k2 = IsLower ? k2 - actual_kc : k2;
            if ((!IsLower) && (k2 < rows) && (k2 + actual_kc > rows)) {
                  actual_kc = rows - k2;
                  k2 = k2 + actual_kc - kc;
            }
            if (index == j) {
                  k2_of_the_block = k2;
                  actual_kc_of_the_block = actual_kc;
                  actual_k2_of_the_block = actual_k2;
                  return true;
            }
            index++;
      }
      return false;

}

//// (cut VS1c (b3): the reverse of one gebp call of a triangular product, each of stock's nodes' own partial line, the
////  last made first: res' = scaled + res passes res's adjoint through; scaled = c alpha gives c alpha G; the
////  accumulator's adds give each product that adjoint; a product lhs rhs gives lhs rhs c_adj and rhs lhs c_adj.
////  add_to_the_lhs_adjoint takes a place's share (nothing for the buffer's constants))
template <typename LhsOf, typename AddToTheLhsAdjoint>
inline void reverse_of_a_gebp_call_of_a_triangular_product_as_stock_on_vars(const double* G_res,
                                                                           const long ldGR,
                                                                           const long r0,
                                                                           const long m,
                                                                           const double* rhs,
                                                                           const long ldB,
                                                                           double* G_rhs,
                                                                           const long ldGB,
                                                                           const long d0,
                                                                           const long depth,
                                                                           const long n,
                                                                           const LhsOf& lhs_of,
                                                                           const AddToTheLhsAdjoint& add_to_the_lhs_adjoint,
                                                                           const double alpha) {

      for (long t = n - 1; t >= 0; t--) {
            const double* const b = rhs + d0 + t * ldB;
            double* const gb = G_rhs + d0 + t * ldGB;
            for (long i = m - 1; i >= 0; i--) {
                  const long r = r0 + i;
                  const double adj = G_res[r + t * ldGR];
                  double c_adjoint = 0.0;
                  c_adjoint += alpha * adj;
                  for (long k = depth - 1; k >= 0; k--) {
                        add_to_the_lhs_adjoint(r, k, b[k], c_adjoint);
                        gb[k] += lhs_of(r, k) * c_adjoint;
                  }
            }
      }

}

//// (cut VS1c (b3): the reverse of triangular_times_dense_as_stock_on_vars: its gebp calls in reverse of the kernel's
////  order (the kc blocks from the last; in a block the rectangular calls from the last i2, then the panels from the
////  last k1, each its target call then its buffer call). G_L takes L's adjoints at L's places (strides glrs, glcs),
////  G_rhs rhs's; res's adjoints G_res pass through unchanged)
template <bool IsLower, bool UnitDiag>
inline void reverse_of_triangular_times_dense_as_stock_on_vars(const double* L,
                                                              const long lhs_row_stride,
                                                              const long lhs_col_stride,
                                                              double* G_L,
                                                              const long glrs,
                                                              const long glcs,
                                                              double* G_diagonal,
                                                              const long rows_of_the_call,
                                                              const long depth_of_the_call,
                                                              const double* rhs,
                                                              const long ldB,
                                                              double* G_rhs,
                                                              const long ldGB,
                                                              const double* G_res,
                                                              const long ldGR,
                                                              const long n,
                                                              const long total_cols,
                                                              const double alpha) {

      constexpr long SmallPanelWidth = 2 * small_panel_width_of_eigen_on_vars;
      const long diagSize = std::min(rows_of_the_call, depth_of_the_call);
      const long rows = IsLower ? rows_of_the_call : diagSize;
      const long depth = IsLower ? diagSize : depth_of_the_call;
      long kc = 1;
      long mc = 1;
      blocking_of_a_solve_of_eigen_on_vars(depth, rows, total_cols, kc, mc);
      const long panelWidth = std::min(SmallPanelWidth, std::min(kc, mc));
      const auto lhs = [L, lhs_row_stride, lhs_col_stride](const long i, const long k) {
            return L[i * lhs_row_stride + k * lhs_col_stride];
      };
      //// (cut VS1c (b3), the checker's 04:1x condition: a G_L of nullptr takes the rhs side alone; cut TD1, its 05:0x
      ////  finding: a diagonal place of L that is another node's own (T(i, i) is h_i's) goes to G_diagonal when given)
      const auto add_to_L = [G_L, glrs, glcs, G_diagonal](const long i, const long k, const double b, const double c_adjoint) {
            if (G_L == nullptr) return;
            if (i == k && G_diagonal != nullptr) {
                  G_diagonal[i] += b * c_adjoint;
            } else {
                  G_L[i * glrs + k * glcs] += b * c_adjoint;
            }
      };
      long blocks = 0;
      {
            long k2 = 0;
            long actual_kc = 0;
            long actual_k2 = 0;
            while (kc_block_of_a_triangular_product<IsLower>(blocks, rows, depth, kc, k2, actual_kc, actual_k2)) blocks++;
      }
      for (long jb = blocks - 1; jb >= 0; jb--) {
            long k2 = 0;
            long actual_kc = 0;
            long actual_k2 = 0;
            kc_block_of_a_triangular_product<IsLower>(jb, rows, depth, kc, k2, actual_kc, actual_k2);
            const long start = IsLower ? k2 : 0;
            const long end = IsLower ? rows : std::min(actual_k2, rows);
            const auto block_of = [&lhs, actual_k2](const long r, const long d) {
                  return lhs(r, actual_k2 + d);
            };
            const auto block_adjoint = [&add_to_L, actual_k2](const long r, const long d, const double b, const double c) {
                  add_to_L(r, actual_k2 + d, b, c);
            };
            if (end > start) {
                  for (long i2 = start + ((end - start - 1) / mc) * mc; i2 >= start; i2 -= mc) {
                        const long actual_mc = std::min(i2 + mc, end) - i2;
                        reverse_of_a_gebp_call_of_a_triangular_product_as_stock_on_vars(G_res, ldGR, i2, actual_mc, rhs, ldB, G_rhs,
                                                                                       ldGB, actual_k2, actual_kc, n, block_of,
                                                                                       block_adjoint, alpha);
                  }
            }
            if ((IsLower || actual_k2 < rows) && actual_kc > 0) {
                  for (long k1 = ((actual_kc - 1) / panelWidth) * panelWidth; k1 >= 0; k1 -= panelWidth) {
                        const long width = std::min(actual_kc - k1, panelWidth);
                        const long lengthTarget = IsLower ? actual_kc - k1 - width : k1;
                        const long startBlock = actual_k2 + k1;
                        if (lengthTarget > 0) {
                              const long startTarget = IsLower ? actual_k2 + k1 + width : actual_k2;
                              const auto target_of = [&lhs, startBlock](const long r, const long d) {
                                    return lhs(r, startBlock + d);
                              };
                              const auto target_adjoint = [&add_to_L, startBlock](const long r, const long d, const double b,
                                                                                  const double c) {
                                    add_to_L(r, startBlock + d, b, c);
                              };
                              reverse_of_a_gebp_call_of_a_triangular_product_as_stock_on_vars(G_res, ldGR, startTarget, lengthTarget, rhs,
                                                                                             ldB, G_rhs, ldGB, startBlock, width, n,
                                                                                             target_of, target_adjoint, alpha);
                        }
                        const auto buffer_of = [&lhs, startBlock](const long r, const long d) {
                              const long i = r - startBlock;
                              if (i == d) return UnitDiag ? 1.0 : lhs(startBlock + i, startBlock + d);
                              const bool inside = IsLower ? (i > d) : (i < d);
                              return inside ? lhs(startBlock + i, startBlock + d) : 0.0;
                        };
                        const auto buffer_adjoint = [&add_to_L, startBlock](const long r, const long d, const double b,
                                                                            const double c) {
                              const long i = r - startBlock;
                              const bool a_place_of_L = (i == d) ? (!UnitDiag) : (IsLower ? (i > d) : (i < d));
                              if (a_place_of_L) add_to_L(startBlock + i, startBlock + d, b, c);
                        };
                        reverse_of_a_gebp_call_of_a_triangular_product_as_stock_on_vars(G_res, ldGR, startBlock, width, rhs, ldB,
                                                                                       G_rhs, ldGB, startBlock, width, n, buffer_of,
                                                                                       buffer_adjoint, alpha);
                  }
            }
      }

}

//// (cut VS1c (b3): the reverse of block_householder_triangular_factor_as_stock_on_vars, each of stock's nodes' own
////  partial line, the last made first. T is the factor as made; G_T (row-major) holds its adjoints and is spent; V's
////  adjoints go to G_V (column stride ldGV), h's to G_h. Rows from i = 0 up: T(i, i) = h_i's own node; the row's
////  updates from j = i + 1 up, each its adds and p = z_j T(j, l) (l descending), then M_j = z_j T(j, j); then row i's
////  trmv: its panels from the last, each its gevv entries (adj_alpha = G alpha; v1 += adj_alpha v2, v2 += adj_alpha v1;
////  alpha += G result, gevv's own dotval_ taken as its result, the 11:5x ruling's edge) and its in-panel entries (m2 =
////  alpha v_ii, then m = alpha sum and the sum's products); then alpha = (1 1) neg and neg = -h_i. z, z_adjoints:
////  rooms of nb numbers)
inline void reverse_of_block_householder_triangular_factor_as_stock_on_vars(const double* T,
                                                                           double* G_T,
                                                                           const double* V,
                                                                           const long ldV,
                                                                           const long rowsV,
                                                                           const long nb,
                                                                           const double* h,
                                                                           double* G_V,
                                                                           const long ldGV,
                                                                           double* G_h,
                                                                           double* z,
                                                                           double* z_adjoints) {

      constexpr long PanelWidth = static_cast<long>(EIGEN_TUNE_TRIANGULAR_PANEL_WIDTH);
      //// (cut TD1: T(i, i) is h_i's own node, so each term of T's diagonal goes straight into G_h, h's running
      ////  adjoint: P2's by its caller, M_j's here)
      for (long i = 0; i < nb; i++) {
            const long rs = rowsV - i - 1;
            const long rt = nb - i - 1;
            if (rt <= 0) continue;
            trmv_row_of_the_triangular_factor_as_stock_on_vars(z, V, ldV, rowsV, nb, h, i);
            for (long t = 0; t < rt; t++) z_adjoints[t] = 0.0;
            for (long j = i + 1; j < nb; j++) {
                  const double z_of_j = z[j - i - 1];
                  for (long l = nb - 1; l > j; l--) {
                        const double adj = G_T[i * nb + l];
                        double p_adjoint = 0.0;
                        p_adjoint += adj;
                        z_adjoints[j - i - 1] += T[j * nb + l] * p_adjoint;
                        G_T[j * nb + l] += z_of_j * p_adjoint;
                  }
                  const double adj = G_T[i * nb + j];
                  z_adjoints[j - i - 1] += T[j * nb + j] * adj;
                  G_h[j] += z_of_j * adj;
            }
            const double minus_h = -h[i];
            const double actual_alpha = (1.0 * 1.0) * minus_h;
            double alpha_adjoint = 0.0;
            const double* const v = V + (i + 1) + i * ldV;
            const double* const B = V + (i + 1) + (i + 1) * ldV;
            double* const gv = G_V + (i + 1) + i * ldGV;
            double* const gB = G_V + (i + 1) + (i + 1) * ldGV;
            const long diagSize = std::min(rt, rs);
            const long cols = rs;
            if (diagSize > 0) {
                  for (long pi = ((diagSize - 1) / PanelWidth) * PanelWidth; pi >= 0; pi -= PanelWidth) {
                        const long width = std::min(PanelWidth, diagSize - pi);
                        const long r = cols - pi - width;
                        if (r > 0) {
                              const long s = pi + width;
                              for (long t = width - 1; t >= 0; t--) {
                                    const double adj = z_adjoints[pi + t];
                                    const double adj_alpha = adj * actual_alpha;
                                    for (long k = 0; k < r; k++) {
                                          gB[(s + k) + (pi + t) * ldGV] += adj_alpha * v[s + k];
                                          gv[s + k] += adj_alpha * B[(s + k) + (pi + t) * ldV];
                                    }
                                    const double result = result_of_eval_gevv(B + s + (pi + t) * ldV, 1, v + s, 1, r);
                                    alpha_adjoint += adj * result;
                              }
                        }
                        for (long k = width - 1; k >= 0; k--) {
                              const long ii = pi + k;
                              const double adj = z_adjoints[ii];
                              alpha_adjoint += v[ii] * adj;
                              gv[ii] += actual_alpha * adj;
                              const long s = ii + 1;
                              const long rr = width - k - 1;
                              if (rr > 0) {
                                    const double sum = sum_of_products_rounded_apart(B + s + ii * ldV, 1, v + s, 1, rr);
                                    alpha_adjoint += sum * adj;
                                    double s_adjoint = 0.0;
                                    s_adjoint += actual_alpha * adj;
                                    for (long l = rr - 1; l >= 0; l--) {
                                          gB[(s + l) + ii * ldGV] += v[s + l] * s_adjoint;
                                          gv[s + l] += B[(s + l) + ii * ldV] * s_adjoint;
                                    }
                              }
                        }
                  }
            }
            double minus_h_adjoint = 0.0;
            minus_h_adjoint += 1.0 * alpha_adjoint;
            G_h[i] -= minus_h_adjoint;
      }

}

//// (cut VS1c (b3), with the checker's 04:1x condition: the reverse of a block step of the stan::math::var arithmetic
////  form (P1, P2, P3) over all of mat's total_cols columns, in three passes, each over the chunks from the last, so
////  each adjoint takes its terms as stock's reverse gives them (all of P3's before any of P1's): pass 1, P3's V terms;
////  pass 2, P2's T terms; pass 3, P1's V terms and mat-before's. Each chunk's tmp and T_tmp, and the rhs-side adjoints
////  a pass needs, are made again from mat_before by the forward's own calls. G_mat holds mat's adjoints after the step
////  and becomes those before it; mat's adjoint passes P3 through)
inline void reverse_of_a_block_householder_step_as_stock_on_vars(const double* mat_before,
                                                                const long ld_of_mat,
                                                                double* G_mat,
                                                                const long ld_of_G,
                                                                const double* V,
                                                                const long ldV,
                                                                const long rowsV,
                                                                const long nb,
                                                                const double* T,
                                                                const bool forward,
                                                                double* G_V,
                                                                const long ldGV,
                                                                double* G_T,
                                                                double* G_h,
                                                                const long total_cols,
                                                                const long columns_of_a_chunk,
                                                                double* tmp,
                                                                double* T_tmp,
                                                                double* G_tmp,
                                                                double* G_T_tmp) {

      //// (cut TD1: T(i, i) is h_i's own node, so P2's terms at T's diagonal go straight into G_h, h's running adjoint)
      if (total_cols <= 0) return;
      const long chunk = std::max(1L, columns_of_a_chunk);
      const long last_c0 = ((total_cols - 1) / chunk) * chunk;
      const auto remake = [&](const long c0, const long n) {
            for (long t = 0; t < nb * n; t++) tmp[t] = 0.0;
            triangular_times_dense_as_stock_on_vars<false, true>(V, ldV, 1, nb, rowsV, mat_before + c0 * ld_of_mat, ld_of_mat, tmp, nb, n,
                                                                 c0, total_cols, 1.0);
            for (long t = 0; t < nb * n; t++) T_tmp[t] = 0.0;
            if (forward) {
                  triangular_times_dense_as_stock_on_vars<false, false>(T, nb, 1, nb, nb, tmp, nb, T_tmp, nb, n, c0, total_cols, 1.0);
            } else {
                  triangular_times_dense_as_stock_on_vars<true, false>(T, 1, nb, nb, nb, tmp, nb, T_tmp, nb, n, c0, total_cols, 1.0);
            }
      };
      const auto P3_reversed = [&](const long c0, const long n, double* G_V_or_none) {
            for (long t = 0; t < nb * n; t++) G_T_tmp[t] = 0.0;
            reverse_of_triangular_times_dense_as_stock_on_vars<true, true>(V, 1, ldV, G_V_or_none, 1, ldGV, nullptr, rowsV, nb, T_tmp, nb,
                                                                           G_T_tmp, nb, G_mat + c0 * ld_of_G, ld_of_G, n, total_cols, -1.0);
      };
      const auto P2_reversed = [&](const long n, double* G_T_or_none) {
            for (long t = 0; t < nb * n; t++) G_tmp[t] = 0.0;
            if (forward) {
                  reverse_of_triangular_times_dense_as_stock_on_vars<false, false>(T, nb, 1, G_T_or_none, nb, 1, G_h, nb, nb, tmp, nb, G_tmp,
                                                                                   nb, G_T_tmp, nb, n, total_cols, 1.0);
            } else {
                  reverse_of_triangular_times_dense_as_stock_on_vars<true, false>(T, 1, nb, G_T_or_none, 1, nb, G_h, nb, nb, tmp, nb, G_tmp,
                                                                                  nb, G_T_tmp, nb, n, total_cols, 1.0);
            }
      };
      for (long c0 = last_c0; c0 >= 0; c0 -= chunk) {
            const long n = std::min(chunk, total_cols - c0);
            remake(c0, n);
            P3_reversed(c0, n, G_V);
      }
      for (long c0 = last_c0; c0 >= 0; c0 -= chunk) {
            const long n = std::min(chunk, total_cols - c0);
            remake(c0, n);
            P3_reversed(c0, n, nullptr);
            P2_reversed(n, G_T);
      }
      for (long c0 = last_c0; c0 >= 0; c0 -= chunk) {
            const long n = std::min(chunk, total_cols - c0);
            remake(c0, n);
            P3_reversed(c0, n, nullptr);
            P2_reversed(n, nullptr);
            reverse_of_triangular_times_dense_as_stock_on_vars<false, true>(V, ldV, 1, G_V, ldGV, 1, nullptr, nb, rowsV, mat_before + c0 * ld_of_mat,
                                                                            ld_of_mat, G_mat + c0 * ld_of_G, ld_of_G, G_tmp, nb, n, total_cols,
                                                                            1.0);
      }

}

//// (cut VS1d: the reverse of householder_applied_on_the_left_as_stock_on_vars, each of stock's nodes' own partial
////  line, the last node made first, on the build's own flags as stock's chain() lines are. G (column stride ldG) holds
////  the corner's adjoints after the step and becomes those before it; D (column stride ldD) is the corner kept before
////  the step; e_adjoints and tau_adjoint take e's and tau's. t, tp and te are made again from D by the forward's own
////  calls, so they are the forward's numbers. The nodes, in the forward's order: t_j = 0 + gevv (one column: 0 + 1 s,
////  s the dot's sum of e_k b_k); tp_j = t_j + r0_j; q_j = tau tp_j and r0_j - q_j; te_i = tau e_i; p_ij = tp_j te_i and
////  d_ij - p_ij. rows = 1: f = 1 - tau and x f)
inline void reverse_of_householder_applied_on_the_left_as_stock_on_vars(double* G,
                                                                       const long ldG,
                                                                       const double* D,
                                                                       const long ldD,
                                                                       const long rows,
                                                                       const long cols,
                                                                       const double* e,
                                                                       const double tau,
                                                                       double* e_adjoints,
                                                                       double& tau_adjoint,
                                                                       double* t,
                                                                       double* tp,
                                                                       double* tp_adjoints,
                                                                       double* te,
                                                                       double* te_adjoints) {

      if (rows == 1) {
            const double f = 1.0 - tau;
            double f_adjoint = 0.0;
            for (long j = cols - 1; j >= 0; j--) {
                  const double adj = G[j * ldG];
                  double x_adjoint = 0.0;
                  x_adjoint += f * adj;
                  f_adjoint += D[j * ldD] * adj;
                  G[j * ldG] = x_adjoint;
            }
            tau_adjoint -= f_adjoint;
            return;
      }
      if (tau == 0.0) return;
      const long n = rows - 1;
      if (cols == 1) {
            const double dot = sum_of_products_rounded_apart(e, 1, D + 1, 1, n);
            t[0] = 0.0 + 1.0 * dot;
      } else {
            for (long j = 0; j < cols; j++) t[j] = 0.0 + gevv_value_as_stock_on_vars(D + 1 + j * ldD, 1, e, 1, n);
      }
      for (long j = 0; j < cols; j++) {
            tp[j] = t[j] + D[j * ldD];
            tp_adjoints[j] = 0.0;
      }
      for (long i = 0; i < n; i++) {
            te[i] = tau * e[i];
            te_adjoints[i] = 0.0;
      }
      //// (bottom: d_ij - p_ij, d += adj, p -= adj; p_ij = tp_j te_i, tp += te p_adj, te += tp p_adj)
      for (long j = cols - 1; j >= 0; j--) {
            for (long i = n - 1; i >= 0; i--) {
                  const double adj = G[1 + i + j * ldG];
                  double p_adjoint = 0.0;
                  p_adjoint -= adj;
                  tp_adjoints[j] += te[i] * p_adjoint;
                  te_adjoints[i] += tp[j] * p_adjoint;
            }
      }
      //// (te_i = tau e_i: tau += e te_adj, e += tau te_adj)
      for (long i = n - 1; i >= 0; i--) {
            tau_adjoint += e[i] * te_adjoints[i];
            e_adjoints[i] += tau * te_adjoints[i];
      }
      //// (row(0): r0_j - q_j, r0 += adj, q -= adj; q_j = tau tp_j, tau += tp q_adj, tp += tau q_adj)
      for (long j = cols - 1; j >= 0; j--) {
            const double adj = G[j * ldG];
            double q_adjoint = 0.0;
            q_adjoint -= adj;
            tau_adjoint += tp[j] * q_adjoint;
            tp_adjoints[j] += tau * q_adjoint;
      }
      //// (tp_j = t_j + r0_j: both += tp_adj; t_j = 0 + g_j: g += t_adj)
      for (long j = cols - 1; j >= 0; j--) G[j * ldG] += tp_adjoints[j];
      if (cols == 1) {
            //// (m = alpha s, alpha the constant 1: s += alpha m_adj; the dot's adds give each product s's adjoint;
            ////  e_k b_k: e += b p_adj, b += e p_adj)
            double s_adjoint = 0.0;
            s_adjoint += 1.0 * tp_adjoints[0];
            for (long k = n - 1; k >= 0; k--) {
                  e_adjoints[k] += D[1 + k] * s_adjoint;
                  G[1 + k] += e[k] * s_adjoint;
            }
      } else {
            //// (gevv_vvv_vari::chain: adj_alpha = adj alpha; v1 += adj_alpha v2, v2 += adj_alpha v1, in i order)
            for (long j = cols - 1; j >= 0; j--) {
                  const double adj_alpha = tp_adjoints[j] * 1.0;
                  for (long k = 0; k < n; k++) {
                        G[1 + k + j * ldG] += adj_alpha * e[k];
                        e_adjoints[k] += adj_alpha * D[1 + k + j * ldD];
                  }
            }
      }

}

//// (cut VS1d: the reverse of householder_made_in_place_as_stock_on_vars, each of stock's nodes' own partial line, the
////  last node made first. x is the column kept before the step (n numbers); beta and tau the step's outputs, essential
////  its output tail (n - 1). x_adjoints holds beta's adjoint at [0] and the essential part's after it, and becomes x's;
////  tau_adjoint is tau's. The tol branch: beta is c0's own node, so c0 keeps beta's adjoint; the essential part and tau
////  are constants. Else, in the forward's order: the squaredNorm's p_i = x_i x_i and sums, a2 = c0 c0, u = a2 + s,
////  beta0 = sqrt(u), beta = -beta0 for c0 >= 0, d = c0 - beta, e_i = x_i / d, nb = beta - c0, tau = nb / beta)
inline void reverse_of_householder_made_in_place_as_stock_on_vars(const double* x,
                                                                 const long n,
                                                                 const double beta,
                                                                 double* x_adjoints,
                                                                 const double tau_adjoint) {

      const double tailSqNorm = (n == 1) ? 0.0 : sum_of_products_rounded_apart(x + 1, 1, x + 1, 1, n - 1);
      const double tol = (std::numeric_limits<double>::min)();
      double s_adjoint = 0.0;
      if (tailSqNorm <= tol) {
            for (long i = 1; i < n; i++) x_adjoints[i] = 0.0;
      } else {
            const double c0 = x[0];
            const bool negated = (c0 >= 0.0);
            const double beta0 = negated ? -beta : beta;
            const double d = c0 - beta;
            const double nb = beta - c0;
            double beta_adjoint = x_adjoints[0];
            double c0_adjoint = 0.0;
            double d_adjoint = 0.0;
            double nb_adjoint = 0.0;
            //// (tau = nb / beta)
            nb_adjoint += tau_adjoint / beta;
            beta_adjoint -= tau_adjoint * nb / (beta * beta);
            //// (nb = beta - c0)
            beta_adjoint += nb_adjoint;
            c0_adjoint -= nb_adjoint;
            //// (e_i = x_i / d, the last first; x_i's first adjoint)
            for (long i = n - 1; i >= 1; i--) {
                  const double adj = x_adjoints[i];
                  double x_i_adjoint = 0.0;
                  x_i_adjoint += adj / d;
                  d_adjoint -= adj * x[i] / (d * d);
                  x_adjoints[i] = x_i_adjoint;
            }
            //// (d = c0 - beta)
            c0_adjoint += d_adjoint;
            beta_adjoint -= d_adjoint;
            //// (beta = -beta0, or beta0's own node)
            double beta0_adjoint = 0.0;
            if (negated) {
                  beta0_adjoint -= beta_adjoint;
            } else {
                  beta0_adjoint = beta_adjoint;
            }
            //// (beta0 = sqrt(u): u += adj / (2 beta0) when beta0 != 0; u = a2 + s; a2 = c0 c0, both lines)
            double u_adjoint = 0.0;
            if (beta0 != 0.0) {
                  u_adjoint += beta0_adjoint / (2.0 * beta0);
            }
            double a2_adjoint = 0.0;
            a2_adjoint += u_adjoint;
            s_adjoint += u_adjoint;
            c0_adjoint += c0 * a2_adjoint;
            c0_adjoint += c0 * a2_adjoint;
            x_adjoints[0] = c0_adjoint;
      }
      //// (the squaredNorm's sums give each p_i s's adjoint; p_i = x_i x_i, both lines)
      for (long i = n - 1; i >= 1; i--) {
            x_adjoints[i] += x[i] * s_adjoint;
            x_adjoints[i] += x[i] * s_adjoint;
      }

}

//// Eigen's apply_block_householder_on_the_left (BlockHouseholder.h 85-106), its T and its two products in the
//// store, a chunk of columns of mat at a time: if forward mat = H0 H1 ... mat, else mat = ... H1 H0 mat
//// (cut VS1c (b1): the either form; the old name is the double form. The stan::math::var arithmetic form builds T
////  that way; its three products stay the double form until VS1c (b2))
template <bool stock_runs_it_on_vars, typename MatrixType, typename VectorsType, typename CoeffsType, typename S>
inline void block_householder_on_the_left_by_columns_of_either_form(MatrixType& mat,
                                                                    const VectorsType& vectors,
                                                                    const CoeffsType& hCoeffs,
                                                                    const bool forward,
                                                                    const householder_workspace_in_the_store<S>& w);
template <typename MatrixType, typename VectorsType, typename CoeffsType, typename S>
inline void block_householder_on_the_left_by_columns(MatrixType& mat,
                                                     const VectorsType& vectors,
                                                     const CoeffsType& hCoeffs,
                                                     const bool forward,
                                                     const householder_workspace_in_the_store<S>& w) {

      block_householder_on_the_left_by_columns_of_either_form<false>(mat, vectors, hCoeffs, forward, w);

}
template <bool stock_runs_it_on_vars, typename MatrixType, typename VectorsType, typename CoeffsType, typename S>
inline void block_householder_on_the_left_by_columns_of_either_form(MatrixType& mat,
                                                                    const VectorsType& vectors,
                                                                    const CoeffsType& hCoeffs,
                                                                    const bool forward,
                                                                    const householder_workspace_in_the_store<S>& w) {

      using map_of_a_matrix = Eigen::Map<Eigen::Matrix<S, -1, -1>>;
      using map_of_a_row_major_matrix = Eigen::Map<Eigen::Matrix<S, -1, -1, Eigen::RowMajor>>;
      const Eigen::Index nbVecs = vectors.cols();
      map_of_a_row_major_matrix T(w.T, nbVecs, nbVecs);
      if constexpr (stock_runs_it_on_vars) {
            //// (cut VS1c (b1): a real scalar's conjugate() is the coefficients themselves, so both directions build T so)
            block_householder_triangular_factor_as_stock_on_vars(w.T, vectors.data(), static_cast<long>(vectors.outerStride()),
                                                                 static_cast<long>(vectors.rows()), static_cast<long>(nbVecs),
                                                                 hCoeffs.data());
      } else if (forward) {
            Eigen::internal::make_block_householder_triangular_factor(T, vectors, hCoeffs);
      } else {
            Eigen::internal::make_block_householder_triangular_factor(T, vectors, hCoeffs.conjugate());
      }
      const Eigen::TriangularView<const VectorsType, Eigen::UnitLower> V(vectors);
      //// (A -= V T V^* A, Eigen's three lines, for each chunk of A's columns)
      const Eigen::Index cols = mat.cols();
      if constexpr (stock_runs_it_on_vars) {
            //// (cut VS1c (b2): P1 tmp = V^T mat, UnitUpper, row-major V^T(i, k) = V(k, i), into zeros, alpha 1; P2 tmp
            ////  = T^T tmp (Lower, T^T(i, k) = T(k, i)) or T tmp (Upper), into zeros as its aliasing makes it, alpha 1;
            ////  P3 mat -= V tmp, UnitLower, alpha -1; each by stock's triangular product on stan::math::var arithmetic)
            const long nb = static_cast<long>(nbVecs);
            const long rows_of_V = static_cast<long>(vectors.rows());
            const long ld_of_V = static_cast<long>(vectors.outerStride());
            const long ld_of_mat = static_cast<long>(mat.outerStride());
            const long total_cols = static_cast<long>(cols);
            for (long c0 = 0; c0 < total_cols; c0 += w.columns_of_a_chunk) {
                  const long n = std::min(w.columns_of_a_chunk, total_cols - c0);
                  double* const tmp = w.V_adjoint_times_A;
                  double* const T_tmp = w.T_times_V_adjoint_times_A;
                  double* const mat_of_the_chunk = mat.data() + c0 * ld_of_mat;
                  for (long t = 0; t < nb * n; t++) tmp[t] = 0.0;
                  triangular_times_dense_as_stock_on_vars<false, true>(vectors.data(), ld_of_V, 1, nb, rows_of_V,
                                                                       mat_of_the_chunk, ld_of_mat, tmp, nb, n, c0,
                                                                       total_cols, 1.0);
                  for (long t = 0; t < nb * n; t++) T_tmp[t] = 0.0;
                  if (forward) {
                        triangular_times_dense_as_stock_on_vars<false, false>(w.T, nb, 1, nb, nb, tmp, nb, T_tmp, nb, n, c0,
                                                                              total_cols, 1.0);
                  } else {
                        triangular_times_dense_as_stock_on_vars<true, false>(w.T, 1, nb, nb, nb, tmp, nb, T_tmp, nb, n, c0,
                                                                             total_cols, 1.0);
                  }
                  triangular_times_dense_as_stock_on_vars<true, true>(vectors.data(), 1, ld_of_V, rows_of_V, nb, T_tmp, nb,
                                                                      mat_of_the_chunk, ld_of_mat, n, c0, total_cols, -1.0);
            }
            return;
      }
      for (Eigen::Index c0 = 0; c0 < cols; c0 += w.columns_of_a_chunk) {
            const Eigen::Index n = std::min<Eigen::Index>(w.columns_of_a_chunk, cols - c0);
            map_of_a_matrix tmp(w.V_adjoint_times_A, nbVecs, n);
            map_of_a_matrix T_tmp(w.T_times_V_adjoint_times_A, nbVecs, n);
            auto mat_of_the_chunk = mat.middleCols(c0, n);
            tmp.noalias() = V.adjoint() * mat_of_the_chunk;
            if (forward) {
                  T_tmp.noalias() = T.template triangularView<Eigen::Upper>() * tmp;
            } else {
                  T_tmp.noalias() = T.template triangularView<Eigen::Upper>().adjoint() * tmp;
            }
            mat_of_the_chunk.noalias() -= V * T_tmp;
      }

}

//// Eigen's householder_qr_inplace_blocked::run (HouseholderQR.h 304-356) with Eigen's block of 48, in place over the
//// store: on return mat holds R on and above its diagonal and the Householder vectors below it, hCoeffs their
//// coefficients, as HouseholderQR's m_qr and m_hCoeffs
//// (cut VS1c: stock_runs_it_on_vars picks the panel's arithmetic: false, Eigen's own on numbers (the old name, for
////  JacobiSVD's and pseudo_eigen's callers, whose stock runs on value_of); true, stan::math::var's (the qr of vars).
////  The block steps after a panel are the double form in both until VS1c (b))
template <bool stock_runs_it_on_vars, typename S>
inline void householder_qr_in_the_store_of_either_form(Eigen::Map<Eigen::Matrix<S, -1, -1>>& mat,
                                                       Eigen::Map<Eigen::Matrix<S, -1, 1>>& hCoeffs,
                                                       const householder_workspace_in_the_store<S>& w);
template <typename S>
inline void householder_qr_in_the_store(Eigen::Map<Eigen::Matrix<S, -1, -1>>& mat,
                                        Eigen::Map<Eigen::Matrix<S, -1, 1>>& hCoeffs,
                                        const householder_workspace_in_the_store<S>& w) {

      householder_qr_in_the_store_of_either_form<false>(mat, hCoeffs, w);

}
inline void householder_qr_in_the_store_as_stock_on_vars(Eigen::Map<Eigen::Matrix<double, -1, -1>>& mat,
                                                         Eigen::Map<Eigen::Matrix<double, -1, 1>>& hCoeffs,
                                                         const householder_workspace_in_the_store<double>& w) {

      householder_qr_in_the_store_of_either_form<true>(mat, hCoeffs, w);

}
template <bool stock_runs_it_on_vars, typename S>
inline void householder_qr_in_the_store_of_either_form(Eigen::Map<Eigen::Matrix<S, -1, -1>>& mat,
                                                       Eigen::Map<Eigen::Matrix<S, -1, 1>>& hCoeffs,
                                                       const householder_workspace_in_the_store<S>& w) {

      using map_of_a_matrix = Eigen::Map<Eigen::Matrix<S, -1, -1>>;
      using map_of_a_column = Eigen::Map<Eigen::Matrix<S, -1, 1>>;
      const Eigen::Index rows = mat.rows();
      const Eigen::Index cols = mat.cols();
      const Eigen::Index size = std::min(rows, cols);
      const Eigen::Index blockSize = std::min<Eigen::Index>(block_of_eigens_householder_steps, size);
      for (Eigen::Index k = 0; k < size; k += blockSize) {
            const Eigen::Index bs = std::min(size - k, blockSize);
            const Eigen::Index tcols = cols - k - bs;
            const Eigen::Index brows = rows - k;
            Eigen::Block<map_of_a_matrix, -1, -1> A11_21 = mat.block(k, k, brows, bs);
            Eigen::Block<map_of_a_column, -1, 1> hCoeffsSegment = hCoeffs.segment(k, bs);
            if constexpr (stock_runs_it_on_vars) {
                  householder_qr_unblocked_as_stock_on_vars(&A11_21.coeffRef(0, 0), static_cast<long>(mat.outerStride()),
                                                            static_cast<long>(brows), static_cast<long>(bs),
                                                            &hCoeffsSegment.coeffRef(0), w.row, nullptr, 1);
            } else {
                  Eigen::internal::householder_qr_inplace_unblocked(A11_21, hCoeffsSegment, w.row);
            }
            if (tcols) {
                  Eigen::Block<map_of_a_matrix, -1, -1> A21_22 = mat.block(k, k + bs, brows, tcols);
                  block_householder_on_the_left_by_columns_of_either_form<stock_runs_it_on_vars>(A21_22, A11_21, hCoeffsSegment, false, w);
            }
      }

}

//// HouseholderSequence<vectors, coeffs>(OnTheLeft, not reversed, shift 0, its length set)::applyThisOnTheLeft(dst,
//// workspace, inputIsIdentity) (HouseholderSequence.h 370-413): dst = H0 H1 ... H(length - 1) dst
//// (cut VS1c: the either form, as householder_qr_in_the_store_of_either_form; the old name is the double form)
template <bool stock_runs_it_on_vars, typename S, typename Dest>
inline void householder_sequence_on_the_left_of_either_form(const Eigen::Map<Eigen::Matrix<S, -1, -1>>& vectors,
                                                            const Eigen::Map<Eigen::Matrix<S, -1, 1>>& coeffs,
                                                            const Eigen::Index length,
                                                            Dest& dst,
                                                            const bool inputIsIdentity,
                                                            const householder_workspace_in_the_store<S>& w);
template <typename S, typename Dest>
inline void householder_sequence_on_the_left(const Eigen::Map<Eigen::Matrix<S, -1, -1>>& vectors,
                                             const Eigen::Map<Eigen::Matrix<S, -1, 1>>& coeffs,
                                             const Eigen::Index length,
                                             Dest& dst,
                                             const bool inputIsIdentity,
                                             const householder_workspace_in_the_store<S>& w) {

      householder_sequence_on_the_left_of_either_form<false>(vectors, coeffs, length, dst, inputIsIdentity, w);

}
template <bool stock_runs_it_on_vars, typename S, typename Dest>
inline void householder_sequence_on_the_left_of_either_form(const Eigen::Map<Eigen::Matrix<S, -1, -1>>& vectors,
                                                            const Eigen::Map<Eigen::Matrix<S, -1, 1>>& coeffs,
                                                            const Eigen::Index length,
                                                            Dest& dst,
                                                            const bool inputIsIdentity,
                                                            const householder_workspace_in_the_store<S>& w) {

      using map_of_a_matrix = Eigen::Map<Eigen::Matrix<S, -1, -1>>;
      constexpr Eigen::Index BlockSize = block_of_eigens_householder_steps;
      const Eigen::Index rows = vectors.rows();
      if (length >= BlockSize && dst.cols() > 1) {
            const Eigen::Index blockSize = length < Eigen::Index(2 * BlockSize) ? (length + 1) / 2 : BlockSize;
            for (Eigen::Index i = 0; i < length; i += blockSize) {
                  const Eigen::Index end = length - i;
                  const Eigen::Index k = std::max<Eigen::Index>(0, end - blockSize);
                  const Eigen::Index bs = end - k;
                  const Eigen::Index start = k;
                  Eigen::Block<const map_of_a_matrix, -1, -1> sub_vecs(vectors, start, k, rows - start, bs);
                  const Eigen::Index dstStart = dst.rows() - rows + k;
                  const Eigen::Index dstRows = rows - k;
                  Eigen::Block<Dest, -1, -1> sub_dst(dst, dstStart, inputIsIdentity ? dstStart : 0, dstRows,
                                                     inputIsIdentity ? dstRows : dst.cols());
                  block_householder_on_the_left_by_columns_of_either_form<stock_runs_it_on_vars>(sub_dst, sub_vecs, coeffs.segment(k, bs), true, w);
            }
      } else {
            for (Eigen::Index kk = 0; kk < length; kk++) {
                  const Eigen::Index actual_k = length - kk - 1;
                  const Eigen::Index dstStart = rows - actual_k;
                  auto corner = dst.bottomRightCorner(dstStart, inputIsIdentity ? dstStart : dst.cols());
                  if constexpr (stock_runs_it_on_vars) {
                        //// (cut VS1c: the same reflector in stan::math::var's arithmetic)
                        householder_applied_on_the_left_as_stock_on_vars(corner.data(), static_cast<long>(corner.outerStride()),
                                                                         static_cast<long>(corner.rows()),
                                                                         static_cast<long>(corner.cols()),
                                                                         vectors.data() + (actual_k + 1) + actual_k * vectors.outerStride(),
                                                                         coeffs.coeff(actual_k), w.row);
                  } else {
                        corner.applyHouseholderOnTheLeft(vectors.col(actual_k).tail(rows - actual_k - 1),
                                                         coeffs.coeff(actual_k), w.row);
                  }
            }
      }

}

//// HouseholderSequence::evalTo(dst, workspace) (HouseholderSequence.h 286-335), dst not the vectors: the rows x rows
//// matrix Q = H0 H1 ... H(length - 1), as `matrix_t Q = qr.householderQ();` makes it
//// (cut VS1c: the either form, as householder_qr_in_the_store_of_either_form; the old name is the double form)
template <bool stock_runs_it_on_vars, typename S>
inline void householder_sequence_into_of_either_form(const Eigen::Map<Eigen::Matrix<S, -1, -1>>& vectors,
                                                     const Eigen::Map<Eigen::Matrix<S, -1, 1>>& coeffs,
                                                     const Eigen::Index length,
                                                     Eigen::Map<Eigen::Matrix<S, -1, -1>>& dst,
                                                     const householder_workspace_in_the_store<S>& w) {

      constexpr Eigen::Index BlockSize = block_of_eigens_householder_steps;
      const Eigen::Index rows = vectors.rows();
      dst.setIdentity();
      if (length > BlockSize) {
            householder_sequence_on_the_left_of_either_form<stock_runs_it_on_vars>(vectors, coeffs, length, dst, true, w);
      } else {
            for (Eigen::Index k = length - 1; k >= 0; k--) {
                  const Eigen::Index cornerSize = rows - k;
                  auto corner = dst.bottomRightCorner(cornerSize, cornerSize);
                  if constexpr (stock_runs_it_on_vars) {
                        //// (cut VS1c: the same reflector in stan::math::var's arithmetic)
                        householder_applied_on_the_left_as_stock_on_vars(corner.data(), static_cast<long>(corner.outerStride()),
                                                                         static_cast<long>(cornerSize),
                                                                         static_cast<long>(cornerSize),
                                                                         vectors.data() + (k + 1) + k * vectors.outerStride(),
                                                                         coeffs.coeff(k), w.row);
                  } else {
                        corner.applyHouseholderOnTheLeft(vectors.col(k).tail(rows - k - 1), coeffs.coeff(k), w.row);
                  }
            }
      }

}
template <typename S>
inline void householder_sequence_into(const Eigen::Map<Eigen::Matrix<S, -1, -1>>& vectors,
                                      const Eigen::Map<Eigen::Matrix<S, -1, 1>>& coeffs,
                                      const Eigen::Index length,
                                      Eigen::Map<Eigen::Matrix<S, -1, -1>>& dst,
                                      const householder_workspace_in_the_store<S>& w) {

      householder_sequence_into_of_either_form<false>(vectors, coeffs, length, dst, w);

}

//// (cut VS1c (b3): one block of householder_qr_inplace_blocked::run on stan::math::var arithmetic, as
////  householder_qr_in_the_store_of_either_form<true> runs it: at k, the panel's bs columns by the unblocked steps, then
////  the block step on the trailing columns, backward. A (column stride ldA) is the matrix whose block starts at (k, k);
////  brows = its rows from k, tcols = its columns after the panel. The forward and the reverse's replay both call it)
inline void one_block_of_the_factor_as_stock_on_vars(double* A,
                                                     const long ldA,
                                                     const long k,
                                                     const long bs,
                                                     const long brows,
                                                     const long tcols,
                                                     double* h,
                                                     const householder_workspace_in_the_store<double>& w) {

      householder_qr_unblocked_as_stock_on_vars(A + k + k * ldA, ldA, brows, bs, h + k, w.row, nullptr, 1);
      if (tcols > 0) {
            Eigen::Map<Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> trailing(A + k + (k + bs) * ldA, brows, tcols,
                                                                                    Eigen::OuterStride<>(ldA));
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> panel(A + k + k * ldA, brows, bs,
                                                                                             Eigen::OuterStride<>(ldA));
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> coefficients(h + k, bs);
            block_householder_on_the_left_by_columns_of_either_form<true>(trailing, panel, coefficients, false, w);
      }

}

//// (cut VS1c (b3): one block of HouseholderSequence::applyThisOnTheLeft's blocked branch on stan::math::var
////  arithmetic (HouseholderSequence.h 374-389), as householder_sequence_on_the_left_of_either_form<true> runs it: the
////  reflectors k .. k + bs - 1 of A's vectors (column stride ldA, R rows) onto dst (R x cols_of_dst, column stride
////  ldD), forward; sub_dst is dst's rows k.. and, with an identity input, its columns k.., else all its columns)
inline void one_block_of_Q_as_stock_on_vars(double* dst,
                                            const long ldD,
                                            const long cols_of_dst,
                                            const double* A,
                                            const long ldA,
                                            const long R,
                                            const double* h,
                                            const long k,
                                            const long bs,
                                            const bool identity,
                                            const householder_workspace_in_the_store<double>& w) {

      const long rows = R - k;
      const long col0 = identity ? k : 0;
      const long cols = identity ? rows : cols_of_dst;
      Eigen::Map<Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> sub_dst(dst + k + col0 * ldD, rows, cols,
                                                                              Eigen::OuterStride<>(ldD));
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>, 0, Eigen::OuterStride<>> sub_vecs(A + k + k * ldA, rows, bs,
                                                                                          Eigen::OuterStride<>(ldA));
      const Eigen::Map<const Eigen::Matrix<double, -1, 1>> coefficients(h + k, bs);
      block_householder_on_the_left_by_columns_of_either_form<true>(sub_dst, sub_vecs, coefficients, true, w);

}

//// (agent 092, 25 Nov 22:2x, Enzo's 22:1x ruling "u need to make sure it doesnt grow with N": the route below ran
////  Stan's own body on vars on the MAIN tape, so its varis grew with R x C x min_size. Kept, never compiled (the macro is
////  never defined); the route of one node is after the #endif)
#ifdef NICOSTAN_QR_ON_THE_MAIN_TAPE_OF_BEFORE_THE_22_1X_RULING
//// The one node that gives a result's adjoints, added in its store by every reader of the result, to the vars Stan's
//// own body made for it (made after those vars, before any reader: its reverse runs after every reader's and before
//// Stan's own tape of the body), a chunk of elements at a time
class node_of_vars_given_their_adjoints_from_the_store final : public stan::math::vari {

public:
      const stan::math::var* vars_;
      const double* adjoints_;
      const long n_;
      const long elements_of_a_chunk_;

      node_of_vars_given_their_adjoints_from_the_store(const stan::math::var* vars,
                                                       const double* adjoints,
                                                       const long n,
                                                       const long elements_of_a_chunk)
          : stan::math::vari(0.0),
            vars_(vars),
            adjoints_(adjoints),
            n_(n),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            for (long s = 0; s < n_; s += elements_of_a_chunk_) {
                  const long e = std::min(n_, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) {
                        if (vars_[k].vi_ != nullptr) vars_[k].vi_->adj_ += adjoints_[k];
                  }
            }

      }

};
//// (a R x C matrix of vars Stan's own body made in the store, given as the caller's matrix of vars Result, held over
////  two stores of the evaluation, its values and its adjoints, as the engine holds a matrix result:
////  hold_a_matrix_over_two_stores_of_the_evaluation, functions/stochastic_column_constrain.hpp:27)
template <typename Result>
inline Result matrix_of_vars_held_over_two_stores(const stan::math::var* vars,
                                                  const long R,
                                                  const long C,
                                                  const long elements_of_a_chunk) {

      namespace ac = ::nico::auto_chunking;
      const long n = R * C;
      double* const values = ac::numbers_of_the_evaluation(n > 0 ? n : 1L);
      double* const adjoints = ac::numbers_of_the_evaluation(n > 0 ? n : 1L);
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long e = std::min(n, s + elements_of_a_chunk);
            for (long k = s; k < e; k++) {
                  values[k] = vars[k].vi_->val_;
                  adjoints[k] = 0.0;
            }
      }
      (void)(new node_of_vars_given_their_adjoints_from_the_store(vars, adjoints, n, elements_of_a_chunk));
      Result result;
      hold_a_matrix_over_two_stores_of_the_evaluation(result, values, adjoints, R, C);
      return result;

}

//// Stan's own `Eigen::HouseholderQR<matrix_t> qr(m.rows(), m.cols()); qr.compute(m);` for a matrix of vars m, over
//// the store: m's vars (its nodes, read a chunk of elements at a time: matrix_operand_of, fill_the_elements_of) are
//// the matrix factored in place, as HouseholderQR copies m into its m_qr
struct householder_qr_of_vars_in_the_store {

      stan::math::var* qr = nullptr;
      stan::math::var* hCoeffs = nullptr;
      householder_workspace_in_the_store<stan::math::var> w;
      long R = 0;
      long C = 0;
      long min_size = 0;
      long elements_of_a_chunk = 1;

};
template <typename EigMat>
inline householder_qr_of_vars_in_the_store householder_qr_of_a_matrix_of_vars(const EigMat& m) {

      using var = stan::math::var;
      static_assert(sizeof(var) == sizeof(stan::math::vari*), "a var is its node's pointer");
      householder_qr_of_vars_in_the_store q;
      q.R = static_cast<long>(m.rows());
      q.C = static_cast<long>(m.cols());
      q.min_size = std::min(q.R, q.C);
      const long widest = std::max(q.R, q.C);
      //// (cut CC3: the calculator's elements of one chunk over widest elements a line, as CC2's jacobi_svd)
      const long columns_of_a_chunk
          = std::max(1L, rows_of_a_chunk_by_the_calculator(widest * widest, bytes_of_a_row_of<EigMat>()) / std::max(1L, widest));
      q.elements_of_a_chunk = std::max(1L, columns_of_a_chunk * q.R);
      matrix_operand_run_by_chunks o = matrix_operand_of(m);
      const long n = q.R * q.C;
      for (long s = 0; s < n; s += q.elements_of_a_chunk) {
            fill_the_elements_of(o, m, s, std::min(q.elements_of_a_chunk, n - s));
      }
      //// (the nodes' store is the matrix factored: a var is its node's pointer, so each place already holds m's var)
      q.qr = reinterpret_cast<var*>(o.nodes);
      q.hCoeffs = elements_in_the_store<var>(q.min_size);
      q.w = householder_workspace_of<var>(widest, columns_of_a_chunk);
      Eigen::Map<Eigen::Matrix<var, -1, -1>> mat(q.qr, q.R, q.C);
      Eigen::Map<Eigen::Matrix<var, -1, 1>> hCoeffs(q.hCoeffs, q.min_size);
      householder_qr_in_the_store(mat, hCoeffs, q.w);
      return q;

}
//// (Stan's own Q: `matrix_t Q = qr.householderQ();` (fat, R x R) or `qr.householderQ() * matrix_t::Identity(m.rows(),
////  min_size)` (thin, R x min_size), then `if (qr.matrixQR().coeff(i, i) < 0) Q.col(i) *= -1.0;`, in the store)
inline stan::math::var* Q_of_a_householder_qr_of_vars(const householder_qr_of_vars_in_the_store& q,
                                                      const bool thin) {

      using var = stan::math::var;
      const long cols_of_Q = thin ? q.min_size : q.R;
      var* const Q_store = elements_in_the_store<var>(q.R * cols_of_Q);
      const Eigen::Map<Eigen::Matrix<var, -1, -1>> vectors(q.qr, q.R, q.C);
      const Eigen::Map<Eigen::Matrix<var, -1, 1>> coeffs(q.hCoeffs, q.min_size);
      Eigen::Map<Eigen::Matrix<var, -1, -1>> Q(Q_store, q.R, cols_of_Q);
      if (thin) {
            //// (HouseholderSequence::operator*, HouseholderSequence.h 424-428: res = Identity, applyThisOnTheLeft(res,
            ////  is_identity && res.rows() == res.cols()))
            Q.setIdentity();
            householder_sequence_on_the_left(vectors, coeffs, static_cast<Eigen::Index>(q.min_size), Q, q.R == q.min_size,
                                             q.w);
      } else {
            householder_sequence_into(vectors, coeffs, static_cast<Eigen::Index>(q.min_size), Q, q.w);
      }
      for (long i = 0; i < q.min_size; i++) {
            if (vectors.coeff(i, i) < 0) {
                  Q.col(i) *= -1.0;
            }
      }
      return Q_store;

}
//// (Stan's own R: fat (qr, qr_R): `matrix_t R = qr.matrixQR();`, its rows below C set to zero, its strictly lower part
////  set to zero and each row with a negative diagonal times -1; thin (qr_thin): `qr.matrixQR().topLeftCorner(min_size,
////  m.cols())`, its strictly lower part set to zero, the same rows times -1; in the store)
inline stan::math::var* R_of_a_householder_qr_of_vars(const householder_qr_of_vars_in_the_store& q,
                                                      const bool thin) {

      using var = stan::math::var;
      const long rows_of_R = thin ? q.min_size : q.R;
      var* const R_store = elements_in_the_store<var>(rows_of_R * q.C);
      const Eigen::Map<Eigen::Matrix<var, -1, -1>> qr(q.qr, q.R, q.C);
      Eigen::Map<Eigen::Matrix<var, -1, -1>> R(R_store, rows_of_R, q.C);
      R = qr.topRows(rows_of_R);
      if (thin) {
            R.template triangularView<Eigen::StrictlyLower>().setZero();
            for (long i = 0; i < q.min_size; ++i) {
                  if (R(i, i) < 0) {
                        R.row(i) *= -1.0;
                  }
            }
      } else {
            if (q.R > q.C) {
                  R.bottomRows(q.R - q.C).setZero();
            }
            for (long i = 0; i < q.min_size; i++) {
                  for (long j = 0; j < i; j++) {
                        R.coeffRef(i, j) = 0.0;
                  }
                  if (R(i, i) < 0) {
                        R.row(i) *= -1.0;
                  }
            }
      }
      return R_store;

}

//// The five routes (declared in functions/qr_declared.hpp), each Stan's own body of stan/math/prim/fun/NAME.hpp step for
//// step over the store, in Stan's order (Q made before R, as Stan's qr and qr_thin make them); the results held over
//// two stores of the evaluation, each with its one node giving the readers' adjoints to Stan's own vars
//// (qr: Q fat R x R, R fat R x C)
template <typename Result, typename EigMat>
Result qr_by_chunks(const EigMat& m) {

      using matrix_t = std::tuple_element_t<0, Result>;
      const householder_qr_of_vars_in_the_store q = householder_qr_of_a_matrix_of_vars(m);
      const stan::math::var* const Q = Q_of_a_householder_qr_of_vars(q, false);
      const stan::math::var* const R = R_of_a_householder_qr_of_vars(q, false);
      matrix_t Q_held = matrix_of_vars_held_over_two_stores<matrix_t>(Q, q.R, q.R, q.elements_of_a_chunk);
      matrix_t R_held = matrix_of_vars_held_over_two_stores<matrix_t>(R, q.R, q.C, q.elements_of_a_chunk);
      return std::make_tuple(std::move(Q_held), std::move(R_held));

}
//// (qr_Q: Q fat, R x R)
template <typename Result, typename EigMat>
Result qr_Q_by_chunks(const EigMat& m) {

      const householder_qr_of_vars_in_the_store q = householder_qr_of_a_matrix_of_vars(m);
      const stan::math::var* const Q = Q_of_a_householder_qr_of_vars(q, false);
      return matrix_of_vars_held_over_two_stores<Result>(Q, q.R, q.R, q.elements_of_a_chunk);

}
//// (qr_R: R fat, R x C)
template <typename Result, typename EigMat>
Result qr_R_by_chunks(const EigMat& m) {

      const householder_qr_of_vars_in_the_store q = householder_qr_of_a_matrix_of_vars(m);
      const stan::math::var* const R = R_of_a_householder_qr_of_vars(q, false);
      return matrix_of_vars_held_over_two_stores<Result>(R, q.R, q.C, q.elements_of_a_chunk);

}
//// (qr_thin: Q thin R x min_size, R thin min_size x C)
template <typename Result, typename EigMat>
Result qr_thin_by_chunks(const EigMat& m) {

      using matrix_t = std::tuple_element_t<0, Result>;
      const householder_qr_of_vars_in_the_store q = householder_qr_of_a_matrix_of_vars(m);
      const stan::math::var* const Q = Q_of_a_householder_qr_of_vars(q, true);
      const stan::math::var* const R = R_of_a_householder_qr_of_vars(q, true);
      matrix_t Q_held = matrix_of_vars_held_over_two_stores<matrix_t>(Q, q.R, q.min_size, q.elements_of_a_chunk);
      matrix_t R_held = matrix_of_vars_held_over_two_stores<matrix_t>(R, q.min_size, q.C, q.elements_of_a_chunk);
      return std::make_tuple(std::move(Q_held), std::move(R_held));

}
//// (qr_thin_Q: Q thin, R x min_size)
template <typename Result, typename EigMat>
Result qr_thin_Q_by_chunks(const EigMat& m) {

      const householder_qr_of_vars_in_the_store q = householder_qr_of_a_matrix_of_vars(m);
      const stan::math::var* const Q = Q_of_a_householder_qr_of_vars(q, true);
      return matrix_of_vars_held_over_two_stores<Result>(Q, q.R, q.min_size, q.elements_of_a_chunk);

}
//// (qr_thin_R: R thin, min_size x C)
template <typename Result, typename EigMat>
Result qr_thin_R_by_chunks(const EigMat& m) {

      const householder_qr_of_vars_in_the_store q = householder_qr_of_a_matrix_of_vars(m);
      const stan::math::var* const R = R_of_a_householder_qr_of_vars(q, true);
      return matrix_of_vars_held_over_two_stores<Result>(R, q.min_size, q.C, q.elements_of_a_chunk);

}
#endif  // NICOSTAN_QR_ON_THE_MAIN_TAPE_OF_BEFORE_THE_22_1X_RULING

////
//// ---- The qr routes of one node (agent 092, 25 Nov 22:2x; design approved by #2 22:2x) ------------------------------
////
//// The forward is Stan's own body on numbers: Eigen's HouseholderQR steps over the store (householder_qr_in_the_store,
//// Eigen's blocks of 48), then Stan's own Q and R and their signs, values in the store. No var is made for any element on
//// the main tape: one node. Its reverse is Stan's own autodiff of those same Eigen steps, run block by block from the last
//// block to the first, and inside a block one chunk of columns at a time: each pass is one nested_rev_autodiff under
//// inside_the_engine, whose vars are that block's reflectors (and, for the factor, its panel) and that chunk's columns;
//// the outputs' adjoints are seeded, grad(), and each input var's .adj() is taken into the store; the nested tape is freed
//// before the next pass. A block's input state is rebuilt from its output in numbers, with no checkpoint kept: a
//// Householder reflector is its own inverse, so A_k = H_k H_(k+1) ... A_(k+1) (apply_block_householder forward), and the
//// Q made so far before a block is that block's transpose applied to Q after it (the same, backward).
struct householder_qr_run_by_blocks {

      //// (the factor: m's values, then Eigen's m_qr; rebuilt back to m's values block by block in the reverse)
      double* A = nullptr;
      double* h = nullptr;
      double* sign = nullptr;
      double* A_adjoints = nullptr;
      double* h_adjoints = nullptr;
      //// (the results asked for, their values and adjoints; Q's working copy, rebuilt block by block in the reverse)
      double* Q_values = nullptr;
      double* Q_adjoints = nullptr;
      double* Q_work = nullptr;
      double* R_values = nullptr;
      double* R_adjoints = nullptr;
      //// (a block's panel as it was factored; R x 48)
      double* panel_copy = nullptr;
#ifdef NICOSTAN_QR_REVERSE_ON_NESTED_PASSES_OF_THE_OLD_ROUTE
      double* panel_adjoints = nullptr;
#endif
      householder_workspace_in_the_store<double> w;
#ifdef NICOSTAN_QR_REVERSE_ON_NESTED_PASSES_OF_THE_OLD_ROUTE
      //// (the vars of one nested pass, in the store, refilled at every pass)
      householder_workspace_in_the_store<stan::math::var> wv;
      stan::math::var* vectors_in = nullptr;
      stan::math::var* vectors_work = nullptr;
      stan::math::var* coeffs = nullptr;
      stan::math::var* columns_in = nullptr;
      stan::math::var* columns_work = nullptr;
#endif
      //// (the reverse on numbers: no stan::math::var and no nested tape; the autodiff of Eigen's own steps written out
      ////  on numbers over these views of the store, each taken once a call)
      //// (the panel, worked back step by step from its factored state to its state before the block: R x 48)
      double* panel_work = nullptr;
      //// (the adjoint of a block's V, the UnitLower view of its reflectors: R x 48)
      double* vectors_adjoints = nullptr;
      //// (the adjoint of one reflector's essential part, in the panel's unblocked steps: R)
      double* v_adjoints = nullptr;
      //// (a block's triangular factor T, row-major, its adjoint, row-major, and the adjoint of its Gram terms s,
      ////  column-major: 48 x 48 each)
      double* T_of_a_block = nullptr;
      double* T_adjoints = nullptr;
      double* gram_adjoints = nullptr;
      //// (one row's Gram terms s and the adjoints of its -h_i s: 48 each)
      double* gram_row = nullptr;
      double* u_adjoints = nullptr;
      //// (V^T X, V^T G, M V^T X and M^T V^T G of a chunk of columns: 48 x the chunk's columns each)
      double* V_transpose_times_X = nullptr;
      double* V_transpose_times_G = nullptr;
      double* M_times_V_transpose_times_X = nullptr;
      double* M_transpose_times_V_transpose_times_G = nullptr;
      long R = 0;
      long C = 0;
      long min_size = 0;
      long cols_of_Q = 0;
      long rows_of_R = 0;
      long columns_of_a_chunk = 1;
      bool with_Q = false;
      bool thin_Q = false;
      bool with_R = false;
      //// (cut VS1d: stock takes no block step here (C <= R, min_size <= 48, Q unblocked), so the reverse is each of
      ////  stock's nodes' own partial on the forward's kept inputs: before factor step k its trailing (R - k) x (C - k)
      ////  block, before each reflector of Q the corner it reads; and five rooms of widest numbers for the reverse)
      bool literal_reverse = false;
      //// (cut VS1e: only the state before every checkpoint_every-th step is kept, checkpoint_every = ceil(sqrt(L)),
      ////  the square-root checkpoint rule; the reverse replays the steps between in the one working state)
      long checkpoint_every = 1;
      double* working_state = nullptr;
      //// (cut VS1c (b3): stock's own branching for each of the two, the factor and Q: unblocked (VS1d / VS1e) or in
      ////  blocks; for blocks, the state before every block_checkpoint_every-th block is kept, ceil(sqrt(blocks)), and a
      ////  room of h for a replay)
      bool factor_unblocked = false;
      bool Q_unblocked = false;
      long block_checkpoint_every = 1;
      double* kept_block_states = nullptr;
      double* kept_Q_block_states = nullptr;
      double* room_h = nullptr;
      double* kept_factor_states = nullptr;
      double* kept_Q_corners = nullptr;
      double* room_t = nullptr;
      double* room_tp = nullptr;
      double* room_tp_adjoints = nullptr;
      double* room_te = nullptr;
      double* room_te_adjoints = nullptr;

};
//// (the forward: m's values into the store, Eigen's HouseholderQR steps on them, then Stan's own Q and R, as
////  stan/math/prim/fun/qr*.hpp make them: Q = householderQ() (fat) or householderQ() * Identity(R, min_size) (thin), each
////  column i with qr.matrixQR()(i, i) < 0 times -1; R = matrixQR() (fat: its rows below C zero) or its top min_size rows
////  (thin), its strictly lower part zero, each row i with R(i, i) < 0 times -1)
template <typename EigMat>
inline householder_qr_run_by_blocks householder_qr_by_blocks(const EigMat& m,
                                                             matrix_operand_run_by_chunks& o,
                                                             const bool with_Q,
                                                             const bool thin_Q,
                                                             const bool with_R,
                                                             const bool thin_R) {

      namespace ac = ::nico::auto_chunking;
      using var = stan::math::var;
      using map_of_numbers = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      using map_of_a_column = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
      constexpr long b = block_of_eigens_householder_steps;
      householder_qr_run_by_blocks q;
      q.R = static_cast<long>(m.rows());
      q.C = static_cast<long>(m.cols());
      q.min_size = std::min(q.R, q.C);
      q.with_Q = with_Q;
      q.thin_Q = thin_Q;
      q.with_R = with_R;
      const long widest = std::max(q.R, q.C);
      //// (cut CC3: the calculator's elements of one chunk over widest elements a line, as CC2's jacobi_svd)
      const long elements_of_a_square_of_the_widest
          = rows_of_a_chunk_by_the_calculator(widest * widest, bytes_of_a_row_of<EigMat>());
      q.columns_of_a_chunk = std::max(1L, std::min(widest, elements_of_a_square_of_the_widest / std::max(1L, widest)));
      const long elements_of_a_chunk = q.columns_of_a_chunk * q.R;
      const long n = q.R * q.C;
      q.A = ac::numbers_of_the_evaluation(n);
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long e = std::min(n, s + elements_of_a_chunk);
            fill_the_elements_of(o, m, s, e - s);
            for (long k = s; k < e; k++) q.A[k] = o.value(k);
      }
      q.h = ac::numbers_of_the_evaluation(q.min_size);
      q.sign = ac::numbers_of_the_evaluation(q.min_size);
      q.w = householder_workspace_of<double>(widest, q.columns_of_a_chunk);
      map_of_numbers A(q.A, q.R, q.C);
      map_of_a_column h(q.h, q.min_size);
      //// (cut VS1d: stock's own branching. The factor is one block with no trailing columns when C <= R and
      ////  min_size <= 48 (HouseholderQR.h 304-356); Q is applied one reflector at a time when thin and not (L >= 48 and
      ////  cols > 1), or fat and L <= 48 (HouseholderSequence.h 286-413). Then every step is one of the unblocked
      ////  steps above, and the reverse is literal on the kept inputs)
      {
            constexpr long BlockSize = block_of_eigens_householder_steps;
            const long L = q.min_size;
            const long cQ = thin_Q ? L : q.R;
            const bool factor_unblocked = (q.C <= q.R) && (L <= BlockSize);
            const bool Q_unblocked = !with_Q || (thin_Q ? !(L >= BlockSize && cQ > 1) : !(L > BlockSize));
            q.literal_reverse = factor_unblocked && Q_unblocked;
            //// (cut VS1c (b3): each of the two takes its own branch)
            q.factor_unblocked = factor_unblocked;
            q.Q_unblocked = Q_unblocked;
      }
      //// (cut VS1e: s = ceil(sqrt(L)), the checkpoints k = 0, s, 2 s, ..., and one working state as large as the
      ////  largest state replayed: the factor's R x C or Q's R x its columns; the reverse's rooms; cut VS1c (b3): a room of
      ////  h for a replay, all in every case)
      long s = 1;
      while (s * s < q.min_size) s++;
      q.checkpoint_every = s;
      {
            const long cols_of_Q_asked = with_Q ? (thin_Q ? q.min_size : q.R) : 0;
            q.working_state = ac::numbers_of_the_evaluation(std::max(1L, std::max(q.R * q.C, q.R * cols_of_Q_asked)));
      }
      q.room_t = ac::numbers_of_the_evaluation(widest);
      q.room_tp = ac::numbers_of_the_evaluation(widest);
      q.room_tp_adjoints = ac::numbers_of_the_evaluation(widest);
      q.room_te = ac::numbers_of_the_evaluation(widest);
      q.room_te_adjoints = ac::numbers_of_the_evaluation(widest);
      q.room_h = ac::numbers_of_the_evaluation(std::max(1L, q.min_size));
      //// (cut VS1c: stock runs these steps on stan::math::var, so their arithmetic)
      if (q.factor_unblocked) {
            long kept = 0;
            for (long k = 0; k < q.min_size; k += s) kept += (q.R - k) * (q.C - k);
            q.kept_factor_states = ac::numbers_of_the_evaluation(std::max(1L, kept));
            //// (the one block of householder_qr_in_the_store_as_stock_on_vars, its steps kept)
            householder_qr_unblocked_as_stock_on_vars(q.A, q.R, q.R, q.C, q.h, q.w.row, q.kept_factor_states, s);
      } else {
            //// (cut VS1c (b3): the blocks of householder_qr_in_the_store_as_stock_on_vars, the state from (k, k) kept
            ////  before every s_b-th block, s_b = ceil(sqrt(blocks)))
            constexpr long BlockSize = block_of_eigens_householder_steps;
            const long blockSize = std::min(BlockSize, q.min_size);
            const long blocks = (q.min_size + blockSize - 1) / blockSize;
            long s_b = 1;
            while (s_b * s_b < blocks) s_b++;
            q.block_checkpoint_every = s_b;
            long kept = 0;
            for (long b2 = 0; b2 < blocks; b2 += s_b) kept += (q.R - b2 * blockSize) * (q.C - b2 * blockSize);
            q.kept_block_states = ac::numbers_of_the_evaluation(std::max(1L, kept));
            long offset = 0;
            for (long b2 = 0; b2 < blocks; b2++) {
                  const long k = b2 * blockSize;
                  const long bs = std::min(q.min_size - k, blockSize);
                  const long brows = q.R - k;
                  const long tcols = q.C - k - bs;
                  if ((b2 % s_b) == 0) {
                        for (long j = 0; j < q.C - k; j++) {
                              for (long i = 0; i < brows; i++) q.kept_block_states[offset + i + j * brows] = q.A[(k + i) + (k + j) * q.R];
                        }
                        offset += brows * (q.C - k);
                  }
                  one_block_of_the_factor_as_stock_on_vars(q.A, q.R, k, bs, brows, tcols, q.h, q.w);
            }
      }
      for (long i = 0; i < q.min_size; i++) q.sign[i] = (A.coeff(i, i) < 0) ? -1.0 : 1.0;
      if (with_Q) {
            q.cols_of_Q = thin_Q ? q.min_size : q.R;
            q.Q_values = ac::numbers_of_the_evaluation(q.R * q.cols_of_Q);
            map_of_numbers Q(q.Q_values, q.R, q.cols_of_Q);
            if (q.Q_unblocked) {
                  //// (cut VS1d: Q.setIdentity, then the reflectors one at a time in Eigen's order, k = L - 1 down to 0,
                  ////  each corner kept before its apply: a fat Q's and an identity thin Q's corner is (R - k) square
                  ////  from (k, k); a thin Q with R > L takes rows k.. and all L columns)
                  const long L = q.min_size;
                  const long cQ = q.cols_of_Q;
                  const bool identity = thin_Q ? (q.R == L) : true;
                  //// (cut VS1e: a corner kept only before the applications a = L - 1 - k that are multiples of s)
                  const long s = q.checkpoint_every;
                  long kept = 0;
                  for (long k = 0; k < L; k++) {
                        if (((L - 1 - k) % s) == 0) kept += (q.R - k) * (identity ? (q.R - k) : cQ);
                  }
                  q.kept_Q_corners = ac::numbers_of_the_evaluation(std::max(1L, kept));
                  Q.setIdentity();
                  long offset = 0;
                  for (long k = L - 1; k >= 0; k--) {
                        const long rows = q.R - k;
                        const long col0 = identity ? k : 0;
                        const long cols = identity ? (q.R - k) : cQ;
                        if (((L - 1 - k) % s) == 0) {
                              for (long j = 0; j < cols; j++) {
                                    for (long i = 0; i < rows; i++) q.kept_Q_corners[offset + i + j * rows] = Q.coeff(k + i, col0 + j);
                              }
                              offset += rows * cols;
                        }
                        householder_applied_on_the_left_as_stock_on_vars(q.Q_values + k + col0 * q.R, q.R, rows, cols,
                                                                         q.A + (k + 1) + k * q.R, q.h[k], q.w.row);
                  }
            } else {
                  //// (cut VS1c (b3): Q.setIdentity, then HouseholderSequence's blocked branch one block at a step, i = 0,
                  ////  blockSize, ..., k = max(0, L - i - blockSize), as householder_sequence_on_the_left_of_either_form<true>
                  ////  (thin: identity when R == L; fat: evalTo's identity); Q kept before every s_Q-th block, s_Q =
                  ////  ceil(sqrt(blocks)))
                  constexpr long BlockSize = block_of_eigens_householder_steps;
                  const long L = q.min_size;
                  const long cQ = q.cols_of_Q;
                  const bool identity = thin_Q ? (q.R == L) : true;
                  const long blockSize = L < 2 * BlockSize ? (L + 1) / 2 : BlockSize;
                  const long blocks_of_Q = (L + blockSize - 1) / blockSize;
                  long s_Q = 1;
                  while (s_Q * s_Q < blocks_of_Q) s_Q++;
                  q.kept_Q_block_states = ac::numbers_of_the_evaluation(std::max(1L, ((blocks_of_Q + s_Q - 1) / s_Q) * q.R * cQ));
                  Q.setIdentity();
                  long offset = 0;
                  for (long a = 0; a < blocks_of_Q; a++) {
                        const long end = L - a * blockSize;
                        const long k = std::max(0L, end - blockSize);
                        const long bs = end - k;
                        if ((a % s_Q) == 0) {
                              for (long t = 0; t < q.R * cQ; t++) q.kept_Q_block_states[offset + t] = q.Q_values[t];
                              offset += q.R * cQ;
                        }
                        one_block_of_Q_as_stock_on_vars(q.Q_values, q.R, cQ, q.A, q.R, q.R, q.h, k, bs, identity, q.w);
                  }
            }
            for (long i = 0; i < q.min_size; i++) {
                  if (A.coeff(i, i) < 0) {
                        Q.col(i) *= -1.0;
                  }
            }
            q.Q_adjoints = zeros_in_the_store(q.R * q.cols_of_Q, elements_of_a_chunk);
            q.Q_work = ac::numbers_of_the_evaluation(q.R * q.cols_of_Q);
      }
      if (with_R) {
            q.rows_of_R = thin_R ? q.min_size : q.R;
            q.R_values = ac::numbers_of_the_evaluation(q.rows_of_R * q.C);
            map_of_numbers Rm(q.R_values, q.rows_of_R, q.C);
            Rm = A.topRows(q.rows_of_R);
            if (thin_R) {
                  Rm.template triangularView<Eigen::StrictlyLower>().setZero();
                  for (long i = 0; i < q.min_size; ++i) {
                        if (Rm(i, i) < 0) {
                              Rm.row(i) *= -1.0;
                        }
                  }
            } else {
                  if (q.R > q.C) {
                        Rm.bottomRows(q.R - q.C).setZero();
                  }
                  for (long i = 0; i < q.min_size; i++) {
                        for (long j = 0; j < i; j++) {
                              Rm.coeffRef(i, j) = 0.0;
                        }
                        if (Rm(i, i) < 0) {
                              Rm.row(i) *= -1.0;
                        }
                  }
            }
            q.R_adjoints = zeros_in_the_store(q.rows_of_R * q.C, std::max(1L, q.columns_of_a_chunk * q.rows_of_R));
      }
      q.A_adjoints = ac::numbers_of_the_evaluation(n);
      q.h_adjoints = ac::numbers_of_the_evaluation(q.min_size);
      q.panel_copy = ac::numbers_of_the_evaluation(q.R * b);
#ifdef NICOSTAN_QR_REVERSE_ON_NESTED_PASSES_OF_THE_OLD_ROUTE
      q.panel_adjoints = ac::numbers_of_the_evaluation(q.R * b);
      q.wv = householder_workspace_of<var>(widest, q.columns_of_a_chunk);
      q.vectors_in = elements_in_the_store<var>(q.R * b);
      q.vectors_work = elements_in_the_store<var>(q.R * b);
      q.coeffs = elements_in_the_store<var>(b);
      q.columns_in = elements_in_the_store<var>(q.R * q.columns_of_a_chunk);
      q.columns_work = elements_in_the_store<var>(q.R * q.columns_of_a_chunk);
#endif
      //// (the reverse's numbers, taken once a call from the store of the evaluation)
      q.panel_work = ::nico::auto_chunking::numbers_of_the_evaluation(q.R * b);
      q.vectors_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(q.R * b);
      q.v_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(q.R);
      q.T_of_a_block = ::nico::auto_chunking::numbers_of_the_evaluation(b * b);
      q.T_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(b * b);
      q.gram_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(b * b);
      q.gram_row = ::nico::auto_chunking::numbers_of_the_evaluation(b);
      q.u_adjoints = ::nico::auto_chunking::numbers_of_the_evaluation(b);
      q.V_transpose_times_X = ::nico::auto_chunking::numbers_of_the_evaluation(b * q.columns_of_a_chunk);
      q.V_transpose_times_G = ::nico::auto_chunking::numbers_of_the_evaluation(b * q.columns_of_a_chunk);
      q.M_times_V_transpose_times_X = ::nico::auto_chunking::numbers_of_the_evaluation(b * q.columns_of_a_chunk);
      q.M_transpose_times_V_transpose_times_G = ::nico::auto_chunking::numbers_of_the_evaluation(b * q.columns_of_a_chunk);
      return q;

}

//// -------------------------------------------------------------------------------------------------------------------
//// The reverse of one chunk of columns of Eigen's apply_block_householder_on_the_left (BlockHouseholder.h 85-106), on
//// numbers: X' = X - V M V^T X, with M = T (forward) or T^T (backward), T the block's upper triangular factor
//// (row-major) and V the UnitLower view of the block's reflectors. Given X (the chunk before the step) and G (the
//// adjoint of X'), G becomes the adjoint of X (its last line), and the adjoints of V and T are added into V_adjoint
//// (rows x bs) and T_adjoint (bs x bs, row-major); only V_adjoint's strictly lower part and T_adjoint's upper part are
//// read afterwards
template <typename ChunkBeforeType,
          typename ChunkAdjointType,
          typename VectorsType>
inline void reverse_of_a_chunk_of_a_block_householder_step(const ChunkBeforeType& chunk_before,
                                                           ChunkAdjointType chunk_adjoint,
                                                           const VectorsType& vectors,
                                                           const Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>& triangular_factor,
                                                           const bool forward,
                                                           Eigen::Map<Eigen::Matrix<double, -1, -1>>& vectors_adjoint,
                                                           Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>& triangular_factor_adjoint,
                                                           double* const V_transpose_times_X_store,
                                                           double* const V_transpose_times_G_store,
                                                           double* const M_times_V_transpose_times_X_store,
                                                           double* const M_transpose_times_V_transpose_times_G_store) {

      const Eigen::Index block_size = vectors.cols();
      const Eigen::Index columns = chunk_before.cols();
      const Eigen::TriangularView<const VectorsType, Eigen::UnitLower> reflectors(vectors);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> V_transpose_times_X(V_transpose_times_X_store,
                                                                    block_size,
                                                                    columns);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> V_transpose_times_G(V_transpose_times_G_store,
                                                                    block_size,
                                                                    columns);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> M_times_V_transpose_times_X(M_times_V_transpose_times_X_store,
                                                                            block_size,
                                                                            columns);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> M_transpose_times_V_transpose_times_G(M_transpose_times_V_transpose_times_G_store,
                                                                                      block_size,
                                                                                      columns);
      V_transpose_times_X.noalias() = reflectors.adjoint() * chunk_before;
      V_transpose_times_G.noalias() = reflectors.adjoint() * chunk_adjoint;
      if (forward) {
            //// (M = T: M Y, M^T Z, and T's adjoint -Z Y^T)
            M_times_V_transpose_times_X.noalias() = triangular_factor.template triangularView<Eigen::Upper>() * V_transpose_times_X;
            M_transpose_times_V_transpose_times_G.noalias() = triangular_factor.template triangularView<Eigen::Upper>().adjoint() * V_transpose_times_G;
            triangular_factor_adjoint.noalias() -= V_transpose_times_G * V_transpose_times_X.transpose();
      } else {
            //// (M = T^T: M Y, M^T Z, and T's adjoint -Y Z^T)
            M_times_V_transpose_times_X.noalias() = triangular_factor.template triangularView<Eigen::Upper>().adjoint() * V_transpose_times_X;
            M_transpose_times_V_transpose_times_G.noalias() = triangular_factor.template triangularView<Eigen::Upper>() * V_transpose_times_G;
            triangular_factor_adjoint.noalias() -= V_transpose_times_X * V_transpose_times_G.transpose();
      }
      //// (V's adjoint: -G (M Y)^T - X (M^T Z)^T)
      vectors_adjoint.noalias() -= chunk_adjoint * M_times_V_transpose_times_X.transpose();
      vectors_adjoint.noalias() -= chunk_before * M_transpose_times_V_transpose_times_G.transpose();
      //// (X's adjoint: G - V M^T Z; last, as the two lines above read G)
      chunk_adjoint.noalias() -= reflectors * M_transpose_times_V_transpose_times_G;

}

//// The reverse of Eigen's make_block_householder_triangular_factor (BlockHouseholder.h 50-79), on numbers. The forward,
//// for i = bs - 1 down to 0: T(i, m) = sum_{l = i + 1 ... m} w_l T(l, m) for m > i, w_l = -h_i s_l,
//// s_l = V(l, i) + sum_{r > l} V(r, i) V(r, l); then T(i, i) = h_i. Its reverse runs i = 0 up to bs - 1 (row i reads
//// only rows below it): h_adjoint[i] += T_adjoint(i, i); u_l = sum_{m >= l} T(l, m) T_adjoint(i, m) (w_l's adjoint);
//// T_adjoint(l, m) += w_l T_adjoint(i, m) for m >= l; h_adjoint[i] -= s . u; s_l's adjoint -h_i u_l goes into the
//// symmetric S_adjoint(i, l) = S_adjoint(l, i), and after the loop V_adjoint += V S_adjoint (V the UnitLower view);
//// only V_adjoint's strictly lower part is read afterwards
template <typename VectorsType>
inline void reverse_of_the_block_householder_triangular_factor(const VectorsType& vectors,
                                                               const double* const coefficients,
                                                               double* const coefficients_adjoint,
                                                               const Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>& triangular_factor,
                                                               Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>& triangular_factor_adjoint,
                                                               double* const gram_adjoints_store,
                                                               double* const gram_row,
                                                               double* const u_adjoints,
                                                               Eigen::Map<Eigen::Matrix<double, -1, -1>>& vectors_adjoint) {

      const Eigen::Index block_size = vectors.cols();
      const Eigen::Index rows = vectors.rows();
      Eigen::Map<Eigen::Matrix<double, -1, -1>> gram_adjoints(gram_adjoints_store,
                                                              block_size,
                                                              block_size);
      gram_adjoints.setZero();
      for (Eigen::Index i = 0; i < block_size; i++) {
            coefficients_adjoint[i] += triangular_factor_adjoint.coeff(i, i);
            const Eigen::Index rest = block_size - i - 1;
            if (rest > 0) {
                  const double coefficient = coefficients[i];
                  //// (s_l, l = i + 1 ... bs - 1)
                  for (Eigen::Index lp = 0; lp < rest; lp++) {
                        const Eigen::Index l = i + 1 + lp;
                        const Eigen::Index below = rows - l - 1;
                        double gram_term = vectors.coeff(l, i);
                        if (below > 0) {
                              gram_term += vectors.col(i).tail(below).dot(vectors.col(l).tail(below));
                        }
                        gram_row[lp] = gram_term;
                  }
                  //// (w_l's adjoint, from T's values and row i of T's adjoint, before row i is spread below)
                  for (Eigen::Index lp = 0; lp < rest; lp++) {
                        const Eigen::Index l = i + 1 + lp;
                        u_adjoints[lp] = triangular_factor.row(l).tail(block_size - l).dot(triangular_factor_adjoint.row(i).tail(block_size - l));
                  }
                  //// (T(l, m)'s adjoint, m >= l: w_l T_adjoint(i, m))
                  for (Eigen::Index lp = 0; lp < rest; lp++) {
                        const Eigen::Index l = i + 1 + lp;
                        triangular_factor_adjoint.row(l).tail(block_size - l) += (-coefficient * gram_row[lp]) * triangular_factor_adjoint.row(i).tail(block_size - l);
                  }
                  //// (h_i's adjoint from w = -h_i s, and s's adjoint -h_i u into the symmetric S_adjoint)
                  double s_dot_u = 0.0;
                  for (Eigen::Index lp = 0; lp < rest; lp++) {
                        s_dot_u += gram_row[lp] * u_adjoints[lp];
                  }
                  coefficients_adjoint[i] -= s_dot_u;
                  for (Eigen::Index lp = 0; lp < rest; lp++) {
                        const Eigen::Index l = i + 1 + lp;
                        const double gram_term_adjoint = -coefficient * u_adjoints[lp];
                        gram_adjoints.coeffRef(i, l) = gram_term_adjoint;
                        gram_adjoints.coeffRef(l, i) = gram_term_adjoint;
                  }
            }
      }
      const Eigen::TriangularView<const VectorsType, Eigen::UnitLower> reflectors(vectors);
      vectors_adjoint.noalias() += reflectors * gram_adjoints;

}

//// The reverse of Eigen's householder_qr_inplace_unblocked (HouseholderQR.h 267-298) on a panel of bs columns, with its
//// makeHouseholderInPlace (Householder.h 62-90) and applyHouseholderOnTheLeft (Householder.h 112-131), on numbers, its
//// steps from the last to the first. panel holds the factored panel and is worked back to the panel before the steps
//// (each reflector H = I - tau u u^T, u = [1; v], is its own inverse); panel_adjoint holds the factored panel's
//// adjoints and becomes the adjoints of the panel before the steps; coefficients_adjoint holds the taus' adjoints
template <typename PanelAdjointType>
inline void reverse_of_householder_qr_inplace_unblocked(Eigen::Map<Eigen::Matrix<double, -1, -1>>& panel,
                                                        PanelAdjointType panel_adjoint,
                                                        const double* const coefficients,
                                                        const double* const coefficients_adjoint,
                                                        double* const v_adjoints_store) {

      const Eigen::Index panel_rows = panel.rows();
      const Eigen::Index block_size = panel.cols();
      Eigen::Map<Eigen::Matrix<double, -1, 1>> v_adjoint(v_adjoints_store,
                                                         panel_rows);
      for (Eigen::Index c = block_size - 1; c >= 0; c--) {
            const Eigen::Index remaining_rows = panel_rows - c;
            const Eigen::Index tail_rows = remaining_rows - 1;
            const Eigen::Index later_columns = block_size - c - 1;
            const double tau = coefficients[c];
            const double beta = panel.coeff(c, c);
            double tau_adjoint = coefficients_adjoint[c];
            if (tail_rows > 0) {
                  v_adjoint.segment(1, tail_rows).setZero();
            }
            //// (applyHouseholderOnTheLeft of step c on each later column y, run only when rows > 1 and tau != 0:
            ////  y' = y - tau (u^T y) u. Undone from y' (y = y' - tau (u^T y') u), then its reverse with w = u^T y and
            ////  z = u^T g: tau's adjoint -= z w; v's adjoint -= tau (w g + z y); g -= tau z u)
            if (tail_rows > 0 && tau != 0.0) {
                  const auto essential = panel.col(c).segment(c + 1, tail_rows);
                  for (Eigen::Index j = 0; j < later_columns; j++) {
                        auto column = panel.col(c + 1 + j).segment(c, remaining_rows);
                        auto column_adjoint = panel_adjoint.col(c + 1 + j).segment(c, remaining_rows);
                        const double u_dot_after = column.coeff(0) + essential.dot(column.tail(tail_rows));
                        column.coeffRef(0) -= tau * u_dot_after;
                        column.tail(tail_rows) -= (tau * u_dot_after) * essential;
                        const double u_dot_before = column.coeff(0) + essential.dot(column.tail(tail_rows));
                        const double u_dot_adjoint = column_adjoint.coeff(0) + essential.dot(column_adjoint.tail(tail_rows));
                        tau_adjoint -= u_dot_adjoint * u_dot_before;
                        v_adjoint.segment(1, tail_rows) -= tau * (u_dot_before * column_adjoint.tail(tail_rows) + u_dot_adjoint * column.tail(tail_rows));
                        column_adjoint.coeffRef(0) -= tau * u_dot_adjoint;
                        column_adjoint.tail(tail_rows) -= (tau * u_dot_adjoint) * essential;
                  }
            }
            if (tau == 0.0) {
                  //// (Eigen's tailSqNorm <= tol branch: beta = c0, the essential part zero and tau zero, none read from the
                  ////  tail; c0's adjoint is beta's, which stays in place)
                  if (tail_rows > 0) {
                        panel_adjoint.col(c).segment(c + 1, tail_rows).setZero();
                  }
            } else {
                  //// (beta = -sign(c0) sqrt(c0^2 + |x|^2), d = c0 - beta, v = x / d, tau = (beta - c0) / beta, so
                  ////  c0 = beta (1 - tau) and x = v d)
                  auto essential = panel.col(c).segment(c + 1, tail_rows);
                  auto essential_adjoint = panel_adjoint.col(c).segment(c + 1, tail_rows);
                  const double c0 = beta * (1.0 - tau);
                  const double d = c0 - beta;
                  v_adjoint.segment(1, tail_rows) += essential_adjoint;
                  const double v_adjoint_dot_v = v_adjoint.segment(1, tail_rows).dot(essential);
                  const double d_adjoint = -v_adjoint_dot_v / d;
                  const double beta_adjoint = panel_adjoint.coeff(c, c) + tau_adjoint * c0 / (beta * beta) - d_adjoint;
                  const double c0_adjoint = -tau_adjoint / beta + d_adjoint + beta_adjoint * c0 / beta;
                  essential_adjoint = v_adjoint.segment(1, tail_rows) / d + (beta_adjoint * d / beta) * essential;
                  essential *= d;
                  panel_adjoint.coeffRef(c, c) = c0_adjoint;
                  panel.coeffRef(c, c) = c0;
            }
      }

}

//// The one node of a qr function: its reverse, block by block, on numbers, as said above
class node_of_a_householder_qr_run_by_blocks final : public stan::math::vari {

public:
      householder_qr_run_by_blocks q_;
      const matrix_operand_run_by_chunks m_;

      node_of_a_householder_qr_run_by_blocks(const householder_qr_run_by_blocks& q,
                                             const matrix_operand_run_by_chunks& m)
          : stan::math::vari(0.0), q_(q), m_(m) {}

      void chain() final {

            using var = stan::math::var;
            using map_of_numbers = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
            using map_of_a_column = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
            using map_of_vars = Eigen::Map<Eigen::Matrix<var, -1, -1>>;
            using map_of_a_column_of_vars = Eigen::Map<Eigen::Matrix<var, -1, 1>>;
            const householder_qr_run_by_blocks& q = q_;
            const long R = q.R;
            const long C = q.C;
            const long chunk = q.columns_of_a_chunk;
            map_of_numbers A(q.A, R, C);
            map_of_a_column h(q.h, q.min_size);
            map_of_numbers A_adj(q.A_adjoints, R, C);
            map_of_a_column h_adj(q.h_adjoints, q.min_size);
            for (long c0 = 0; c0 < C; c0 += chunk) A_adj.middleCols(c0, std::min(chunk, C - c0)).setZero();
            h_adj.setZero();
            //// (R's adjoints into A's: R(i, j) = sign_i A(i, j) for i <= j, i < min_size; zero elsewhere)
            if (q.with_R) {
                  const map_of_numbers R_adj(q.R_adjoints, q.rows_of_R, C);
                  for (long j = 0; j < C; j++) {
                        const long rows = std::min(j + 1, q.min_size);
                        for (long i = 0; i < rows; i++) A_adj.coeffRef(i, j) += q.sign[i] * R_adj.coeff(i, j);
                  }
            }
            //// (Q's adjoints into A's reflectors and h, block by block from the last block applied)
            if (q.with_Q) {
                  const long cQ = q.cols_of_Q;
                  map_of_numbers Qw(q.Q_work, R, cQ);
                  map_of_numbers Q_adj(q.Q_adjoints, R, cQ);
                  const map_of_numbers Q_values(q.Q_values, R, cQ);
                  for (long c0 = 0; c0 < cQ; c0 += chunk) {
                        const long n = std::min(chunk, cQ - c0);
                        Qw.middleCols(c0, n) = Q_values.middleCols(c0, n);
                  }
                  //// (the signs undone: Q before `Q.col(i) *= -1.0`, and its adjoint)
                  for (long i = 0; i < q.min_size; i++) {
                        if (q.sign[i] < 0) {
                              Qw.col(i) *= -1.0;
                              Q_adj.col(i) *= -1.0;
                        }
                  }
                  if (q.Q_unblocked) {
                  //// (cut VS1d: the reflectors' applies, the last applied (k = 0) first, each on its kept corner;
                  ////  e's adjoints into A's below the diagonal, tau's into h's)
                  const long L_of_Q = q.min_size;
                  const bool identity_of_Q = q.thin_Q ? (R == L_of_Q) : true;
                  //// (cut VS1e: the corner before application a = L - 1 - k is rebuilt in the working state: Q's
                  ////  identity start, the corner kept at a's checkpoint c = s floor(a / s) in its place (no reflector
                  ////  before c touched Q outside it), then the reflectors of c .. a - 1 by the forward's own call)
                  const long s = q.checkpoint_every;
                  double* const W = q.working_state;
                  for (long k = 0; k < L_of_Q; k++) {
                        const long rows = R - k;
                        const long col0 = identity_of_Q ? k : 0;
                        const long cols = identity_of_Q ? (R - k) : cQ;
                        const long a = L_of_Q - 1 - k;
                        const long c = (a / s) * s;
                        const long k_of_c = L_of_Q - 1 - c;
                        long offset_of_c = 0;
                        for (long cc = 0; cc < c; cc += s) {
                              const long kk = L_of_Q - 1 - cc;
                              offset_of_c += (R - kk) * (identity_of_Q ? (R - kk) : cQ);
                        }
                        for (long j = 0; j < cols; j++) {
                              for (long i = 0; i < rows; i++) W[i + j * rows] = ((k + i) == (col0 + j)) ? 1.0 : 0.0;
                        }
                        const long rows_of_c = R - k_of_c;
                        const long col0_of_c = identity_of_Q ? k_of_c : 0;
                        const long cols_of_c = identity_of_Q ? (R - k_of_c) : cQ;
                        for (long j = 0; j < cols_of_c; j++) {
                              for (long i = 0; i < rows_of_c; i++) {
                                    W[(k_of_c - k + i) + (col0_of_c - col0 + j) * rows]
                                        = q.kept_Q_corners[offset_of_c + i + j * rows_of_c];
                              }
                        }
                        for (long kj = k_of_c; kj > k; kj--) {
                              const long col0_of_j = identity_of_Q ? kj : 0;
                              const long cols_of_j = identity_of_Q ? (R - kj) : cQ;
                              householder_applied_on_the_left_as_stock_on_vars(W + (kj - k) + (col0_of_j - col0) * rows, rows,
                                                                               R - kj, cols_of_j,
                                                                               q.A + (kj + 1) + kj * R, q.h[kj], q.w.row);
                        }
                        reverse_of_householder_applied_on_the_left_as_stock_on_vars(q.Q_adjoints + k + col0 * R, R,
                                                                                    W, rows,
                                                                                    rows, cols,
                                                                                    q.A + (k + 1) + k * R, q.h[k],
                                                                                    q.A_adjoints + (k + 1) + k * R,
                                                                                    q.h_adjoints[k],
                                                                                    q.room_t, q.room_tp,
                                                                                    q.room_tp_adjoints, q.room_te,
                                                                                    q.room_te_adjoints);
                  }
                  } else {
                  //// (cut VS1c (b3): Q's blocks, the last applied first. Each block's Q before it is rebuilt in the working
                  ////  state from the Q kept at its checkpoint by the forward's own one_block_of_Q; then its block step reversed
                  ////  (three passes), then its T reversed; V's and h's terms go straight into A's and h's running adjoints)
                  {
                        constexpr long BlockSize_of_Q = block_of_eigens_householder_steps;
                        const long L_of_Q = q.min_size;
                        const bool identity_of_Q = q.thin_Q ? (R == L_of_Q) : true;
                        const long blockSize_of_Q = L_of_Q < 2 * BlockSize_of_Q ? (L_of_Q + 1) / 2 : BlockSize_of_Q;
                        const long blocks_of_Q = (L_of_Q + blockSize_of_Q - 1) / blockSize_of_Q;
                        long s_Q = 1;
                        while (s_Q * s_Q < blocks_of_Q) s_Q++;
                        double* const W = q.working_state;
                        for (long a = blocks_of_Q - 1; a >= 0; a--) {
                              const long c = (a / s_Q) * s_Q;
                              const long offset_of_c = (c / s_Q) * R * cQ;
                              for (long t = 0; t < R * cQ; t++) W[t] = q.kept_Q_block_states[offset_of_c + t];
                              for (long aa = c; aa < a; aa++) {
                                    const long end_of_aa = L_of_Q - aa * blockSize_of_Q;
                                    const long k_of_aa = std::max(0L, end_of_aa - blockSize_of_Q);
                                    one_block_of_Q_as_stock_on_vars(W, R, cQ, q.A, R, R, q.h, k_of_aa, end_of_aa - k_of_aa, identity_of_Q, q.w);
                              }
                              const long end = L_of_Q - a * blockSize_of_Q;
                              const long k = std::max(0L, end - blockSize_of_Q);
                              const long bs = end - k;
                              const long rows = R - k;
                              const long col0 = identity_of_Q ? k : 0;
                              const long cols = identity_of_Q ? rows : cQ;
                              const double* const V = q.A + k + k * R;
                              block_householder_triangular_factor_as_stock_on_vars(q.T_of_a_block, V, R, rows, bs, q.h + k);
                              for (long t = 0; t < bs * bs; t++) q.T_adjoints[t] = 0.0;
                              reverse_of_a_block_householder_step_as_stock_on_vars(W + k + col0 * R, R, q.Q_adjoints + k + col0 * R, R, V, R,
                                                                                   rows, bs, q.T_of_a_block, true, q.A_adjoints + k + k * R,
                                                                                   R, q.T_adjoints, q.h_adjoints + k, cols, q.columns_of_a_chunk,
                                                                                   q.w.V_adjoint_times_A, q.w.T_times_V_adjoint_times_A,
                                                                                   q.V_transpose_times_G,
                                                                                   q.M_transpose_times_V_transpose_times_G);
                              reverse_of_block_householder_triangular_factor_as_stock_on_vars(q.T_of_a_block, q.T_adjoints, V, R, rows, bs,
                                                                                             q.h + k, q.A_adjoints + k + k * R, R,
                                                                                             q.h_adjoints + k, q.gram_row, q.u_adjoints);
                        }
                  }
#if 0
                  //// (cut VS1c (b3): the T-form reverse it replaces, kept, never compiled)
                  const long L = q.min_size;
                  constexpr long BlockSize = block_of_eigens_householder_steps;
                  const bool identity = q.thin_Q ? (R == q.min_size) : true;
                  const bool blocked = q.thin_Q ? (L >= BlockSize && cQ > 1) : (L > BlockSize);
                  const long blockSize = blocked ? (L < 2 * BlockSize ? (L + 1) / 2 : BlockSize) : L;
                  const long blocks = (L + blockSize - 1) / blockSize;
                  //// (the blocks in the order Eigen applies them, i = 0, blockSize, ...: k = max(0, L - i - blockSize);
                  ////  undone from the last applied, the one at k = 0, HouseholderSequence.h 374-389)
                  for (long ib = blocks - 1; ib >= 0; ib--) {
                        const long end = L - ib * blockSize;
                        const long k = std::max(0L, end - blockSize);
                        const long bs = end - k;
                        const long rows = R - k;
                        const long c_begin = identity ? k : 0;
                        const auto V = A.block(k, k, rows, bs);
                        auto Q_before = Qw.block(k, c_begin, rows, cQ - c_begin);
                        //// (Q before this block: the block's transpose applied to Q after it, in numbers)
                        block_householder_on_the_left_by_columns(Q_before, V, h.segment(k, bs), false, q.w);
#ifdef NICOSTAN_QR_REVERSE_ON_NESTED_PASSES_OF_THE_OLD_ROUTE
                        //// (one nested pass: the block's rows x (bs + n) vars, freed before the next pass; the same
                        ////  ruling of #2, 25 Nov 22:2x, as the factor's passes below: the rows cannot be cut)
                        for (long c0 = c_begin; c0 < cQ; c0 += chunk) {
                              const long n = std::min(chunk, cQ - c0);
                              ::nico::auto_chunking::inside_the_engine in_a_chunk;
                              const stan::math::nested_rev_autodiff nested;
                              for (long c = 0; c < bs; c++) {
                                    for (long r = 0; r < rows; r++) new (q.vectors_in + r + c * rows) var(A.coeff(k + r, k + c));
                                    new (q.coeffs + c) var(h.coeff(k + c));
                              }
                              for (long jj = 0; jj < n; jj++) {
                                    for (long r = 0; r < rows; r++) {
                                          new (q.columns_in + r + jj * rows) var(Qw.coeff(k + r, c0 + jj));
                                          q.columns_work[r + jj * rows] = q.columns_in[r + jj * rows];
                                    }
                              }
                              const map_of_vars Vv(q.vectors_in, rows, bs);
                              const map_of_a_column_of_vars hv(q.coeffs, bs);
                              map_of_vars Xw(q.columns_work, rows, n);
                              //// (Stan's own step: Eigen's apply_block_householder_on_the_left, forward, on the chunk)
                              (void)::nico::chunked_var::stans_own_body([&]() -> var {
                                    block_householder_on_the_left_by_columns(Xw, Vv, hv, true, q.wv);
                                    return var(0.0);
                              });
                              for (long jj = 0; jj < n; jj++) {
                                    for (long r = 0; r < rows; r++) q.columns_work[r + jj * rows].vi_->adj_ += Q_adj.coeff(k + r, c0 + jj);
                              }
                              stan::math::grad();
                              for (long jj = 0; jj < n; jj++) {
                                    for (long r = 0; r < rows; r++) Q_adj.coeffRef(k + r, c0 + jj) = q.columns_in[r + jj * rows].adj();
                              }
                              for (long c = 0; c < bs; c++) {
                                    for (long r = c + 1; r < rows; r++) A_adj.coeffRef(k + r, k + c) += q.vectors_in[r + c * rows].adj();
                                    h_adj.coeffRef(k + c) += q.coeffs[c].adj();
                              }
                        }
#else
                        //// (the block's T as the forward made it (forward = true: T from h), then each chunk of Q's
                        ////  columns worked back on numbers, the adjoints of V and T summed over the chunks; then T's
                        ////  adjoint into h's and V's, and V's strictly lower part into A's)
                        Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> T_of_the_block(q.T_of_a_block,
                                                                                                  bs,
                                                                                                  bs);
                        Eigen::internal::make_block_householder_triangular_factor(T_of_the_block,
                                                                                  V,
                                                                                  h.segment(k, bs));
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> V_adjoint(q.vectors_adjoints,
                                                                            rows,
                                                                            bs);
                        Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> T_adjoint(q.T_adjoints,
                                                                                             bs,
                                                                                             bs);
                        V_adjoint.setZero();
                        T_adjoint.setZero();
                        for (long c0 = c_begin; c0 < cQ; c0 += chunk) {
                              const long n = std::min(chunk, cQ - c0);
                              reverse_of_a_chunk_of_a_block_householder_step(Qw.block(k, c0, rows, n),
                                                                             Q_adj.block(k, c0, rows, n),
                                                                             V,
                                                                             T_of_the_block,
                                                                             true,
                                                                             V_adjoint,
                                                                             T_adjoint,
                                                                             q.V_transpose_times_X,
                                                                             q.V_transpose_times_G,
                                                                             q.M_times_V_transpose_times_X,
                                                                             q.M_transpose_times_V_transpose_times_G);
                        }
                        reverse_of_the_block_householder_triangular_factor(V,
                                                                           q.h + k,
                                                                           q.h_adjoints + k,
                                                                           T_of_the_block,
                                                                           T_adjoint,
                                                                           q.gram_adjoints,
                                                                           q.gram_row,
                                                                           q.u_adjoints,
                                                                           V_adjoint);
                        for (long c = 0; c < bs; c++) {
                              for (long r = c + 1; r < rows; r++) {
                                    A_adj.coeffRef(k + r, k + c) += V_adjoint.coeff(r, c);
                              }
                        }
#endif
                  }
#endif
                  }
            }
            if (q.factor_unblocked) {
            //// (cut VS1d: the factor's steps from the last: step k's apply on the corner kept before it, then its
            ////  makeHouseholder on the column kept before it; A's adjoints become those of m's elements)
            //// (cut VS1e: step k's trailing block before it is rebuilt in the working state from the block kept at
            ////  its checkpoint c = s floor(k / s), then steps c .. k - 1 by the forward's own calls)
            const long s = q.checkpoint_every;
            double* const W = q.working_state;
            for (long k = q.min_size - 1; k >= 0; k--) {
                  const long rows = R - k;
                  const long cols = C - k;
                  const long c = (k / s) * s;
                  long offset_of_c = 0;
                  for (long cc = 0; cc < c; cc += s) offset_of_c += (R - cc) * (C - cc);
                  const long ld_of_W = R - c;
                  for (long t = 0; t < ld_of_W * (C - c); t++) W[t] = q.kept_factor_states[offset_of_c + t];
                  for (long j = c; j < k; j++) {
                        double* const x = W + (j - c) + (j - c) * ld_of_W;
                        double tau = 0.0;
                        double beta = 0.0;
                        householder_made_in_place_as_stock_on_vars(x, R - j, tau, beta);
                        x[0] = beta;
                        householder_applied_on_the_left_as_stock_on_vars(x + ld_of_W, ld_of_W, R - j, C - j - 1, x + 1, tau,
                                                                         q.w.row + j + 1);
                  }
                  const double* kept = W + (k - c) + (k - c) * ld_of_W;
                  reverse_of_householder_applied_on_the_left_as_stock_on_vars(q.A_adjoints + k + (k + 1) * R, R,
                                                                              kept + ld_of_W, ld_of_W,
                                                                              rows, cols - 1,
                                                                              q.A + (k + 1) + k * R, q.h[k],
                                                                              q.A_adjoints + (k + 1) + k * R,
                                                                              q.h_adjoints[k],
                                                                              q.room_t, q.room_tp,
                                                                              q.room_tp_adjoints, q.room_te,
                                                                              q.room_te_adjoints);
                  reverse_of_householder_made_in_place_as_stock_on_vars(kept, rows, q.A[k + k * R],
                                                                        q.A_adjoints + k + k * R, q.h_adjoints[k]);
            }
            } else {
            //// (cut VS1c (b3): the factor's blocks from the last. Each block's state from (k, k) is rebuilt in the working
            ////  state from the state kept at its checkpoint by the forward's own one_block_of_the_factor (h into room_h);
            ////  then its block step on the trailing columns reversed (three passes) and its T reversed; then the panel's
            ////  unblocked steps from the last, each step's input rebuilt in panel_work from the block's first bs columns;
            ////  every term straight into the running adjoints)
            {
                  constexpr long BlockSize_of_A = block_of_eigens_householder_steps;
                  const long blockSize_of_A = std::min(BlockSize_of_A, q.min_size);
                  const long blocks_of_A = (q.min_size + blockSize_of_A - 1) / blockSize_of_A;
                  const long s_b = q.block_checkpoint_every;
                  double* const W = q.working_state;
                  double* const P = q.panel_work;
                  for (long b2 = blocks_of_A - 1; b2 >= 0; b2--) {
                        const long c = (b2 / s_b) * s_b;
                        long offset_of_c = 0;
                        for (long cc = 0; cc < c; cc += s_b) offset_of_c += (R - cc * blockSize_of_A) * (C - cc * blockSize_of_A);
                        const long k_of_c = c * blockSize_of_A;
                        const long ld_of_W = R - k_of_c;
                        for (long t = 0; t < ld_of_W * (C - k_of_c); t++) W[t] = q.kept_block_states[offset_of_c + t];
                        for (long bb = c; bb < b2; bb++) {
                              const long kk = bb * blockSize_of_A;
                              const long bs_of_bb = std::min(q.min_size - kk, blockSize_of_A);
                              one_block_of_the_factor_as_stock_on_vars(W, ld_of_W, kk - k_of_c, bs_of_bb, R - kk, C - kk - bs_of_bb,
                                                                       q.room_h + k_of_c, q.w);
                        }
                        const long k = b2 * blockSize_of_A;
                        const long bs = std::min(q.min_size - k, blockSize_of_A);
                        const long brows = R - k;
                        const long tcols = C - k - bs;
                        const double* const S = W + (k - k_of_c) + (k - k_of_c) * ld_of_W;
                        const double* const V = q.A + k + k * R;
                        if (tcols > 0) {
                              block_householder_triangular_factor_as_stock_on_vars(q.T_of_a_block, V, R, brows, bs, q.h + k);
                              for (long t = 0; t < bs * bs; t++) q.T_adjoints[t] = 0.0;
                              reverse_of_a_block_householder_step_as_stock_on_vars(S + bs * ld_of_W, ld_of_W, q.A_adjoints + k + (k + bs) * R, R,
                                                                                   V, R, brows, bs, q.T_of_a_block, false,
                                                                                   q.A_adjoints + k + k * R, R, q.T_adjoints, q.h_adjoints + k, tcols,
                                                                                   q.columns_of_a_chunk, q.w.V_adjoint_times_A,
                                                                                   q.w.T_times_V_adjoint_times_A, q.V_transpose_times_G,
                                                                                   q.M_transpose_times_V_transpose_times_G);
                              reverse_of_block_householder_triangular_factor_as_stock_on_vars(q.T_of_a_block, q.T_adjoints, V, R, brows, bs,
                                                                                             q.h + k, q.A_adjoints + k + k * R, R,
                                                                                             q.h_adjoints + k, q.gram_row, q.u_adjoints);
                        }
                        for (long j = bs - 1; j >= 0; j--) {
                              for (long cc = 0; cc < bs; cc++) {
                                    for (long r = 0; r < brows; r++) P[r + cc * brows] = S[r + cc * ld_of_W];
                              }
                              for (long jj = 0; jj < j; jj++) {
                                    double* const x = P + jj + jj * brows;
                                    double tau = 0.0;
                                    double beta = 0.0;
                                    householder_made_in_place_as_stock_on_vars(x, brows - jj, tau, beta);
                                    x[0] = beta;
                                    householder_applied_on_the_left_as_stock_on_vars(x + brows, brows, brows - jj, bs - jj - 1, x + 1, tau,
                                                                                     q.w.row + jj + 1);
                              }
                              const double* const kept = P + j + j * brows;
                              reverse_of_householder_applied_on_the_left_as_stock_on_vars(q.A_adjoints + (k + j) + (k + j + 1) * R, R,
                                                                                          kept + brows, brows, brows - j, bs - j - 1,
                                                                                          q.A + (k + j + 1) + (k + j) * R, q.h[k + j],
                                                                                          q.A_adjoints + (k + j + 1) + (k + j) * R,
                                                                                          q.h_adjoints[k + j], q.room_t, q.room_tp,
                                                                                          q.room_tp_adjoints, q.room_te,
                                                                                          q.room_te_adjoints);
                              reverse_of_householder_made_in_place_as_stock_on_vars(kept, brows - j, q.A[(k + j) + (k + j) * R],
                                                                                    q.A_adjoints + (k + j) + (k + j) * R,
                                                                                    q.h_adjoints[k + j]);
                        }
                  }
            }
#if 0
            //// (cut VS1c (b3): the T-form reverse it replaces, kept, never compiled)
            //// (the factor's blocks, from the last to the first, HouseholderQR.h 304-356)
            const long blockSize = std::min<long>(block_of_eigens_householder_steps, q.min_size);
            const long blocks = (q.min_size + blockSize - 1) / blockSize;
            for (long ib = blocks - 1; ib >= 0; ib--) {
                  const long k = ib * blockSize;
                  const long bs = std::min(q.min_size - k, blockSize);
                  const long brows = R - k;
                  const long tcols = C - k - bs;
                  map_of_numbers panel_copy(q.panel_copy, brows, bs);
#ifdef NICOSTAN_QR_REVERSE_ON_NESTED_PASSES_OF_THE_OLD_ROUTE
                  map_of_numbers panel_adjoints(q.panel_adjoints, brows, bs);
#endif
                  panel_copy = A.block(k, k, brows, bs);
#ifdef NICOSTAN_QR_REVERSE_ON_NESTED_PASSES_OF_THE_OLD_ROUTE
                  panel_adjoints.setZero();
#endif
                  //// (A before this block, in numbers: the trailing columns and the panel's [R11; 0], each times
                  ////  H_k H_(k+1) ... H_(k+bs-1): every reflector its own inverse)
                  if (tcols) {
                        auto trailing = A.block(k, k + bs, brows, tcols);
                        block_householder_on_the_left_by_columns(trailing, panel_copy, h.segment(k, bs), true, q.w);
                  }
                  auto panel = A.block(k, k, brows, bs);
                  panel.setZero();
                  panel.template triangularView<Eigen::Upper>() = panel_copy.template triangularView<Eigen::Upper>();
                  block_householder_on_the_left_by_columns(panel, panel_copy, h.segment(k, bs), true, q.w);
#ifdef NICOSTAN_QR_REVERSE_ON_NESTED_PASSES_OF_THE_OLD_ROUTE
                  //// (the size of one nested pass, #2's ruling of 25 Nov 22:2x: brows x (bs + n) vars, the block's panel
                  ////  and the chunk's columns, freed before the next pass. A Householder panel needs its full column for
                  ////  the norms, so its rows cannot be cut to min(50, chunk_size); this pass is the chunk of this
                  ////  algorithm, and nothing per element stays on the main tape. bs stays Eigen's 48, HouseholderQR.h:416)
                  const long passes = tcols ? (tcols + chunk - 1) / chunk : 1;
                  for (long p = 0; p < passes; p++) {
                        const long c0 = k + bs + p * chunk;
                        const long n = tcols ? std::min(chunk, C - c0) : 0;
                        ::nico::auto_chunking::inside_the_engine in_a_chunk;
                        const stan::math::nested_rev_autodiff nested;
                        for (long c = 0; c < bs; c++) {
                              for (long r = 0; r < brows; r++) {
                                    new (q.vectors_in + r + c * brows) var(A.coeff(k + r, k + c));
                                    q.vectors_work[r + c * brows] = q.vectors_in[r + c * brows];
                              }
                              new (q.coeffs + c) var();
                        }
                        for (long jj = 0; jj < n; jj++) {
                              for (long r = 0; r < brows; r++) {
                                    new (q.columns_in + r + jj * brows) var(A.coeff(k + r, c0 + jj));
                                    q.columns_work[r + jj * brows] = q.columns_in[r + jj * brows];
                              }
                        }
                        map_of_vars Pw(q.vectors_work, brows, bs);
                        map_of_a_column_of_vars hv(q.coeffs, bs);
                        map_of_vars Xw(q.columns_work, brows, n);
                        //// (Stan's own steps: the panel's householder_qr_inplace_unblocked, then the chunk's columns
                        ////  through apply_block_householder_on_the_left, backward, as householder_qr_inplace_blocked)
                        (void)::nico::chunked_var::stans_own_body([&]() -> var {
                              Eigen::internal::householder_qr_inplace_unblocked(Pw, hv, q.wv.row);
                              if (n > 0) block_householder_on_the_left_by_columns(Xw, Pw, hv, false, q.wv);
                              return var(0.0);
                        });
                        //// (the panel's and h's adjoints seeded once, at the first pass; each chunk's own every pass)
                        if (p == 0) {
                              for (long c = 0; c < bs; c++) {
                                    for (long r = 0; r < brows; r++) q.vectors_work[r + c * brows].vi_->adj_ += A_adj.coeff(k + r, k + c);
                                    q.coeffs[c].vi_->adj_ += h_adj.coeff(k + c);
                              }
                        }
                        for (long jj = 0; jj < n; jj++) {
                              for (long r = 0; r < brows; r++) q.columns_work[r + jj * brows].vi_->adj_ += A_adj.coeff(k + r, c0 + jj);
                        }
                        stan::math::grad();
                        for (long c = 0; c < bs; c++) {
                              for (long r = 0; r < brows; r++) panel_adjoints.coeffRef(r, c) += q.vectors_in[r + c * brows].adj();
                        }
                        for (long jj = 0; jj < n; jj++) {
                              for (long r = 0; r < brows; r++) A_adj.coeffRef(k + r, c0 + jj) = q.columns_in[r + jj * brows].adj();
                        }
                  }
                  A_adj.block(k, k, brows, bs) = panel_adjoints;
#else
                  //// (the trailing columns, when there are any: the block's T as the forward made it (forward = false,
                  ////  M = T^T), each chunk of the trailing columns worked back on numbers (A holds them before the step,
                  ////  rebuilt above), the adjoints of V and T summed over the chunks; then T's adjoint into h's and V's,
                  ////  and V's strictly lower part into the panel's)
                  if (tcols) {
                        Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> T_of_the_block(q.T_of_a_block,
                                                                                                  bs,
                                                                                                  bs);
                        Eigen::internal::make_block_householder_triangular_factor(T_of_the_block,
                                                                                  panel_copy,
                                                                                  h.segment(k, bs));
                        Eigen::Map<Eigen::Matrix<double, -1, -1>> V_adjoint(q.vectors_adjoints,
                                                                            brows,
                                                                            bs);
                        Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> T_adjoint(q.T_adjoints,
                                                                                             bs,
                                                                                             bs);
                        V_adjoint.setZero();
                        T_adjoint.setZero();
                        for (long c0 = k + bs; c0 < C; c0 += chunk) {
                              const long n = std::min(chunk, C - c0);
                              reverse_of_a_chunk_of_a_block_householder_step(A.block(k, c0, brows, n),
                                                                             A_adj.block(k, c0, brows, n),
                                                                             panel_copy,
                                                                             T_of_the_block,
                                                                             false,
                                                                             V_adjoint,
                                                                             T_adjoint,
                                                                             q.V_transpose_times_X,
                                                                             q.V_transpose_times_G,
                                                                             q.M_times_V_transpose_times_X,
                                                                             q.M_transpose_times_V_transpose_times_G);
                        }
                        reverse_of_the_block_householder_triangular_factor(panel_copy,
                                                                           q.h + k,
                                                                           q.h_adjoints + k,
                                                                           T_of_the_block,
                                                                           T_adjoint,
                                                                           q.gram_adjoints,
                                                                           q.gram_row,
                                                                           q.u_adjoints,
                                                                           V_adjoint);
                        for (long c = 0; c < bs; c++) {
                              for (long r = c + 1; r < brows; r++) {
                                    A_adj.coeffRef(k + r, k + c) += V_adjoint.coeff(r, c);
                              }
                        }
                  }
                  //// (the panel's own steps, householder_qr_inplace_unblocked, worked back on a copy of the factored panel:
                  ////  the panel's adjoints in A's become the adjoints of the panel before the block)
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> panel_work(q.panel_work,
                                                                       brows,
                                                                       bs);
                  panel_work = panel_copy;
                  reverse_of_householder_qr_inplace_unblocked(panel_work,
                                                              A_adj.block(k, k, brows, bs),
                                                              q.h + k,
                                                              q.h_adjoints + k,
                                                              q.v_adjoints);
#endif
            }
#endif
            }
            //// (m's adjoints, a chunk of elements at a time)
            const long elements = R * C;
            const long elements_of_a_chunk = chunk * R;
            for (long s = 0; s < elements; s += elements_of_a_chunk) {
                  const long e = std::min(elements, s + elements_of_a_chunk);
                  for (long k = s; k < e; k++) m_.add_to_the_adjoint(k, q.A_adjoints[k]);
            }

      }

};
//// (one route of the six: the forward, the one node, then the results asked for held over their two stores each)
template <typename EigMat>
inline householder_qr_run_by_blocks qr_route_by_blocks(const EigMat& m,
                                                       const bool with_Q,
                                                       const bool thin_Q,
                                                       const bool with_R,
                                                       const bool thin_R) {

      matrix_operand_run_by_chunks o = matrix_operand_of(m);
      const householder_qr_run_by_blocks q = householder_qr_by_blocks(m, o, with_Q, thin_Q, with_R, thin_R);
      (void)(new node_of_a_householder_qr_run_by_blocks(q, o));
      return q;

}
template <typename Result, typename EigMat>
Result qr_by_chunks(const EigMat& m) {

      using matrix_t = std::tuple_element_t<0, Result>;
      const householder_qr_run_by_blocks q = qr_route_by_blocks(m, true, false, true, false);
      matrix_t Q_held = result_over_two_stores<matrix_t>(q.Q_values, q.Q_adjoints, q.R, q.cols_of_Q);
      matrix_t R_held = result_over_two_stores<matrix_t>(q.R_values, q.R_adjoints, q.rows_of_R, q.C);
      return std::make_tuple(std::move(Q_held), std::move(R_held));

}
template <typename Result, typename EigMat>
Result qr_Q_by_chunks(const EigMat& m) {

      const householder_qr_run_by_blocks q = qr_route_by_blocks(m, true, false, false, false);
      return result_over_two_stores<Result>(q.Q_values, q.Q_adjoints, q.R, q.cols_of_Q);

}
template <typename Result, typename EigMat>
Result qr_R_by_chunks(const EigMat& m) {

      const householder_qr_run_by_blocks q = qr_route_by_blocks(m, false, false, true, false);
      return result_over_two_stores<Result>(q.R_values, q.R_adjoints, q.rows_of_R, q.C);

}
template <typename Result, typename EigMat>
Result qr_thin_by_chunks(const EigMat& m) {

      using matrix_t = std::tuple_element_t<0, Result>;
      const householder_qr_run_by_blocks q = qr_route_by_blocks(m, true, true, true, true);
      matrix_t Q_held = result_over_two_stores<matrix_t>(q.Q_values, q.Q_adjoints, q.R, q.cols_of_Q);
      matrix_t R_held = result_over_two_stores<matrix_t>(q.R_values, q.R_adjoints, q.rows_of_R, q.C);
      return std::make_tuple(std::move(Q_held), std::move(R_held));

}
template <typename Result, typename EigMat>
Result qr_thin_Q_by_chunks(const EigMat& m) {

      const householder_qr_run_by_blocks q = qr_route_by_blocks(m, true, true, false, false);
      return result_over_two_stores<Result>(q.Q_values, q.Q_adjoints, q.R, q.cols_of_Q);

}
template <typename Result, typename EigMat>
Result qr_thin_R_by_chunks(const EigMat& m) {

      const householder_qr_run_by_blocks q = qr_route_by_blocks(m, false, false, true, true);
      return result_over_two_stores<Result>(q.R_values, q.R_adjoints, q.rows_of_R, q.C);

}

}  // namespace chunked_functions
}  // namespace nico
