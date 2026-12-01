#pragma once
//// inverse_spd(m) of a symmetric positive-definite K x K m, numbers or vars, chunk by chunk (agent 101, 25 Nov). Stock's
//// body (prim/fun/inverse_spd.hpp): check_symmetric(m); mmt = 0.5 (m + m^T); LDLT of mmt; "LDLT factor failed" when its
//// info() is not Success; "matrix not positive definite" when not isPositive(); check_positive of vectorD(); then
//// ldlt.solve(I). Here, #2's route: the K rows of I solved through mmt's LDLT held once in the store (Eigen's own
//// ldlt_inplace<Lower>::unblocked on the block, agent 077's ldlt_in_place_of_a_block, functions/inv_wishart_rng.hpp),
//// i.e. mdivide_left_ldlt(mmt, I), whose reverse is stock's own (rev/fun/mdivide_left_ldlt.hpp:58-60), then stock's
//// 0.5 (m + m^T): half of each adjoint to m(p, q) and half to m(q, p). functions/rows_solved_through_a_matrix_held_once.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rows_solved_through_a_matrix_held_once.hpp>
#include <NicoStan/auto_chunking_in_var/functions/inverse_spd_declared.hpp>
//// (cut IS3: Eigen's own blocked kernels with their panels in the store, level3_blocking_in_the_store, and the result
////  held over two stores, result_over_two_stores and zeros_in_the_store)
#include <NicoStan/auto_chunking_in_var/functions/mdivide_left_tri_low.hpp>
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <cmath>
#include <limits>
#include <utility>

namespace nico {
namespace chunked_functions {

//// ---- Cut IS3: inverse_spd of a plain matrix of vars read in place. Stan's own body (stock prim/fun/inverse_spd.hpp)
//// ---- on m's values in the store of the evaluation made once: check_symmetric; mmt = 0.5 (m + m^T); Eigen 3.4's
//// ---- ldlt_inplace<Lower>::unblocked (LDLT.h), line for line, its transpositions chosen on the values; stock's three
//// ---- checks; then Eigen's LDLT::solve(I) (_solve_impl_transposed, step for step) by chunks of the identity's columns,
//// ---- the calculator's chunk. No stan::math::var is made for any element: one node. Its chain() is the reverse of
//// ---- those same steps on numbers, in the reverse order of stock's tape: the solve's chunks, the last first; then the
//// ---- factor's steps from the last to the first, each step's transposition applied again after its reverse (a swap
//// ---- is its own inverse; step k writes only column k, which no earlier step reads); then 0.5 (m + m^T). Each scalar's
//// ---- partials are Stan's own (operator/ of two vars: the dividend's adj / divisor, the divisor's
//// ---- -adj dividend / divisor^2; a product's, the other factor), summed by blocks (the folded-order note).
struct inverse_spd_of_vars_in_the_store {

      long K = 0;
      long columns_of_a_chunk = 1;
      //// (cut VS1b: the kc and mc of stock's two solveInPlace, Eigen's blocking of (K, K, K))
      long kc_of_eigen = 1;
      long mc_of_eigen = 1;
      //// (the factor in place, L below the diagonal and D on it; each step's A21 before its division, the dividends of
      ////  stock's operator/; the factor's adjoints; L's adjoint from the solve, its two blocked products summed in it)
      double* factor = nullptr;
      double* before_the_division = nullptr;
      double* factor_adjoints = nullptr;
      double* adjoints_of_L_from_the_solve = nullptr;
      //// (Eigen's temp of a step and its adjoint; the transpositions)
      double* temp = nullptr;
      double* temp_adjoints = nullptr;
      int* transpositions = nullptr;
      //// (the inverse: its values, and the adjoints its readers add)
      double* values = nullptr;
      double* adjoints = nullptr;
      //// (a chunk of columns: L^-1 P I_c; P X_c; the adjoint worked back)
      double* first_solve = nullptr;
      double* last_solve = nullptr;
      double* chunk_adjoints = nullptr;

};

//// (Eigen's transposition of step k of ldlt_inplace<Lower>::unblocked, LDLT.h, on the lower triangle; its own inverse)
inline void transposition_of_a_step_of_the_ldlt(Eigen::Map<Eigen::Matrix<double, -1, -1>>& mat,
                                                const long k,
                                                const long p) {

      const long K = static_cast<long>(mat.rows());
      const long s = K - p - 1;
      mat.row(k).head(k).swap(mat.row(p).head(k));
      mat.col(k).tail(s).swap(mat.col(p).tail(s));
      std::swap(mat.coeffRef(k, k), mat.coeffRef(p, p));
      for (long i = k + 1; i < p; i++) {
            const double tmp = mat.coeffRef(i, k);
            mat.coeffRef(i, k) = mat.coeffRef(p, i);
            mat.coeffRef(p, i) = tmp;
      }

}

//// (Eigen's dst = m_transpositions * dst, the swaps in order, or its transpose, the swaps from the last)
inline void transpositions_of_the_ldlt_on_rows(Eigen::Map<Eigen::Matrix<double, -1, -1>>& dst,
                                               const int* transpositions,
                                               const bool in_order) {

      const long K = static_cast<long>(dst.rows());
      for (long t = 0; t < K; t++) {
            const long i = in_order ? t : K - 1 - t;
            const long j = transpositions[i];
            if (j != i) dst.row(i).swap(dst.row(j));
      }

}

//// (cut VS1a: Eigen's redux of a cwiseProduct on stan::math::var scalars, s = p_0 then s = s + p_j: each product and
////  each add is its own node, rounded apart, so contraction into a fused multiply-add is off for this function)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
__attribute__((noinline)) inline double sum_of_products_rounded_apart(const double* x,
                                                                    const long x_stride,
                                                                    const double* y,
                                                                    const long y_stride,
                                                                    const long n) {

      if (n <= 0) return 0.0;
      double s = x[0] * y[0];
      for (long j = 1; j < n; j++) {
            const double p = x[j * x_stride] * y[j * y_stride];
            s = s + p;
      }
      return s;

}
#pragma GCC pop_options

//// (cut VS1a: gevv_vvv_vari::eval_gevv's own statements, rev/core/gevv_vvv_vari.hpp :18-27, result = 0 then
////  result += v1 v2, written as stock writes them so they are compiled with the same flags as stock's)
inline double result_of_eval_gevv(const double* v1,
                                  const long stride1,
                                  const double* v2,
                                  const long stride2,
                                  const long length) {

      double result = 0;
      for (long i = 0; i < length; i++) {
            result += v1[i * stride1] * v2[i * stride2];
      }
      return result;

}

//// (cut LK1: Eigen 3.4's ldlt_inplace<Lower>::unblocked (LDLT.h) line for line on the K x K factor in the store, its
////  transpositions chosen on the values, with one line of ours keeping each step's A21 before its division; gives
////  Eigen's ret and sets its sign. Shared by inverse_spd and lkj_corr_lpdf, whose stock bodies run Eigen's LDLT)
//// (cut VS1a: stock_runs_it_on_vars picks the arithmetic of a step's two reductions: false, Eigen's own on doubles
////  (MN1's stock LDLT of value_of(Sigma)); true, Eigen's on stan::math::var, the redux rounded apart and Stan's gevv)
template <bool stock_runs_it_on_vars>
inline bool ldlt_steps_of_either_form(double* factor,
                                      double* before_the_division,
                                      double* temp_store,
                                      int* transpositions,
                                      const long K,
                                      Eigen::internal::SignMatrix& sign) {

      Eigen::Map<Eigen::Matrix<double, -1, -1>> mat(factor, K, K);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> before(before_the_division, K, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> temp(temp_store, K);
      bool ret = true;
      sign = Eigen::internal::ZeroSign;
      //// (cut LS1: Eigen's size == 0 case, ZeroSign and true, with no read of the factor and no transposition written)
      if (K == 0) {
            return true;
      }
      if (K <= 1) {
            transpositions[0] = 0;
            if (mat.coeff(0, 0) > 0.0) {
                  sign = Eigen::internal::PositiveSemiDef;
            } else if (mat.coeff(0, 0) < 0.0) {
                  sign = Eigen::internal::NegativeSemiDef;
            } else {
                  sign = Eigen::internal::ZeroSign;
            }
            return true;
      }
      bool found_zero_pivot = false;
      for (long k = 0; k < K; k++) {
            Eigen::Index index_of_biggest_in_corner;
            mat.diagonal().tail(K - k).cwiseAbs().maxCoeff(&index_of_biggest_in_corner);
            index_of_biggest_in_corner += k;
            const long p = static_cast<long>(index_of_biggest_in_corner);
            transpositions[k] = static_cast<int>(p);
            if (k != p) transposition_of_a_step_of_the_ldlt(mat, k, p);
            const long rs = K - k - 1;
            if (k > 0) {
                  temp.head(k) = mat.diagonal().head(k).asDiagonal() * mat.row(k).head(k).transpose();
                  if constexpr (stock_runs_it_on_vars) {
                        //// (cut VS1a: (A10 * temp).value(), Eigen's inner product on stan::math::var, rounded apart)
                        mat.coeffRef(k, k) -= sum_of_products_rounded_apart(&mat.coeffRef(k, 0), K, temp.data(), 1, k);
                        //// (A21 -= A20 temp: one row, Eigen's dot, rounded apart; more, Stan's gevv a row, a + (-1) result)
                        if (rs == 1) {
                              mat.coeffRef(k + 1, k) -= sum_of_products_rounded_apart(&mat.coeffRef(k + 1, 0), K, temp.data(), 1, k);
                        } else if (rs > 1) {
                              for (long i = k + 1; i < K; i++) {
                                    const double result = result_of_eval_gevv(&mat.coeffRef(i, 0), K, temp.data(), 1, k);
                                    mat.coeffRef(i, k) += -1.0 * result;
                              }
                        }
                  } else {
                        mat.coeffRef(k, k) -= (mat.row(k).head(k) * temp.head(k)).value();
                        if (rs > 0) mat.col(k).tail(rs).noalias() -= mat.block(k + 1, 0, rs, k) * temp.head(k);
                  }
            }
            const double realAkk = mat.coeff(k, k);
            const bool pivot_is_valid = (std::abs(realAkk) > 0.0);
            if (k == 0 && !pivot_is_valid) {
                  sign = Eigen::internal::ZeroSign;
                  for (long j = 0; j < K; j++) {
                        transpositions[j] = static_cast<int>(j);
                        ret = ret && (mat.col(j).tail(K - j - 1).array() == 0.0).all();
                  }
                  return ret;
            }
            if ((rs > 0) && pivot_is_valid) {
                  //// (cut LS1: kept only for a caller whose reverse reads the dividends; nullptr skips it)
                  if (before_the_division != nullptr) before.col(k).tail(rs) = mat.col(k).tail(rs);
                  mat.col(k).tail(rs) /= realAkk;
            } else if (rs > 0) {
                  ret = ret && (mat.col(k).tail(rs).array() == 0.0).all();
            }
            if (found_zero_pivot && pivot_is_valid) {
                  ret = false;
            } else if (!pivot_is_valid) {
                  found_zero_pivot = true;
            }
            if (sign == Eigen::internal::PositiveSemiDef) {
                  if (realAkk < 0.0) sign = Eigen::internal::Indefinite;
            } else if (sign == Eigen::internal::NegativeSemiDef) {
                  if (realAkk > 0.0) sign = Eigen::internal::Indefinite;
            } else if (sign == Eigen::internal::ZeroSign) {
                  if (realAkk > 0.0) {
                        sign = Eigen::internal::PositiveSemiDef;
                  } else if (realAkk < 0.0) {
                        sign = Eigen::internal::NegativeSemiDef;
                  }
            }
      }
      return ret;

}

//// (cut VS1a: the double form, for a stock LDLT on doubles (MN1 b's value_of(Sigma)))
inline bool ldlt_steps_in_the_store(double* factor,
                                    double* before_the_division,
                                    double* temp_store,
                                    int* transpositions,
                                    const long K,
                                    Eigen::internal::SignMatrix& sign) {

      return ldlt_steps_of_either_form<false>(factor, before_the_division, temp_store, transpositions, K, sign);

}

//// (cut VS1a: the arithmetic of stan::math::var scalars, for a stock LDLT on them (inverse_spd's IS3, lkj_corr_lpdf's
////  LK1))
inline bool ldlt_steps_in_the_store_as_stock_on_vars(double* factor,
                                                     double* before_the_division,
                                                     double* temp_store,
                                                     int* transpositions,
                                                     const long K,
                                                     Eigen::internal::SignMatrix& sign) {

      return ldlt_steps_of_either_form<true>(factor, before_the_division, temp_store, transpositions, K, sign);

}

//// (cut VS1b: the register blocking of Eigen 3.4's gebp on stan::math::var scalars, GeneralBlockPanelKernel.h :418-456:
////  not vectorizable, so LhsProgress 1, nr 4, mr = (min(16, registers) / 2 / nr) = 2 on every machine, and
////  triangular_solve_matrix's SmallPanelWidth = max(mr, nr) = 4. The solves below are written for these numbers)
static_assert(Eigen::internal::gebp_traits<stan::math::var, stan::math::var>::mr == 2
                  && Eigen::internal::gebp_traits<stan::math::var, stan::math::var>::nr == 4
                  && Eigen::internal::gebp_traits<stan::math::var, stan::math::var>::LhsProgress == 1,
              "auto-chunking: Eigen's gebp blocking on stan::math::var is not mr 2, nr 4, LhsProgress 1 (cut VS1b)");
constexpr long small_panel_width_of_eigen_on_vars = 4;

#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
//// (cut VS1b: one entry of Eigen 3.4's gebp_kernel on stan::math::var scalars, its accumulator from 0 and c = a b + c a
////  product at a time, each product and each add its own node, rounded apart. The odd last entry of a call's mc, in a
////  group of four columns (lhs_process_one_packet, :1190-1300), takes even k in C and odd k in D over the peeled depth,
////  depth & ~7, then C = C + D, then the rest in order. The caller writes res = C (-1) + res, whose value is res - C)
__attribute__((noinline)) inline double sum_of_a_gebp_entry_as_stock_on_vars(const double* x,
                                                                            const long x_stride,
                                                                            const double* a,
                                                                            const long a_stride,
                                                                            const long depth,
                                                                            const bool two_accumulators) {

      double c = 0.0;
      long k = 0;
      if (two_accumulators) {
            const long peeled = depth & ~7L;
            double d = 0.0;
            for (; k < peeled; k += 2) {
                  const double p0 = x[k * x_stride] * a[k * a_stride];
                  c = p0 + c;
                  const double p1 = x[(k + 1) * x_stride] * a[(k + 1) * a_stride];
                  d = p1 + d;
            }
            c = c + d;
      }
      for (; k < depth; k++) {
            const double p = x[k * x_stride] * a[k * a_stride];
            c = p + c;
      }
      return c;

}

//// (cut VS1b: matrixL().solveInPlace(dst) of stock's LDLT::solve on stan::math::var, Eigen 3.4's
////  triangular_solve_matrix<OnTheLeft, UnitLower, ColMajor tri, ColMajor other> (TriangularSolverMatrix.h :50-185) on
////  the factor's strict lower part. Each column of dst on its own (Eigen's column blocks, subcols, change no number):
////  kc blocks from 0; in a panel, otherij *= a with a = Scalar(1), then r(i3) -= b l(i3) for the panel's entries below
////  i, one node each; then the panel's gebp to the block's entries below it (depth below 8, one accumulator); after the
////  block, R2 -= A21 B to the entries from k2 + kc, mc at a time. Stock's dst has all K columns, so column g is in a
////  group of four iff g < (K / 4) 4. kc, mc: Eigen's blocking of (K, K, K))
__attribute__((noinline)) inline void unit_lower_solved_as_stock_on_vars(const double* L,
                                                                       const long K,
                                                                       double* dst,
                                                                       const long n,
                                                                       const long first_column,
                                                                       const long kc,
                                                                       const long mc) {

      constexpr long W = small_panel_width_of_eigen_on_vars;
      const long columns_in_groups = (K / 4) * 4;
      for (long t = 0; t < n; t++) {
            double* x = dst + t * K;
            const bool in_a_group = (first_column + t) < columns_in_groups;
            for (long k2 = 0; k2 < K; k2 += kc) {
                  const long actual_kc = std::min(K - k2, kc);
                  for (long k1 = 0; k1 < actual_kc; k1 += W) {
                        const long width = std::min(actual_kc - k1, W);
                        for (long k = 0; k < width; k++) {
                              const long i = k2 + k1 + k;
                              const long rs = width - k - 1;
                              const double b = x[i] * 1.0;
                              x[i] = b;
                              for (long i3 = 0; i3 < rs; i3++) {
                                    const double p = b * L[(i + 1 + i3) + i * K];
                                    x[i + 1 + i3] = x[i + 1 + i3] - p;
                              }
                        }
                        const long length_target = actual_kc - k1 - width;
                        const long start_block = k2 + k1;
                        const long start_target = k2 + k1 + width;
                        for (long r = start_target; r < start_target + length_target; r++) {
                              x[r] = x[r] - sum_of_a_gebp_entry_as_stock_on_vars(L + r + start_block * K, K, x + start_block, 1, width, false);
                        }
                  }
                  for (long i2 = k2 + kc; i2 < K; i2 += mc) {
                        const long actual_mc = std::min(mc, K - i2);
                        for (long r = i2; r < i2 + actual_mc; r++) {
                              const bool odd_last = (actual_mc % 2 == 1) && (r == i2 + actual_mc - 1);
                              x[r] = x[r] - sum_of_a_gebp_entry_as_stock_on_vars(L + r + k2 * K, K, x + k2, 1, actual_kc, odd_last && in_a_group);
                        }
                  }
            }
      }

}

//// (cut VS1b: matrixU().solveInPlace(dst), U = L^T, Eigen 3.4's triangular_solve_matrix<OnTheLeft, UnitUpper, RowMajor
////  tri, ColMajor other>: kc blocks from K down; in a panel, i = k2 - k1 - k - 1 from the panel's last up, b = Scalar(0)
////  then b += U(i, s + i3) r(i3) for the k entries below i already solved, and otherij = (otherij - b) a with a =
////  Scalar(1); then the panel's gebp to the block's entries above it; after the block, R2 -= A21 B to the entries
////  [0, k2 - kc), mc at a time from 0, its depth from column k2 - kc. U(i, j) = L(j, i))
__attribute__((noinline)) inline void unit_upper_of_the_transpose_solved_as_stock_on_vars(const double* L,
                                                                                        const long K,
                                                                                        double* dst,
                                                                                        const long n,
                                                                                        const long first_column,
                                                                                        const long kc,
                                                                                        const long mc) {

      constexpr long W = small_panel_width_of_eigen_on_vars;
      const long columns_in_groups = (K / 4) * 4;
      for (long t = 0; t < n; t++) {
            double* x = dst + t * K;
            const bool in_a_group = (first_column + t) < columns_in_groups;
            for (long k2 = K; k2 > 0; k2 -= kc) {
                  const long actual_kc = std::min(k2, kc);
                  for (long k1 = 0; k1 < actual_kc; k1 += W) {
                        const long width = std::min(actual_kc - k1, W);
                        for (long k = 0; k < width; k++) {
                              const long i = k2 - k1 - k - 1;
                              const long s = i + 1;
                              double b = 0.0;
                              for (long i3 = 0; i3 < k; i3++) {
                                    const double p = L[(s + i3) + i * K] * x[s + i3];
                                    b = b + p;
                              }
                              x[i] = (x[i] - b) * 1.0;
                        }
                        const long length_target = actual_kc - k1 - width;
                        const long start_block = k2 - k1 - width;
                        const long start_target = k2 - actual_kc;
                        for (long r = start_target; r < start_target + length_target; r++) {
                              x[r] = x[r] - sum_of_a_gebp_entry_as_stock_on_vars(L + start_block + r * K, 1, x + start_block, 1, width, false);
                        }
                  }
                  const long end = k2 - kc;
                  for (long i2 = 0; i2 < end; i2 += mc) {
                        const long actual_mc = std::min(mc, end - i2);
                        for (long r = i2; r < i2 + actual_mc; r++) {
                              const bool odd_last = (actual_mc % 2 == 1) && (r == i2 + actual_mc - 1);
                              x[r] = x[r] - sum_of_a_gebp_entry_as_stock_on_vars(L + (k2 - kc) + r * K, 1, x + (k2 - kc), 1, actual_kc, odd_last && in_a_group);
                        }
                  }
            }
      }

}
#pragma GCC pop_options

//// (cut VS1b: the kc and mc of a solveInPlace's own blocking, gemm_blocking_space's computeProductBlockingSizes on
////  stan::math::var with KcFactor 4 and one thread (GeneralMatrixMatrix.h :348-362), its depth k, its m and its n as the
////  caller gives them; mc as the kernel takes it, min(m, blocking.mc()). None for k = 0, where stock solves nothing)
inline void blocking_of_a_solve_of_eigen_on_vars(const long k,
                                                 const long m,
                                                 const long n,
                                                 long& kc,
                                                 long& mc) {

      kc = 1;
      mc = 1;
      if (k <= 0 || m <= 0) return;
      Eigen::Index kc_of_eigen = k;
      Eigen::Index mc_of_eigen = m;
      Eigen::Index nc_of_eigen = n;
      const Eigen::Index one_thread = 1;
      Eigen::internal::computeProductBlockingSizes<stan::math::var, stan::math::var, 4>(kc_of_eigen, mc_of_eigen, nc_of_eigen, one_thread);
      kc = std::max(1L, static_cast<long>(kc_of_eigen));
      mc = std::max(1L, std::min(m, static_cast<long>(mc_of_eigen)));

}

//// (cut LK1: the reverse of those steps on numbers, from the last to the first (none for K = 1), given the factor's
////  adjoints: each step's division (stock's operator/ of two vars, the dividend before the division), A21 -= A20 temp,
////  akk -= A10 temp, temp = D A10^T, then the step's transposition applied again to the values and to the adjoints. On
////  return the adjoints are those of the matrix the steps began from, its lower triangle (Eigen's LDLT<Lower> reads it
////  alone), and the factor's values are spent)
inline void reverse_of_the_ldlt_steps_in_the_store(double* factor,
                                                   const double* before_the_division,
                                                   double* factor_adjoints,
                                                   double* temp_store,
                                                   double* temp_adjoints,
                                                   const int* transpositions,
                                                   const long K) {

      if (K <= 1) return;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> mat(factor, K, K);
      const Eigen::Map<const Eigen::Matrix<double, -1, -1>> before(before_the_division, K, K);
      Eigen::Map<Eigen::Matrix<double, -1, -1>> mat_adj(factor_adjoints, K, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> temp(temp_store, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> temp_adj(temp_adjoints, K);
      for (long k = K - 1; k >= 0; k--) {
            const long rs = K - k - 1;
            const double akk = mat.coeff(k, k);
            //// (A21 /= realAkk: stock's operator/ of two vars per element, the dividend before the division)
            for (long i = K - 1; i > k; i--) {
                  const double g = mat_adj.coeff(i, k);
                  mat_adj.coeffRef(k, k) -= g * before.coeff(i, k) / (akk * akk);
                  mat_adj.coeffRef(i, k) = g / akk;
            }
            if (k > 0) {
                  //// (temp = D A10^T as the forward made it: row k's head and D_j, j < k, are final)
                  temp.head(k) = mat.diagonal().head(k).asDiagonal() * mat.row(k).head(k).transpose();
                  temp_adj.head(k).setZero();
                  //// (A21 -= A20 temp: A20's adjoint -= A21's adjoint temp^T, temp's -= A20^T A21's adjoint)
                  if (rs > 0) {
                        mat_adj.block(k + 1, 0, rs, k).noalias() -= mat_adj.col(k).tail(rs) * temp.head(k).transpose();
                        temp_adj.head(k).noalias() -= mat.block(k + 1, 0, rs, k).transpose() * mat_adj.col(k).tail(rs);
                  }
                  //// (mat(k, k) -= A10 temp: A10's adjoint -= its adjoint temp^T, temp's -= its adjoint A10^T)
                  const double g_kk = mat_adj.coeff(k, k);
                  mat_adj.row(k).head(k) -= g_kk * temp.head(k).transpose();
                  temp_adj.head(k) -= g_kk * mat.row(k).head(k).transpose();
                  //// (temp_j = D_j a_kj: D_j's adjoint += temp_j's a_kj, a_kj's += temp_j's D_j)
                  for (long j = 0; j < k; j++) {
                        mat_adj.coeffRef(j, j) += temp_adj.coeff(j) * mat.coeff(k, j);
                        mat_adj.coeffRef(k, j) += temp_adj.coeff(j) * mat.coeff(j, j);
                  }
            }
            //// (step k's transposition applied again, to the values and to the adjoints)
            const long p = transpositions[k];
            if (p != k) {
                  transposition_of_a_step_of_the_ldlt(mat, k, p);
                  transposition_of_a_step_of_the_ldlt(mat_adj, k, p);
            }
      }

}

class node_of_inverse_spd_of_vars final : public stan::math::vari {

public:
      inverse_spd_of_vars_in_the_store s_;
      const matrix_operand_run_by_chunks m_;
      level3_blocking_in_the_store solve_blocking_;
      level3_blocking_in_the_store product_blocking_;

      node_of_inverse_spd_of_vars(const inverse_spd_of_vars_in_the_store& s,
                                  const matrix_operand_run_by_chunks& m,
                                  const level3_blocking_in_the_store& solve_blocking,
                                  const level3_blocking_in_the_store& product_blocking)
          : stan::math::vari(0.0),
            s_(s),
            m_(m),
            solve_blocking_(solve_blocking),
            product_blocking_(product_blocking) {}

      void chain() final {

            const inverse_spd_of_vars_in_the_store& s = s_;
            const long K = s.K;
            const long c = s.columns_of_a_chunk;
            Eigen::Map<Eigen::Matrix<double, -1, -1>> mat(s.factor, K, K);
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> before(s.before_the_division, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> mat_adj(s.factor_adjoints, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> L_adj(s.adjoints_of_L_from_the_solve, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> temp(s.temp, K);
            Eigen::Map<Eigen::Matrix<double, -1, 1>> temp_adj(s.temp_adjoints, K);
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> X(s.values, K, K);
            const Eigen::Map<Eigen::Matrix<double, -1, -1>> X_adj(s.adjoints, K, K);
            for (long c0 = 0; c0 < K; c0 += c) {
                  const long n = std::min(c, K - c0);
                  mat_adj.middleCols(c0, n).setZero();
                  L_adj.middleCols(c0, n).setZero();
            }
            const double tolerance = (std::numeric_limits<double>::min)();
            //// (1) Eigen's LDLT::solve(I), chunk by chunk of the identity's columns, the last chunk first
            const long chunks = (K + c - 1) / c;
            for (long ic = chunks - 1; ic >= 0; ic--) {
                  const long c0 = ic * c;
                  const long n = std::min(c, K - c0);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> Y1(s.first_solve, K, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> Y3(s.last_solve, K, n);
                  Eigen::Map<Eigen::Matrix<double, -1, -1>> G(s.chunk_adjoints, K, n);
                  //// (dst = P^T dst, the last step: Y3 = P X_c from X's values, and its adjoint G = P X_adj_c)
                  Y3 = X.middleCols(c0, n);
                  transpositions_of_the_ldlt_on_rows(Y3, s.transpositions, true);
                  G = X_adj.middleCols(c0, n);
                  transpositions_of_the_ldlt_on_rows(G, s.transpositions, true);
                  //// (matrixU().solveInPlace(dst), U = L^T: the adjoint of its right-hand side L^-1 G; L's adjoint
                  ////  -Y3 G^T, its strict lower part read)
                  blocked_triangle_solved_into<Eigen::Lower | Eigen::UnitDiag, Eigen::ColMajor>(s.factor, K, G.data(), n, solve_blocking_);
                  blocked_product_into<Eigen::ColMajor, Eigen::RowMajor>(s.adjoints_of_L_from_the_solve, K, K, K, n, s.last_solve, K, s.chunk_adjoints, K, -1.0, product_blocking_);
                  //// (the forward's first two steps again on the same numbers: Y1 = L^-1 P I_c)
                  Y1.setZero();
                  for (long j = 0; j < n; j++) Y1.coeffRef(c0 + j, j) = 1.0;
                  transpositions_of_the_ldlt_on_rows(Y1, s.transpositions, true);
                  //// (cut VS1b: the forward's own solve on stan::math::var arithmetic, so Y1 is the forward's numbers)
                  unit_lower_solved_as_stock_on_vars(s.factor, K, Y1.data(), n, c0, s.kc_of_eigen, s.mc_of_eigen);
                  //// (dst.row(i) /= vecD(i), stock's operator/ of two vars element by element, or setZero where
                  ////  |D_i| <= DBL_MIN, a constant with no adjoint)
                  for (long i = 0; i < K; i++) {
                        const double d = mat.coeff(i, i);
                        if (std::abs(d) > tolerance) {
                              for (long j = n - 1; j >= 0; j--) {
                                    mat_adj.coeffRef(i, i) -= G.coeff(i, j) * Y1.coeff(i, j) / (d * d);
                              }
                              G.row(i) /= d;
                        } else {
                              G.row(i).setZero();
                        }
                  }
                  //// (matrixL().solveInPlace(dst): the adjoint of P I_c is L^-T G, a constant's; L's adjoint -G Y1^T)
                  blocked_triangle_solved_into<Eigen::Upper | Eigen::UnitDiag, Eigen::RowMajor>(s.factor, K, G.data(), n, solve_blocking_);
                  blocked_product_into<Eigen::ColMajor, Eigen::RowMajor>(s.adjoints_of_L_from_the_solve, K, K, K, n, s.chunk_adjoints, K, s.first_solve, K, -1.0, product_blocking_);
            }
            for (long j = 0; j < K; j++) {
                  mat_adj.col(j).tail(K - j - 1) += L_adj.col(j).tail(K - j - 1);
            }
            //// (2) Eigen's ldlt_inplace<Lower>::unblocked, its steps from the last to the first (none for K = 1)
            reverse_of_the_ldlt_steps_in_the_store(s.factor, s.before_the_division, s.factor_adjoints, s.temp,
                                                   s.temp_adjoints, s.transpositions, K);
            //// (3) mmt = 0.5 (m + m^T): m(p, q) and m(q, p) each take half of mmt(p, q)'s adjoint; only mmt's lower part
            ////  has one (LDLT<Lower> reads it alone), so m(p, q) takes half of the adjoint at (max, min), the diagonal two halves
            const long elements = K * K;
            const long elements_of_a_chunk = c * K;
            for (long s0 = 0; s0 < elements; s0 += elements_of_a_chunk) {
                  const long e = std::min(elements, s0 + elements_of_a_chunk);
                  for (long k = s0; k < e; k++) {
                        const long p = k % K;
                        const long q = k / K;
                        const double a = (p >= q) ? mat_adj.coeff(p, q) : mat_adj.coeff(q, p);
                        m_.add_to_the_adjoint(k, 0.5 * a);
                        if (p == q) m_.add_to_the_adjoint(k, 0.5 * a);
                  }
            }

      }

};

template <typename Plain, typename TA>
inline Plain inverse_spd_of_vars_by_chunks(const TA& m) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(m.rows());
      inverse_spd_of_vars_in_the_store s;
      s.K = K;
      //// (cut MI1's chunk: a column of the chunk is K numbers wide, its value and adjoint, so its bytes are K of an element's)
      s.columns_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, K * (bytes_of_a_row_of<TA>() + 16));
      const long c = s.columns_of_a_chunk;
      s.factor = ac::numbers_of_the_evaluation(K * K);
      s.before_the_division = ac::numbers_of_the_evaluation(K * K);
      s.factor_adjoints = ac::numbers_of_the_evaluation(K * K);
      s.adjoints_of_L_from_the_solve = ac::numbers_of_the_evaluation(K * K);
      s.temp = ac::numbers_of_the_evaluation(K);
      s.temp_adjoints = ac::numbers_of_the_evaluation(K);
      void* place_of_the_view = nullptr;
      s.transpositions = ac::integers_in_storage_made_once(static_cast<std::size_t>(K), place_of_the_view);
      s.values = ac::numbers_of_the_evaluation(K * K);
      s.adjoints = zeros_in_the_store(K * K, c * K);
      s.first_solve = ac::numbers_of_the_evaluation(K * c);
      s.last_solve = ac::numbers_of_the_evaluation(K * c);
      s.chunk_adjoints = ac::numbers_of_the_evaluation(K * c);
      level3_blocking_in_the_store solve_blocking(K, K, c, c);
      level3_blocking_in_the_store product_blocking(c, K, K, 0);
      //// (m's values into the block, a chunk of columns at a time; its nodes kept in the operand's store for the reverse)
      matrix_operand_run_by_chunks m_o = matrix_operand_of(m);
      values_into_a_block(m_o, m, s.factor, K * K, c * K);
      //// (stock: check_symmetric("inverse_spd", "m", m_ref), on the filled values so a held matrix works)
      stan::math::check_symmetric("inverse_spd", "m", Eigen::Map<const Eigen::Matrix<double, -1, -1>>(s.factor, K, K));
      //// (stock: mmt = 0.5 * (m_ref + m_ref.transpose()), every element)
      for (long q = 0; q < K; q++) {
            for (long p = 0; p < q; p++) {
                  const double v = 0.5 * (s.factor[p + q * K] + s.factor[q + p * K]);
                  s.factor[p + q * K] = v;
                  s.factor[q + p * K] = v;
            }
            const double d = s.factor[q + q * K];
            s.factor[q + q * K] = 0.5 * (d + d);
      }
      //// (stock: LDLT<plain_type_t<EigMat>> ldlt(mmt), Eigen's ldlt_inplace<Lower>::unblocked line for line; the one
      ////  line of ours keeps A21 before its division)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> mat(s.factor, K, K);
      Eigen::Map<Eigen::Matrix<double, -1, 1>> temp(s.temp, K);
      Eigen::internal::SignMatrix sign = Eigen::internal::ZeroSign;
      //// (cut VS1a: stock runs this LDLT on stan::math::var, so its arithmetic)
      const bool ret = ldlt_steps_in_the_store_as_stock_on_vars(s.factor, s.before_the_division, s.temp, s.transpositions,
                                                                K, sign);
      //// (stock's three checks, in its order, with its messages)
      if (!ret) {
            stan::math::throw_domain_error("invese_spd", "LDLT factor failed", "", "");
      }
      if (!(sign == Eigen::internal::PositiveSemiDef || sign == Eigen::internal::ZeroSign)) {
            stan::math::throw_domain_error("invese_spd", "matrix not positive definite", "", "");
      }
      for (long k = 0; k < K; k++) {
            if (!(mat.coeff(k, k) > 0.0)) {
                  temp = mat.diagonal();
                  stan::math::check_positive("inverse_spd", "matrix not positive definite", temp);
            }
      }
      //// (stock: ldlt.solve(Identity(K, K)), Eigen's _solve_impl_transposed step for step, chunk by chunk of columns)
      const double tolerance = (std::numeric_limits<double>::min)();
      //// (cut VS1b: stock's dst holds all K columns of I, so each solveInPlace's blocking is (K, K, K); the two solves
      ////  in stan::math::var's arithmetic, each column of the chunk with its index in stock's dst)
      blocking_of_a_solve_of_eigen_on_vars(K, K, K, s.kc_of_eigen, s.mc_of_eigen);
      for (long c0 = 0; c0 < K; c0 += c) {
            const long n = std::min(c, K - c0);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> dst(s.values + c0 * K, K, n);
            dst.setZero();
            for (long j = 0; j < n; j++) dst.coeffRef(c0 + j, j) = 1.0;
            transpositions_of_the_ldlt_on_rows(dst, s.transpositions, true);
            unit_lower_solved_as_stock_on_vars(s.factor, K, dst.data(), n, c0, s.kc_of_eigen, s.mc_of_eigen);
            for (long i = 0; i < K; i++) {
                  const double d = mat.coeff(i, i);
                  if (std::abs(d) > tolerance) {
                        dst.row(i) /= d;
                  } else {
                        dst.row(i).setZero();
                  }
            }
            unit_upper_of_the_transpose_solved_as_stock_on_vars(s.factor, K, dst.data(), n, c0, s.kc_of_eigen, s.mc_of_eigen);
            transpositions_of_the_ldlt_on_rows(dst, s.transpositions, false);
      }
      (void)(new node_of_inverse_spd_of_vars(s, m_o, solve_blocking, product_blocking));
      return result_over_two_stores<Plain>(s.values, s.adjoints, K, K);

}

template <typename Plain, typename TA>
inline result_of_rows_solved_t<Plain> inverse_spd_by_chunks(const TA& m) {

      if constexpr (!std::is_same<typename Plain::Scalar, double>::value) {
            //// (cut IS3: a matrix of vars takes Stan's own LDLT steps and their reverse, above)
            return inverse_spd_of_vars_by_chunks<Plain>(m);
      } else {
      rows_solved_through_a_matrix_held_once h;
      h.kind = static_cast<int>(matrix_held_for_rows::symmetric_factor);
      h.half_to_each_side = true;
      h.K = static_cast<long>(m.rows());
      h.R = h.K;
      const long K = h.K;
      //// (cut MI1: a row of the chunk is K numbers wide, its value and adjoint, so its bytes are K of an element's)
      h.rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(K, K * (bytes_of_a_row_of<TA>() + 16));
      h.f.kind = static_cast<int>(factor_of_a_left_solve::ldlt);
      h.f.K = K;
      h.f.rows_of_a_chunk = h.rows_of_a_chunk;
      const long r = h.rows_of_a_chunk;
      h.f.factor = ::nico::auto_chunking::numbers_of_the_evaluation(K * K);
      matrix_operand_run_by_chunks a_o = matrix_operand_of(m);
      //// (stock: check_symmetric("inverse_spd", "m", m_ref), on the values in place; a NaN fails it as in stock)
      values_of_A_into_the_block(a_o, m, h.f.factor, K, r, "inverse_spd", "m", true);
      //// (stock: mmt = 0.5 * (m_ref + m_ref.transpose()), in the block, column by column)
      for (long q = 0; q < K; q++) {
            for (long p = 0; p < q; p++) {
                  const double v = 0.5 * (h.f.factor[p + q * K] + h.f.factor[q + p * K]);
                  h.f.factor[p + q * K] = v;
                  h.f.factor[q + p * K] = v;
            }
      }
      //// (stock: LDLT<plain_type_t<EigMat>> ldlt(mmt), its info(), isPositive() and vectorD() checks, in stock's order)
      Eigen::Map<Eigen::Matrix<double, -1, -1>> F(h.f.factor, K, K);
      bool factor_is_positive = false;
      const bool succeeded = ldlt_in_place_of_a_block(F, h.f.transpositions, factor_is_positive);
      if (!succeeded) {
            stan::math::throw_domain_error("invese_spd", "LDLT factor failed", "", "");
      }
      if (!factor_is_positive) {
            stan::math::throw_domain_error("invese_spd", "matrix not positive definite", "", "");
      }
      for (long k = 0; k < K; k++) {
            if (!(F(k, k) > 0.0)) {
                  stan::math::check_positive("inverse_spd", "matrix not positive definite", F(k, k));
            }
      }
      const matrix_operand_run_by_chunks b_o;
      if constexpr (std::is_same<typename Plain::Scalar, double>::value) {
            return rows_of_numbers_solved<Plain>(h, b_o, true);
      } else {
            return rows_of_vars_solved<Plain>(h, a_o, b_o, true);
      }
      }

}

}  // namespace chunked_functions
}  // namespace nico
