#pragma once
//// log_determinant of a square matrix chunk by chunk (his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/rev/fun/log_determinant.hpp (and prim/fun/log_determinant.hpp for numbers). The
//// forward: m's values into the store of the evaluation chunk by chunk (column-major, element k); Stan's
//// arena_m.val().colPivHouseholderQr() as Eigen's own body of it (Eigen/src/QR/ColPivHouseholderQR.h, computeInPlace,
//// line for line) on the K x K store, its Householder coefficients, column norms, transpositions, permutation and
//// workspace each K numbers of the same store (so no factor, no pivot list and no workspace is a new container);
//// the value m_hh.logAbsDeterminant() (Eigen's m_qr.diagonal().cwiseAbs().array().log().sum()); Stan's
//// m_hh.inverse().transpose() as Eigen's own ColPivHouseholderQR::_solve_impl of the identity (Q^T applied by its
//// Householder reflectors, the upper triangular solve in place, the rows put back by the column permutation) into a
//// second K x K piece of the store, written transposed. The reverse, as Stan's callback:
//// arena_m.adj() += log_det.adj() * arena_m_inv_transpose, chunk by chunk over the elements. One node.
//// Nothing about a model. (Copied from functions/determinant.hpp, agent 031, its LU swapped for Stan's QR.)
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_declared.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <Eigen/QR>
#include <Eigen/Householder>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace nico {
namespace chunked_functions {

class node_of_log_determinant_run_by_chunks final : public stan::math::vari {

public:
      matrix_operand_run_by_chunks m_;
      const double* inverse_transpose_;
      const long elements_;
      const long elements_of_a_chunk_;

      node_of_log_determinant_run_by_chunks(const double value,
                                            const matrix_operand_run_by_chunks& m,
                                            const double* inverse_transpose,
                                            const long elements,
                                            const long elements_of_a_chunk)
          : stan::math::vari(value),
            m_(m),
            inverse_transpose_(inverse_transpose),
            elements_(elements),
            elements_of_a_chunk_(elements_of_a_chunk) {}

      void chain() final {

            //// (Stan's arena_m.adj() += log_det.adj() * arena_m_inv_transpose)
            const double f = adj_;
            for (long s = 0; s < elements_; s += elements_of_a_chunk_) {
                  const long e = std::min(elements_, s + elements_of_a_chunk_);
                  for (long k = s; k < e; k++) m_.add_to_the_adjoint(k, f * inverse_transpose_[k]);
            }

      }

};

//// (Eigen's ColPivHouseholderQR::computeInPlace on qr (K x K, in the store), line for line; the K-number pieces of
////  the store hold m_hCoeffs, m_temp, m_colNormsUpdated, m_colNormsDirect and m_colsTranspositions; it returns
////  m_nonzero_pivots)
inline long col_piv_householder_qr_in_the_store(Eigen::Map<Eigen::Matrix<double, -1, -1>>& qr,
                                                double* h_coeffs,
                                                double* temp,
                                                double* col_norms_updated,
                                                double* col_norms_direct,
                                                long* cols_transpositions) {

      const long rows = static_cast<long>(qr.rows());
      const long cols = static_cast<long>(qr.cols());
      const long size = std::min(rows, cols);
      for (long k = 0; k < cols; ++k) {
            col_norms_direct[k] = qr.col(k).norm();
            col_norms_updated[k] = col_norms_direct[k];
      }
      Eigen::Map<Eigen::Matrix<double, -1, 1>> norms_updated(col_norms_updated, cols);
      const double eps = std::numeric_limits<double>::epsilon();
      const double max_norm_times_eps = norms_updated.maxCoeff() * eps;
      const double threshold_helper = (max_norm_times_eps * max_norm_times_eps) / static_cast<double>(rows);
      const double norm_downdate_threshold = std::sqrt(eps);
      long nonzero_pivots = size;
      for (long k = 0; k < size; ++k) {
            Eigen::Index biggest_col_index_in_the_tail;
            const double biggest = norms_updated.tail(cols - k).maxCoeff(&biggest_col_index_in_the_tail);
            const double biggest_col_sq_norm = biggest * biggest;
            const long biggest_col_index = static_cast<long>(biggest_col_index_in_the_tail) + k;
            if (nonzero_pivots == size && biggest_col_sq_norm < threshold_helper * static_cast<double>(rows - k))
                  nonzero_pivots = k;
            cols_transpositions[k] = biggest_col_index;
            if (k != biggest_col_index) {
                  qr.col(k).swap(qr.col(biggest_col_index));
                  std::swap(col_norms_updated[k], col_norms_updated[biggest_col_index]);
                  std::swap(col_norms_direct[k], col_norms_direct[biggest_col_index]);
            }
            double beta;
            qr.col(k).tail(rows - k).makeHouseholderInPlace(h_coeffs[k], beta);
            qr.coeffRef(k, k) = beta;
            qr.bottomRightCorner(rows - k, cols - k - 1)
                .applyHouseholderOnTheLeft(qr.col(k).tail(rows - k - 1), h_coeffs[k], temp + k + 1);
            for (long j = k + 1; j < cols; ++j) {
                  if (col_norms_updated[j] != 0.0) {
                        double t = std::abs(qr.coeff(k, j)) / col_norms_updated[j];
                        t = (1.0 + t) * (1.0 - t);
                        t = t < 0.0 ? 0.0 : t;
                        const double ratio = col_norms_updated[j] / col_norms_direct[j];
                        const double t2 = t * ratio * ratio;
                        if (t2 <= norm_downdate_threshold) {
                              col_norms_direct[j] = qr.col(j).tail(rows - k - 1).norm();
                              col_norms_updated[j] = col_norms_direct[j];
                        } else {
                              col_norms_updated[j] *= std::sqrt(t);
                        }
                  }
            }
      }
      return nonzero_pivots;

}

//// (m a square matrix of more than min(50, chunk_size) elements: of vars, the node; of numbers, the number)
template <typename T>
std::conditional_t<stan::is_var<stan::scalar_type_t<std::decay_t<T>>>::value, stan::math::var, double>
log_determinant_by_chunks(const T& m) {

      namespace ac = ::nico::auto_chunking;
      constexpr bool of_vars = stan::is_var<stan::scalar_type_t<std::decay_t<T>>>::value;
      stan::math::check_square("log_determinant", "m", m);
      const long K = static_cast<long>(m.rows());
      const long elements = K * K;
      const long elements_of_a_chunk = rows_of_a_chunk_by_the_calculator(elements, 32);
      matrix_operand_run_by_chunks m_o = matrix_operand_of(m);
      double* const qr_store = ac::numbers_of_the_evaluation(elements);
      for (long s = 0; s < elements; s += elements_of_a_chunk) {
            const long n = std::min(elements, s + elements_of_a_chunk) - s;
            fill_the_elements_of(m_o, m, s, n);
            for (long k = s; k < s + n; k++) qr_store[k] = m_o.value(k);
      }
      //// (each K numbers of the store; a long takes no more room than a double)
      double* const h_coeffs = ac::numbers_of_the_evaluation(K);
      double* const temp = ac::numbers_of_the_evaluation(K);
      double* const col_norms_updated = ac::numbers_of_the_evaluation(K);
      double* const col_norms_direct = ac::numbers_of_the_evaluation(K);
      static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
      long* const cols_transpositions = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(K));
      Eigen::Map<Eigen::Matrix<double, -1, -1>> qr(qr_store, K, K);
      const long nonzero_pivots = col_piv_householder_qr_in_the_store(qr, h_coeffs, temp, col_norms_updated,
                                                                      col_norms_direct, cols_transpositions);
      //// (Eigen's ColPivHouseholderQR::logAbsDeterminant: m_qr.diagonal().cwiseAbs().array().log().sum())
      const double log_det = qr.diagonal().cwiseAbs().array().log().sum();
      if constexpr (!of_vars) {
            (void)nonzero_pivots;
            return log_det;
      } else {
            //// (Eigen's m_colsPermutation: the identity with the transpositions applied on the right, K numbers)
            long* const permutation = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(K));
            for (long k = 0; k < K; ++k) permutation[k] = k;
            for (long k = 0; k < K; ++k) std::swap(permutation[k], permutation[cols_transpositions[k]]);
            //// (Eigen's ColPivHouseholderQR::_solve_impl of the identity: c = I; c = Q^T c by the reflectors in
            ////  order; the top-left nonzero_pivots block of R solved in place; dst.row(perm[i]) = c.row(i), the rows
            ////  past nonzero_pivots zero; written transposed, so inverse_transpose(j, perm[i]) = c(i, j))
            double* const c_store = ac::numbers_of_the_evaluation(elements);
            //// (cut LD1: inverse_transpose over qr_store, the factor's store: qr is last read by the reflectors and the
            ////  solve into c above, and log_det before them; the permuted transpose below reads only c and permutation)
            double* const inverse_transpose = qr_store;
            Eigen::Map<Eigen::Matrix<double, -1, -1>> c(c_store, K, K);
            Eigen::Map<Eigen::Matrix<double, -1, -1>> inv_t(inverse_transpose, K, K);
            //// (cut LDQ1 b: the blocked branch's T and two tmp pieces sized from K alone, the largest block Eigen can
            ////  take for any rank (len <= K), and carved every evaluation, so their sizes never follow the rank)
            const long max_bs = K >= 48 ? (K < 96 ? (K + 1) / 2 : 48) : 0;
            double* const t_store = max_bs > 0 ? ac::numbers_of_the_evaluation(max_bs * max_bs) : nullptr;
            double* const tmp_store = max_bs > 0 ? ac::numbers_of_the_evaluation(max_bs * K) : nullptr;
            double* const t_tmp_store = max_bs > 0 ? ac::numbers_of_the_evaluation(max_bs * K) : nullptr;
            if (nonzero_pivots == 0) {
                  inv_t.setZero();
            } else {
                  c.setIdentity();
                  //// (cut LDQ1: Eigen's own HouseholderSequence::applyThisOnTheLeft (HouseholderSequence.h :374-397) as
                  ////  stock's m_hh.inverse() runs it, Q^T reversed: its blocked branch for nonzero_pivots >= 48 (its
                  ////  BlockSize) and more than one column, blocks of (len + 1) / 2 below 96 else 48, k = i, each block
                  ////  apply_block_householder_on_the_left (BlockHouseholder.h) on rows k..K-1, all columns: T, tmp = V' A,
                  ////  T' tmp, A -= V (T' tmp); T and the two tmp pieces in the store of the evaluation, taken once before
                  ////  the blocks; below that, its unblocked branch, the reflectors one by one, as before)
                  if (nonzero_pivots >= 48 && K > 1) {
                        const long block_size = nonzero_pivots < 96 ? (nonzero_pivots + 1) / 2 : 48;
                        for (long i = 0; i < nonzero_pivots; i += block_size) {
                              const long k = i;
                              const long bs = std::min(nonzero_pivots, i + block_size) - k;
                              const auto vectors = qr.block(k, k, K - k, bs);
                              auto sub_dst = c.block(k, 0, K - k, K);
                              Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> t(t_store, bs, bs);
                              Eigen::internal::make_block_householder_triangular_factor(t, vectors,
                                                                                        Eigen::Map<const Eigen::Matrix<double, -1, 1>>(h_coeffs + k, bs).conjugate());
                              const Eigen::TriangularView<const decltype(vectors), Eigen::UnitLower> v(vectors);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> tmp(tmp_store, bs, K);
                              Eigen::Map<Eigen::Matrix<double, -1, -1>> t_tmp(t_tmp_store, bs, K);
                              tmp.noalias() = v.adjoint() * sub_dst;
                              t_tmp.noalias() = t.template triangularView<Eigen::Upper>().adjoint() * tmp;
                              sub_dst.noalias() -= v * t_tmp;
                        }
                  } else {
                        for (long k = 0; k < nonzero_pivots; k++) {
                              c.bottomRows(K - k).applyHouseholderOnTheLeft(qr.col(k).tail(K - k - 1), h_coeffs[k], temp);
                        }
                  }
                  qr.topLeftCorner(nonzero_pivots, nonzero_pivots)
                      .template triangularView<Eigen::Upper>()
                      .solveInPlace(c.topRows(nonzero_pivots));
                  for (long i = 0; i < K; ++i) {
                        const long r = permutation[i];
                        if (i < nonzero_pivots) {
                              for (long j = 0; j < K; ++j) inv_t.coeffRef(j, r) = c.coeff(i, j);
                        } else {
                              for (long j = 0; j < K; ++j) inv_t.coeffRef(j, r) = 0.0;
                        }
                  }
            }
            return stan::math::var(new node_of_log_determinant_run_by_chunks(log_det, m_o, inverse_transpose, elements,
                                                                             elements_of_a_chunk));
      }

}

}  // namespace chunked_functions
}  // namespace nico
