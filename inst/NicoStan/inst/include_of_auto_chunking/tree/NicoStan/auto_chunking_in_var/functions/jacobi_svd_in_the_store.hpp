#pragma once
//// singular_values and svd of a matrix of vars (a var_value or a plain matrix of vars) of more than min(50, chunk_size)
//// elements, Stan's own bodies of stan/math/rev/fun/singular_values.hpp and stan/math/rev/fun/svd.hpp over the store of
//// the evaluation made once (numbers_of_the_evaluation; his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562).
//// The forward is Stan's `Eigen::JacobiSVD<Eigen::Matrix<double, -1, -1>> svd(m.val(), ComputeThinU | ComputeThinV)`,
//// Eigen's own steps of JacobiSVD::compute (JacobiSVD.h 667-777) with its default ColPivHouseholderQR preconditioner
//// (qr_preconditioner_impl, JacobiSVD.h 156-245; ColPivHouseholderQR::computeInPlace, ColPivHouseholderQR.h 482-590)
//// run over views (Eigen::Map) of the store: the scaled matrix, its QR, U, V, the work matrix, the singular values,
//// the column norms and the pivots all sit in the store; the Householder Q is applied by
//// functions/householder_qr_in_the_store.hpp (Eigen's blocks, a chunk of columns at a time). The reverse is Stan's own
//// reverse_pass_callback of each function, made by chunks of the columns of m (the calculator's chunk), each chunk Stan's
//// own expression for its columns. Eigen's own products keep their own cache-sized blocking buffers.
#include <NicoStan/auto_chunking_in_var/functions/householder_qr_in_the_store.hpp>
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <NicoStan/auto_chunking_in_var/functions/jacobi_svd_routes_declared.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace nico {
namespace chunked_functions {

//// (ColPivHouseholderQR::computeInPlace, ColPivHouseholderQR.h 482-590, over the store: qr (rows x cols) is the matrix
////  on entry, its QR on return; hCoeffs, the transpositions, the permutation's indices and the column norms in the
////  store; the number of nonzero pivots returned, as m_nonzero_pivots)
inline Eigen::Index col_piv_householder_qr_in_the_store(double* qr_numbers,
                                                        const Eigen::Index rows,
                                                        const Eigen::Index cols,
                                                        double* hCoeffs_numbers,
                                                        int* permutation,
                                                        const householder_workspace_in_the_store<double>& w) {

      using std::abs;
      namespace ac = ::nico::auto_chunking;
      const double epsilon = Eigen::NumTraits<double>::epsilon();
      map_of_a_matrix_of_numbers m_qr(qr_numbers, rows, cols);
      const Eigen::Index size = std::min(rows, cols);
      map_of_a_column_of_numbers m_hCoeffs(hCoeffs_numbers, size);
      int* const transpositions = reinterpret_cast<int*>(ac::numbers_of_the_evaluation(cols / 2 + 1));
      map_of_a_column_of_numbers m_colNormsUpdated(ac::numbers_of_the_evaluation(cols), cols);
      map_of_a_column_of_numbers m_colNormsDirect(ac::numbers_of_the_evaluation(cols), cols);
      for (Eigen::Index k = 0; k < cols; ++k) {
            m_colNormsDirect.coeffRef(k) = m_qr.col(k).norm();
            m_colNormsUpdated.coeffRef(k) = m_colNormsDirect.coeffRef(k);
      }
      const double threshold_helper
          = Eigen::numext::abs2<double>(m_colNormsUpdated.maxCoeff() * epsilon) / double(rows);
      const double norm_downdate_threshold = Eigen::numext::sqrt(epsilon);
      Eigen::Index m_nonzero_pivots = size;
      for (Eigen::Index k = 0; k < size; ++k) {
            Eigen::Index biggest_col_index;
            const double biggest_col_sq_norm
                = Eigen::numext::abs2(m_colNormsUpdated.tail(cols - k).maxCoeff(&biggest_col_index));
            biggest_col_index += k;
            if (m_nonzero_pivots == size && biggest_col_sq_norm < threshold_helper * double(rows - k))
                  m_nonzero_pivots = k;
            transpositions[k] = static_cast<int>(biggest_col_index);
            if (k != biggest_col_index) {
                  m_qr.col(k).swap(m_qr.col(biggest_col_index));
                  std::swap(m_colNormsUpdated.coeffRef(k), m_colNormsUpdated.coeffRef(biggest_col_index));
                  std::swap(m_colNormsDirect.coeffRef(k), m_colNormsDirect.coeffRef(biggest_col_index));
            }
            double beta;
            m_qr.col(k).tail(rows - k).makeHouseholderInPlace(m_hCoeffs.coeffRef(k), beta);
            m_qr.coeffRef(k, k) = beta;
            m_qr.bottomRightCorner(rows - k, cols - k - 1)
                .applyHouseholderOnTheLeft(m_qr.col(k).tail(rows - k - 1), m_hCoeffs.coeffRef(k), w.row + k + 1);
            for (Eigen::Index j = k + 1; j < cols; ++j) {
                  if (m_colNormsUpdated.coeffRef(j) != 0.0) {
                        double temp = abs(m_qr.coeffRef(k, j)) / m_colNormsUpdated.coeffRef(j);
                        temp = (1.0 + temp) * (1.0 - temp);
                        temp = temp < 0.0 ? 0.0 : temp;
                        const double temp2
                            = temp * Eigen::numext::abs2<double>(m_colNormsUpdated.coeffRef(j) / m_colNormsDirect.coeffRef(j));
                        if (temp2 <= norm_downdate_threshold) {
                              m_colNormsDirect.coeffRef(j) = m_qr.col(j).tail(rows - k - 1).norm();
                              m_colNormsUpdated.coeffRef(j) = m_colNormsDirect.coeffRef(j);
                        } else {
                              m_colNormsUpdated.coeffRef(j) *= Eigen::numext::sqrt(temp);
                        }
                  }
            }
      }
      //// (m_colsPermutation.setIdentity(cols), then applyTranspositionOnTheRight(k, transpositions[k]) for k < size:
      ////  PermutationBase swaps indices k and transpositions[k])
      for (Eigen::Index k = 0; k < cols; ++k) permutation[k] = static_cast<int>(k);
      for (Eigen::Index k = 0; k < size; ++k) std::swap(permutation[k], permutation[transpositions[k]]);
      return m_nonzero_pivots;

}
//// (a permutation's dense matrix, as PermutationBase::evalTo writes it: zero, then (indices(i), i) = 1)
inline void dense_of_a_permutation(map_of_a_matrix_of_numbers& dst,
                                   const int* permutation) {

      dst.setZero();
      for (Eigen::Index i = 0; i < dst.rows(); ++i) dst.coeffRef(permutation[i], i) = 1.0;

}

//// (the thin SVD's stores: U (R x M), the singular values d (M), V (C x M), M = min(R, C))
struct stores_of_a_jacobi_svd {

      double* U = nullptr;
      double* d = nullptr;
      double* V = nullptr;
      long R = 0;
      long C = 0;
      long M = 0;

};
//// JacobiSVD(A, ComputeThinU | ComputeThinV)::compute (JacobiSVD.h 667-777), Eigen's own four steps, over the store;
//// A (R x C, column-major) is read, not written
inline stores_of_a_jacobi_svd jacobi_svd_in_the_store(const double* A,
                                                      const long R,
                                                      const long C,
                                                      const long columns_of_a_chunk) {

      using std::abs;
      namespace ac = ::nico::auto_chunking;
      using map_of_numbers_read = Eigen::Map<const Eigen::Matrix<double, -1, -1>>;
      stores_of_a_jacobi_svd s;
      s.R = R;
      s.C = C;
      s.M = std::min(R, C);
      const Eigen::Index m_diagSize = s.M;
      s.U = ac::numbers_of_the_evaluation(R * s.M);
      s.d = ac::numbers_of_the_evaluation(s.M);
      s.V = ac::numbers_of_the_evaluation(C * s.M);
      map_of_a_matrix_of_numbers m_matrixU(s.U, R, s.M);
      map_of_a_column_of_numbers m_singularValues(s.d, s.M);
      map_of_a_matrix_of_numbers m_matrixV(s.V, C, s.M);
      map_of_a_matrix_of_numbers m_workMatrix(ac::numbers_of_the_evaluation(s.M * s.M), s.M, s.M);
      const double precision = 2.0 * Eigen::NumTraits<double>::epsilon();
      const double considerAsZero = (std::numeric_limits<double>::min)();
      //// (scale = matrix.cwiseAbs().maxCoeff<PropagateNaN>())
      double scale = 0.0;
      for (long k = 0; k < R * C; k++) {
            const double a = abs(A[k]);
            if (std::isnan(a)) {
                  scale = a;
                  break;
            }
            scale = std::max(scale, a);
      }
      if (!(Eigen::numext::isfinite)(scale)) {
            //// (Eigen returns with m_info = InvalidInput and no decomposition; Stan's body reads what JacobiSVD holds)
            const double not_a_number = std::numeric_limits<double>::quiet_NaN();
            m_matrixU.setConstant(not_a_number);
            m_singularValues.setConstant(not_a_number);
            m_matrixV.setConstant(not_a_number);
            return s;
      }
      if (scale == 0.0) scale = 1.0;
      /*** step 1. The R-SVD step: a QR decomposition reduces to the case of a square matrix */
      if (R != C) {
            const long widest = std::max(R, C);
            householder_workspace_in_the_store<double> w = householder_workspace_of<double>(widest, columns_of_a_chunk);
            int* const permutation = reinterpret_cast<int*>(ac::numbers_of_the_evaluation(widest / 2 + 1));
            const map_of_numbers_read matrix(A, R, C);
            if (C > R) {
                  //// (qr_preconditioner_impl<..., PreconditionIfMoreColsThanRows>::run: m_adjoint = (A / scale)^T, its QR)
                  double* const qr_numbers = ac::numbers_of_the_evaluation(C * R);
                  map_of_a_matrix_of_numbers m_adjoint(qr_numbers, C, R);
                  for (long c0 = 0; c0 < C; c0 += w.columns_of_a_chunk) {
                        const long n = std::min(w.columns_of_a_chunk, C - c0);
                        m_adjoint.middleRows(c0, n) = (matrix.middleCols(c0, n) / scale).adjoint();
                  }
                  double* const hCoeffs_numbers = ac::numbers_of_the_evaluation(R);
                  const Eigen::Index nonzero_pivots
                      = col_piv_householder_qr_in_the_store(qr_numbers, C, R, hCoeffs_numbers, permutation, w);
                  m_workMatrix = m_adjoint.block(0, 0, R, R).template triangularView<Eigen::Upper>().adjoint();
                  m_matrixV.setIdentity();
                  const Eigen::Map<Eigen::Matrix<double, -1, -1>> vectors(qr_numbers, C, R);
                  const Eigen::Map<Eigen::Matrix<double, -1, 1>> coeffs(hCoeffs_numbers, R);
                  householder_sequence_on_the_left(vectors, coeffs, nonzero_pivots, m_matrixV, false, w);
                  dense_of_a_permutation(m_matrixU, permutation);
            } else {
                  //// (qr_preconditioner_impl<..., PreconditionIfMoreRowsThanCols>::run: the QR of A / scale)
                  double* const qr_numbers = ac::numbers_of_the_evaluation(R * C);
                  map_of_a_matrix_of_numbers m_scaledMatrix(qr_numbers, R, C);
                  for (long c0 = 0; c0 < C; c0 += w.columns_of_a_chunk) {
                        const long n = std::min(w.columns_of_a_chunk, C - c0);
                        m_scaledMatrix.middleCols(c0, n) = matrix.middleCols(c0, n) / scale;
                  }
                  double* const hCoeffs_numbers = ac::numbers_of_the_evaluation(C);
                  const Eigen::Index nonzero_pivots
                      = col_piv_householder_qr_in_the_store(qr_numbers, R, C, hCoeffs_numbers, permutation, w);
                  m_workMatrix = m_scaledMatrix.block(0, 0, C, C).template triangularView<Eigen::Upper>();
                  m_matrixU.setIdentity();
                  const Eigen::Map<Eigen::Matrix<double, -1, -1>> vectors(qr_numbers, R, C);
                  const Eigen::Map<Eigen::Matrix<double, -1, 1>> coeffs(hCoeffs_numbers, C);
                  householder_sequence_on_the_left(vectors, coeffs, nonzero_pivots, m_matrixU, false, w);
                  dense_of_a_permutation(m_matrixV, permutation);
            }
      } else {
            const map_of_numbers_read matrix(A, R, C);
            m_workMatrix = matrix.block(0, 0, m_diagSize, m_diagSize) / scale;
            m_matrixU.setIdentity();
            m_matrixV.setIdentity();
      }
      /*** step 2. The main Jacobi SVD iteration. ***/
      double maxDiagEntry = m_workMatrix.cwiseAbs().diagonal().maxCoeff();
      bool finished = false;
      while (!finished) {
            finished = true;
            for (Eigen::Index p = 1; p < m_diagSize; ++p) {
                  for (Eigen::Index q = 0; q < p; ++q) {
                        const double threshold = Eigen::numext::maxi<double>(considerAsZero, precision * maxDiagEntry);
                        if (abs(m_workMatrix.coeff(p, q)) > threshold || abs(m_workMatrix.coeff(q, p)) > threshold) {
                              finished = false;
                              //// (svd_precondition_2x2_block_to_be_real of a real matrix returns true, JacobiSVD.h:358)
                              Eigen::JacobiRotation<double> j_left, j_right;
                              Eigen::internal::real_2x2_jacobi_svd(m_workMatrix, p, q, &j_left, &j_right);
                              m_workMatrix.applyOnTheLeft(p, q, j_left);
                              m_matrixU.applyOnTheRight(p, q, j_left.transpose());
                              m_workMatrix.applyOnTheRight(p, q, j_right);
                              m_matrixV.applyOnTheRight(p, q, j_right);
                              maxDiagEntry = Eigen::numext::maxi<double>(
                                  maxDiagEntry,
                                  Eigen::numext::maxi<double>(abs(m_workMatrix.coeff(p, p)), abs(m_workMatrix.coeff(q, q))));
                        }
                  }
            }
      }
      /*** step 3. The work matrix is now diagonal: its diagonal made positive gives the singular values ***/
      for (Eigen::Index i = 0; i < m_diagSize; ++i) {
            const double a = m_workMatrix.coeff(i, i);
            m_singularValues.coeffRef(i) = abs(a);
            if (a < 0.0) m_matrixU.col(i) = -m_matrixU.col(i);
      }
      m_singularValues *= scale;
      /*** step 4. The singular values sorted in descending order ***/
      for (Eigen::Index i = 0; i < m_diagSize; i++) {
            Eigen::Index pos;
            const double maxRemainingSingularValue = m_singularValues.tail(m_diagSize - i).maxCoeff(&pos);
            if (maxRemainingSingularValue == 0.0) break;
            if (pos) {
                  pos += i;
                  std::swap(m_singularValues.coeffRef(i), m_singularValues.coeffRef(pos));
                  m_matrixU.col(pos).swap(m_matrixU.col(i));
                  m_matrixV.col(pos).swap(m_matrixV.col(i));
            }
      }
      return s;

}
//// (m's values into the store, a chunk of elements at a time: matrix_operand_of, fill_the_elements_of, its value(k))
template <typename EigMat>
inline double* values_of_a_matrix_operand_in_the_store(const EigMat& m,
                                                       matrix_operand_run_by_chunks& o,
                                                       const long elements_of_a_chunk) {

      const long n = o.rows * o.cols;
      double* const A = ::nico::auto_chunking::numbers_of_the_evaluation(n);
      for (long s = 0; s < n; s += elements_of_a_chunk) {
            const long e = std::min(n, s + elements_of_a_chunk);
            fill_the_elements_of(o, m, s, e - s);
            for (long k = s; k < e; k++) A[k] = o.value(k);
      }
      return A;

}

//// The one node of singular_values: Stan's own reverse, m.adj += U diag(d.adj) V^T, made a chunk of the columns J of
//// m at a time: m.adj(:, J) += U (diag(d.adj) V(J, :)^T)
class node_of_the_singular_values_run_by_columns final : public stan::math::vari {

public:
      const matrix_operand_run_by_chunks m_;
      const double* U_;
      const double* V_;
      const double* adjoints_of_d_;
      double* T_;
      double* G_;
      const long R_;
      const long C_;
      const long M_;
      const long columns_of_a_chunk_;

      node_of_the_singular_values_run_by_columns(const matrix_operand_run_by_chunks& m,
                                                 const double* U,
                                                 const double* V,
                                                 const double* adjoints_of_d,
                                                 double* T,
                                                 double* G,
                                                 const long R,
                                                 const long C,
                                                 const long M,
                                                 const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            m_(m),
            U_(U),
            V_(V),
            adjoints_of_d_(adjoints_of_d),
            T_(T),
            G_(G),
            R_(R),
            C_(C),
            M_(M),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> U(U_, R_, M_);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> V(V_, C_, M_);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> adjoints_of_d(adjoints_of_d_, M_);
            for (long c0 = 0; c0 < C_; c0 += columns_of_a_chunk_) {
                  const long n = std::min(columns_of_a_chunk_, C_ - c0);
                  map_of_a_matrix_of_numbers T(T_, M_, n);
                  map_of_a_matrix_of_numbers G(G_, R_, n);
                  T.noalias() = adjoints_of_d.asDiagonal() * V.middleRows(c0, n).transpose();
                  G.noalias() = U * T;
                  for (long jj = 0; jj < n; jj++) {
                        for (long i = 0; i < R_; i++) m_.add_to_the_adjoint(i + (c0 + jj) * R_, G.coeff(i, jj));
                  }
            }

      }

};
//// The one node of svd: Stan's own reverse (rev/fun/svd.hpp's reverse_pass_callback), m.adj += u_adj + d_adj + v_adj,
//// u_adj = 0.5 U (Fp o (U^T U.adj - (U^T U.adj)^T)) V^T + (I - U U^T) U.adj diag(1 / d) V^T,
//// d_adj = U diag(d.adj) V^T,
//// v_adj = 0.5 U (Fm o (V^T V.adj - (V^T V.adj)^T)) V^T + U diag(1 / d) V.adj^T (I - V V^T),
//// Fp(i, j) = 1 / (d_j - d_i) + 1 / (d_i + d_j), Fm(i, j) = 1 / (d_j - d_i) - 1 / (d_i + d_j), both 0 on the diagonal;
//// made a chunk of the columns J of m at a time, with B = the three M x M middle terms, P = (U.adj - U (U^T U.adj))
//// diag(1 / d) and W = V.adj^T V = (V^T V.adj)^T made once in the reverse: m.adj(:, J) += U (B X + diag(1 / d) (Y - W X))
//// + P X, X = V(J, :)^T, Y = V.adj(J, :)^T (no R x R or C x C identity made)
class node_of_the_svd_run_by_columns final : public stan::math::vari {

public:
      const matrix_operand_run_by_chunks m_;
      const double* U_;
      const double* d_;
      const double* V_;
      const double* adjoints_of_U_;
      const double* adjoints_of_d_;
      const double* adjoints_of_V_;
      double* UtUadj_;
      double* VtVadj_;
      double* B_;
      double* P_;
      double* T1_;
      double* T2_;
      double* G_;
      const long R_;
      const long C_;
      const long M_;
      const long columns_of_a_chunk_;

      node_of_the_svd_run_by_columns(const matrix_operand_run_by_chunks& m,
                                     const stores_of_a_jacobi_svd& s,
                                     const double* adjoints_of_U,
                                     const double* adjoints_of_d,
                                     const double* adjoints_of_V,
                                     double* UtUadj,
                                     double* VtVadj,
                                     double* B,
                                     double* P,
                                     double* T1,
                                     double* T2,
                                     double* G,
                                     const long columns_of_a_chunk)
          : stan::math::vari(0.0),
            m_(m),
            U_(s.U),
            d_(s.d),
            V_(s.V),
            adjoints_of_U_(adjoints_of_U),
            adjoints_of_d_(adjoints_of_d),
            adjoints_of_V_(adjoints_of_V),
            UtUadj_(UtUadj),
            VtVadj_(VtVadj),
            B_(B),
            P_(P),
            T1_(T1),
            T2_(T2),
            G_(G),
            R_(s.R),
            C_(s.C),
            M_(s.M),
            columns_of_a_chunk_(columns_of_a_chunk) {}

      void chain() final {

            const long R = R_;
            const long C = C_;
            const long M = M_;
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> U(U_, R, M);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> d(d_, M);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> V(V_, C, M);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjoints_of_U(adjoints_of_U_, R, M);
            const Eigen::Map<const Eigen::Matrix<double, -1, 1>> adjoints_of_d(adjoints_of_d_, M);
            const Eigen::Map<const Eigen::Matrix<double, -1, -1>> adjoints_of_V(adjoints_of_V_, C, M);
            map_of_a_matrix_of_numbers UtUadj(UtUadj_, M, M);
            map_of_a_matrix_of_numbers VtVadj(VtVadj_, M, M);
            map_of_a_matrix_of_numbers B(B_, M, M);
            map_of_a_matrix_of_numbers P(P_, R, M);
            //// (which results the call gave: svd all three; svd_U only U (Stan's rev/fun/svd_U.hpp callback, its Fp
            ////  term and its (I - U U^T) term); svd_V only V (rev/fun/svd_V.hpp, its Fm term and its (I - V V^T) term);
            ////  a result not given has no adjoint store, nullptr, and its terms are not made)
            const bool with_U = adjoints_of_U_ != nullptr;
            const bool with_d = adjoints_of_d_ != nullptr;
            const bool with_V = adjoints_of_V_ != nullptr;
            //// (Stan's UUadjT = U^T U.adj and VTVadj = V^T V.adj)
            if (with_U) UtUadj.noalias() = U.transpose() * adjoints_of_U;
            if (with_V) VtVadj.noalias() = V.transpose() * adjoints_of_V;
            //// (Stan's arena_Fp, arena_Fm, element by element as Stan makes them, into the middle terms)
            for (long j = 0; j < M; j++) {
                  for (long i = 0; i < M; i++) {
                        if (i == j) {
                              B.coeffRef(i, i) = with_d ? adjoints_of_d.coeff(i) : 0.0;
                        } else {
                              const double a = 1.0 / (d.coeff(j) - d.coeff(i));
                              const double b = 1.0 / (d.coeff(i) + d.coeff(j));
                              const double Fp = a + b;
                              const double Fm = a - b;
                              double middle = 0.0;
                              if (with_U) middle += 0.5 * (Fp * (UtUadj.coeff(i, j) - UtUadj.coeff(j, i)));
                              if (with_V) middle += 0.5 * (Fm * (VtVadj.coeff(i, j) - VtVadj.coeff(j, i)));
                              B.coeffRef(i, j) = middle;
                        }
                  }
            }
            //// (P = (I - U U^T) U.adj diag(1 / d) = (U.adj - U (U^T U.adj)) diag(1 / d))
            //// (cut SV1: P is the U result's adjoint store itself, so it already holds U.adj; U * UtUadj does not read it)
            if (with_U) {
                  P.noalias() -= U * UtUadj;
                  for (long j = 0; j < M; j++) P.col(j) *= 1.0 / d.coeff(j);
            }
            for (long c0 = 0; c0 < C; c0 += columns_of_a_chunk_) {
                  const long n = std::min(columns_of_a_chunk_, C - c0);
                  map_of_a_matrix_of_numbers T1(T1_, M, n);
                  map_of_a_matrix_of_numbers T2(T2_, M, n);
                  map_of_a_matrix_of_numbers G(G_, R, n);
                  const auto X = V.middleRows(c0, n).transpose();
                  T1.noalias() = B * X;
                  if (with_V) {
                        const auto Y = adjoints_of_V.middleRows(c0, n).transpose();
                        //// (diag(1 / d) (V.adj^T - V.adj^T V V^T) for the columns J: diag(1 / d) (Y - (V^T V.adj)^T X))
                        T2.noalias() = VtVadj.transpose() * X;
                        T2 = Y - T2;
                        for (long i = 0; i < M; i++) T2.row(i) *= 1.0 / d.coeff(i);
                        T1 += T2;
                  }
                  G.noalias() = U * T1;
                  if (with_U) G.noalias() += P * X;
                  for (long jj = 0; jj < n; jj++) {
                        for (long i = 0; i < R; i++) m_.add_to_the_adjoint(i + (c0 + jj) * R, G.coeff(i, jj));
                  }
            }

      }

};

//// (rev/fun/singular_values.hpp: Result = return_var_matrix_t<Eigen::Matrix<double, -1, 1>, EigMat>)
template <typename Result, typename EigMat>
Result singular_values_by_chunks(const EigMat& m) {

      const long R = static_cast<long>(m.rows());
      const long C = static_cast<long>(m.cols());
      //// (cut CC2: the calculator's elements of one chunk over max(R, C) elements a column, as lkj_cov_lpdf.hpp
      ////  :70-72; min(max(R, C), a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk
          = std::max(1L, rows_of_a_chunk_by_the_calculator(std::max(R, C) * std::max(R, C), bytes_of_a_row_of<EigMat>())
                             / std::max(1L, std::max(R, C)));
      matrix_operand_run_by_chunks o = matrix_operand_of(m);
      const double* const A = values_of_a_matrix_operand_in_the_store(m, o, std::max(1L, columns_of_a_chunk * R));
      const stores_of_a_jacobi_svd s = jacobi_svd_in_the_store(A, R, C, columns_of_a_chunk);
      double* const adjoints_of_d = zeros_in_the_store(s.M, columns_of_a_chunk);
      double* const T = ::nico::auto_chunking::numbers_of_the_evaluation(s.M * columns_of_a_chunk);
      double* const G = ::nico::auto_chunking::numbers_of_the_evaluation(R * columns_of_a_chunk);
      (void)(new node_of_the_singular_values_run_by_columns(o, s.U, s.V, adjoints_of_d, T, G, R, C, s.M,
                                                            columns_of_a_chunk));
      return result_over_two_stores<Result>(s.d, adjoints_of_d, s.M, 1);

}
//// (rev/fun/svd.hpp: Result = std::tuple<mat_ret_type, vec_ret_type, mat_ret_type>)
template <typename Result, typename EigMat>
Result svd_by_chunks(const EigMat& m) {

      namespace ac = ::nico::auto_chunking;
      using matrix_result_t = std::tuple_element_t<0, Result>;
      using vector_result_t = std::tuple_element_t<1, Result>;
      const long R = static_cast<long>(m.rows());
      const long C = static_cast<long>(m.cols());
      //// (cut CC2: the calculator's elements of one chunk over max(R, C) elements a column, as lkj_cov_lpdf.hpp
      ////  :70-72; min(max(R, C), a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk
          = std::max(1L, rows_of_a_chunk_by_the_calculator(std::max(R, C) * std::max(R, C), bytes_of_a_row_of<EigMat>())
                             / std::max(1L, std::max(R, C)));
      matrix_operand_run_by_chunks o = matrix_operand_of(m);
      const double* const A = values_of_a_matrix_operand_in_the_store(m, o, std::max(1L, columns_of_a_chunk * R));
      const stores_of_a_jacobi_svd s = jacobi_svd_in_the_store(A, R, C, columns_of_a_chunk);
      const long M = s.M;
      double* const adjoints_of_U = zeros_in_the_store(R * M, std::max(1L, columns_of_a_chunk * R));
      double* const adjoints_of_d = zeros_in_the_store(M, columns_of_a_chunk);
      double* const adjoints_of_V = zeros_in_the_store(C * M, std::max(1L, columns_of_a_chunk * C));
      double* const UtUadj = ac::numbers_of_the_evaluation(M * M);
      double* const VtVadj = ac::numbers_of_the_evaluation(M * M);
      double* const B = ac::numbers_of_the_evaluation(M * M);
      //// (cut SV1: P is made in place in the U result's adjoint store, which nothing reads after this node starts: the
      ////  node is made before the results are handed back)
      double* const P = adjoints_of_U;
      double* const T1 = ac::numbers_of_the_evaluation(M * columns_of_a_chunk);
      double* const T2 = ac::numbers_of_the_evaluation(M * columns_of_a_chunk);
      double* const G = ac::numbers_of_the_evaluation(R * columns_of_a_chunk);
      (void)(new node_of_the_svd_run_by_columns(o, s, adjoints_of_U, adjoints_of_d, adjoints_of_V, UtUadj, VtVadj, B, P,
                                                T1, T2, G, columns_of_a_chunk));
      matrix_result_t U_result = result_over_two_stores<matrix_result_t>(s.U, adjoints_of_U, R, M);
      vector_result_t d_result = result_over_two_stores<vector_result_t>(s.d, adjoints_of_d, M, 1);
      matrix_result_t V_result = result_over_two_stores<matrix_result_t>(s.V, adjoints_of_V, C, M);
      return std::make_tuple(std::move(U_result), std::move(d_result), std::move(V_result));

}
//// (rev/fun/svd_U.hpp and rev/fun/svd_V.hpp: Result = return_var_matrix_t<Eigen::Matrix<double, -1, -1>, EigMat>;
////  the same forward and the same node as svd, the one result given)
template <typename Result, typename EigMat>
Result one_factor_of_the_svd_by_chunks(const EigMat& m,
                                       const bool the_U) {

      namespace ac = ::nico::auto_chunking;
      const long R = static_cast<long>(m.rows());
      const long C = static_cast<long>(m.cols());
      //// (cut CC2: the calculator's elements of one chunk over max(R, C) elements a column, as lkj_cov_lpdf.hpp
      ////  :70-72; min(max(R, C), a chunk's elements) put every column in one chunk)
      const long columns_of_a_chunk
          = std::max(1L, rows_of_a_chunk_by_the_calculator(std::max(R, C) * std::max(R, C), bytes_of_a_row_of<EigMat>())
                             / std::max(1L, std::max(R, C)));
      matrix_operand_run_by_chunks o = matrix_operand_of(m);
      const double* const A = values_of_a_matrix_operand_in_the_store(m, o, std::max(1L, columns_of_a_chunk * R));
      const stores_of_a_jacobi_svd s = jacobi_svd_in_the_store(A, R, C, columns_of_a_chunk);
      const long M = s.M;
      double* const adjoints_of_U = the_U ? zeros_in_the_store(R * M, std::max(1L, columns_of_a_chunk * R)) : nullptr;
      double* const adjoints_of_V = the_U ? nullptr : zeros_in_the_store(C * M, std::max(1L, columns_of_a_chunk * C));
      double* const UtUadj = ac::numbers_of_the_evaluation(M * M);
      double* const VtVadj = ac::numbers_of_the_evaluation(M * M);
      double* const B = ac::numbers_of_the_evaluation(M * M);
      //// (cut SV1: P is made in place in the U result's adjoint store, nullptr for svd_V as before)
      double* const P = adjoints_of_U;
      double* const T1 = ac::numbers_of_the_evaluation(M * columns_of_a_chunk);
      double* const T2 = ac::numbers_of_the_evaluation(M * columns_of_a_chunk);
      double* const G = ac::numbers_of_the_evaluation(R * columns_of_a_chunk);
      (void)(new node_of_the_svd_run_by_columns(o, s, adjoints_of_U, nullptr, adjoints_of_V, UtUadj, VtVadj, B, P, T1,
                                                T2, G, columns_of_a_chunk));
      if (the_U) return result_over_two_stores<Result>(s.U, adjoints_of_U, R, M);
      return result_over_two_stores<Result>(s.V, adjoints_of_V, C, M);

}
template <typename Result, typename EigMat>
Result svd_U_by_chunks(const EigMat& m) {

      return one_factor_of_the_svd_by_chunks<Result>(m, true);

}
template <typename Result, typename EigMat>
Result svd_V_by_chunks(const EigMat& m) {

      return one_factor_of_the_svd_by_chunks<Result>(m, false);

}

}  // namespace chunked_functions
}  // namespace nico
