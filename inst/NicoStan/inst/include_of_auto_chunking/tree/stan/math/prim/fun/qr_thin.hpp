#ifndef STAN_MATH_PRIM_FUN_QR_THIN_HPP
#define STAN_MATH_PRIM_FUN_QR_THIN_HPP

#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/qr_declared.hpp>
#endif
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#include <tuple>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/qr_thin_Q.hpp>
#include <stan/math/prim/fun/qr_thin_R.hpp>
#include <type_traits>
#include <utility>
#endif

namespace stan {
namespace math {

/**
 * Returns the thin QR decomposition
 *
 * @tparam EigMat type of the matrix
 * @param m Matrix.
 * @return A tuple containing (Q,R):
 * 1. Orthogonal matrix with minimal columns
 * 2. Upper triangular matrix with minimal rows
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>,
           Eigen::Matrix<value_type_t<EigMat>, -1, -1>>
qr_thin(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a matrix of vars of more than min(50, chunk_size) elements: Stan's own body below, step for step, over the store
  ////  of the evaluation, functions/householder_qr_in_the_store.hpp; a matrix of numbers has nothing to chunk, its
  ////  derivatives none: Stan's own body runs)
  if constexpr (is_var<value_type_t<EigMat>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::qr_thin_by_chunks<
          std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>, Eigen::Matrix<value_type_t<EigMat>, -1, -1>>>(m);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("qr_thin", static_cast<long>(m.size()));
  }
  if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value
                && std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using mat_st_t = Eigen::DenseStorage<value_type_t<EigMat>, -1, -1, -1, 0>;
    const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
    const Eigen::Index R = m.rows();
    const Eigen::Index C = m.cols();
    if (R > 0 && C > 0 && ::nico::auto_chunking::more_than_one_chunk()
        && ((m_st.nico_in_columns() && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R)))
            || (m_st.nico_in_rows() && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C)))
            || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R)))
            || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))))) {
      return std::make_tuple(qr_thin_Q(m), qr_thin_R(m));
    }
  }
#endif
  using matrix_t
      = Eigen::Matrix<value_type_t<EigMat>, -1, -1>;
  if (unlikely(m.size() == 0)) {
    return std::make_tuple(matrix_t(0, 0), matrix_t(0, 0));
  }

  Eigen::HouseholderQR<matrix_t> qr(m.rows(), m.cols());
  qr.compute(m);
  const int min_size = std::min(m.rows(), m.cols());
  matrix_t Q = qr.householderQ() * matrix_t::Identity(m.rows(), min_size);
  for (int i = 0; i < min_size; i++) {
    if (qr.matrixQR().coeff(i, i) < 0) {
      Q.col(i) *= -1.0;
    }
  }
  matrix_t R = qr.matrixQR().topLeftCorner(min_size, m.cols());
  R.template triangularView<Eigen::StrictlyLower>().setZero();
  for (int i = 0; i < min_size; ++i) {
    if (R(i, i) < 0) {
      R.row(i) *= -1.0;
    }
  }
  return std::make_tuple(std::move(Q), std::move(R));
}

}  // namespace math
}  // namespace stan

#endif
