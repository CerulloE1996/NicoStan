#ifndef STAN_MATH_PRIM_FUN_SYMMETRIZE_FROM_UPPER_TRI_HPP
#define STAN_MATH_PRIM_FUN_SYMMETRIZE_FROM_UPPER_TRI_HPP

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <stan/math/prim/fun/symmetrize_from_lower_tri.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return a symmetric matrix using elements from the upper triangular part of
 * the input matrix.
 *
 * @tparam T type of elements in the matrix
 * @param m Matrix.
 * @throw std:invalid_argument if the matrix is not square.
 */
template <typename T, require_eigen_t<T>* = nullptr>
inline Eigen::Matrix<value_type_t<T>, -1, -1>
symmetrize_from_upper_tri(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (open rows batch 1, 25 Nov: more than min(50, chunk_size) elements, chunk by chunk,
  ////  functions/symmetrize_from_upper_tri.hpp; Stan's own check first)
  if constexpr (::nico::chunked_functions::a_rearrangement_takes<Eigen::Matrix<value_type_t<T>, -1, -1>, T>::value) {
    if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(m.size()), m)) {
      check_square("symmetrize_from_upper_tri", "m", m);
      return ::nico::chunked_functions::symmetrize_by_chunks<false, Eigen::Matrix<value_type_t<T>, -1, -1>>(m);
    }
  }
  if constexpr (std::is_same<value_type_t<T>, stan::math::var_value<double>>::value
                && std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using mat_st_t = Eigen::DenseStorage<value_type_t<T>, -1, -1, -1, 0>;
    const Eigen::Index k = m.rows();
    const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
    const bool m_held = m_st.nico_in_columns() || m_st.nico_in_rows();
    if (::nico::auto_chunking::more_than_one_chunk() && k > 0 && m.cols() == k
        && (m_held
            || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(k)) && ::nico::auto_chunking::buffer_can_wait(k)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(k))))) {
      check_square("symmetrize_from_upper_tri", "m", m);
      return symmetrize_from_lower_tri(transpose(m));
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("symmetrize_from_upper_tri", static_cast<long>(m.size()));
#endif
  check_square("symmetrize_from_upper_tri", "m", m);
  return m.template selfadjointView<Eigen::Upper>();
}

}  // namespace math
}  // namespace stan

#endif
