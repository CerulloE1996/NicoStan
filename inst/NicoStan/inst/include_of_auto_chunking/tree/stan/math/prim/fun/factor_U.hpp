#ifndef STAN_MATH_PRIM_FUN_FACTOR_U_HPP
#define STAN_MATH_PRIM_FUN_FACTOR_U_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/atanh.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <array>
#include <cmath>
#include <new>
#include <type_traits>
#endif
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

//// -------------------------------------------------------------------------------------
template <typename T_x>
inline T_x factor_u_atanh(const T_x& val) {

      if constexpr (std::is_arithmetic<T_x>::value) {
            return std::atanh(val);
      } else {
            return atanh(val);
      }
}

//// -------------------------------------------------------------------------------------
template <typename T_x>
inline T_x factor_u_sqrt(const T_x& val) {

      if constexpr (std::is_arithmetic<T_x>::value) {
            return std::sqrt(val);
      } else {
            return sqrt(val);
      }
}

//// -------------------------------------------------------------------------------------
template <typename ScalarT>
inline ScalarT* factor_u_acc_buffer(
    const std::size_t dim_k) {

      //// (cut FU1: the dim_k running products in the store of the evaluation made once, at any dim_k, each placed by
      ////  new as ScalarT() (a var's vi_ nullptr, a double 0); every one is written before it is read)
      //// (FU1 b: each entry takes as many numbers as its scalar's bytes need, so a wider scalar (an fvar) fits too)
      constexpr long numbers_of_an_entry = static_cast<long>((sizeof(ScalarT) + sizeof(double) - 1) / sizeof(double));
      ScalarT* const acc_ptr
          = reinterpret_cast<ScalarT*>(::nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(dim_k) * numbers_of_an_entry));
      for (std::size_t idx = 0; idx < dim_k; idx++) {
            ::new (static_cast<void*>(acc_ptr + idx)) ScalarT();
      }
      return acc_ptr;
}

//// -------------------------------------------------------------------------------------
inline stan::math::var factor_u_read_held_slice(
    const Eigen::Matrix<stan::math::var, -1, 1>& slice_vec,
    const std::size_t entry_idx) {

      if (reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
              slice_vec).nico_holds_an_operation()) {
            return ::nico::auto_chunking::element_of_a_held_vector(
                slice_vec,
                static_cast<Eigen::Index>(entry_idx));
      }
      return slice_vec.coeff(static_cast<Eigen::Index>(entry_idx));
}

//// -------------------------------------------------------------------------------------
template <typename T_CPCs>
inline void factor_u_from_cols_mat(
    const Eigen::Matrix<stan::math::var, -1, -1>& src_mat,
    const std::size_t dim_k,
    T_CPCs& cpcs_out) {

      stan::math::var* acc_ptr
          = factor_u_acc_buffer<stan::math::var>(
              dim_k);
      acc_ptr[0] = -0.0;
      for (std::size_t col_idx = 1; col_idx < dim_k; col_idx++) {
            const Eigen::Matrix<stan::math::var, -1, 1> col_vec
                = stan::math::col(
                    src_mat,
                    static_cast<std::size_t>(col_idx + 1));
            const stan::math::var first_val
                = factor_u_read_held_slice(
                    col_vec,
                    0);
            cpcs_out.coeffRef(static_cast<Eigen::Index>(col_idx - 1))
                = internal::factor_u_atanh(first_val);
            acc_ptr[col_idx] = 1.0 - first_val * first_val;
            for (std::size_t row_idx = 1; row_idx < col_idx; row_idx++) {
                  const std::size_t row_pos
                      = (row_idx * (2 * dim_k - 1 - row_idx)) / 2;
                  const std::size_t out_idx
                      = row_pos + (col_idx - row_idx - 1);
                  const stan::math::var raw_val
                      = factor_u_read_held_slice(
                          col_vec,
                          row_idx);
                  const stan::math::var c_val
                      = raw_val / internal::factor_u_sqrt(acc_ptr[col_idx] / acc_ptr[row_idx]);
                  cpcs_out.coeffRef(static_cast<Eigen::Index>(out_idx))
                      = internal::factor_u_atanh(c_val);
                  acc_ptr[col_idx] *= 1.0 - c_val * c_val;
            }
      }
}

//// -------------------------------------------------------------------------------------
template <typename T_CPCs>
inline void factor_u_from_rows_mat(
    const Eigen::Matrix<stan::math::var, -1, -1>& src_mat,
    const std::size_t dim_k,
    T_CPCs& cpcs_out) {

      stan::math::var* acc_ptr
          = factor_u_acc_buffer<stan::math::var>(
              dim_k);
      acc_ptr[0] = -0.0;
      std::size_t position = 0;
      std::size_t pull = dim_k - 1;
      const Eigen::Matrix<stan::math::var, -1, 1> row_zero
          = stan::math::to_vector(
              stan::math::row(
                  src_mat,
                  1));
      for (std::size_t col_idx = 1; col_idx < dim_k; col_idx++) {
            const stan::math::var first_val
                = factor_u_read_held_slice(
                    row_zero,
                    col_idx);
            cpcs_out.coeffRef(static_cast<Eigen::Index>(col_idx - 1))
                = internal::factor_u_atanh(first_val);
            acc_ptr[col_idx] = 1.0 - first_val * first_val;
      }
      for (std::size_t row_idx = 1; row_idx < (dim_k - 1); row_idx++) {
            position += pull;
            pull--;
            const Eigen::Matrix<stan::math::var, -1, 1> row_vec
                = stan::math::to_vector(
                    stan::math::row(
                        src_mat,
                        static_cast<std::size_t>(row_idx + 1)));
            for (std::size_t k_idx = 0; k_idx < pull; k_idx++) {
                  const std::size_t col_idx = row_idx + 1 + k_idx;
                  const stan::math::var raw_val
                      = factor_u_read_held_slice(
                          row_vec,
                          col_idx);
                  const stan::math::var c_val
                      = raw_val / internal::factor_u_sqrt(acc_ptr[col_idx] / acc_ptr[row_idx]);
                  cpcs_out.coeffRef(static_cast<Eigen::Index>(position + k_idx))
                      = internal::factor_u_atanh(c_val);
                  acc_ptr[col_idx] *= 1.0 - c_val * c_val;
            }
      }
}

//// -------------------------------------------------------------------------------------
template <typename T_CPCs>
inline void factor_u_from_cols_mat_transposed(
    const Eigen::Matrix<stan::math::var, -1, -1>& inner_mat,
    const std::size_t dim_k,
    T_CPCs& cpcs_out) {

      stan::math::var* acc_ptr
          = factor_u_acc_buffer<stan::math::var>(
              dim_k);
      acc_ptr[0] = -0.0;
      std::size_t position = 0;
      std::size_t pull = dim_k - 1;
      const Eigen::Matrix<stan::math::var, -1, 1> row_zero
          = stan::math::col(
              inner_mat,
              1);
      for (std::size_t col_idx = 1; col_idx < dim_k; col_idx++) {
            const stan::math::var first_val
                = factor_u_read_held_slice(
                    row_zero,
                    col_idx);
            cpcs_out.coeffRef(static_cast<Eigen::Index>(col_idx - 1))
                = internal::factor_u_atanh(first_val);
            acc_ptr[col_idx] = 1.0 - first_val * first_val;
      }
      for (std::size_t row_idx = 1; row_idx < (dim_k - 1); row_idx++) {
            position += pull;
            pull--;
            const Eigen::Matrix<stan::math::var, -1, 1> row_vec
                = stan::math::col(
                    inner_mat,
                    static_cast<std::size_t>(row_idx + 1));
            for (std::size_t k_idx = 0; k_idx < pull; k_idx++) {
                  const std::size_t col_idx = row_idx + 1 + k_idx;
                  const stan::math::var raw_val
                      = factor_u_read_held_slice(
                          row_vec,
                          col_idx);
                  const stan::math::var c_val
                      = raw_val / internal::factor_u_sqrt(acc_ptr[col_idx] / acc_ptr[row_idx]);
                  cpcs_out.coeffRef(static_cast<Eigen::Index>(position + k_idx))
                      = internal::factor_u_atanh(c_val);
                  acc_ptr[col_idx] *= 1.0 - c_val * c_val;
            }
      }
}

//// -------------------------------------------------------------------------------------
template <typename T_CPCs>
inline void factor_u_from_rows_mat_transposed(
    const Eigen::Matrix<stan::math::var, -1, -1>& inner_mat,
    const std::size_t dim_k,
    T_CPCs& cpcs_out) {

      stan::math::var* acc_ptr
          = factor_u_acc_buffer<stan::math::var>(
              dim_k);
      acc_ptr[0] = -0.0;
      for (std::size_t col_idx = 1; col_idx < dim_k; col_idx++) {
            const Eigen::Matrix<stan::math::var, -1, 1> col_vec
                = stan::math::to_vector(
                    stan::math::row(
                        inner_mat,
                        static_cast<std::size_t>(col_idx + 1)));
            const stan::math::var first_val
                = factor_u_read_held_slice(
                    col_vec,
                    0);
            cpcs_out.coeffRef(static_cast<Eigen::Index>(col_idx - 1))
                = internal::factor_u_atanh(first_val);
            acc_ptr[col_idx] = 1.0 - first_val * first_val;
            for (std::size_t row_idx = 1; row_idx < col_idx; row_idx++) {
                  const std::size_t row_pos
                      = (row_idx * (2 * dim_k - 1 - row_idx)) / 2;
                  const std::size_t out_idx
                      = row_pos + (col_idx - row_idx - 1);
                  const stan::math::var raw_val
                      = factor_u_read_held_slice(
                          col_vec,
                          row_idx);
                  const stan::math::var c_val
                      = raw_val / internal::factor_u_sqrt(acc_ptr[col_idx] / acc_ptr[row_idx]);
                  cpcs_out.coeffRef(static_cast<Eigen::Index>(out_idx))
                      = internal::factor_u_atanh(c_val);
                  acc_ptr[col_idx] *= 1.0 - c_val * c_val;
            }
      }
}

}  // namespace internal
#endif

/**
 * This function is intended to make starting values, given a unit
 * upper-triangular matrix U such that U'DU is a correlation matrix
 *
 * @tparam T type of elements in the matrix
 * @param U Sigma matrix
 * @param CPCs fill this unbounded
 */
template <typename T_U, typename T_CPCs, require_eigen_t<T_U>* = nullptr,
          require_eigen_vector_t<T_CPCs>* = nullptr,
          require_vt_same<T_U, T_CPCs>* = nullptr>
void factor_U(const T_U& U, T_CPCs&& CPCs) {
  size_t K = U.rows();
  size_t position = 0;
  size_t pull = K - 1;

#ifdef NICOSTAN_AUTO_CHUNKING
      if constexpr (std::is_same<typename std::decay<T_U>::type, Eigen::Matrix<stan::math::var, -1, -1>>::value) {
            const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& storage_u
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(U);
            const bool u_in_cols = storage_u.nico_in_columns();
            const bool u_in_rows = storage_u.nico_in_rows();
            if (u_in_cols || u_in_rows) {
                  if (K == 2) {
                        if (u_in_cols) {
                              const Eigen::Matrix<stan::math::var, -1, 1> col_one
                                  = stan::math::col(
                                      U,
                                      2);
                              CPCs(0) = internal::factor_u_atanh(
                                  internal::factor_u_read_held_slice(
                                      col_one,
                                      0));
                        } else {
                              const Eigen::Matrix<stan::math::var, -1, 1> row_zero
                                  = stan::math::to_vector(
                                      stan::math::row(
                                          U,
                                          1));
                              CPCs(0) = internal::factor_u_atanh(
                                  internal::factor_u_read_held_slice(
                                      row_zero,
                                      1));
                        }
                        return;
                  }
                  if (K >= 3) {
                        if (u_in_cols) {
                              internal::factor_u_from_cols_mat(
                                  U,
                                  K,
                                  CPCs);
                        } else {
                              internal::factor_u_from_rows_mat(
                                  U,
                                  K,
                                  CPCs);
                        }
                        return;
                  }
            }
      } else if constexpr (
          std::is_same<
              typename std::decay<T_U>::type,
              Eigen::Transpose<Eigen::Matrix<stan::math::var, -1, -1>>>::value
          || std::is_same<
              typename std::decay<T_U>::type,
              Eigen::Transpose<const Eigen::Matrix<stan::math::var, -1, -1>>>::value) {
            const Eigen::Matrix<stan::math::var, -1, -1>& inner_mat
                = U.nestedExpression();
            const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& storage_inner
                = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(inner_mat);
            const bool inner_in_cols = storage_inner.nico_in_columns();
            const bool inner_in_rows = storage_inner.nico_in_rows();
            if (inner_in_cols || inner_in_rows) {
                  if (K == 2) {
                        if (inner_in_cols) {
                              const Eigen::Matrix<stan::math::var, -1, 1> col_zero
                                  = stan::math::col(
                                      inner_mat,
                                      1);
                              CPCs(0) = internal::factor_u_atanh(
                                  internal::factor_u_read_held_slice(
                                      col_zero,
                                      1));
                        } else {
                              const Eigen::Matrix<stan::math::var, -1, 1> row_one
                                  = stan::math::to_vector(
                                      stan::math::row(
                                          inner_mat,
                                          2));
                              CPCs(0) = internal::factor_u_atanh(
                                  internal::factor_u_read_held_slice(
                                      row_one,
                                      0));
                        }
                        return;
                  }
                  if (K >= 3) {
                        if (inner_in_cols) {
                              internal::factor_u_from_cols_mat_transposed(
                                  inner_mat,
                                  K,
                                  CPCs);
                        } else {
                              internal::factor_u_from_rows_mat_transposed(
                                  inner_mat,
                                  K,
                                  CPCs);
                        }
                        return;
                  }
            }
      }
      if (K >= 3) {
            stan::value_type_t<T_U>* acc_ptr
                = internal::factor_u_acc_buffer<stan::value_type_t<T_U>>(
                    K);
            auto read_unheld_entry = [&](
                const std::size_t row_idx,
                const std::size_t col_idx) -> stan::value_type_t<T_U> {
                  if constexpr (
                      std::is_same<
                          typename std::decay<T_U>::type,
                          Eigen::Matrix<stan::math::var, -1, -1>>::value
                      || std::is_same<
                          typename std::decay<T_U>::type,
                          Eigen::Matrix<double, -1, -1>>::value
                      || std::is_same<
                          typename std::decay<T_U>::type,
                          Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>>>::value
                      || std::is_same<
                          typename std::decay<T_U>::type,
                          Eigen::Map<const Eigen::Matrix<stan::math::var, -1, -1>>>::value
                      || std::is_same<
                          typename std::decay<T_U>::type,
                          Eigen::Transpose<Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>>>>::value
                      || std::is_same<
                          typename std::decay<T_U>::type,
                          Eigen::Transpose<Eigen::Matrix<stan::math::var, -1, -1>>>::value
                      || std::is_same<
                          typename std::decay<T_U>::type,
                          Eigen::Transpose<const Eigen::Matrix<stan::math::var, -1, -1>>>::value) {
                        return U.coeff(
                            static_cast<Eigen::Index>(row_idx),
                            static_cast<Eigen::Index>(col_idx));
                  } else {
                        const Eigen::Ref<const stan::plain_type_t<T_U>>& u_ref = U;
                        return u_ref.coeff(
                            static_cast<Eigen::Index>(row_idx),
                            static_cast<Eigen::Index>(col_idx));
                  }
            };
            acc_ptr[0] = -0.0;
            for (std::size_t col_idx = 1; col_idx < K; col_idx++) {
                  const stan::value_type_t<T_U> c_val
                      = read_unheld_entry(
                          0,
                          col_idx);
                  CPCs.coeffRef(static_cast<Eigen::Index>(col_idx - 1))
                      = internal::factor_u_atanh(c_val);
                  acc_ptr[col_idx] = 1.0 - c_val * c_val;
            }
            for (std::size_t row_idx = 1; row_idx < (K - 1); row_idx++) {
                  position += pull;
                  pull--;
                  for (std::size_t k_idx = 0; k_idx < pull; k_idx++) {
                        const std::size_t col_idx = row_idx + 1 + k_idx;
                        const stan::value_type_t<T_U> c_val
                            = read_unheld_entry(
                                  row_idx,
                                  col_idx)
                              / internal::factor_u_sqrt(acc_ptr[col_idx] / acc_ptr[row_idx]);
                        CPCs.coeffRef(static_cast<Eigen::Index>(position + k_idx))
                            = internal::factor_u_atanh(c_val);
                        acc_ptr[col_idx] *= 1.0 - c_val * c_val;
                  }
            }
            return;
      }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more; stock's
  ////  only callers are prim/constraint/corr_matrix_free.hpp:45 and cov_matrix_free_lkj.hpp:44, unconstraining outside
  ////  an evaluation, where the stop never fires)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("factor_U", static_cast<long>(U.size()));
#endif
  const Eigen::Ref<const plain_type_t<T_U>>& U_ref = U;

  if (K == 2) {
    CPCs(0) = atanh(U_ref(0, 1));
    return;
  }

  Eigen::Array<value_type_t<T_U>, 1, -1> temp
      = U_ref.row(0).tail(pull);

  CPCs.head(pull) = temp;

  Eigen::Array<value_type_t<T_U>, -1, 1> acc(K);
  acc(0) = -0.0;
  acc.tail(pull) = 1.0 - temp.square();
  for (size_t i = 1; i < (K - 1); i++) {
    position += pull;
    pull--;
    temp = U_ref.row(i).tail(pull);
    temp /= sqrt(acc.tail(pull) / acc(i));
    CPCs.segment(position, pull) = temp;
    acc.tail(pull) *= 1.0 - temp.square();
  }
  CPCs = 0.5 * ((1.0 + CPCs) / (1.0 - CPCs)).log();  // now unbounded
}

}  // namespace math
}  // namespace stan

#endif
