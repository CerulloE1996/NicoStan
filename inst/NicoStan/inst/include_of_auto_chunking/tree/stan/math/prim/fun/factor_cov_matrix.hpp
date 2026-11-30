#ifndef STAN_MATH_PRIM_FUN_FACTOR_COV_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_FACTOR_COV_MATRIX_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/factor_U.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <array>
#include <cmath>
#include <new>
#include <type_traits>
#include <utility>
#endif
#include <cstddef>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

//// -------------------------------------------------------------------------------------
template <typename T_x>
inline T_x factor_cov_sqrt(const T_x& val) {

      if constexpr (std::is_arithmetic<T_x>::value) {
            return std::sqrt(val);
      } else {
            return sqrt(val);
      }
}

//// -------------------------------------------------------------------------------------
template <typename T_x>
inline T_x factor_cov_log(const T_x& val) {

      if constexpr (std::is_arithmetic<T_x>::value) {
            return std::log(val);
      } else {
            return log(val);
      }
}

//// -------------------------------------------------------------------------------------
inline stan::math::var factor_cov_read_held_slice(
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
inline stan::math::var* factor_cov_var_workspace(
    const std::size_t count,
    std::array<stan::math::var, 48>& small_stack) {

      if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(count))) {
            return small_stack.data();
      }
      stan::math::var* arena_ptr
          = ::nico::auto_chunking::vars_on_the_arena(static_cast<Eigen::Index>(count));
      for (std::size_t idx = 0; idx < count; idx++) {
            ::new (static_cast<void*>(arena_ptr + idx)) stan::math::var(0.0);
      }
      return arena_ptr;
}

//// -------------------------------------------------------------------------------------
inline bool factor_cov_ldlt_inplace(
    Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>>& r_mat,
    const std::size_t dim_k) {

      std::array<stan::math::var, 48> temp_stack;
      stan::math::var* temp_ptr
          = factor_cov_var_workspace(
              dim_k,
              temp_stack);
      if (dim_k <= 1) {
            if (dim_k == 0) {
                  return true;
            }
            const double val_00 = r_mat.coeff(
                0,
                0).val();
            return val_00 >= 0.0;
      }
      bool ret_ok = true;
      bool found_zero_pivot = false;
      int sign_mode = 0;
      for (std::size_t k = 0; k < dim_k; k++) {
            std::size_t best_idx = k;
            double best_abs = std::fabs(r_mat.coeff(
                static_cast<Eigen::Index>(k),
                static_cast<Eigen::Index>(k)).val());
            for (std::size_t probe = k + 1; probe < dim_k; probe++) {
                  const double probe_abs = std::fabs(r_mat.coeff(
                      static_cast<Eigen::Index>(probe),
                      static_cast<Eigen::Index>(probe)).val());
                  if (probe_abs > best_abs) {
                        best_abs = probe_abs;
                        best_idx = probe;
                  }
            }
            if (k != best_idx) {
                  const Eigen::Index kk = static_cast<Eigen::Index>(k);
                  const Eigen::Index bb = static_cast<Eigen::Index>(best_idx);
                  for (Eigen::Index col_i = 0; col_i < kk; col_i++) {
                        std::swap(
                            r_mat.coeffRef(
                                kk,
                                col_i),
                            r_mat.coeffRef(
                                bb,
                                col_i));
                  }
                  for (Eigen::Index row_i = bb + 1; row_i < static_cast<Eigen::Index>(dim_k); row_i++) {
                        std::swap(
                            r_mat.coeffRef(
                                row_i,
                                kk),
                            r_mat.coeffRef(
                                row_i,
                                bb));
                  }
                  std::swap(
                      r_mat.coeffRef(
                          kk,
                          kk),
                      r_mat.coeffRef(
                          bb,
                          bb));
                  for (Eigen::Index mid_i = kk + 1; mid_i < bb; mid_i++) {
                        std::swap(
                            r_mat.coeffRef(
                                mid_i,
                                kk),
                            r_mat.coeffRef(
                                bb,
                                mid_i));
                  }
            }
            const Eigen::Index kk = static_cast<Eigen::Index>(k);
            if (k > 0) {
                  for (Eigen::Index c = 0; c < kk; c++) {
                        temp_ptr[c] = r_mat.coeff(
                            c,
                            c) * r_mat.coeff(
                            kk,
                            c);
                  }
                  stan::math::var dot_diag(0.0);
                  for (Eigen::Index c = 0; c < kk; c++) {
                        dot_diag += r_mat.coeff(
                            kk,
                            c) * temp_ptr[c];
                  }
                  r_mat.coeffRef(
                      kk,
                      kk) -= dot_diag;
                  for (Eigen::Index r = kk + 1; r < static_cast<Eigen::Index>(dim_k); r++) {
                        stan::math::var dot_sub(0.0);
                        for (Eigen::Index c = 0; c < kk; c++) {
                              dot_sub += r_mat.coeff(
                                  r,
                                  c) * temp_ptr[c];
                        }
                        r_mat.coeffRef(
                            r,
                            kk) -= dot_sub;
                  }
            }
            const stan::math::var diag_akk = r_mat.coeff(
                kk,
                kk);
            const double val_akk = diag_akk.val();
            const bool pivot_is_valid = (std::fabs(val_akk) > 0.0);
            if (k == 0 && !pivot_is_valid) {
                  return true;
            }
            if ((k + 1 < dim_k) && pivot_is_valid) {
                  for (Eigen::Index r = kk + 1; r < static_cast<Eigen::Index>(dim_k); r++) {
                        r_mat.coeffRef(
                            r,
                            kk) /= diag_akk;
                  }
            } else if (k + 1 < dim_k) {
                  for (Eigen::Index r = kk + 1; r < static_cast<Eigen::Index>(dim_k); r++) {
                        if (r_mat.coeff(
                                r,
                                kk).val() != 0.0) {
                              ret_ok = false;
                        }
                  }
            }
            if (found_zero_pivot && pivot_is_valid) {
                  ret_ok = false;
            } else if (!pivot_is_valid) {
                  found_zero_pivot = true;
            }
            if (sign_mode == 1) {
                  if (val_akk < 0.0) {
                        sign_mode = 2;
                  }
            } else if (sign_mode == -1) {
                  if (val_akk > 0.0) {
                        sign_mode = 2;
                  }
            } else if (sign_mode == 0) {
                  if (val_akk > 0.0) {
                        sign_mode = 1;
                  } else if (val_akk < 0.0) {
                        sign_mode = -1;
                  }
            }
            if (!ret_ok || sign_mode == 2 || sign_mode == -1) {
                  return false;
            }
      }
      return ret_ok && (sign_mode == 1 || sign_mode == 0);
}

}  // namespace internal
#endif

/**
 * This function is intended to make starting values, given a
 * covariance matrix Sigma
 *
 * The transformations are hard coded as log for standard
 * deviations and Fisher transformations (atanh()) of CPCs
 *
 * @tparam T type of elements in the matrix and arrays
 * @param[in] Sigma covariance matrix
 * @param[out] CPCs fill this unbounded (does not resize)
 * @param[out] sds fill this unbounded
 * @return false if any of the diagonals of Sigma are 0
 */
template <typename T_Sigma, typename T_CPCs, typename T_sds,
          require_eigen_t<T_Sigma>* = nullptr,
          require_all_eigen_vector_t<T_CPCs, T_sds>* = nullptr,
          require_all_vt_same<T_Sigma, T_CPCs, T_sds>* = nullptr>
bool factor_cov_matrix(const T_Sigma& Sigma, T_CPCs&& CPCs, T_sds&& sds) {
  using T_scalar = value_type_t<T_Sigma>;
  size_t K = sds.rows();
#ifdef NICOSTAN_AUTO_CHUNKING
      if constexpr (std::is_same<typename stan::value_type<T_Sigma>::type, stan::math::var>::value) {
            if (K == 0) {
                  return true;
            }
            bool sigma_in_cols = false;
            bool sigma_in_rows = false;
            if constexpr (std::is_same<
                              typename std::decay<T_Sigma>::type,
                              Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                  const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& storage_sigma
                      = reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(Sigma);
                  sigma_in_cols = storage_sigma.nico_in_columns();
                  sigma_in_rows = storage_sigma.nico_in_rows();
            }
            std::array<stan::math::var, 48> inv_sd_stack;
            stan::math::var* inv_sd_ptr
                = internal::factor_cov_var_workspace(
                    K,
                    inv_sd_stack);
            for (std::size_t col_idx = 0; col_idx < K; col_idx++) {
                  stan::math::var diag_val(0.0);
                  if (sigma_in_cols) {
                        if constexpr (std::is_same<
                                          typename std::decay<T_Sigma>::type,
                                          Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                              const Eigen::Matrix<stan::math::var, -1, 1> col_vec
                                  = stan::math::col(
                                      Sigma,
                                      static_cast<std::size_t>(col_idx + 1));
                              diag_val = internal::factor_cov_read_held_slice(
                                  col_vec,
                                  col_idx);
                        }
                  } else if (sigma_in_rows) {
                        if constexpr (std::is_same<
                                          typename std::decay<T_Sigma>::type,
                                          Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                              const Eigen::Matrix<stan::math::var, -1, 1> row_vec
                                  = stan::math::to_vector(
                                      stan::math::row(
                                          Sigma,
                                          static_cast<std::size_t>(col_idx + 1)));
                              diag_val = internal::factor_cov_read_held_slice(
                                  row_vec,
                                  col_idx);
                        }
                  } else {
                        diag_val = Sigma.coeff(
                            static_cast<Eigen::Index>(col_idx),
                            static_cast<Eigen::Index>(col_idx));
                  }
                  sds.coeffRef(static_cast<Eigen::Index>(col_idx)) = diag_val;
                  if (diag_val.val() <= 0.0) {
                        return false;
                  }
            }
            for (std::size_t col_idx = 0; col_idx < K; col_idx++) {
                  const stan::math::var sd_val
                      = internal::factor_cov_sqrt(
                          sds.coeff(static_cast<Eigen::Index>(col_idx)));
                  inv_sd_ptr[col_idx] = stan::math::var(1.0) / sd_val;
                  sds.coeffRef(static_cast<Eigen::Index>(col_idx))
                      = internal::factor_cov_log(sd_val);
            }
            std::array<stan::math::var, 48> r_stack;
            stan::math::var* r_raw_ptr
                = (K <= 6)
                    ? r_stack.data()
                    : ::nico::auto_chunking::vars_on_the_arena(static_cast<Eigen::Index>(K * K));
            if (K > 6) {
                  const std::size_t total_entries = K * K;
                  for (std::size_t idx = 0; idx < total_entries; idx++) {
                        ::new (static_cast<void*>(r_raw_ptr + idx)) stan::math::var(0.0);
                  }
            }
            Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>> r_map(
                r_raw_ptr,
                static_cast<Eigen::Index>(K),
                static_cast<Eigen::Index>(K));
            if (sigma_in_cols) {
                  if constexpr (std::is_same<
                                    typename std::decay<T_Sigma>::type,
                                    Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                        for (std::size_t col_idx = 0; col_idx < K; col_idx++) {
                              const Eigen::Matrix<stan::math::var, -1, 1> col_vec
                                  = stan::math::col(
                                      Sigma,
                                      static_cast<std::size_t>(col_idx + 1));
                              r_map.coeffRef(
                                  static_cast<Eigen::Index>(col_idx),
                                  static_cast<Eigen::Index>(col_idx)) = stan::math::var(1.0);
                              for (std::size_t row_idx = col_idx + 1; row_idx < K; row_idx++) {
                                    const stan::math::var entry_val
                                        = internal::factor_cov_read_held_slice(
                                            col_vec,
                                            row_idx);
                                    const stan::math::var corr_val
                                        = inv_sd_ptr[row_idx] * entry_val * inv_sd_ptr[col_idx];
                                    r_map.coeffRef(
                                        static_cast<Eigen::Index>(row_idx),
                                        static_cast<Eigen::Index>(col_idx)) = corr_val;
                                    r_map.coeffRef(
                                        static_cast<Eigen::Index>(col_idx),
                                        static_cast<Eigen::Index>(row_idx)) = corr_val;
                              }
                        }
                  }
            } else if (sigma_in_rows) {
                  if constexpr (std::is_same<
                                    typename std::decay<T_Sigma>::type,
                                    Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                        for (std::size_t row_idx = 0; row_idx < K; row_idx++) {
                              const Eigen::Matrix<stan::math::var, -1, 1> row_vec
                                  = stan::math::to_vector(
                                      stan::math::row(
                                          Sigma,
                                          static_cast<std::size_t>(row_idx + 1)));
                              r_map.coeffRef(
                                  static_cast<Eigen::Index>(row_idx),
                                  static_cast<Eigen::Index>(row_idx)) = stan::math::var(1.0);
                              for (std::size_t col_idx = 0; col_idx < row_idx; col_idx++) {
                                    const stan::math::var entry_val
                                        = internal::factor_cov_read_held_slice(
                                            row_vec,
                                            col_idx);
                                    const stan::math::var corr_val
                                        = inv_sd_ptr[row_idx] * entry_val * inv_sd_ptr[col_idx];
                                    r_map.coeffRef(
                                        static_cast<Eigen::Index>(row_idx),
                                        static_cast<Eigen::Index>(col_idx)) = corr_val;
                                    r_map.coeffRef(
                                        static_cast<Eigen::Index>(col_idx),
                                        static_cast<Eigen::Index>(row_idx)) = corr_val;
                              }
                        }
                  }
            } else {
                  const Eigen::Ref<const stan::plain_type_t<T_Sigma>>& sigma_ref = Sigma;
                  for (std::size_t col_idx = 0; col_idx < K; col_idx++) {
                        r_map.coeffRef(
                            static_cast<Eigen::Index>(col_idx),
                            static_cast<Eigen::Index>(col_idx)) = stan::math::var(1.0);
                        for (std::size_t row_idx = col_idx + 1; row_idx < K; row_idx++) {
                              const stan::math::var corr_val
                                  = inv_sd_ptr[row_idx]
                                    * sigma_ref.coeff(
                                        static_cast<Eigen::Index>(row_idx),
                                        static_cast<Eigen::Index>(col_idx))
                                    * inv_sd_ptr[col_idx];
                              r_map.coeffRef(
                                  static_cast<Eigen::Index>(row_idx),
                                  static_cast<Eigen::Index>(col_idx)) = corr_val;
                              r_map.coeffRef(
                                  static_cast<Eigen::Index>(col_idx),
                                  static_cast<Eigen::Index>(row_idx)) = corr_val;
                        }
                  }
            }
            if (!internal::factor_cov_ldlt_inplace(
                    r_map,
                    K)) {
                  return false;
            }
            stan::math::factor_U(
                r_map.transpose(),
                CPCs);
            return true;
      }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more; stock's
  ////  only callers are prim/constraint/corr_matrix_free.hpp:45 and cov_matrix_free_lkj.hpp:44, unconstraining outside
  ////  an evaluation, where the stop never fires)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("factor_cov_matrix", static_cast<long>(Sigma.size()));
#endif
  const Eigen::Ref<const plain_type_t<T_Sigma>>& Sigma_ref = Sigma;
  sds = Sigma_ref.diagonal().array();
  if ((sds <= 0.0).any()) {
    return false;
  }
  sds = sds.sqrt();

  Eigen::DiagonalMatrix<T_scalar, -1> D(K);
  D.diagonal() = sds.inverse();
  sds = sds.log();  // now unbounded

  Eigen::Matrix<T_scalar, -1, -1> R = D * Sigma_ref * D;
  // to hopefully prevent pivoting due to floating point error
  R.diagonal().setOnes();
  Eigen::LDLT<Eigen::Matrix<T_scalar, -1, -1>> ldlt;
  ldlt = R.ldlt();
  if (!ldlt.isPositive()) {
    return false;
  }
  Eigen::Matrix<T_scalar, -1, -1> U = ldlt.matrixU();
  factor_U(U, CPCs);
  return true;
}

}  // namespace math
}  // namespace stan

#endif
