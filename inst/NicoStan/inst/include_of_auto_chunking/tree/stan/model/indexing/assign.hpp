#ifndef STAN_MODEL_INDEXING_ASSIGN_HPP
#define STAN_MODEL_INDEXING_ASSIGN_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/functor.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/model/indexing/access_helpers.hpp>
#include <stan/model/indexing/index.hpp>
#include <stan/model/indexing/rvalue_at.hpp>
#include <stan/model/indexing/rvalue_index_size.hpp>
#include <type_traits>
#include <vector>
#include <tuple>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstring>
namespace nico {
namespace auto_chunking {
template <typename T>
struct eigen_assignment_is_a_constant;
inline stan::math::var_value<double>* vars_kept_for_a_read(const long n);
template <typename P>
inline P* pointers_kept_for_a_read(const long n);
}
}
#endif

namespace stan {

namespace model {

/**
 * Indexing Notes:
 * The different index types:
 * index_uni - A single cell.
 * index_multi - Access multiple cells.
 * index_omni - A no-op for all indices along a dimension.
 * index_min - index from min:N
 * index_max - index from 1:max
 * index_min_max - index from min:max
 * nil_index_list - no-op
 * The order of the overloads are
 * vector / row_vector:
 *  - all index overloads
 * matrix:
 *  - all row index overloads
 *    - Assigns a subset of rows.
 *  - column/row overloads
 *    - overload on both the row and column indices.
 *  - column overloads
 *    - These take a subset of columns and then call the row slice assignment
 *       over the column subset.
 * Std vector:
 *  - single element and elementwise overloads
 *  - General overload for nested std vectors.
 */

template <typename Tuple1, typename Tuple2,
          require_all_t<internal::is_tuple<Tuple1>,
                        internal::is_tuple<Tuple2>>* = nullptr>
inline void assign(Tuple1&& x, Tuple2&& y, const char* name);

/**
 * Assign one object to another.
 *
 * @tparam T lvalue variable type
 * @tparam U rvalue variable type, which must be assignable to `T`
 * @param[in,out] x lvalue
 * @param[in] y rvalue
 * @param[in] name Name of lvalue variable
 */
template <
    typename T, typename U,
    require_t<std::is_assignable<std::decay_t<T>&, std::decay_t<U>>>* = nullptr,
    require_all_not_t<internal::is_tuple<T>, internal::is_tuple<U>>* = nullptr>
inline void assign(T&& x, U&& y, const char* name) {
  internal::assign_impl(x, std::forward<U>(y), name);
}

/**
 * Assign to a single element of an Eigen Vector.
 *
 * Types: vector[uni] <- scalar
 *
 * @tparam Vec Eigen type with either dynamic rows or columns, but not both.
 * @tparam U Type of value (must be assignable to T).
 * @param[in] x Vector variable to be assigned.
 * @param[in] y Value to assign.
 * @param[in] name Name of variable
 * @param[in] idx index to assign to.
 * @throw std::out_of_range If the index is out of bounds.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
__attribute__((noinline, cold)) inline void nico_assign_into_a_vector_of_var_not_lean(
    Eigen::Matrix<stan::math::var_value<double>, -1, 1>& x, const stan::math::var_value<double>& y,
    const char* name, index_uni idx) {
  stan::math::check_range("vector[uni] assign", name, x.size(), idx.n_);
  if (::nico::auto_chunking::vector_write_is_connected(x)) {
    ::nico::auto_chunking::write_an_element_of_a_vector_of_the_model(x, y, idx.n_ - 1);
    return;
  }
  //// (NicoStan t1: a handle written into Stan's own vector: the rows of an operation)
  if (::nico::auto_chunking::a_handle_written_into_stans_own_vector(x, y, idx.n_ - 1)) return;
  x.coeffRef(idx.n_ - 1) = y;
}
#endif
template <typename Vec, typename U, require_eigen_vector_t<Vec>* = nullptr,
          require_stan_scalar_t<U>* = nullptr>
__attribute__((always_inline)) inline void assign(Vec&& x,
                                                  U&& y,
                                                  const char* name,
                                                  index_uni idx) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                && std::is_same<std::decay_t<U>, stan::math::var_value<double>>::value) {
    constexpr bool y_is_rvalue = (std::is_lvalue_reference<U>::value == false);
    const auto* nico_data = reinterpret_cast<const std::uintptr_t*>(&x);
    if ((nico_data[0] & 1) != 0 && nico_data[0] != 1 && (y.vi_.raw() & 1) != 0 && idx.n_ >= 1
        && idx.n_ <= x.size()) {
      if constexpr (y_is_rvalue) {
        if (::nico::auto_chunking::lean_write_of_a_confirmed_row_rvalue(nico_data[0] >> 3, idx.n_ - 1, y.vi_.raw())) {
          return;
        }
      } else {
        if (::nico::auto_chunking::lean_write_of_a_confirmed_row(nico_data[0] >> 3, idx.n_ - 1, y)) {
          return;
        }
      }
    }
    //// (NicoStan v2: a plain var into Stan's own vector: Stan's own write, inline)
    if (idx.n_ >= 1 && idx.n_ <= x.size()
        && ::nico::auto_chunking::plain_write_into_stans_own_vector(x, y, idx.n_ - 1)) {
      return;
    }
    nico_assign_into_a_vector_of_var_not_lean(x, y, name, idx);
    return;
  }
#endif
  stan::math::check_range("vector[uni] assign", name, x.size(), idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                || std::is_same<std::decay_t<Vec>,
                                Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    if (::nico::auto_chunking::vector_write_is_connected(x)) {
      ::nico::auto_chunking::write_an_element_of_a_vector_of_the_model(x, y, idx.n_ - 1);
      return;
    }
    if constexpr (std::is_same<std::decay_t<Vec>,
                               Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                  && std::is_same<std::decay_t<U>, stan::math::var_value<double>>::value) {
      if ((y.vi_.raw() & 1) == 0
          && ::nico::auto_chunking::plain_write_into_stans_own_vector(
              x,
              y,
              idx.n_ - 1)) {
        return;
      }
      //// (cut RV2 e: any write plain_write declined, a handle or not, goes on as the column's does (:104), so row 0
      ////  of a cut row vector reaches the fill's arm)
      if (::nico::auto_chunking::a_handle_written_into_stans_own_vector(x,
                                                                        y,
                                                                        idx.n_ - 1)) {
        return;
      }
    }
  }
#endif
  x.coeffRef(idx.n_ - 1) = y;
}

/**
 * Assign to a non-contiguous subset of elements in a vector.
 *
 * Types:  vector[multi] <- vector
 *
 * @tparam Vec1 Eigen type with either dynamic rows or columns, but not both.
 * @tparam Vec2 Eigen type with either dynamic rows or columns, but not both.
 * @param[in] x Vector to be assigned.
 * @param[in] y Value vector.
 * @param[in] name Name of variable
 * @param[in] idx Index holding an `std::vector` of cells to assign to.
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the value size isn't the same as
 * the indexed size.
 */
template <typename Vec1, typename Vec2,
          require_all_eigen_vector_t<Vec1, Vec2>* = nullptr>
inline void assign(Vec1&& x, const Vec2& y, const char* name,
                   const index_multi& idx) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::auto_chunking::eigen_assignment_is_a_constant<std::decay_t<Vec2>>::value
                && std::is_same<stan::value_type_t<Vec2>, double>::value) {
    stan::math::check_size_match("vector[multi] assign", name, idx.ns_.size(),
                                 "right hand side", y.size());
    if (::nico::auto_chunking::write_a_vector_index(x, y, idx.ns_, name)) return;
  }
#endif
  const auto& y_ref = stan::math::to_ref(y);
  stan::math::check_size_match("vector[multi] assign", name, idx.ns_.size(),
                               "right hand side", y_ref.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::auto_chunking::write_a_vector_index(x, y_ref, idx.ns_, name)) return;
#endif
  const auto x_size = x.size();
  for (int n = 0; n < y_ref.size(); ++n) {
    stan::math::check_range("vector[multi] assign", name, x_size, idx.ns_[n]);
    x.coeffRef(idx.ns_[n] - 1) = y_ref.coeff(n);
  }
}

/**
 * Assign to a range of an Eigen vector
 *
 * Types:  vector[min_max] <- vector
 *
 * @tparam Vec1 A type with either dynamic rows or columns, but not both.
 * @tparam Vec2 A type with either dynamic rows or columns, but not both.
 * @param[in] x vector variable to be assigned.
 * @param[in] y Value vector.
 * @param[in] name Name of variable
 * @param[in] idx `index_min_max`.
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the value size isn't the same as
 * the indexed size.
 */
template <typename Vec1, typename Vec2,
          require_all_vector_t<Vec1, Vec2>* = nullptr,
          require_all_not_std_vector_t<Vec1, Vec2>* = nullptr>
inline void assign(Vec1&& x, const Vec2& y, const char* name,
                   index_min_max idx) {
  if (likely(idx.max_ >= idx.min_)) {
    stan::math::check_range("vector[min_max] min assign", name, x.size(),
                            idx.min_);
    stan::math::check_range("vector[min_max] max assign", name, x.size(),
                            idx.max_);
    const auto slice_start = idx.min_ - 1;
    const auto slice_size = idx.max_ - slice_start;
    stan::math::check_size_match("vector[min_max] assign", name, slice_size,
                                 "right hand side", y.size());
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::auto_chunking::write_a_vector_range(x, y, slice_start, slice_size)) return;
#endif
    internal::assign_impl(x.segment(slice_start, slice_size), y, name);
  } else {
    stan::math::check_size_match("vector[negative_min_max] assign", name, 0,
                                 "right hand side", y.size());
  }
}

/**
 * Assign to a tail slice of a vector
 *
 * Types:  vector[min:N] <- vector
 *
 * @tparam Vec1 A type with either dynamic rows or columns, but not both.
 * @tparam Vec2 A type with either dynamic rows or columns, but not both.
 * @param[in] x vector to be assigned to.
 * @param[in] y Value vector.
 * @param[in] name Name of variable
 * @param[in] idx An index.
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the value size isn't the same as
 * the indexed size.
 */
template <typename Vec1, typename Vec2,
          require_all_vector_t<Vec1, Vec2>* = nullptr,
          require_all_not_std_vector_t<Vec1, Vec2>* = nullptr>
inline void assign(Vec1&& x, const Vec2& y, const char* name, index_min idx) {
  stan::math::check_range("vector[min] assign", name, x.size(), idx.min_);
  stan::math::check_size_match("vector[min] assign", name,
                               x.size() - idx.min_ + 1, "right hand side",
                               y.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::auto_chunking::write_a_vector_range(x, y, idx.min_ - 1, x.size() - idx.min_ + 1)) return;
#endif
  internal::assign_impl(x.tail(x.size() - idx.min_ + 1), y, name);
}

/**
 * Assign to a head slice of the assignee vector
 *
 * Types:  vector[1:max] <- vector
 *
 * @tparam Vec1 A type with either dynamic rows or columns, but not both.
 * @tparam Vec2 A type with either dynamic rows or columns, but not both.
 * @param[in] x vector to be assigned to.
 * @param[in] y Value vector.
 * @param[in] name Name of variable
 * @param[in] idx An index.
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the value size isn't the same as
 * the indexed size.
 */
template <typename Vec1, typename Vec2,
          require_all_vector_t<Vec1, Vec2>* = nullptr,
          require_all_not_std_vector_t<Vec1, Vec2>* = nullptr>
inline void assign(Vec1&& x, const Vec2& y, const char* name, index_max idx) {
  if (likely(idx.max_ > 0)) {
    stan::math::check_range("vector[max] assign", name, x.size(), idx.max_);
    stan::math::check_size_match("vector[max] assign", name, idx.max_,
                                 "right hand side", y.size());
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::auto_chunking::write_a_vector_range(x, y, 0, idx.max_)) return;
#endif
    internal::assign_impl(x.head(idx.max_), y, name);
  } else {
    stan::math::check_size_match("vector[max < 1] assign", name, 0,
                                 "right hand side", y.size());
  }
}

/**
 * Assign a vector to another vector.
 *
 * Types:  vector[omni] <- vector
 *
 * @tparam Vec1 A type with either dynamic rows or columns, but not both.
 * @tparam Vec2 A type with either dynamic rows or columns, but not both.
 * @param[in] x vector to be assigned to.
 * @param[in] y Value vector.
 * @param[in] name Name of variable
 * @throw std::invalid_argument If the value size isn't the same as
 * the indexed size.
 */
template <typename Vec1, typename Vec2,
          require_all_vector_t<Vec1, Vec2>* = nullptr,
          require_all_not_std_vector_t<Vec1, Vec2>* = nullptr>
inline void assign(Vec1&& x, Vec2&& y, const char* name, index_omni /* idx */) {
  stan::math::check_size_match("vector[omni] assign", name, x.size(),
                               "right hand side", y.size());
  internal::assign_impl(x, std::forward<Vec2>(y), name);
}

/**
 * Assign a row vector to a row of an eigen matrix.
 *
 * Types:  mat[uni] = row_vector
 *
 * @tparam Mat A type with dynamic rows and columns.
 * @tparam RowVec A type with dynamic columns and a compile time rows equal
 * to 1.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value row vector.
 * @param[in] name Name of variable
 * @param[in] idx An index holding the row to be assigned to.
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the number of columns in the row
 * vector and matrix do not match.
 */
template <typename Mat, typename RowVec,
          require_dense_dynamic_t<Mat>* = nullptr,
          require_row_vector_t<RowVec>* = nullptr>
inline void assign(Mat&& x, const RowVec& y, const char* name, index_uni idx) {
  stan::math::check_range("matrix[uni] assign row", name, x.rows(), idx.n_);
  stan::math::check_size_match("matrix[uni] assign columns", name, x.cols(),
                               "right hand side size", y.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::auto_chunking::row_is_held(x, y, idx.n_ - 1)) return;
#endif
  internal::assign_impl(x.row(idx.n_ - 1), y, name);
}

#ifdef NICOSTAN_AUTO_CHUNKING
template <typename Vec>
inline stan::math::var_value<double> nico_read_vec_elem(const Vec& y,
                                                        Eigen::Index j) {
  if constexpr (std::is_same<std::decay_t<Vec>,
                             Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    using nico_rvst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
    const auto& sy = reinterpret_cast<const nico_rvst_t&>(y);
    if (sy.nico_holds_an_operation()) {
      return ::nico::auto_chunking::element_of_a_held_vector(y, j);
    }
  } else if constexpr (std::is_same<std::decay_t<Vec>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    using nico_vst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
    const auto& sy = reinterpret_cast<const nico_vst_t&>(y);
    if (sy.nico_holds_an_operation()) {
      return ::nico::auto_chunking::element_of_a_held_vector(y, j);
    }
  }
  return stan::math::var_value<double>(y.coeff(j));
}

template <typename V>
inline bool nico_vec_is_held(const V& v) {
  using TV = std::decay_t<V>;
  if constexpr (std::is_same<TV, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    using nico_vst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
    const auto& st = reinterpret_cast<const nico_vst_t&>(v);
    return st.nico_holds_an_operation() || st.nico_waits();
  } else if constexpr (std::is_same<TV, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    using nico_rst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, Eigen::RowMajor>;
    const auto& st = reinterpret_cast<const nico_rst_t&>(v);
    return st.nico_holds_an_operation() || st.nico_waits();
  } else {
    return false;
  }
}

inline bool nico_storage_is_gp_tagged(
    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& st) {
  return st.nico_in_columns()
         && st.cols() > 0
         && (st.nico_operation_of_the_column(0) & (std::uintptr_t{1} << 50)) != 0;
}

inline bool nico_promote_gp_matrix_to_held_columns(
    Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x) {
  Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx
      = reinterpret_cast<
          Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
  if (!nico_storage_is_gp_tagged(sx)) {
    return false;
  }
  const Eigen::Index R = x.rows();
  const Eigen::Index C = x.cols();
  if (R <= 0 || C <= 0) {
    return false;
  }
  std::uintptr_t* const col_ops = ::nico::auto_chunking::pointers_kept_for_a_read<std::uintptr_t>(
      static_cast<long>(C));
  for (Eigen::Index j = 0; j < C; j++) {
    const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
        = ::nico::auto_chunking::column_of_a_matrix(
            x,
            j);
    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>& sc
        = reinterpret_cast<
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_j);
    if (!sc.nico_holds_an_operation()) {
      return false;
    }
    const std::uintptr_t op_j = sc.nico_operation();
    ::nico::auto_chunking::operation_is_shared(op_j);
    col_ops[j] = op_j;
  }
  sx.nico_wait(
      R,
      C);
  for (Eigen::Index j = 0; j < C; j++) {
    sx.nico_hold_the_column(
        j,
        col_ops[j]);
  }
  return true;
}

inline bool nico_lift_plain_matrix_to_columns(
    Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x) {
  Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx
      = reinterpret_cast<
          Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
  if (nico_storage_is_gp_tagged(sx)) {
    return false;
  }
  if (sx.nico_in_columns()) {
    return true;
  }
  if (sx.nico_in_rows() || !::nico::auto_chunking::buffers_go_on_the_arena()) {
    return false;
  }
  const Eigen::Index R = x.rows();
  const Eigen::Index C = x.cols();
  if (R <= 0 || C <= 0 || !::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
    return false;
  }
  const stan::math::var_value<double>* src = x.data();
  if (src == nullptr) return false;
  const long total = static_cast<long>(R) * static_cast<long>(C);
  const stan::math::var_value<double>* base = src;
  if (!::nico::auto_chunking::vars_are_deserializer_parameters(src, total)) {
    stan::math::var_value<double>* kept
        = ::nico::auto_chunking::vars_kept_for_a_read(static_cast<long>(total));
    std::memcpy(static_cast<void*>(kept), static_cast<const void*>(src),
                static_cast<std::size_t>(total) * sizeof(stan::math::var_value<double>));
    base = kept;
  }
  sx.nico_wait(R, C);
  for (Eigen::Index j = 0; j < C; j++) {
    sx.nico_hold_the_column(
        j, ::nico::auto_chunking::hold_a_read_of_the_parameters(base + j * R, R, 1));
  }
  return true;
}

inline bool nico_lift_plain_matrix_to_rows(
    Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x) {
  using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
  auto& sx = reinterpret_cast<nico_mst_t&>(x);
  if (sx.nico_in_rows()) return true;
  if (sx.nico_in_columns() || !::nico::auto_chunking::buffers_go_on_the_arena()) {
    return false;
  }
  const Eigen::Index R = x.rows();
  const Eigen::Index C = x.cols();
  if (R <= 0 || C <= 0 || !::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
    return false;
  }
  const stan::math::var_value<double>* src = x.data();
  if (src == nullptr) return false;
  const long total = static_cast<long>(R) * static_cast<long>(C);
  const stan::math::var_value<double>* base = src;
  if (!::nico::auto_chunking::vars_are_deserializer_parameters(src, total)) {
    stan::math::var_value<double>* kept
        = ::nico::auto_chunking::vars_kept_for_a_read(static_cast<long>(total));
    std::memcpy(static_cast<void*>(kept), static_cast<const void*>(src),
                static_cast<std::size_t>(total) * sizeof(stan::math::var_value<double>));
    base = kept;
  }
  sx.nico_wait_in_rows(R, C);
  for (Eigen::Index i = 0; i < R; i++) {
    sx.nico_hold_the_row(
        i, ::nico::auto_chunking::hold_a_read_of_the_parameters(base + i, C, R));
  }
  return true;
}

template <typename Mat2>
inline bool nico_assign_matrix_block(
    Eigen::Matrix<stan::math::var_value<double>, -1, -1>& x,
    const Mat2& y,
    const Eigen::Index row_start,
    const Eigen::Index row_count,
    const Eigen::Index col_start,
    const Eigen::Index col_count) {
  if (!::nico::auto_chunking::buffers_go_on_the_arena() || row_count <= 0 || col_count <= 0) {
    return false;
  }
  const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx
      = reinterpret_cast<
          const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
  if (nico_storage_is_gp_tagged(sx)) {
    if (!nico_promote_gp_matrix_to_held_columns(x)) {
      return false;
    }
  }
  if constexpr (std::is_same<std::decay_t<Mat2>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sy
        = reinterpret_cast<
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(y);
    if (!sx.nico_in_rows() && !sx.nico_in_columns()) {
      if (sy.nico_in_rows()) {
        (void)nico_lift_plain_matrix_to_rows(x);
      } else if (sy.nico_in_columns()) {
        (void)nico_lift_plain_matrix_to_columns(x);
      }
    }
    if (sx.nico_in_rows()) {
      bool all_y_rows_held = sy.nico_in_rows();
      if (all_y_rows_held) {
        for (Eigen::Index r = 0; r < row_count; r++) {
          if (sy.nico_operation_of_the_row(r) == 0) { all_y_rows_held = false; break; }
        }
      }
      if (col_start == 0 && col_count == x.cols() && all_y_rows_held) {
        if (!::nico::auto_chunking::row_is_held(
                x, ::nico::auto_chunking::row_of_a_matrix(y, 0), row_start)) {
          return false;
        }
        for (Eigen::Index r = 1; r < row_count; r++) {
          ::nico::auto_chunking::row_is_held(
              x, ::nico::auto_chunking::row_of_a_matrix(y, r), row_start + r);
        }
        return true;
      }
      auto x_row0 = ::nico::auto_chunking::row_of_a_matrix(x, row_start);
      bool ok0 = false;
      if (all_y_rows_held) {
        auto y_row0 = ::nico::auto_chunking::row_of_a_matrix(y, 0);
        ok0 = ::nico::auto_chunking::write_a_vector_range(x_row0, y_row0, col_start, col_count);
      } else {
        ok0 = ::nico::auto_chunking::write_a_vector_range(x_row0, y.row(0), col_start, col_count);
      }
      if (!ok0 || !::nico::auto_chunking::row_is_held(x, x_row0, row_start)) return false;
      for (Eigen::Index r = 1; r < row_count; r++) {
        auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, row_start + r);
        bool okr = false;
        if (all_y_rows_held) {
          auto y_row = ::nico::auto_chunking::row_of_a_matrix(y, r);
          okr = ::nico::auto_chunking::write_a_vector_range(x_row, y_row, col_start, col_count);
        } else {
          okr = ::nico::auto_chunking::write_a_vector_range(x_row, y.row(r), col_start, col_count);
        }
        if (okr) ::nico::auto_chunking::row_is_held(x, x_row, row_start + r);
      }
      return true;
    }
    bool all_y_cols_held = sy.nico_in_columns();
    if (all_y_cols_held && !nico_storage_is_gp_tagged(sy)) {
      for (Eigen::Index j = 0; j < col_count; j++) {
        if (sy.nico_operation_of_the_column(j) == 0) {
          all_y_cols_held = false;
          break;
        }
      }
    }
    if (row_start == 0 && row_count == x.rows() && all_y_cols_held) {
      if (!::nico::auto_chunking::column_is_held(
              x, ::nico::auto_chunking::column_of_a_matrix(y, 0), col_start)) {
        return false;
      }
      for (Eigen::Index j = 1; j < col_count; j++) {
        ::nico::auto_chunking::column_is_held(
            x, ::nico::auto_chunking::column_of_a_matrix(y, j), col_start + j);
      }
      return true;
    }
    if (!sx.nico_in_columns()) return false;
    auto x_col0 = ::nico::auto_chunking::column_of_a_matrix(x, col_start);
    bool ok0 = false;
    if (all_y_cols_held) {
      auto y_col0 = ::nico::auto_chunking::column_of_a_matrix(y, 0);
      ok0 = ::nico::auto_chunking::write_a_vector_range(x_col0, y_col0, row_start, row_count);
    } else {
      ok0 = ::nico::auto_chunking::write_a_vector_range(x_col0, y.col(0), row_start, row_count);
    }
    if (!ok0 || !::nico::auto_chunking::column_is_held(x, x_col0, col_start)) return false;
    for (Eigen::Index j = 1; j < col_count; j++) {
      auto x_col = ::nico::auto_chunking::column_of_a_matrix(x, col_start + j);
      bool okj = false;
      if (all_y_cols_held) {
        auto y_col = ::nico::auto_chunking::column_of_a_matrix(y, j);
        okj = ::nico::auto_chunking::write_a_vector_range(x_col, y_col, row_start, row_count);
      } else {
        okj = ::nico::auto_chunking::write_a_vector_range(x_col, y.col(j), row_start, row_count);
      }
      if (okj) ::nico::auto_chunking::column_is_held(x, x_col, col_start + j);
    }
    return true;
  } else if constexpr (stan::is_eigen<std::decay_t<Mat2>>::value
                       && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                           || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
    const auto& y_ref = stan::math::to_ref(y);
    if (sx.nico_in_rows()) {
      auto x_row0 = ::nico::auto_chunking::row_of_a_matrix(x, row_start);
      if (!::nico::auto_chunking::write_a_vector_range(x_row0, y_ref.row(0), col_start, col_count)) {
        return false;
      }
      if (!::nico::auto_chunking::row_is_held(x, x_row0, row_start)) return false;
      for (Eigen::Index r = 1; r < row_count; r++) {
        auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, row_start + r);
        if (::nico::auto_chunking::write_a_vector_range(x_row, y_ref.row(r), col_start, col_count)) {
          ::nico::auto_chunking::row_is_held(x, x_row, row_start + r);
        }
      }
      return true;
    }
    if (!sx.nico_in_columns()) return false;
    auto x_col0 = ::nico::auto_chunking::column_of_a_matrix(x, col_start);
    if (!::nico::auto_chunking::write_a_vector_range(x_col0, y_ref.col(0), row_start, row_count)) {
      return false;
    }
    if (!::nico::auto_chunking::column_is_held(x, x_col0, col_start)) return false;
    for (Eigen::Index j = 1; j < col_count; j++) {
      auto x_col = ::nico::auto_chunking::column_of_a_matrix(x, col_start + j);
      if (::nico::auto_chunking::write_a_vector_range(x_col, y_ref.col(j), row_start, row_count)) {
        ::nico::auto_chunking::column_is_held(x, x_col, col_start + j);
      }
    }
    return true;
  } else {
    return false;
  }
}
#endif

/**
 * Assign to a non-contiguous subset of a matrice's rows.
 *
 * Types:  mat[multi] = mat
 *
 * @tparam Mat An Eigen type with dynamic rows and columns.
 * @tparam Mat2 An Eigen type with dynamic rows and columns.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] idx multi index
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2,
          require_all_eigen_dense_dynamic_t<Mat1, Mat2>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name,
                   const index_multi& idx) {
  const auto& y_ref = stan::math::to_ref(y);
  stan::math::check_size_match("matrix[multi] assign rows", name,
                               idx.ns_.size(), "right hand side rows",
                               y.rows());
  stan::math::check_size_match("matrix[multi] assign columns", name, x.cols(),
                               "right hand side columns", y.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                    || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
    using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx
        = reinterpret_cast<
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
    const long nico_r = static_cast<long>(idx.ns_.size());
    if (!nico_storage_is_gp_tagged(sx)
        && nico_r > 0
        && x.cols() > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      bool y_in_cols = false;
      bool y_in_rows = false;
      if constexpr (std::is_same<std::decay_t<Mat2>,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        const auto& sy = reinterpret_cast<const nico_mst_t&>(y);
        y_in_cols = sy.nico_in_columns();
        y_in_rows = sy.nico_in_rows();
        if (!sx.nico_in_columns() && !sx.nico_in_rows()) {
          if (y_in_cols) {
            (void)nico_lift_plain_matrix_to_columns(x);
          } else if (y_in_rows) {
            (void)nico_lift_plain_matrix_to_rows(x);
          }
        }
        if (sx.nico_in_rows() && y_in_rows) {
          bool all_y_rows_held = true;
          for (Eigen::Index i = 0; i < y.rows(); i++) {
            if (sy.nico_operation_of_the_row(i) == 0) { all_y_rows_held = false; break; }
          }
          if (all_y_rows_held) {
            for (int i = 0; i < idx.ns_.size(); i++) {
              stan::math::check_range("matrix[multi] assign row", name, x.rows(), idx.ns_[i]);
            }
            if (::nico::auto_chunking::row_is_held(
                    x, ::nico::auto_chunking::row_of_a_matrix(y, 0), idx.ns_[0] - 1)) {
              for (int i = 1; i < static_cast<int>(idx.ns_.size()); i++) {
                ::nico::auto_chunking::row_is_held(
                    x, ::nico::auto_chunking::row_of_a_matrix(y, i), idx.ns_[i] - 1);
              }
              return;
            }
          }
        }
      }
      if (sx.nico_in_columns()) {
        if constexpr (std::is_same<std::decay_t<Mat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          if (y_in_cols) {
            const auto& sy = reinterpret_cast<const nico_mst_t&>(y);
            bool all_y_held = true;
            for (Eigen::Index j = 0; j < x.cols(); j++) {
              if (sy.nico_operation_of_the_column(j) == 0) { all_y_held = false; break; }
            }
            if (all_y_held) {
              for (int i = 0; i < idx.ns_.size(); i++) {
                stan::math::check_range("matrix[multi] assign row", name, x.rows(), idx.ns_[i]);
              }
              bool ok = ::nico::auto_chunking::write_a_matrix_column_index(
                  x, ::nico::auto_chunking::column_of_a_matrix(y, 0), idx.ns_, 0, name);
              if (ok) {
                for (Eigen::Index j = 1; j < x.cols(); j++) {
                  ::nico::auto_chunking::write_a_matrix_column_index(
                      x, ::nico::auto_chunking::column_of_a_matrix(y, j), idx.ns_, j, name);
                }
                return;
              }
            }
          }
        }
        if (!y_in_cols && !y_in_rows) {
          for (int i = 0; i < idx.ns_.size(); i++) {
            stan::math::check_range("matrix[multi] assign row", name, x.rows(), idx.ns_[i]);
          }
          bool all_ok = true;
          for (Eigen::Index j = 0; j < x.cols(); j++) {
            if (!::nico::auto_chunking::write_a_matrix_column_index(
                    x, y_ref.col(j), idx.ns_, j, name)) {
              all_ok = false;
              break;
            }
          }
          if (all_ok) return;
        }
      }
      if (sx.nico_in_rows() && !y_in_cols && !y_in_rows && x.cols() > 0) {
        for (int i = 0; i < idx.ns_.size(); i++) {
          stan::math::check_range("matrix[multi] assign row", name, x.rows(), idx.ns_[i]);
        }
        bool all_ok = true;
        for (int i = 0; i < static_cast<int>(idx.ns_.size()); i++) {
          auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, idx.ns_[i] - 1);
          if (!(::nico::auto_chunking::write_a_vector_range(x_row, y_ref.row(i), 0, x.cols())
                && ::nico::auto_chunking::row_is_held(x, x_row, idx.ns_[i] - 1))) {
            all_ok = false;
            break;
          }
        }
        if (all_ok) return;
      }
    }
  }
#endif
  for (int i = 0; i < idx.ns_.size(); ++i) {
    const int n = idx.ns_[i];
    stan::math::check_range("matrix[multi] assign row", name, x.rows(), n);
    x.row(n - 1) = y_ref.row(i);
  }
}

/**
 * Assign a matrix to another matrix
 *
 * Types:  mat[omni] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type with dynamic rows and columns.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2,
          require_all_dense_dynamic_t<Mat1, Mat2>* = nullptr>
inline void assign(Mat1&& x, Mat2&& y, const char* name, index_omni /* idx */) {
  stan::math::check_size_match("matrix[omni] assign rows", name, x.rows(),
                               "right hand side rows", y.rows());
  stan::math::check_size_match("matrix[omni] assign columns", name, x.cols(),
                               "right hand side columns", y.cols());
  internal::assign_impl(x, std::forward<Mat2>(y), name);
}

/**
 * Assign a matrix to the bottom rows of the assignee matrix.
 *
 * Types:  mat[min] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type with dynamic rows and columns.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] idx min index
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2,
          require_dense_dynamic_t<Mat1>* = nullptr,
          require_matrix_t<Mat2>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name, index_min idx) {
  const auto row_size = x.rows() - (idx.min_ - 1);
  stan::math::check_range("matrix[min] assign row", name, x.rows(), idx.min_);
  stan::math::check_size_match("matrix[min] assign rows", name, row_size,
                               "right hand side rows", y.rows());
  stan::math::check_size_match("matrix[min] assign columns", name, x.cols(),
                               "right hand side columns", y.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && stan::is_eigen<std::decay_t<Mat2>>::value
                && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                    || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
    if (nico_assign_matrix_block(x, y, idx.min_ - 1, row_size, 0, x.cols())) return;
  }
#endif
  internal::assign_impl(x.bottomRows(row_size), y, name);
}

/**
 * Assign a matrix to the top rows of the assignee matrix.
 *
 * Types:  mat[max] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type with dynamic rows and columns.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] idx max index
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2,
          require_dense_dynamic_t<Mat1>* = nullptr,
          require_matrix_t<Mat2>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name, index_max idx) {
  stan::math::check_size_match("matrix[max] assign columns", name, x.cols(),
                               "right hand side columns", y.cols());
  if (likely(idx.max_ > 0)) {
    stan::math::check_range("matrix[max] assign row", name, x.rows(), idx.max_);
    stan::math::check_size_match("matrix[max] assign rows", name, idx.max_,
                                 "right hand side rows", y.rows());
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<std::decay_t<Mat1>,
                               Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                  && stan::is_eigen<std::decay_t<Mat2>>::value
                  && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                      || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
      if (nico_assign_matrix_block(x, y, 0, idx.max_, 0, x.cols())) return;
    }
#endif
    internal::assign_impl(x.topRows(idx.max_), y, name);
  } else {
    stan::math::check_size_match("matrix[max < 1] assign rows", name, 0,
                                 "right hand side rows", y.rows());
  }
}

/**
 * Assign a matrix to a range of rows of the assignee matrix.
 *
 * Types:  mat[min_max] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type with dynamic rows and columns.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] idx An index for a min_max range of rows
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2,
          require_dense_dynamic_t<Mat1>* = nullptr,
          require_matrix_t<Mat2>* = nullptr>
inline void assign(Mat1&& x, Mat2&& y, const char* name, index_min_max idx) {
  stan::math::check_size_match("matrix[min_max] assign columns", name, x.cols(),
                               "right hand side columns", y.cols());
  if (likely(idx.max_ >= idx.min_)) {
    stan::math::check_range("matrix[min_max] min row indexing", name, x.rows(),
                            idx.min_);
    stan::math::check_range("matrix[min_max] max row indexing", name, x.rows(),
                            idx.max_);
    const auto row_size = idx.max_ - idx.min_ + 1;
    stan::math::check_size_match("matrix[min_max] assign rows", name, row_size,
                                 "right hand side rows", y.rows());
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<std::decay_t<Mat1>,
                               Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                  && stan::is_eigen<std::decay_t<Mat2>>::value
                  && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                      || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
      if (nico_assign_matrix_block(x, y, idx.min_ - 1, row_size, 0, x.cols())) return;
    }
#endif
    internal::assign_impl(x.middleRows(idx.min_ - 1, row_size), y, name);
  } else {
    stan::math::check_size_match("matrix[negative_min_max] assign rows", name,
                                 0, "right hand side", y.rows());
  }
}

/**
 * Assign to a block of an Eigen matrix.
 *
 * Types:  mat[min_max, min_max] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type with dynamic rows and columns.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Matrix variable to assign from.
 * @param[in] name Name of variable
 * @param[in] row_idx min_max index for selecting rows
 * @param[in] col_idx min_max index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2,
          require_dense_dynamic_t<Mat1>* = nullptr>
inline void assign(Mat1&& x, Mat2&& y, const char* name, index_min_max row_idx,
                   index_min_max col_idx) {
  if (likely((row_idx.max_ >= row_idx.min_)
             && (col_idx.max_ >= col_idx.min_))) {
    stan::math::check_range("matrix[min_max, min_max] assign min row", name,
                            x.rows(), row_idx.min_);

    stan::math::check_range("matrix[min_max, min_max] assign min column", name,
                            x.cols(), col_idx.min_);
    stan::math::check_range("matrix[min_max, min_max] assign max row", name,
                            x.rows(), row_idx.max_);
    stan::math::check_range("matrix[min_max, min_max] assign max column", name,
                            x.cols(), col_idx.max_);
    auto row_size = row_idx.max_ - (row_idx.min_ - 1);
    auto col_size = col_idx.max_ - (col_idx.min_ - 1);
    stan::math::check_size_match("matrix[min_max, min_max] assign rows", name,
                                 row_size, "right hand side rows", y.rows());
    stan::math::check_size_match("matrix[min_max, min_max] assign columns",
                                 name, col_size, "right hand side columns",
                                 y.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<std::decay_t<Mat1>,
                               Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                  && stan::is_eigen<std::decay_t<Mat2>>::value
                  && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                      || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
      if (nico_assign_matrix_block(x, y, row_idx.min_ - 1, row_size,
                                   col_idx.min_ - 1, col_size)) return;
    }
#endif
    internal::assign_impl(
        x.block(row_idx.min_ - 1, col_idx.min_ - 1, row_size, col_size), y,
        name);
  } else {
    // Check the indexing is valid but don't actually do assignment
    if (row_idx.max_ >= row_idx.min_) {
      stan::math::check_range(
          "matrix[min_max, negative_min_max] assign min row", name, x.rows(),
          row_idx.min_);
      stan::math::check_range(
          "matrix[min_max, negative_min_max] assign max row", name, x.rows(),
          row_idx.max_);
      stan::math::check_size_match("matrix[min_max, negative_min_max] assign",
                                   name, 0, "right hand side columns",
                                   y.cols());

    } else if (col_idx.max_ >= col_idx.min_) {
      stan::math::check_range(
          "matrix[negative_min_max, min_max] assign min column", name, x.cols(),
          col_idx.min_);
      stan::math::check_range(
          "matrix[negative_min_max, min_max] assign max column", name, x.cols(),
          col_idx.max_);
      stan::math::check_size_match("matrix[min_max, min_max] assign rows", name,
                                   0, "right hand side", y.rows());
    } else {
      stan::math::check_size_match(
          "matrix[negative_min_max, negative_min_max] assign rows", name, 0,
          "right hand side", y.rows());
      stan::math::check_size_match(
          "matrix[negative_min_max, negative_min_max] assign cols", name, 0,
          "right hand side", y.cols());
    }
  }
}

/**
 * Assign to a cell of an Eigen Matrix.
 *
 * Types:  mat[single, single] = scalar
 *
 * @tparam Mat Eigen type with dynamic rows and columns.
 * @tparam U Scalar type.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value scalar.
 * @param[in] name Name of variable
 * @param[in] row_idx uni index for selecting rows
 * @param[in] col_idx uni index for selecting columns
 * @throw std::out_of_range If either of the indices are out of bounds.
 */
template <typename Mat, typename U,
          require_eigen_dense_dynamic_t<Mat>* = nullptr>
__attribute__((always_inline)) inline void assign(
    Mat&& x, const U& y, const char* name, index_uni row_idx, index_uni col_idx) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && (std::is_same<std::decay_t<U>, stan::math::var_value<double>>::value
                    || std::is_arithmetic<std::decay_t<U>>::value)) {
    const std::uintptr_t nico_bits = *reinterpret_cast<const std::uintptr_t*>(&x);
    //// (cut TP1c: the (1, 1) write of a matrix of more elements than a chunk goes on to
    ////  matrix_element_is_written, where a fill of all its elements is armed as a collapse)
    if ((nico_bits & 5) == 0 && nico_bits != 0 && row_idx.n_ >= 1 && row_idx.n_ <= x.rows()
        && col_idx.n_ >= 1 && col_idx.n_ <= x.cols()
        && !(row_idx.n_ == 1 && col_idx.n_ == 1
             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.rows() * x.cols())))) {
      auto* ptr = reinterpret_cast<stan::math::var_value<double>*>(
          nico_bits & ~static_cast<std::uintptr_t>(2));
      ptr[(row_idx.n_ - 1) + (col_idx.n_ - 1) * x.rows()] = y;
      return;
    }
  }
#endif
  stan::math::check_range("matrix[uni,uni] assign row", name, x.rows(),
                          row_idx.n_);
  stan::math::check_range("matrix[uni,uni] assign column", name, x.cols(),
                          col_idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (::nico::auto_chunking::matrix_element_is_written(x, y, row_idx.n_ - 1, col_idx.n_ - 1)) return;
  }
#endif
  x.coeffRef(row_idx.n_ - 1, col_idx.n_ - 1) = y;
}

/**
 * Assign multiple possibly unordered cells of row vector to a row of an eigen
 * matrix.
 *
 * Types:  mat[uni, multi] = row_vector
 *
 * @tparam Mat1 Eigen type with dynamic rows and columns.
 * @tparam Vec Eigen type with dynamic columns and compile time rows of 1.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Row vector.
 * @param[in] name Name of variable
 * @param[in] row_idx uni index for selecting rows
 * @param[in] col_idx multi index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and value matrix do not match.
 */
template <typename Mat1, typename Vec,
          require_eigen_dense_dynamic_t<Mat1>* = nullptr,
          require_eigen_row_vector_t<Vec>* = nullptr>
inline void assign(Mat1&& x, const Vec& y, const char* name, index_uni row_idx,
                   const index_multi& col_idx) {
  const auto& y_ref = stan::math::to_ref(y);
  stan::math::check_range("matrix[uni, multi] assign row", name, x.rows(),
                          row_idx.n_);
  stan::math::check_size_match("matrix[uni, multi] assign", name,
                               col_idx.ns_.size(), "right hand side",
                               y_ref.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx
        = reinterpret_cast<
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
    if (!nico_storage_is_gp_tagged(sx)
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      if (!sx.nico_in_rows() && !sx.nico_in_columns()
          && nico_vec_is_held(y_ref)) {
        (void)nico_lift_plain_matrix_to_rows(x);
      }
      if (sx.nico_in_rows()
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(col_idx.ns_.size()))) {
        auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, row_idx.n_ - 1);
        if (::nico::auto_chunking::write_a_vector_index(x_row, y_ref, col_idx.ns_, name)
            && ::nico::auto_chunking::row_is_held(x, x_row, row_idx.n_ - 1)) {
          return;
        }
      }
      if (sx.nico_in_columns() || sx.nico_in_rows()) {
        for (int i = 0; i < static_cast<int>(col_idx.ns_.size()); i++) {
          stan::math::check_range("matrix[uni, multi] assign column", name, x.cols(),
                                  col_idx.ns_[i]);
        }
        bool all_ok = true;
        for (int i = 0; i < static_cast<int>(col_idx.ns_.size()); i++) {
          if (!::nico::auto_chunking::matrix_element_is_written(
                  x, nico_read_vec_elem(y_ref, i), row_idx.n_ - 1, col_idx.ns_[i] - 1)) {
            all_ok = false;
            break;
          }
        }
        if (all_ok) return;
      }
    }
  }
#endif
  for (int i = 0; i < col_idx.ns_.size(); ++i) {
    stan::math::check_range("matrix[uni, multi] assign column", name, x.cols(),
                            col_idx.ns_[i]);
    x.coeffRef(row_idx.n_ - 1, col_idx.ns_[i] - 1) = y_ref.coeff(i);
  }
}

/**
 * Assign to multiple possibly unordered cell's of a matrix from an input
 * matrix.
 *
 * Types:  mat[multi, multi] = mat
 *
 * @tparam Mat1 Eigen type with dynamic rows and columns.
 * @tparam Mat2 Eigen type with dynamic rows and columns.
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] row_idx multi index for selecting rows
 * @param[in] col_idx multi index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and value matrix do not match.
 */
template <typename Mat1, typename Mat2,
          require_all_eigen_dense_dynamic_t<Mat1, Mat2>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name,
                   const index_multi& row_idx, const index_multi& col_idx) {
  const auto& y_ref = stan::math::to_ref(y);
  stan::math::check_size_match("matrix[multi,multi] assign rows", name,
                               row_idx.ns_.size(), "right hand side rows",
                               y_ref.rows());
  stan::math::check_size_match("matrix[multi,multi] assign columns", name,
                               col_idx.ns_.size(), "right hand side columns",
                               y_ref.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
    const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& sx
        = reinterpret_cast<
            const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(x);
    const int n_cols = static_cast<int>(col_idx.ns_.size());
    const int n_rows = static_cast<int>(row_idx.ns_.size());
    if (!nico_storage_is_gp_tagged(sx)
        && n_cols > 0
        && n_rows > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      if constexpr (std::is_same<std::decay_t<Mat2>,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        const auto& sy = reinterpret_cast<const nico_mst_t&>(y);
        if (!sx.nico_in_columns() && !sx.nico_in_rows()) {
          if (sy.nico_in_columns()) {
            (void)nico_lift_plain_matrix_to_columns(x);
          } else if (sy.nico_in_rows()) {
            (void)nico_lift_plain_matrix_to_rows(x);
          }
        }
      }
      if (sx.nico_in_rows()) {
        for (int i = 0; i < n_rows; i++) {
          stan::math::check_range("matrix[multi,multi] assign row", name, x.rows(),
                                  row_idx.ns_[i]);
        }
        bool all_ok = true;
        for (int i = 0; i < n_rows; i++) {
          auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, row_idx.ns_[i] - 1);
          bool okr = false;
          if constexpr (std::is_same<std::decay_t<Mat2>,
                                     Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            auto y_row = ::nico::auto_chunking::row_of_a_matrix(y, i);
            okr = ::nico::auto_chunking::write_a_vector_index(x_row, y_row, col_idx.ns_, name);
          } else {
            okr = ::nico::auto_chunking::write_a_vector_index(x_row, y_ref.row(i), col_idx.ns_, name);
          }
          if (!okr || !::nico::auto_chunking::row_is_held(x, x_row, row_idx.ns_[i] - 1)) {
            all_ok = false;
            break;
          }
        }
        if (all_ok) return;
      }
    }
    if (sx.nico_in_columns()
        && !nico_storage_is_gp_tagged(sx)
        && n_cols > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      for (int j = 0; j < n_cols; j++) {
        stan::math::check_range("matrix[multi,multi] assign column", name, x.cols(),
                                col_idx.ns_[j]);
      }
      bool all_ok = true;
      for (int j = 0; j < n_cols; j++) {
        if constexpr (std::is_same<std::decay_t<Mat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto y_col = ::nico::auto_chunking::column_of_a_matrix(y, j);
          if (!::nico::auto_chunking::write_a_matrix_column_index(
                  x, y_col, row_idx.ns_, col_idx.ns_[j] - 1, name)) {
            all_ok = false;
            break;
          }
        } else {
          if (!::nico::auto_chunking::write_a_matrix_column_index(
                  x, y_ref.col(j), row_idx.ns_, col_idx.ns_[j] - 1, name)) {
            all_ok = false;
            break;
          }
        }
      }
      if (all_ok) return;
    }
  }
#endif
  for (int j = 0; j < y_ref.cols(); ++j) {
    const int n = col_idx.ns_[j];
    stan::math::check_range("matrix[multi,multi] assign column", name, x.cols(),
                            n);
    for (int i = 0; i < y_ref.rows(); ++i) {
      const int m = row_idx.ns_[i];
      stan::math::check_range("matrix[multi,multi] assign row", name, x.rows(),
                              m);
      x.coeffRef(m - 1, n - 1) = y_ref.coeff(i, j);
    }
  }
}

/**
 * Assign to any rows of a single column of a matrix.
 *
 * Types:  mat[Idx, uni] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type that's assignable to the indexed matrix.
 * @tparam Idx The row index type
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Matrix variable to assign from.
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows
 * @param[in] col_idx uni index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2, typename Idx,
          require_dense_dynamic_t<Mat1>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name,
                   const Idx& row_idx, index_uni col_idx) {
  stan::math::check_range("matrix[..., uni] assign column", name, x.cols(),
                          col_idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<Idx>, index_omni>::value) {
    if (::nico::auto_chunking::column_is_held(x, y, col_idx.n_ - 1)) return;
  }
  if constexpr (std::is_same<std::decay_t<Idx>, index_multi>::value) {
    if (::nico::auto_chunking::write_a_matrix_column_index(x, y, row_idx.ns_, col_idx.n_ - 1, name)) return;
  }
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && (std::is_same<std::decay_t<Idx>, index_min_max>::value
                    || std::is_same<std::decay_t<Idx>, index_min>::value
                    || std::is_same<std::decay_t<Idx>, index_max>::value)) {
    using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
    const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
    if (!sx.nico_in_columns() && !sx.nico_in_rows()
        && ::nico::auto_chunking::buffers_go_on_the_arena()
        && nico_vec_is_held(y)) {
      (void)nico_lift_plain_matrix_to_columns(x);
    }
    if (sx.nico_in_columns()
        && !nico_storage_is_gp_tagged(sx)
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      Eigen::Index slice_start = 0;
      Eigen::Index slice_size = 0;
      bool non_empty = true;
      if constexpr (std::is_same<std::decay_t<Idx>, index_min_max>::value) {
        if (likely(row_idx.max_ >= row_idx.min_)) {
          stan::math::check_range("vector[min_max] min assign", name, x.rows(), row_idx.min_);
          stan::math::check_range("vector[min_max] max assign", name, x.rows(), row_idx.max_);
          slice_start = row_idx.min_ - 1;
          slice_size = row_idx.max_ - slice_start;
        } else {
          non_empty = false;
        }
      } else if constexpr (std::is_same<std::decay_t<Idx>, index_min>::value) {
        stan::math::check_range("vector[min] assign", name, x.rows(), row_idx.min_);
        slice_start = row_idx.min_ - 1;
        slice_size = x.rows() - slice_start;
      } else {
        if (likely(row_idx.max_ > 0)) {
          stan::math::check_range("vector[max] assign", name, x.rows(), row_idx.max_);
          slice_start = 0;
          slice_size = row_idx.max_;
        } else {
          non_empty = false;
        }
      }
      stan::math::check_size_match("matrix[..., uni] assign rows", name, slice_size,
                                   "right hand side", y.size());
      if (!non_empty) return;
      auto x_col = ::nico::auto_chunking::column_of_a_matrix(x, col_idx.n_ - 1);
      if (::nico::auto_chunking::write_a_vector_range(x_col, y, slice_start, slice_size)
          && ::nico::auto_chunking::column_is_held(x, x_col, col_idx.n_ - 1)) {
        return;
      }
    }
  }
#endif
  assign(x.col(col_idx.n_ - 1), y, name, row_idx);
}

/**
 * Assign to a non-contiguous set of columns of a matrix.
 *
 * Types:  mat[Idx, multi] = mat
 *
 * @tparam Mat1 Eigen type with dynamic rows and columns.
 * @tparam Mat2 Eigen type
 * @tparam Idx The row index type
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows
 * @param[in] col_idx multi index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and value matrix do not match.
 */
template <typename Mat1, typename Mat2, typename Idx,
          require_eigen_dense_dynamic_t<Mat1>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name,
                   const Idx& row_idx, const index_multi& col_idx) {
  const auto& y_ref = stan::math::to_ref(y);
  stan::math::check_size_match("matrix[..., multi] assign column sizes", name,
                               col_idx.ns_.size(), "right hand side columns",
                               y_ref.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<Mat2>,
                                Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                && std::is_same<std::decay_t<Idx>, index_omni>::value) {
    using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
    const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
    const auto& sy = reinterpret_cast<const nico_mst_t&>(y);
    if (col_idx.ns_.size() > 0 && x.rows() == y.rows() && x.rows() > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena() && sx.nico_in_rows()) {
      bool all_y_rows_held = sy.nico_in_rows();
      if (all_y_rows_held) {
        for (Eigen::Index r = 0; r < x.rows(); r++) {
          if (sy.nico_operation_of_the_row(r) == 0) { all_y_rows_held = false; break; }
        }
      }
      auto x_row0 = ::nico::auto_chunking::row_of_a_matrix(x, 0);
      bool ok0 = false;
      if (all_y_rows_held) {
        auto y_row0 = ::nico::auto_chunking::row_of_a_matrix(y, 0);
        ok0 = ::nico::auto_chunking::write_a_vector_index(x_row0, y_row0, col_idx.ns_, name);
      } else {
        ok0 = ::nico::auto_chunking::write_a_vector_index(x_row0, y.row(0), col_idx.ns_, name);
      }
      if (ok0 && ::nico::auto_chunking::row_is_held(x, x_row0, 0)) {
        for (Eigen::Index r = 1; r < x.rows(); r++) {
          auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, r);
          bool okr = false;
          if (all_y_rows_held) {
            auto y_row = ::nico::auto_chunking::row_of_a_matrix(y, r);
            okr = ::nico::auto_chunking::write_a_vector_index(x_row, y_row, col_idx.ns_, name);
          } else {
            okr = ::nico::auto_chunking::write_a_vector_index(x_row, y.row(r), col_idx.ns_, name);
          }
          if (okr) ::nico::auto_chunking::row_is_held(x, x_row, r);
        }
        return;
      }
    }
    if (col_idx.ns_.size() > 0 && x.rows() == y.rows()
        && ::nico::auto_chunking::buffers_go_on_the_arena()
        && sy.nico_in_columns()
        && !nico_storage_is_gp_tagged(sx)) {
      bool all_y_held = true;
      if (!nico_storage_is_gp_tagged(sy)) {
        for (int j = 0; j < static_cast<int>(col_idx.ns_.size()); j++) {
          if (sy.nico_operation_of_the_column(j) == 0) {
            all_y_held = false;
            break;
          }
        }
      }
      if (all_y_held) {
        for (int j = 0; j < static_cast<int>(col_idx.ns_.size()); j++) {
          stan::math::check_range("matrix[..., multi] assign column", name, x.cols(),
                                  col_idx.ns_[j]);
        }
        if (::nico::auto_chunking::column_is_held(
                x, ::nico::auto_chunking::column_of_a_matrix(y, 0), col_idx.ns_[0] - 1)) {
          for (int j = 1; j < static_cast<int>(col_idx.ns_.size()); j++) {
            ::nico::auto_chunking::column_is_held(
                x, ::nico::auto_chunking::column_of_a_matrix(y, j), col_idx.ns_[j] - 1);
          }
          return;
        }
      }
    }
  } else if constexpr (std::is_same<std::decay_t<Mat1>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                       && (std::is_same<std::decay_t<Idx>, index_min_max>::value
                           || std::is_same<std::decay_t<Idx>, index_min>::value
                           || std::is_same<std::decay_t<Idx>, index_max>::value)) {
    using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
    const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
    const int n_cols = static_cast<int>(col_idx.ns_.size());
    if (!sx.nico_in_columns() && !sx.nico_in_rows() && n_cols > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      if constexpr (std::is_same<std::decay_t<Mat2>,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (reinterpret_cast<const nico_mst_t&>(y).nico_in_columns()) {
          (void)nico_lift_plain_matrix_to_columns(x);
        }
      }
    }
    if (sx.nico_in_columns()
        && !nico_storage_is_gp_tagged(sx)
        && n_cols > 0
        && ::nico::auto_chunking::buffers_go_on_the_arena()) {
      for (int j = 0; j < n_cols; j++) {
        stan::math::check_range("matrix[..., multi] assign column", name, x.cols(),
                                col_idx.ns_[j]);
      }
      for (int j = 0; j < n_cols; j++) {
        if constexpr (std::is_same<std::decay_t<Mat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          assign(x, ::nico::auto_chunking::column_of_a_matrix(y, j), name,
                 row_idx, index_uni(col_idx.ns_[j]));
        } else {
          assign(x, y_ref.col(j), name, row_idx, index_uni(col_idx.ns_[j]));
        }
      }
      return;
    }
  }
#endif
  for (int j = 0; j < col_idx.ns_.size(); ++j) {
    const int n = col_idx.ns_[j];
    stan::math::check_range("matrix[..., multi] assign column", name, x.cols(),
                            n);
    assign(x.col(n - 1), y_ref.col(j), name, row_idx);
  }
}

/**
 * Assign to any rows of a matrix.
 *
 * Types:  mat[Idx, omni] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type assignable to the slice of the matrix.
 * @tparam Idx The row index type
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and value matrix do not match.
 */
template <typename Mat1, typename Mat2, typename Idx,
          require_dense_dynamic_t<Mat1>* = nullptr>
inline void assign(Mat1&& x, Mat2&& y, const char* name, const Idx& row_idx,
                   index_omni /* idx */) {
  assign(x, std::forward<Mat2>(y), name, row_idx);
}

/**
 * Assign any rows and min:N columns of a matrix.
 *
 * Types:  mat[Idx, min] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type assignable to the slice of the matrix.
 * @tparam Idx The row index type
 * @param[in] x Matrix variable to be assigned.
 * index (inclusive) to the end of a container.
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows
 * @param[in] col_idx min index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2, typename Idx,
          require_dense_dynamic_t<Mat1>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name,
                   const Idx& row_idx, index_min col_idx) {
  const auto start_col = col_idx.min_ - 1;
  const auto col_size = x.cols() - start_col;
  stan::math::check_range("matrix[..., min] assign column", name, x.cols(),
                          col_idx.min_);
  stan::math::check_size_match("matrix[..., min] assign columns", name,
                               col_size, "right hand side columns", y.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if constexpr (std::is_same<std::decay_t<Idx>, index_omni>::value
                  && stan::is_eigen<std::decay_t<Mat2>>::value
                  && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                      || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
      stan::math::check_size_match("matrix[omni] assign rows", name, x.rows(),
                                   "right hand side rows", y.rows());
      if (nico_assign_matrix_block(x, y, 0, x.rows(), start_col, col_size)) return;
    } else if constexpr (std::is_same<std::decay_t<Idx>, index_min_max>::value
                          || std::is_same<std::decay_t<Idx>, index_min>::value
                          || std::is_same<std::decay_t<Idx>, index_max>::value
                          || std::is_same<std::decay_t<Idx>, index_multi>::value) {
      using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
      if (!sx.nico_in_columns() && !sx.nico_in_rows() && col_size > 0
          && ::nico::auto_chunking::buffers_go_on_the_arena()) {
        if constexpr (std::is_same<std::decay_t<Mat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          if (reinterpret_cast<const nico_mst_t&>(y).nico_in_columns()) {
            (void)nico_lift_plain_matrix_to_columns(x);
          }
        }
      }
      if (sx.nico_in_columns()
          && !nico_storage_is_gp_tagged(sx)
          && col_size > 0
          && ::nico::auto_chunking::buffers_go_on_the_arena()) {
        for (Eigen::Index j = 0; j < col_size; j++) {
          if constexpr (std::is_same<std::decay_t<Mat2>,
                                     Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            assign(x, ::nico::auto_chunking::column_of_a_matrix(y, j), name,
                   row_idx, index_uni(static_cast<int>(start_col + j + 1)));
          } else {
            assign(x, y.col(j), name, row_idx, index_uni(static_cast<int>(start_col + j + 1)));
          }
        }
        return;
      }
    } else if constexpr (std::is_same<std::decay_t<Idx>, index_uni>::value
                          && stan::is_eigen_vector<std::decay_t<Mat2>>::value) {
      using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
      if (::nico::auto_chunking::buffers_go_on_the_arena()
          && !sx.nico_in_rows() && !sx.nico_in_columns()
          && nico_vec_is_held(y)) {
        (void)nico_lift_plain_matrix_to_rows(x);
      }
      if (::nico::auto_chunking::buffers_go_on_the_arena()
          && (sx.nico_in_rows() || sx.nico_in_columns())) {
        stan::math::check_range("matrix[uni, ...] assign row", name, x.rows(), row_idx.n_);
        if (sx.nico_in_rows()) {
          auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, row_idx.n_ - 1);
          if (::nico::auto_chunking::write_a_vector_range(x_row, y, start_col, col_size)
              && ::nico::auto_chunking::row_is_held(x, x_row, row_idx.n_ - 1)) {
            return;
          }
        }
        if (sx.nico_in_columns() && !nico_storage_is_gp_tagged(sx)) {
          bool all_ok = true;
          for (Eigen::Index j = 0; j < col_size; j++) {
            if (!::nico::auto_chunking::matrix_element_is_written(
                    x, nico_read_vec_elem(y, j), row_idx.n_ - 1, start_col + j)) {
              all_ok = false;
              break;
            }
          }
          if (all_ok) return;
        }
      }
    }
  }
#endif
  assign(x.rightCols(col_size), y, name, row_idx);
}

/**
 * Assign to any rows and 1:max columns of a matrix.
 *
 * Types:  mat[Idx, max] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type assignable to the slice of the matrix.
 * @tparam Idx The row index type
 * @param[in] x Matrix variable to be assigned.
 * container up to the specified maximum index (inclusive).
 * @param[in] y Value matrix.
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows
 * @param[in] col_idx max index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2, typename Idx,
          require_dense_dynamic_t<Mat1>* = nullptr>
inline void assign(Mat1&& x, const Mat2& y, const char* name,
                   const Idx& row_idx, index_max col_idx) {
  if (likely(col_idx.max_ > 0)) {
    stan::math::check_range("matrix[..., max] assign", name, x.cols(),
                            col_idx.max_);
    stan::math::check_size_match("matrix[..., max] assign columns", name,
                                 col_idx.max_, "right hand side columns",
                                 y.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if constexpr (std::is_same<std::decay_t<Idx>, index_omni>::value
                  && stan::is_eigen<std::decay_t<Mat2>>::value
                  && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                      || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
      stan::math::check_size_match("matrix[omni] assign rows", name, x.rows(),
                                   "right hand side rows", y.rows());
      if (nico_assign_matrix_block(x, y, 0, x.rows(), 0, col_idx.max_)) return;
    } else if constexpr (std::is_same<std::decay_t<Idx>, index_min_max>::value
                          || std::is_same<std::decay_t<Idx>, index_min>::value
                          || std::is_same<std::decay_t<Idx>, index_max>::value
                          || std::is_same<std::decay_t<Idx>, index_multi>::value) {
      using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
      if (!sx.nico_in_columns() && !sx.nico_in_rows() && col_idx.max_ > 0
          && ::nico::auto_chunking::buffers_go_on_the_arena()) {
        if constexpr (std::is_same<std::decay_t<Mat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          if (reinterpret_cast<const nico_mst_t&>(y).nico_in_columns()) {
            (void)nico_lift_plain_matrix_to_columns(x);
          }
        }
      }
      if (sx.nico_in_columns()
          && !nico_storage_is_gp_tagged(sx)
          && col_idx.max_ > 0
          && ::nico::auto_chunking::buffers_go_on_the_arena()) {
        for (Eigen::Index j = 0; j < col_idx.max_; j++) {
          if constexpr (std::is_same<std::decay_t<Mat2>,
                                     Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            assign(x, ::nico::auto_chunking::column_of_a_matrix(y, j), name,
                   row_idx, index_uni(static_cast<int>(0 + j + 1)));
          } else {
            assign(x, y.col(j), name, row_idx, index_uni(static_cast<int>(0 + j + 1)));
          }
        }
        return;
      }
    } else if constexpr (std::is_same<std::decay_t<Idx>, index_uni>::value
                          && stan::is_eigen_vector<std::decay_t<Mat2>>::value) {
      using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
      if (::nico::auto_chunking::buffers_go_on_the_arena()
          && !sx.nico_in_rows() && !sx.nico_in_columns()
          && nico_vec_is_held(y)) {
        (void)nico_lift_plain_matrix_to_rows(x);
      }
      if (::nico::auto_chunking::buffers_go_on_the_arena()
          && (sx.nico_in_rows() || sx.nico_in_columns())) {
        stan::math::check_range("matrix[uni, ...] assign row", name, x.rows(), row_idx.n_);
        if (sx.nico_in_rows()) {
          auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, row_idx.n_ - 1);
          if (::nico::auto_chunking::write_a_vector_range(x_row, y, 0, col_idx.max_)
              && ::nico::auto_chunking::row_is_held(x, x_row, row_idx.n_ - 1)) {
            return;
          }
        }
        if (sx.nico_in_columns() && !nico_storage_is_gp_tagged(sx)) {
          bool all_ok = true;
          for (Eigen::Index j = 0; j < col_idx.max_; j++) {
            if (!::nico::auto_chunking::matrix_element_is_written(
                    x, nico_read_vec_elem(y, j), row_idx.n_ - 1, 0 + j)) {
              all_ok = false;
              break;
            }
          }
          if (all_ok) return;
        }
      }
    }
  }
#endif
    assign(x.leftCols(col_idx.max_), y, name, row_idx);
  } else {
    stan::math::check_size_match("matrix[..., max] assign columns", name, 0,
                                 "right hand side columns", y.cols());
  }
}

/**
 * Assign to any rows and a range of columns.
 *
 * Types:  mat[Idx, min_max] = mat
 *
 * @tparam Mat1 A type with dynamic rows and columns.
 * @tparam Mat2 A type assignable to the slice of the matrix.
 * @tparam Idx The row index type
 * @param[in] x Matrix variable to be assigned.
 * @param[in] y Matrix variable to assign from.
 * @param[in] name Name of variable
 * @param[in] row_idx index for selecting rows
 * @param[in] col_idx max index for selecting columns
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions of the indexed
 * matrix and right-hand side matrix do not match.
 */
template <typename Mat1, typename Mat2, typename Idx,
          require_dense_dynamic_t<Mat1>* = nullptr>
inline void assign(Mat1&& x, Mat2&& y, const char* name, const Idx& row_idx,
                   index_min_max col_idx) {
  if (likely(col_idx.max_ >= col_idx.min_)) {
    stan::math::check_range("matrix[..., min_max] assign min column", name,
                            x.cols(), col_idx.min_);
    stan::math::check_range("matrix[..., min_max] assign max column", name,
                            x.cols(), col_idx.max_);
    const auto col_start = col_idx.min_ - 1;
    const auto col_size = col_idx.max_ - col_start;
    stan::math::check_size_match("matrix[..., min_max] assign column size",
                                 name, col_size, "right hand side", y.cols());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<Mat1>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if constexpr (std::is_same<std::decay_t<Idx>, index_omni>::value
                  && stan::is_eigen<std::decay_t<Mat2>>::value
                  && (std::is_same<stan::value_type_t<Mat2>, stan::math::var_value<double>>::value
                      || std::is_same<stan::value_type_t<Mat2>, double>::value)) {
      stan::math::check_size_match("matrix[omni] assign rows", name, x.rows(),
                                   "right hand side rows", y.rows());
      if (nico_assign_matrix_block(x, y, 0, x.rows(), col_start, col_size)) return;
    } else if constexpr (std::is_same<std::decay_t<Idx>, index_min_max>::value
                          || std::is_same<std::decay_t<Idx>, index_min>::value
                          || std::is_same<std::decay_t<Idx>, index_max>::value
                          || std::is_same<std::decay_t<Idx>, index_multi>::value) {
      using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
      if (!sx.nico_in_columns() && !sx.nico_in_rows() && col_size > 0
          && ::nico::auto_chunking::buffers_go_on_the_arena()) {
        if constexpr (std::is_same<std::decay_t<Mat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          if (reinterpret_cast<const nico_mst_t&>(y).nico_in_columns()) {
            (void)nico_lift_plain_matrix_to_columns(x);
          }
        }
      }
      if (sx.nico_in_columns()
          && !nico_storage_is_gp_tagged(sx)
          && col_size > 0
          && ::nico::auto_chunking::buffers_go_on_the_arena()) {
        for (Eigen::Index j = 0; j < col_size; j++) {
          if constexpr (std::is_same<std::decay_t<Mat2>,
                                     Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            assign(x, ::nico::auto_chunking::column_of_a_matrix(y, j), name,
                   row_idx, index_uni(static_cast<int>(col_start + j + 1)));
          } else {
            assign(x, y.col(j), name, row_idx, index_uni(static_cast<int>(col_start + j + 1)));
          }
        }
        return;
      }
    } else if constexpr (std::is_same<std::decay_t<Idx>, index_uni>::value
                          && stan::is_eigen_vector<std::decay_t<Mat2>>::value) {
      using nico_mst_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
      const auto& sx = reinterpret_cast<const nico_mst_t&>(x);
      if (::nico::auto_chunking::buffers_go_on_the_arena()
          && !sx.nico_in_rows() && !sx.nico_in_columns()
          && nico_vec_is_held(y)) {
        (void)nico_lift_plain_matrix_to_rows(x);
      }
      if (::nico::auto_chunking::buffers_go_on_the_arena()
          && (sx.nico_in_rows() || sx.nico_in_columns())) {
        stan::math::check_range("matrix[uni, ...] assign row", name, x.rows(), row_idx.n_);
        if (sx.nico_in_rows()) {
          auto x_row = ::nico::auto_chunking::row_of_a_matrix(x, row_idx.n_ - 1);
          if (::nico::auto_chunking::write_a_vector_range(x_row, y, col_start, col_size)
              && ::nico::auto_chunking::row_is_held(x, x_row, row_idx.n_ - 1)) {
            return;
          }
        }
        if (sx.nico_in_columns() && !nico_storage_is_gp_tagged(sx)) {
          bool all_ok = true;
          for (Eigen::Index j = 0; j < col_size; j++) {
            if (!::nico::auto_chunking::matrix_element_is_written(
                    x, nico_read_vec_elem(y, j), row_idx.n_ - 1, col_start + j)) {
              all_ok = false;
              break;
            }
          }
          if (all_ok) return;
        }
      }
    }
  }
#endif
    assign(x.middleCols(col_start, col_size), y, name, row_idx);
  } else {
    stan::math::check_size_match("matrix[..., negative_min_max] assign columns",
                                 name, 0, "right hand side columns", y.cols());
  }
}

/**
 * Assign the elements of one standard vector to another.
 *
 *  std_vector = std_vector
 *
 * @tparam T Type of Std vector to be assigned to.
 * @tparam U Type of Std vector to be assigned from.
 * @param[in] x lvalue variable
 * @param[in] y rvalue variable
 * @param[in] name name of lvalue variable
 */
template <typename T, typename U, require_all_std_vector_t<T, U>* = nullptr,
          require_not_t<
              std::is_assignable<std::decay_t<T>&, std::decay_t<U>>>* = nullptr>
inline void assign(T&& x, U&& y, const char* name) {
  if (unlikely(x.size() != 0)) {
    stan::math::check_size_match("assign array size", name, x.size(),
                                 "right hand side", y.size());
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr ((std::is_same<std::decay_t<T>, std::vector<std::vector<stan::math::var_value<double>>>>::value
                 || std::is_same<std::decay_t<T>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
                 || std::is_same<std::decay_t<T>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value)
                && (std::is_same<std::decay_t<U>, std::vector<std::vector<stan::math::var_value<double>>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<std::vector<double>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<double, 1, -1>>>::value)) {
    if (x.size() == y.size() && y.size() > 0) {
      if (::nico::auto_chunking::array_2d_subarray_range_is_written(
              x,
              y,
              0,
              static_cast<Eigen::Index>(y.size()),
              name)) {
        return;
      }
    }
  }
#endif
  if (std::is_rvalue_reference<U&&>::value) {
    for (size_t i = 0; i < y.size(); ++i) {
      assign(x[i], std::move(y[i]), name);
    }
  } else {
    for (size_t i = 0; i < y.size(); ++i) {
      assign(x[i], y[i], name);
    }
  }
}

/**
 * Assign to a single element of an std vector with additional subsetting on
 *  that element.
 *
 * Types:  std_vector<T>[uni | Idx] = T
 *
 * @tparam StdVec A standard vector
 * @tparam Idx Type of tail of index list.
 * @tparam U A type assignable to the value type of `StdVec`
 * @param[in] x Array variable to be assigned.
 * @param[in] y Value.
 * @param[in] name Name of variable
 * @param[in] idx1 uni index
 * @param[in] idxs Remaining indices
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions do not match in the
 * tail assignment.
 */
template <typename StdVec, typename U, typename... Idxs,
          require_std_vector_t<StdVec>* = nullptr>
inline void assign(StdVec&& x, U&& y, const char* name, index_uni idx1,
                   const Idxs&... idxs) {
  stan::math::check_range("array[uni,...] assign", name, x.size(), idx1.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (sizeof...(Idxs) == 1
                && (std::is_same<std::decay_t<StdVec>,
                                 std::vector<std::vector<stan::math::var_value<double>>>>::value
                    || std::is_same<std::decay_t<StdVec>,
                                    std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
                    || std::is_same<std::decay_t<StdVec>,
                                    std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value)) {
    if constexpr ((std::is_same<std::decay_t<Idxs>, index_uni>::value && ...)) {
      const auto& col_idx = std::get<0>(
          std::tie(
              idxs...));
      if (::nico::auto_chunking::array_2d_cell_is_written(
              x,
              y,
              static_cast<Eigen::Index>(idx1.n_ - 1),
              static_cast<Eigen::Index>(col_idx.n_ - 1),
              name)) {
        return;
      }
    } else if constexpr ((std::is_same<std::decay_t<Idxs>, index_omni>::value && ...)) {
      if (::nico::auto_chunking::array_2d_row_is_written(
              x,
              y,
              static_cast<Eigen::Index>(idx1.n_ - 1),
              name)) {
        return;
      }
    }
  }
#endif
  assign(x[idx1.n_ - 1], std::forward<U>(y), name, idxs...);
}

/**
 * Assign to a single element of an std vector.
 *
 * Types:  x[uni] = y
 *
 * @tparam StdVec A standard vector
 * @tparam Idx Type of tail of index list.
 * @tparam U A type assignable to the value type of `StdVec`
 * @param[in] x Array variable to be assigned.
 * @param[in] y Value.
 * @param[in] name Name of variable
 * @param[in] idx uni index
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the dimensions do not match in the
 * tail assignment.
 */
template <typename StdVec, typename U, require_std_vector_t<StdVec>* = nullptr,
          require_t<std::is_assignable<value_type_t<StdVec>&, U>>* = nullptr>
inline void assign(StdVec&& x, U&& y, const char* name, index_uni idx) {
  stan::math::check_range("array[uni,...] assign", name, x.size(), idx.n_);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<StdVec>,
                             std::vector<stan::math::var_value<double>>>::value) {
    if (::nico::auto_chunking::array_element_is_written(
            x,
            y,
            idx.n_ - 1)) {
      return;
    }
  } else if constexpr (std::is_same<std::decay_t<StdVec>,
                                    std::vector<std::vector<stan::math::var_value<double>>>>::value
                       || std::is_same<std::decay_t<StdVec>,
                                       std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
                       || std::is_same<std::decay_t<StdVec>,
                                       std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value) {
    if (::nico::auto_chunking::array_2d_row_is_written(
            x,
            y,
            static_cast<Eigen::Index>(idx.n_ - 1),
            name)) {
      return;
    }
  }
#endif
  assign(x[idx.n_ - 1], std::forward<U>(y), name);
}

/**
 * Assign to the elements of an std vector with additional subsetting on each
 * element.
 *
 * Types:  x[Idx1 | Idx2] = y
 *
 * @tparam T A standard vector.
 * @tparam Idx1 Type of multiple index heading index list.
 * @tparam Idx2 Type of tail of index list.
 * @tparam U A standard vector
 * @param[in] x Array variable to be assigned.
 * @param[in] y Value.
 * @param[in] name Name of variable
 * @param[in] idx1 first index
 * @param[in] idxs Remaining indices
 * @throw std::out_of_range If any of the indices are out of bounds.
 * @throw std::invalid_argument If the size of the multiple indexing
 * and size of first dimension of value do not match, or any of
 * the recursive tail assignment dimensions do not match.
 */
template <typename T, typename Idx1, typename... Idxs, typename U,
          require_all_std_vector_t<T, U>* = nullptr,
          require_not_same_t<Idx1, index_uni>* = nullptr>
inline void assign(T&& x, U&& y, const char* name, const Idx1& idx1,
                   const Idxs&... idxs) {
  int x_idx_size = rvalue_index_size(idx1, x.size());
  // If there is a reverse min_max index or negative max index
  if (std::is_same<std::decay_t<Idx1>, index_min_max>::value
      || std::is_same<std::decay_t<Idx1>, index_max>::value) {
    if (x_idx_size == 0) {
      if (std::is_same<std::decay_t<Idx1>, index_min_max>::value) {
        stan::math::check_size_match("array[negative_min_max, ...] assign",
                                     name, 0, "right hand side", y.size());
      } else {
        stan::math::check_size_match("array[max < 1, ...] assign", name, 0,
                                     "right hand side", y.size());
      }
      return;
    }
  }
  stan::math::check_size_match("array[multi, ...] assign", name, x_idx_size,
                               "right hand side size", y.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (sizeof...(Idxs) == 0
                && std::is_same<std::decay_t<T>,
                                std::vector<stan::math::var_value<double>>>::value
                && std::is_same<std::decay_t<U>,
                                std::vector<stan::math::var_value<double>>>::value
                && (std::is_same<std::decay_t<Idx1>, index_min_max>::value
                    || std::is_same<std::decay_t<Idx1>, index_min>::value
                    || std::is_same<std::decay_t<Idx1>, index_max>::value
                    || std::is_same<std::decay_t<Idx1>, index_omni>::value)) {
    if (x_idx_size == 0) return;
    const int first = rvalue_at(0, idx1);
    if (::nico::auto_chunking::array_range_is_written(x, y, first - 1, x_idx_size, name)) return;
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (sizeof...(Idxs) == 0
                && std::is_same<std::decay_t<T>,
                                std::vector<stan::math::var_value<double>>>::value
                && std::is_same<std::decay_t<U>,
                                std::vector<stan::math::var_value<double>>>::value
                && std::is_same<std::decay_t<Idx1>, index_multi>::value) {
    if (::nico::auto_chunking::array_index_is_written(x, y, idx1.ns_, name)) return;
  }
  if constexpr (sizeof...(Idxs) == 0
                && (std::is_same<std::decay_t<T>, std::vector<std::vector<stan::math::var_value<double>>>>::value
                    || std::is_same<std::decay_t<T>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
                    || std::is_same<std::decay_t<T>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value)
                && (std::is_same<std::decay_t<U>, std::vector<std::vector<stan::math::var_value<double>>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<std::vector<double>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<U>, std::vector<Eigen::Matrix<double, 1, -1>>>::value)) {
    if constexpr (std::is_same<std::decay_t<Idx1>, index_multi>::value) {
      if (::nico::auto_chunking::array_2d_subarray_index_is_written(
              x,
              y,
              idx1.ns_,
              name)) {
        return;
      }
    } else if constexpr (std::is_same<std::decay_t<Idx1>, index_min_max>::value
                         || std::is_same<std::decay_t<Idx1>, index_min>::value
                         || std::is_same<std::decay_t<Idx1>, index_max>::value
                         || std::is_same<std::decay_t<Idx1>, index_omni>::value) {
      if (x_idx_size == 0) {
        return;
      }
      const int first_one_based = rvalue_at(
          0,
          idx1);
      if (::nico::auto_chunking::array_2d_subarray_range_is_written(
              x,
              y,
              static_cast<Eigen::Index>(first_one_based - 1),
              static_cast<Eigen::Index>(x_idx_size),
              name)) {
        return;
      }
    }
  }
  if constexpr (sizeof...(Idxs) == 1) {
    using TailIdx = std::decay_t<typename std::tuple_element<0, std::tuple<Idxs...>>::type>;
    using X_decay = std::decay_t<T>;
    using Y_decay = std::decay_t<U>;
    constexpr bool is_2d_var_arr
        = std::is_same<X_decay, std::vector<std::vector<stan::math::var_value<double>>>>::value
          || std::is_same<X_decay, std::vector<Eigen::Matrix<stan::math::var_value<double>, -1, 1>>>::value
          || std::is_same<X_decay, std::vector<Eigen::Matrix<stan::math::var_value<double>, 1, -1>>>::value;
    constexpr bool is_1d_rhs
        = std::is_same<Y_decay, std::vector<stan::math::var_value<double>>>::value
          || std::is_same<Y_decay, std::vector<double>>::value;
    if constexpr (std::is_same<TailIdx, index_uni>::value && is_2d_var_arr && is_1d_rhs) {
      const auto& col_idx = std::get<0>(std::tie(idxs...));
      if constexpr (std::is_same<std::decay_t<Idx1>, index_multi>::value) {
        if (::nico::auto_chunking::array_2d_column_index_is_written(
                x,
                y,
                idx1.ns_,
                static_cast<Eigen::Index>(col_idx.n_),
                name)) {
          return;
        }
      } else if constexpr (std::is_same<std::decay_t<Idx1>, index_min_max>::value
                           || std::is_same<std::decay_t<Idx1>, index_min>::value
                           || std::is_same<std::decay_t<Idx1>, index_max>::value
                           || std::is_same<std::decay_t<Idx1>, index_omni>::value) {
        if (x_idx_size == 0) {
          return;
        }
        const int first_one_based = rvalue_at(
            0,
            idx1);
        if (::nico::auto_chunking::array_2d_column_range_is_written(
                x,
                y,
                static_cast<Eigen::Index>(first_one_based - 1),
                static_cast<Eigen::Index>(x_idx_size),
                static_cast<Eigen::Index>(col_idx.n_))) {
          return;
        }
      }
    }
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<std::decay_t<U>,
                             std::vector<stan::math::var_value<double>>>::value) {
    if (::nico::auto_chunking::element_is_the_engines(y)) {
      for (size_t n = 0; n < y.size(); n++) {
        size_t i = rvalue_at(n, idx1);
        stan::math::check_range("array[multi, ...] assign", name, x.size(), i);
        stan::math::var_value<double> y_elem
            = ::nico::auto_chunking::element_of_a_held_vector(y, static_cast<Eigen::Index>(n));
        assign(x[i - 1], y_elem, name, idxs...);
      }
      return;
    }
    if (::nico::auto_chunking::is_a_nuisance_array(y)) {
      const std::size_t npos = ::nico::auto_chunking::nuisance_position_of_array(y);
      const bool is_col = ::nico::auto_chunking::is_col_array_row_pos(npos);
      for (size_t n = 0; n < y.size(); n++) {
        size_t i = rvalue_at(n, idx1);
        stan::math::check_range("array[multi, ...] assign", name, x.size(), i);
        stan::math::var_value<double> y_elem = is_col
            ? ::nico::auto_chunking::col_array_element_at(npos, static_cast<Eigen::Index>(n))
            : ::nico::auto_chunking::nuisance_value(npos + n);
        assign(x[i - 1], y_elem, name, idxs...);
      }
      return;
    }
  }
#endif
  for (size_t n = 0; n < y.size(); ++n) {
    size_t i = rvalue_at(n, idx1);
    stan::math::check_range("array[multi, ...] assign", name, x.size(), i);
    if (std::is_rvalue_reference<U&&>::value) {
      assign(x[i - 1], std::move(y[n]), name, idxs...);
    } else {
      assign(x[i - 1], y[n], name, idxs...);
    }
  }
}

namespace internal {
template <typename T, T... I>
inline constexpr auto make_tuple_seq(std::integer_sequence<T, I...>) {
  return std::make_tuple(I...);
}
}  // namespace internal

/**
 * Assign one tuple to another
 * @tparam Tuple1 Tuple with the same number of elements as `Tuple2`
 * @tparam Tuple2 Tuple with the same number of elements as `Tuple1`
 * @param x A tuple with elements to be assigned to
 * @param y A tuple with elements to be assigned from
 * @param name The name of the tuple to assign to
 */
template <
    typename Tuple1, typename Tuple2,
    require_all_t<internal::is_tuple<Tuple1>, internal::is_tuple<Tuple2>>*>
inline void assign(Tuple1&& x, Tuple2&& y, const char* name) {
  constexpr auto t1_size = std::tuple_size<std::decay_t<Tuple1>>::value;
  stan::math::for_each(
      [name](auto&& x_sub, auto&& y_sub, auto idx_name) mutable {
        assign(std::forward<decltype(x_sub)>(x_sub),
               std::forward<decltype(y_sub)>(y_sub),
               (std::string(name) + "." + std::to_string(idx_name)).c_str());
      },
      std::forward<Tuple1>(x), std::forward<Tuple2>(y),
      internal::make_tuple_seq(std::make_index_sequence<t1_size>()));
}

}  // namespace model
}  // namespace stan
#endif
