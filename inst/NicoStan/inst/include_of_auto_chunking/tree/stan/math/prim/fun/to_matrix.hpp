#ifndef STAN_MATH_PRIM_FUN_TO_MATRIX_HPP
#define STAN_MATH_PRIM_FUN_TO_MATRIX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#endif
#include <vector>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename ScalarT, typename ReadElemFn>
inline Eigen::Matrix<ScalarT, -1, -1> to_matrix_pack_columns(
    const Eigen::Index num_rows,
    const Eigen::Index num_cols,
    const ReadElemFn& read_elem) {
  Eigen::Matrix<ScalarT, -1, 1> z_seed = stan::math::rep_vector(
      ScalarT(0.0),
      static_cast<int>(num_rows));
  if (!reinterpret_cast<
          const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(z_seed)
           .nico_holds_an_operation()) {
    return Eigen::Matrix<ScalarT, -1, -1>();
  }
  Eigen::Matrix<ScalarT, -1, -1> out;
  Eigen::DenseStorage<ScalarT, -1, -1, -1, 0>& out_st = reinterpret_cast<
      Eigen::DenseStorage<ScalarT, -1, -1, -1, 0>&>(out);
  out_st.nico_wait(
      num_rows,
      num_cols);
  for (Eigen::Index col_idx = 0; col_idx < num_cols; col_idx++) {
    Eigen::Matrix<ScalarT, -1, 1> acc = z_seed;
    //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena, its
    ////  words read as the element type)
    for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < num_rows; pos += nico_piece) {
      const Eigen::Index blk = (num_rows - pos < nico_piece) ? (num_rows - pos) : nico_piece;
      static_assert(sizeof(ScalarT) == sizeof(stan::math::var), "to_matrix: the arena's words are read as the element type");
      Eigen::Map<Eigen::Matrix<ScalarT, -1, 1>> tile(reinterpret_cast<ScalarT*>(::nico::auto_chunking::vars_on_the_arena(blk)), blk);
      ::nico::chunked_var::stans_own_body([&]() -> bool {
        for (Eigen::Index k = 0; k < blk; k++) {
          tile.coeffRef(k) = read_elem(pos + k, col_idx);
        }
        return true;
      });
      acc = stan::math::append_row(
          acc,
          tile);
    }
    Eigen::Matrix<ScalarT, -1, 1> col_vec = stan::math::tail(
        acc,
        static_cast<int>(num_rows));
    if (!reinterpret_cast<
            const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(col_vec)
             .nico_holds_an_operation()) {
      return Eigen::Matrix<ScalarT, -1, -1>();
    }
    const std::uintptr_t op_handle = reinterpret_cast<
        const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(col_vec)
                                         .nico_operation();
    ::nico::auto_chunking::operation_is_shared(op_handle);
    ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
    out_st.nico_hold_the_column(
        col_idx,
        op_handle);
  }
  return out;
}

//// -------------------------------------------------------------------------------------
template <typename ScalarT>
inline Eigen::Matrix<ScalarT, -1, -1> to_matrix_chunk_rv_list(
    const std::vector<Eigen::Matrix<ScalarT, 1, -1>>& x) {
  const Eigen::Index num_rows = static_cast<Eigen::Index>(x.size());
  if (num_rows <= 0) {
    return Eigen::Matrix<ScalarT, -1, -1>();
  }
  const Eigen::Index num_cols = x[0].size();
  if (num_cols <= 0 || !::nico::auto_chunking::more_than_one_chunk()) {
    return Eigen::Matrix<ScalarT, -1, -1>();
  }
  bool any_row_held = false;
  for (Eigen::Index row_idx = 0; row_idx < num_rows; row_idx++) {
    const Eigen::Matrix<ScalarT, 1, -1>& row_ref
        = x[static_cast<std::size_t>(row_idx)];
    if (row_ref.size() != num_cols) {
      return Eigen::Matrix<ScalarT, -1, -1>();
    }
    if (reinterpret_cast<
            const Eigen::DenseStorage<ScalarT, -1, 1, -1, 0>&>(row_ref)
            .nico_holds_an_operation()) {
      any_row_held = true;
    }
  }
  const bool cols_cut = ::nico::auto_chunking::buffer_can_wait(num_cols)
                        && ::nico::auto_chunking::rows_are_cut(
                            static_cast<long>(num_cols));
  const bool rows_cut = (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(num_rows)))
                        && ::nico::auto_chunking::buffer_can_wait(num_rows)
                        && ::nico::auto_chunking::rows_are_cut(
                            static_cast<long>(num_rows));
  if (cols_cut && (any_row_held || !rows_cut || num_cols > num_rows)) {
    if (!any_row_held && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(num_cols))) {
      return Eigen::Matrix<ScalarT, -1, -1>();
    }
    Eigen::Matrix<ScalarT, -1, -1> out;
    Eigen::DenseStorage<ScalarT, -1, -1, -1, 0>& out_st = reinterpret_cast<
        Eigen::DenseStorage<ScalarT, -1, -1, -1, 0>&>(out);
    out_st.nico_wait_in_rows(
        num_rows,
        num_cols);
    for (Eigen::Index row_idx = 0; row_idx < num_rows; row_idx++) {
      Eigen::Matrix<ScalarT, -1, 1> row_col = stan::math::to_vector(
          x[static_cast<std::size_t>(row_idx)]);
      if (!reinterpret_cast<
              const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(row_col)
               .nico_holds_an_operation()) {
        row_col = stan::math::add(
            row_col,
            ScalarT(0.0));
      }
      if (!reinterpret_cast<
              const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(row_col)
               .nico_holds_an_operation()) {
        return Eigen::Matrix<ScalarT, -1, -1>();
      }
      const std::uintptr_t op_handle = reinterpret_cast<
          const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(row_col)
                                           .nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_handle);
      ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
      out_st.nico_hold_the_row(
          row_idx,
          op_handle);
    }
    return out;
  }
  if (rows_cut) {
    return stan::math::internal::to_matrix_pack_columns<ScalarT>(
        num_rows,
        num_cols,
        [&](
            const Eigen::Index row_idx,
            const Eigen::Index col_idx) -> ScalarT {
          return x[static_cast<std::size_t>(row_idx)].coeff(col_idx);
        });
  }
  return Eigen::Matrix<ScalarT, -1, -1>();
}

//// -------------------------------------------------------------------------------------
template <typename ScalarT>
inline Eigen::Matrix<ScalarT, -1, -1> to_matrix_chunk_var_2d_list(
    const std::vector<std::vector<ScalarT>>& x) {
  const Eigen::Index num_rows = static_cast<Eigen::Index>(x.size());
  if (num_rows <= 0) {
    return Eigen::Matrix<ScalarT, -1, -1>();
  }
  const Eigen::Index num_cols = static_cast<Eigen::Index>(x[0].size());
  if (num_cols <= 0 || !::nico::auto_chunking::more_than_one_chunk()) {
    return Eigen::Matrix<ScalarT, -1, -1>();
  }
  bool any_row_ready = false;
  for (Eigen::Index row_idx = 0; row_idx < num_rows; row_idx++) {
    const std::vector<ScalarT>& row_arr
        = x[static_cast<std::size_t>(row_idx)];
    if (static_cast<Eigen::Index>(row_arr.size()) != num_cols) {
      return Eigen::Matrix<ScalarT, -1, -1>();
    }
    if (::nico::auto_chunking::is_a_held_op_array(row_arr)
        || ::nico::auto_chunking::is_a_nuisance_array(row_arr)) {
      any_row_ready = true;
    }
  }
  const bool cols_cut = ::nico::auto_chunking::buffer_can_wait(num_cols)
                        && ::nico::auto_chunking::rows_are_cut(
                            static_cast<long>(num_cols));
  const bool rows_cut = (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(num_rows)))
                        && ::nico::auto_chunking::buffer_can_wait(num_rows)
                        && ::nico::auto_chunking::rows_are_cut(
                            static_cast<long>(num_rows));
  if (cols_cut && (any_row_ready || !rows_cut || num_cols > num_rows)) {
    if (!any_row_ready && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(num_cols))) {
      return Eigen::Matrix<ScalarT, -1, -1>();
    }
    Eigen::Matrix<ScalarT, -1, -1> out;
    Eigen::DenseStorage<ScalarT, -1, -1, -1, 0>& out_st = reinterpret_cast<
        Eigen::DenseStorage<ScalarT, -1, -1, -1, 0>&>(out);
    out_st.nico_wait_in_rows(
        num_rows,
        num_cols);
    for (Eigen::Index row_idx = 0; row_idx < num_rows; row_idx++) {
      Eigen::Matrix<ScalarT, -1, 1> row_col = stan::math::to_vector(
          x[static_cast<std::size_t>(row_idx)]);
      if (!reinterpret_cast<
              const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(row_col)
               .nico_holds_an_operation()) {
        row_col = stan::math::add(
            row_col,
            ScalarT(0.0));
      }
      if (!reinterpret_cast<
              const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(row_col)
               .nico_holds_an_operation()) {
        return Eigen::Matrix<ScalarT, -1, -1>();
      }
      const std::uintptr_t op_handle = reinterpret_cast<
          const Eigen::DenseStorage<ScalarT, -1, -1, 1, 0>&>(row_col)
                                           .nico_operation();
      ::nico::auto_chunking::operation_is_shared(op_handle);
      ::nico::auto_chunking::a_vector_holds_the_operation(op_handle);
      out_st.nico_hold_the_row(
          row_idx,
          op_handle);
    }
    return out;
  }
  if (rows_cut) {
    return stan::math::internal::to_matrix_pack_columns<ScalarT>(
        num_rows,
        num_cols,
        [&](
            const Eigen::Index row_idx,
            const Eigen::Index col_idx) -> ScalarT {
          return x[static_cast<std::size_t>(row_idx)][static_cast<std::size_t>(col_idx)];
        });
  }
  return Eigen::Matrix<ScalarT, -1, -1>();
}

}  // namespace internal
#endif

/**
 * Returns a matrix with dynamic dimensions constructed from an
 * Eigen matrix.
 *
 * @tparam EigMat type of the matrix
 *
 * @param x matrix
 * @return the matrix representation of the input
 */
template <typename EigMat, require_eigen_dense_dynamic_t<EigMat>* = nullptr>
inline EigMat to_matrix(EigMat&& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> EigMat {
#endif
  return std::forward<EigMat>(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (!std::is_reference<EigMat>::value
                && ::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x));
    } else {
      using v_t = value_type_t<EigMat>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<std::decay_t<EigMat>, mat_t>::value) {
        const auto& st = reinterpret_cast<const mat_st_t&>(x);
        if (st.nico_in_columns() || st.nico_in_rows()) {
          return std::forward<EigMat>(x);
        }
      }
      //// (agent 094, QC #3 21:3x: no chunked route took the call: Stan's own whole body never runs at
      ////  min(49, chunk_size) elements or more whilst an evaluation runs outside a chunk, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return std::forward<EigMat>(x);
  }
#endif
}

/**
 * Returns a matrix with dynamic dimensions constructed from an
 * Eigen row or column vector.
 * The runtime dimensions will be the same as the input.
 *
 * @tparam EigMat type of the vector/row vector
 *
 * @param matrix input vector/row vector
 * @return the matrix representation of the input
 */
template <typename EigVec, require_eigen_vector_t<EigVec>* = nullptr>
inline auto to_matrix(EigVec&& matrix) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return Eigen::Matrix<value_type_t<EigVec>, -1, -1>(
      std::forward<EigVec>(matrix));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(matrix)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(matrix)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, matrix);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(matrix)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(matrix));
    } else {
      using v_t = value_type_t<EigVec>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<std::decay_t<EigVec>, vec_t>::value) {
        const Eigen::Index R = matrix.rows();
        if (R > 0 && reinterpret_cast<const col_st_t&>(matrix).nico_holds_an_operation()
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          out_st.nico_wait(R, 1);
          const std::uintptr_t h = reinterpret_cast<const col_st_t&>(matrix).nico_operation();
          ::nico::auto_chunking::operation_is_shared(h);
          ::nico::auto_chunking::a_vector_holds_the_operation(h);
          out_st.nico_hold_the_column(0, h);
          return out;
        }
      } else if constexpr (std::is_same<std::decay_t<EigVec>, rv_t>::value) {
        const Eigen::Index C = matrix.cols();
        if (C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          vec_t v = to_vector(matrix);
          if (reinterpret_cast<const col_st_t&>(v).nico_holds_an_operation()) {
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(1, C);
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(v).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_row(0, h);
            return out;
          }
        }
      }
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(matrix.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(matrix.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a matrix representation of a standard vector of Eigen
 * row vectors with the same dimensions and indexing order.
 *
 * @tparam T type of the elements in the vector
 * @param x Eigen vector of vectors of scalar values
 * @return the matrix representation of the input
 */
template <typename T>
inline Eigen::Matrix<T, -1, -1> to_matrix(
    const std::vector<Eigen::Matrix<T, 1, -1>>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::every_call_is_a_var<T>::value) {
    Eigen::Matrix<T, -1, -1> held;
    if (::nico::auto_chunking::matrix_from_nuisance_rows(held, x)) return held;
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<T, -1, -1> {
#endif
  int rows = x.size();
  if (rows == 0) {
    return {};
  }
  int cols = x[0].size();
  Eigen::Matrix<T, -1, -1> result(rows, cols);
  for (int i = 0, ij = 0; i < cols; i++) {
    for (int j = 0; j < rows; j++, ij++) {
      result.coeffRef(ij) = x[j][i];
    }
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        auto nico_chunked_rows = internal::to_matrix_chunk_rv_list(x);
        if (nico_chunked_rows.rows() > 0 && nico_chunked_rows.cols() > 0) {
          return nico_chunked_rows;
        }
      }
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04; elements = rows x columns)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "to_matrix", x.empty() ? 0L : static_cast<long>(x.size()) * static_cast<long>(x[0].size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
      auto nico_chunked_rows = internal::to_matrix_chunk_rv_list(x);
      if (nico_chunked_rows.rows() > 0 && nico_chunked_rows.cols() > 0) {
        return nico_chunked_rows;
      }
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "to_matrix", x.empty() ? 0L : static_cast<long>(x.size()) * static_cast<long>(x[0].size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a matrix representation of the standard vector of
 * standard vectors with the same dimensions and indexing order.
 *
 * @tparam T type of elements in the vector
 * @param x vector of vectors of scalar values
 * @return the matrix representation of the input
 */
template <typename T>
inline Eigen::Matrix<return_type_t<T, double>, -1, -1>
to_matrix(const std::vector<std::vector<T>>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (::nico::chunked_var::every_call_is_a_var<T>::value) {
    Eigen::Matrix<T, -1, -1> held;
    if (::nico::auto_chunking::matrix_from_nuisance_2d_array(held, x)) return held;
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T, double>, -1, -1> {
#endif
  size_t rows = x.size();
  if (rows == 0) {
    return {};
  }
  size_t cols = x[0].size();
  Eigen::Matrix<return_type_t<T, double>, -1, -1>
      result(rows, cols);
  for (size_t i = 0, ij = 0; i < cols; i++) {
    for (size_t j = 0; j < rows; j++, ij++) {
      result.coeffRef(ij) = x[j][i];
    }
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        auto nico_chunked_rows = internal::to_matrix_chunk_var_2d_list(x);
        if (nico_chunked_rows.rows() > 0 && nico_chunked_rows.cols() > 0) {
          return nico_chunked_rows;
        }
      }
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04; elements = rows x columns)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "to_matrix", x.empty() ? 0L : static_cast<long>(x.size()) * static_cast<long>(x[0].size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
      auto nico_chunked_rows = internal::to_matrix_chunk_var_2d_list(x);
      if (nico_chunked_rows.rows() > 0 && nico_chunked_rows.cols() > 0) {
        return nico_chunked_rows;
      }
    }
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "to_matrix", x.empty() ? 0L : static_cast<long>(x.size()) * static_cast<long>(x[0].size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a matrix representation of the vector in column-major
 * order with the specified number of rows and columns.
 *
 * @tparam EigMat type of the matrix
 *
 * @param x matrix
 * @param m rows
 * @param n columns
 * @return Reshaped inputted matrix
 * @throw <code>std::invalid_argument</code> if the sizes
 * do not match
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, -1, -1>
to_matrix(EigMat&& x, int m, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, -1, -1> {
#endif
  static constexpr const char* function = "to_matrix(matrix)";
  check_size_match(function, "rows * columns", m * n, "vector size", x.size());
  Eigen::Matrix<value_type_t<EigMat>, -1, -1> y
      = std::forward<EigMat>(x);
  y.resize(m, n);
  return y;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (cut TM2: x a column of vars held as ONE arena column with adjoints at stride 1, a bounded vector or any route's
  ////  result held over two stores of the evaluation: stock's reshape of x, column-major, is held over x's own two
  ////  stores by result_held_over_the_two_stores, functions/rearrangement_run_by_chunks.hpp, nothing copied; its
  ////  readers add into x's adjoints in place. Taken before every_call, whose pool matrix no held-matrix reader
  ////  takes; any other x, or m n other than x's size, goes on below as before)
  //// (cut TM2b: the test is a function declared in declarations_of_open_rows_batch_1.hpp and defined after the engine,
  ////  in rearrangement_run_by_chunks.hpp, so the engine's names are looked up where they exist)
  if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    double* nico_values = nullptr;
    double* nico_adjoints = nullptr;
    if (::nico::chunked_functions::a_column_held_as_one_arena_column_with_adjoints(x, static_cast<long>(m),
                                                                                   static_cast<long>(n), nico_values,
                                                                                   nico_adjoints)) {
      return ::nico::chunked_functions::result_held_over_the_two_stores<
          Eigen::Matrix<value_type_t<EigMat>, -1, -1>>(nico_values, nico_adjoints, static_cast<long>(m),
                                                       static_cast<long>(n));
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(m), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x, m, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x, m, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(m), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x, m, n));
    } else {
      using v_t = value_type_t<EigMat>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using rv_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          bool x_held = false;
          bool x_in_cols = false;
          bool x_in_rows = false;
          if constexpr (std::is_same<std::decay_t<EigMat>, mat_t>::value) {
            const auto& x_st = reinterpret_cast<const mat_st_t&>(x);
            x_in_cols = x_st.nico_in_columns()
                && (x.cols() == 0
                    || (x_st.nico_operation_of_the_column(0)
                        & (static_cast<std::uintptr_t>(1) << 50)) == 0);
            x_in_rows = x_st.nico_in_rows();
            x_held = x_in_cols || x_in_rows;
          } else if constexpr (std::is_same<std::decay_t<EigMat>, vec_t>::value) {
            x_held = reinterpret_cast<const col_st_t&>(x).nico_holds_an_operation();
          } else if constexpr (std::is_same<std::decay_t<EigMat>, rv_t>::value) {
            x_held = reinterpret_cast<const rv_st_t&>(x).nico_holds_an_operation();
          }
          if (x_held) {
            check_size_match("to_matrix(matrix)", "rows * columns", m * n, "vector size", x.size());
            if (m == 0 || n == 0) {
              return mat_t(m, n);
            }
            if constexpr (std::is_same<std::decay_t<EigMat>, mat_t>::value) {
              if (x.rows() == m && x.cols() == n) {
                return std::forward<EigMat>(x);
              }
            }
            const Eigen::Index sz = static_cast<Eigen::Index>(m) * static_cast<Eigen::Index>(n);
            vec_t flat;
            bool flat_held = false;
            if constexpr (std::is_same<std::decay_t<EigMat>, vec_t>::value) {
              flat = x;
              flat_held = reinterpret_cast<const col_st_t&>(flat).nico_holds_an_operation();
            } else if constexpr (std::is_same<std::decay_t<EigMat>, rv_t>::value) {
              flat = transpose(x);
              flat_held = reinterpret_cast<const col_st_t&>(flat).nico_holds_an_operation();
            } else if constexpr (std::is_same<std::decay_t<EigMat>, mat_t>::value) {
              const auto& x_st = reinterpret_cast<const mat_st_t&>(x);
              const Eigen::Index R_in = x.rows();
              const Eigen::Index C_in = x.cols();
              if (x_in_cols) {
                const std::uintptr_t h0 = x_st.nico_operation_of_the_column(0);
                ::nico::auto_chunking::operation_is_shared(h0);
                reinterpret_cast<col_st_t&>(flat).nico_hold(h0, R_in);
                for (Eigen::Index j = 1; j < C_in; j++) {
                  vec_t cj;
                  const std::uintptr_t hj = x_st.nico_operation_of_the_column(j);
                  ::nico::auto_chunking::operation_is_shared(hj);
                  reinterpret_cast<col_st_t&>(cj).nico_hold(hj, R_in);
                  flat = append_row(flat, cj);
                }
                flat_held = reinterpret_cast<const col_st_t&>(flat).nico_holds_an_operation();
              } else if (x_in_rows) {
                const Eigen::Index S_seed = (sz > C_in) ? sz : C_in;
                vec_t z_seed = rep_vector(v_t(0.0), static_cast<int>(S_seed));
                if (!reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
                  throw std::logic_error("nico::auto_chunking: to_matrix requires chunked seed for row-held matrix");
                }
                vec_t acc = z_seed;
                //// (cut HV1 c, cdb946f3's 18:2x: the piece from the calculator, min(48, chunk_size - 1); each piece a fresh
                ////  block of the tape's arena, appended as a Map of exactly its nb elements, the remainder too. The old
                ////  tile of 50 appended whole after 48 carried two elements that were not the matrix's)
                const Eigen::Index nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1));
                static_assert(sizeof(v_t) == sizeof(stan::math::var), "to_matrix: the arena's words are read as the element type");
                v_t* tile_data = nullptr;
                Eigen::Index nb = 0;
                for (Eigen::Index j = 0; j < C_in; j++) {
                  for (Eigen::Index i = 0; i < R_in; i++) {
                    vec_t ri;
                    const std::uintptr_t hi = x_st.nico_operation_of_the_row(i);
                    ::nico::auto_chunking::operation_is_shared(hi);
                    reinterpret_cast<col_st_t&>(ri).nico_hold(hi, C_in);
                    if (nb == 0) tile_data = reinterpret_cast<v_t*>(::nico::auto_chunking::vars_on_the_arena(nico_piece));
                    tile_data[nb++] = ::nico::auto_chunking::element_of_a_held_vector(ri, j);
                    if (nb == nico_piece) {
                      Eigen::Map<vec_t> tile(tile_data, nb);
                      acc = append_row(acc, tile);
                      nb = 0;
                    }
                  }
                }
                if (nb > 0) {
                  Eigen::Map<vec_t> piece(tile_data, nb);
                  acc = append_row(acc, piece);
                }
                flat = tail(acc, static_cast<int>(sz));
                flat_held = reinterpret_cast<const col_st_t&>(flat).nico_holds_an_operation();
              }
            }
            if (!flat_held) {
              throw std::logic_error("nico::auto_chunking: to_matrix failed to produce chunked flat vector");
            }
            const bool cut_m = ::nico::auto_chunking::buffer_can_wait(m)
                               && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m));
            const bool cut_n = ::nico::auto_chunking::buffer_can_wait(n)
                               && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n));
            if (cut_m && (!cut_n || m >= n)) {
              mat_t out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              out_st.nico_wait(m, n);
              for (int j = 0; j < n; j++) {
                vec_t cj = segment(flat, static_cast<size_t>(j) * static_cast<size_t>(m) + 1, static_cast<size_t>(m));
                if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
                  throw std::logic_error("nico::auto_chunking: to_matrix column segment not held");
                }
                const std::uintptr_t hj = reinterpret_cast<const col_st_t&>(cj).nico_operation();
                ::nico::auto_chunking::operation_is_shared(hj);
                ::nico::auto_chunking::a_vector_holds_the_operation(hj);
                out_st.nico_hold_the_column(j, hj);
              }
              return out;
            }
            if (cut_n) {
              vec_t z_seed = rep_vector(v_t(0.0), static_cast<int>(sz));
              if (!reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation()) {
                throw std::logic_error("nico::auto_chunking: to_matrix requires chunked seed for row-held output");
              }
              mat_t out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              out_st.nico_wait_in_rows(m, n);
              for (int i = 0; i < m; i++) {
                vec_t acc = z_seed;
                //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's
                ////  arena, its words read as the element type)
                for (int pos = 0, nico_piece = static_cast<int>(std::max<long>(1, std::min<long>(48, ::nico::auto_chunking::chunk_size_of_the_model() - 1))); pos < n; pos += nico_piece) {
                  const int blk = (n - pos < nico_piece) ? (n - pos) : nico_piece;
                  static_assert(sizeof(v_t) == sizeof(stan::math::var), "to_matrix: the arena's words are read as the element type");
                  Eigen::Map<vec_t> tile(reinterpret_cast<v_t*>(::nico::auto_chunking::vars_on_the_arena(blk)), blk);
                  ::nico::chunked_var::stans_own_body([&]() -> bool {
                    for (int k = 0; k < blk; k++) {
                      tile.coeffRef(k) = ::nico::auto_chunking::element_of_a_held_vector(flat,
                                                                                         static_cast<Eigen::Index>(i)
                                                                                             + static_cast<Eigen::Index>(pos + k)
                                                                                                   * static_cast<Eigen::Index>(m));
                    }
                    return true;
                  });
                  acc = stan::math::append_row(
                      acc,
                      tile);
                }
                vec_t ri = tail(acc, n);
                if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                  throw std::logic_error("nico::auto_chunking: to_matrix row tail not held");
                }
                const std::uintptr_t hi = reinterpret_cast<const col_st_t&>(ri).nico_operation();
                ::nico::auto_chunking::operation_is_shared(hi);
                ::nico::auto_chunking::a_vector_holds_the_operation(hi);
                out_st.nico_hold_the_row(i, hi);
              }
              return out;
            }
            if (!::nico::auto_chunking::rows_are_cut(static_cast<long>(m))
                && !::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
              return ::nico::chunked_var::stans_own_body([&]() -> mat_t {
                mat_t out_mat(m, n);
                for (int col_idx = 0; col_idx < n; col_idx++) {
                  for (int row_idx = 0; row_idx < m; row_idx++) {
                    out_mat.coeffRef(row_idx, col_idx) = ::nico::auto_chunking::element_of_a_held_vector(
                        flat, static_cast<Eigen::Index>(col_idx) * static_cast<Eigen::Index>(m)
                                  + static_cast<Eigen::Index>(row_idx));
                  }
                }
                return out_mat;
              });
            }
            throw std::logic_error("nico::auto_chunking: to_matrix reshape failed on cut dimensions");
          }
        }
      }
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a matrix representation of the vector in column-major
 * order with the specified number of rows and columns.
 *
 * @tparam T type of elements in the vector
 * @param x vector of values
 * @param m rows
 * @param n columns
 * @return the matrix representation of the input
 * @throw <code>std::invalid_argument</code>
 * if the sizes do not match
 */
template <typename T>
inline auto to_matrix(const std::vector<T>& x, int m, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  static constexpr const char* function = "to_matrix(array)";
  check_size_match(function, "rows * columns", m * n, "vector size", x.size());
  return Eigen::Map<const Eigen::Matrix<T, -1, -1>>(
      &x[0], m, n);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(m), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if constexpr (::nico::chunked_var::every_call_is_a_var<T>::value) {
      nico_plain_of_the_call held;
      if (::nico::auto_chunking::matrix_from_an_array_read_of_the_nuisance_block(held, x, m, n)) return held;
    }
    //// (agent 071, 25 Nov: min(49, chunk_size) vars or more, chunk by chunk, functions/to_matrix.hpp, column-major
    ////  as Stan's Map(&x[0], m, n): element k of the result is x[k]; the same route as the col_major overload below)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<nico_plain_of_the_call, std::vector<T>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(x.size()), x)) {
        check_size_match("to_matrix of an array", "rows * columns", m * n, "vector size", x.size());
        return ::nico::chunked_functions::copy_by_chunks<nico_plain_of_the_call>(x, m, n);
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x, m, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x, m, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(m), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x, m, n));
    } else {
      using v_t = std::decay_t<T>;
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        const Eigen::Index sz = static_cast<Eigen::Index>(x.size());
        if (m > 0 && n > 0 && static_cast<long>(m) * static_cast<long>(n) == static_cast<long>(sz)
            && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_matrix(to_vector(x), m, n);
        }
      }
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a matrix representation of the vector in column-major
 * order with the specified number of rows and columns.
 *
 * @param x vector of values
 * @param m rows
 * @param n columns
 * @return the matrix representation of the input
 * @throw <code>std::invalid_argument</code>
 * if the sizes do not match
 */
inline Eigen::Matrix<double, -1, -1> to_matrix(
    const std::vector<int>& x, int m, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<double, -1, -1> {
#endif
  static constexpr const char* function = "to_matrix(array)";
  int x_size = x.size();
  check_size_match(function, "rows * columns", m * n, "vector size", x_size);
  Eigen::Matrix<double, -1, -1> result(m, n);
  for (int i = 0; i < x_size; i++) {
    result.coeffRef(i) = x[i];
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(m), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x, m, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x, m, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(m), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x, m, n));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a matrix representation of the vector in column-major
 * order with the specified number of rows and columns.
 *
 * @tparam EigMat type of the matrix
 *
 * @param x matrix
 * @param m rows
 * @param n columns
 * @param col_major column-major indicator:
 * if 1, output matrix is transversed in column-major order,
 * if 0, output matrix is transversed in row-major order,
 * otherwise function throws std::invalid_argument
 * @return Reshaped inputted matrix
 * @throw <code>std::invalid_argument</code>
 * if the sizes do not match
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline Eigen::Matrix<value_type_t<EigMat>, -1, -1>
to_matrix(EigMat&& x, int m, int n, bool col_major) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<EigMat>, -1, -1> {
#endif
  if (col_major) {
    return to_matrix(std::forward<EigMat>(x), m, n);
  } else {
    Eigen::Matrix<value_type_t<EigMat>, -1, -1> res
        = to_matrix(std::forward<EigMat>(x), n, m);
    res.transposeInPlace();
    return res;
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(m), decltype(n), decltype(col_major)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x, m, n, col_major)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x, m, n, col_major);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(m), decltype(n), decltype(col_major)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x, m, n, col_major));
    } else {
      using v_t = value_type_t<EigMat>;
      if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value) {
        const Eigen::Index sz = x.size();
        if (m > 0 && n > 0 && static_cast<long>(m) * static_cast<long>(n) == static_cast<long>(sz)
            && ::nico::auto_chunking::buffer_can_wait(sz)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(sz))) {
          bool connected = false;
          if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<v_t, -1, -1>>::value) {
            const auto& x_st = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(x);
            connected = x_st.nico_in_columns() || x_st.nico_in_rows() || ::nico::auto_chunking::element_is_the_engines(x);
          } else {
            connected = ::nico::auto_chunking::element_is_the_engines(x);
          }
          if (connected) {
            if (col_major) {
              return to_matrix(std::forward<EigMat>(x), m, n);
            } else {
              return transpose(to_matrix(std::forward<EigMat>(x), n, m));
            }
          }
        }
      }
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a matrix representation of the vector in column-major
 * order with the specified number of rows and columns.
 *
 * @tparam T type of elements in the vector
 * @param x vector of values
 * @param m rows
 * @param n columns
 * @param col_major column-major indicator:
 * if 1, output matrix is transversed in column-major order,
 * if 0, output matrix is transversed in row-major order,
 * otherwise function throws std::invalid_argument
 * @return the matrix representation of the input
 * @throw <code>std::invalid_argument</code>
 * if the sizes do not match
 */
template <typename T>
inline Eigen::Matrix<return_type_t<T, double>, -1, -1>
to_matrix(const std::vector<T>& x, int m, int n, bool col_major) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (open rows batch 1, 25 Nov: min(49, chunk_size) vars or more, chunk by chunk, functions/to_matrix.hpp, in
  ////  column-major order (Stan's to_matrix(x, m, n)) or row-major (result(i, j) = x[i n + j]); Stan's own check)
  if constexpr (::nico::chunked_functions::a_rearrangement_takes<Eigen::Matrix<return_type_t<T, double>, -1, -1>,
                                                                 std::vector<T>>::value) {
    if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(x.size()), x)) {
      check_size_match("to_matrix", "rows * columns", m * n, "matrix size", x.size());
      if (col_major) {
        return ::nico::chunked_functions::copy_by_chunks<Eigen::Matrix<return_type_t<T, double>, -1, -1>>(x, m, n);
      }
      return ::nico::chunked_functions::to_matrix_in_rows_by_chunks<Eigen::Matrix<return_type_t<T, double>, -1, -1>>(
          x, m, n);
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T, double>, -1, -1> {
#endif
  if (col_major) {
    return to_matrix(x, m, n);
  }
  check_size_match("to_matrix", "rows * columns", m * n, "matrix size",
                   x.size());
  Eigen::Matrix<return_type_t<T, double>, -1, -1>
      result(m, n);
  for (int i = 0, ij = 0; i < m; i++) {
    for (int j = 0; j < n; j++, ij++) {
      result.coeffRef(i, j) = x[ij];
    }
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(m), decltype(n), decltype(col_major)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix>(x, m, n, col_major)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_matrix, false>(
          [](const auto&... nico_a) { return to_matrix(nico_a...); }, x, m, n, col_major);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(m), decltype(n), decltype(col_major)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_matrix(nico_a...); }(x, m, n, col_major));
    } else {
      using v_t = std::decay_t<T>;
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        const Eigen::Index sz = static_cast<Eigen::Index>(x.size());
        if (m > 0 && n > 0 && static_cast<long>(m) * static_cast<long>(n) == static_cast<long>(sz)
            && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          if (col_major) {
            return to_matrix(to_vector(x), m, n);
          } else {
            return transpose(to_matrix(to_vector(x), n, m));
          }
        }
      }
      //// (agent 094, QC #3 21:3x: the stop before Stan's own whole body, B03 / G04)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_matrix", static_cast<long>(x.size()));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
