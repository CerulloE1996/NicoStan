#ifndef STAN_MATH_PRIM_FUN_BLOCK_HPP
#define STAN_MATH_PRIM_FUN_BLOCK_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/sub_col.hpp>
#include <stan/math/prim/fun/sub_row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return a nrows x ncols submatrix starting at (i-1, j-1).
 *
 * @tparam T type of elements in the matrix
 * @param m Matrix.
 * @param i Starting row.
 * @param j Starting column.
 * @param nrows Number of rows in block.
 * @param ncols Number of columns in block.
 * @throw std::out_of_range if either index is out of range.
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline auto block(const T& m, size_t i, size_t j, size_t nrows, size_t ncols) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_row_index("block", "i", m, i);
  check_row_index("block", "i+nrows-1", m, i + nrows - 1);
  check_column_index("block", "j", m, j);
  check_column_index("block", "j+ncols-1", m, j + ncols - 1);
  return m.block(i - 1, j - 1, nrows, ncols);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(i), decltype(j), decltype(nrows), decltype(ncols)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_block>(m, i, j, nrows, ncols)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_block, false>(
          [](const auto&... nico_a) { return block(nico_a...); }, m, i, j, nrows, ncols);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(i), decltype(j), decltype(nrows), decltype(ncols)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return block(nico_a...); }(m, i, j, nrows, ncols));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (nrows > 0 && ncols > 0 && i >= 1 && j >= 1
            && i <= static_cast<size_t>(m.rows())
            && j <= static_cast<size_t>(m.cols())
            && nrows <= static_cast<size_t>(m.rows()) - i + 1
            && ncols <= static_cast<size_t>(m.cols()) - j + 1) {
          using v_t = value_type_t<T>;
          using vec_t = Eigen::Matrix<v_t, -1, 1>;
          using mat_t = Eigen::Matrix<v_t, -1, -1>;
          using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
          using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
          const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
          const bool m_in_cols = m_st.nico_in_columns();
          const bool m_in_rows = m_st.nico_in_rows();
          if (!m_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nrows)) || m_in_cols)
              && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(nrows))
              && (::nico::auto_chunking::rows_are_cut(static_cast<long>(nrows))
                  || (m_in_cols && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.rows()))))) {
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (size_t c = 0; c < ncols; c++) {
              vec_t col_c = segment(col(m, j + c), i, nrows);
              if (!reinterpret_cast<const col_st_t&>(col_c).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols));
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_c).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(static_cast<Eigen::Index>(c), h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
          if (!m_in_cols && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(ncols)) || m_in_rows)
              && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(ncols))
              && (::nico::auto_chunking::rows_are_cut(static_cast<long>(ncols))
                  || (m_in_rows && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.cols()))))) {
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (size_t r = 0; r < nrows; r++) {
              vec_t row_r = segment(to_vector(row(m, i + r)), j, ncols);
              if (!reinterpret_cast<const col_st_t&>(row_r).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait_in_rows(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols));
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_r).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(static_cast<Eigen::Index>(r), h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
          if (m_in_cols && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(ncols))
              && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(ncols))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.rows()))) {
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (size_t r = 0; r < nrows; r++) {
              vec_t row_r = to_vector(sub_row(m, i + r, j, ncols));
              if (!reinterpret_cast<const col_st_t&>(row_r).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait_in_rows(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols));
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_r).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(static_cast<Eigen::Index>(r), h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
          if (m_in_rows && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nrows))
              && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(nrows))
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.cols()))) {
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (size_t c = 0; c < ncols; c++) {
              vec_t col_c = sub_col(m, i, j + c, nrows);
              if (!reinterpret_cast<const col_st_t&>(col_c).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols));
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_c).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(static_cast<Eigen::Index>(c), h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
          if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nrows * ncols))) {
            if (m_in_cols
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.rows()))) {
              mat_t out = ::nico::chunked_var::stans_own_body([&]() -> mat_t { return mat_t(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols)); });
              bool ok = true;
              for (size_t c = 0; c < ncols; c++) {
                const vec_t c_v = col(m, j + c);
                if (!reinterpret_cast<const col_st_t&>(c_v).nico_holds_an_operation()) {
                  ok = false;
                  break;
                }
                for (size_t r = 0; r < nrows; r++) {
                  out.coeffRef(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c))
                      = ::nico::auto_chunking::element_of_a_held_vector(
                          c_v, static_cast<Eigen::Index>(i - 1 + r));
                }
              }
              if (ok) {
                return out;
              }
            }
            if (m_in_rows
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.cols()))) {
              mat_t out = ::nico::chunked_var::stans_own_body([&]() -> mat_t { return mat_t(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols)); });
              bool ok = true;
              for (size_t r = 0; r < nrows; r++) {
                const vec_t r_v = to_vector(row(m, i + r));
                if (!reinterpret_cast<const col_st_t&>(r_v).nico_holds_an_operation()) {
                  ok = false;
                  break;
                }
                for (size_t c = 0; c < ncols; c++) {
                  out.coeffRef(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c))
                      = ::nico::auto_chunking::element_of_a_held_vector(
                          r_v, static_cast<Eigen::Index>(j - 1 + c));
                }
              }
              if (ok) {
                return out;
              }
            }
          }
        }
      }
      //// (cut SB2: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("block", static_cast<long>(nrows * ncols));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
