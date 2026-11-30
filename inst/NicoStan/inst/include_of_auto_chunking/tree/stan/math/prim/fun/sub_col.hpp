#ifndef STAN_MATH_PRIM_FUN_SUB_COL_HPP
#define STAN_MATH_PRIM_FUN_SUB_COL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <algorithm>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return a nrows x 1 subcolumn starting at (i-1, j-1).
 *
 * @tparam T type of the matrix
 * @param m Matrix.
 * @param i Starting row + 1.
 * @param j Starting column + 1.
 * @param nrows Number of rows in block.
 * @throw std::out_of_range if either index is out of range.
 */
template <
    typename T, require_matrix_t<T>* = nullptr,
    require_all_not_nonscalar_prim_or_rev_kernel_expression_t<T>* = nullptr>
inline auto sub_col(const T& m, size_t i, size_t j, size_t nrows) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_row_index("sub_col", "i", m, i);
  if (nrows > 0) {
    check_row_index("sub_col", "i+nrows-1", m, i + nrows - 1);
  }
  check_column_index("sub_col", "j", m, j);
  return m.col(j - 1).segment(i - 1, nrows);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(i), decltype(j), decltype(nrows)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sub_col>(m, i, j, nrows)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sub_col, false>(
          [](const auto&... nico_a) { return sub_col(nico_a...); }, m, i, j, nrows);
    }
    //// (open rows batch 1: more than min(50, chunk_size) rows, chunk by chunk, functions/sub_col.hpp; Stan's own checks
    ////  first. After the engine's own route above, which takes a held matrix with nothing made; the copy is for the rest)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<nico_plain_of_the_call, T>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(nrows), m)) {
        check_row_index("sub_col", "i", m, i);
        check_row_index("sub_col", "i+nrows-1", m, i + nrows - 1);
        check_column_index("sub_col", "j", m, j);
        return ::nico::chunked_functions::sub_col_by_chunks<nico_plain_of_the_call>(
            m, static_cast<long>(i), static_cast<long>(j), static_cast<long>(nrows));
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(i), decltype(j), decltype(nrows)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sub_col(nico_a...); }(m, i, j, nrows));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        using v_t = value_type_t<T>;
        using vec_t = Eigen::Matrix<v_t, -1, 1>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
        const bool m_in_cols = m_st.nico_in_columns();
        const bool m_in_rows = m_st.nico_in_rows();
        const bool bounds_ok = (nrows > 0 && i >= 1 && j >= 1
                                && j <= static_cast<size_t>(m.cols())
                                && i <= static_cast<size_t>(m.rows())
                                && nrows <= static_cast<size_t>(m.rows()) - i + 1);
        if (bounds_ok && !m_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nrows)) || m_in_cols)
            && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(nrows))
            && (::nico::auto_chunking::rows_are_cut(static_cast<long>(nrows))
                || (m_in_cols && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.rows()))))) {
          return segment(col(m, j), i, nrows);
        }
        if (bounds_ok && m_in_rows && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nrows))
            && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(nrows))
            && (::nico::auto_chunking::rows_are_cut(static_cast<long>(nrows))
                || ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.cols())))) {
          //// (element j of each of the nrows held operations m's table names from i on, gathered into ONE block
          ////  of the storage made once, with no vector made per element; the same vars the 50-var pieces held;
          ////  one with no held operation: the next way below, as before)
          const stan::math::var* const gathered = ::nico::auto_chunking::vars_gathered_into_one_block(
              static_cast<long>(nrows),
              [&](const long r, stan::math::var& var_of_r) {
                const std::uintptr_t entry = m_st.nico_table()[static_cast<Eigen::Index>(i - 1 + r)];
                const std::uintptr_t h = entry >> 3;
                if ((entry & 7) == 1 && h > 0 && (h & (static_cast<std::uintptr_t>(1) << 50)) == 0) {
                  ::nico::auto_chunking::operation_is_shared(h);
                  var_of_r = ::nico::auto_chunking::row_of_an_operation(
                      static_cast<long>(h) - 1,
                      static_cast<long>(j - 1));
                  return true;
                }
                const vec_t r_v = stan::math::to_vector(stan::math::row(
                    m,
                    i + static_cast<std::size_t>(r)));
                if (!reinterpret_cast<const col_st_t&>(r_v).nico_holds_an_operation()) {
                  return false;
                }
                var_of_r = ::nico::auto_chunking::element_of_a_held_vector(
                    r_v,
                    static_cast<Eigen::Index>(j - 1));
                return true;
              });
          if (gathered != nullptr) {
            //// (the result reads the gathered block where it is, no second copy; a writer of it takes a buffer of
            ////  its own first: storage_of_a_vector_of_var.hpp 1222-1227)
            vec_t out;
            reinterpret_cast<col_st_t&>(out).nico_view(
                gathered,
                static_cast<Eigen::Index>(nrows));
            return out;
          }
        }
        if (bounds_ok && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nrows))) {
          if (m_in_cols
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.rows()))) {
            const vec_t c_j = col(m, j);
            if (reinterpret_cast<const col_st_t&>(c_j).nico_holds_an_operation()) {
              vec_t out = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(static_cast<Eigen::Index>(nrows)); });
              for (size_t r = 0; r < nrows; r++) {
                out.coeffRef(static_cast<Eigen::Index>(r))
                    = ::nico::auto_chunking::element_of_a_held_vector(
                        c_j, static_cast<Eigen::Index>(i - 1 + r));
              }
              return out;
            }
          }
          if (m_in_rows
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.cols()))) {
            vec_t out = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(static_cast<Eigen::Index>(nrows)); });
            bool ok = true;
            for (size_t r = 0; r < nrows; r++) {
              const vec_t r_v = to_vector(row(m, i + r));
              if (!reinterpret_cast<const col_st_t&>(r_v).nico_holds_an_operation()) {
                ok = false;
                break;
              }
              out.coeffRef(static_cast<Eigen::Index>(r))
                  = ::nico::auto_chunking::element_of_a_held_vector(
                      r_v, static_cast<Eigen::Index>(j - 1));
            }
            if (ok) {
              return out;
            }
          }
        }
      }
      //// (agent 087, 25 Nov: no chunked route took the call: Stan's own whole body never runs above min(50,
      ////  chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sub_col", static_cast<long>(nrows));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sub_col", static_cast<long>(nrows));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
