#ifndef STAN_MATH_PRIM_FUN_SUB_ROW_HPP
#define STAN_MATH_PRIM_FUN_SUB_ROW_HPP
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
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return a 1 x ncols subrow starting at (i-1, j-1).
 *
 * @tparam T type of the matrix
 * @param m Matrix Input matrix.
 * @param i Starting row + 1.
 * @param j Starting column + 1.
 * @param ncols Number of columns in block.
 * @throw std::out_of_range if either index is out of range.
 */
template <
    typename T, require_matrix_t<T>* = nullptr,
    require_all_not_nonscalar_prim_or_rev_kernel_expression_t<T>* = nullptr>
inline auto sub_row(const T& m, size_t i, size_t j, size_t ncols) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_row_index("sub_row", "i", m, i);
  check_column_index("sub_row", "j", m, j);
  if (ncols > 0) {
    check_column_index("sub_col", "j+ncols-1", m, j + ncols - 1);
  }
  return m.row(i - 1).segment(j - 1, ncols);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(i), decltype(j), decltype(ncols)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sub_row>(m, i, j, ncols)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sub_row, false>(
          [](const auto&... nico_a) { return sub_row(nico_a...); }, m, i, j, ncols);
    }
    //// (open rows batch 1: min(49, chunk_size) columns or more, chunk by chunk, functions/sub_row.hpp; Stan's own
    ////  checks first. After the engine's own route above, which takes a held matrix with nothing made; the copy is for
    ////  the rest)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<nico_plain_of_the_call, T>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(ncols), m)) {
        check_row_index("sub_row", "i", m, i);
        check_column_index("sub_row", "j", m, j);
        check_column_index("sub_col", "j+ncols-1", m, j + ncols - 1);
        return ::nico::chunked_functions::sub_row_by_chunks<nico_plain_of_the_call>(
            m, static_cast<long>(i), static_cast<long>(j), static_cast<long>(ncols));
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(i), decltype(j), decltype(ncols)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sub_row(nico_a...); }(m, i, j, ncols));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        using v_t = value_type_t<T>;
        using vec_t = Eigen::Matrix<v_t, -1, 1>;
        using rv_t = Eigen::Matrix<v_t, 1, -1>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
        const bool m_in_cols = m_st.nico_in_columns();
        const bool m_in_rows = m_st.nico_in_rows();
        const bool bounds_ok = (ncols > 0 && i >= 1 && j >= 1
                                && i <= static_cast<size_t>(m.rows())
                                && j <= static_cast<size_t>(m.cols())
                                && ncols <= static_cast<size_t>(m.cols()) - j + 1);
        if (bounds_ok && !m_in_cols && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(ncols)) || m_in_rows)
            && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(ncols))
            && (::nico::auto_chunking::rows_are_cut(static_cast<long>(ncols))
                || (m_in_rows && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.cols()))))) {
          return rv_t(transpose(segment(to_vector(row(m, i)), j, ncols)));
        }
        if (bounds_ok && m_in_cols && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(ncols))
            && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(ncols))
            && (::nico::auto_chunking::rows_are_cut(static_cast<long>(ncols))
                || ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.rows())))) {
          const Eigen::Index seed_len = std::max<Eigen::Index>(
              static_cast<Eigen::Index>(ncols),
              m.rows());
          vec_t acc = stan::math::rep_vector(
              v_t(0.0),
              static_cast<int>(seed_len));
          bool ok = reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation();
          //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
          for (std::size_t c0 = 0, nico_piece = static_cast<std::size_t>(std::max<long>(1, std::min<long>(48, ::nico::auto_chunking::chunk_size_of_the_model() - 1))); ok && c0 < ncols; c0 += nico_piece) {
            const std::size_t blk = (ncols - c0 < nico_piece) ? (ncols - c0) : nico_piece;
            Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(static_cast<Eigen::Index>(blk)), static_cast<Eigen::Index>(blk));
            for (std::size_t k = 0; k < blk; k++) {
              const vec_t c_v = stan::math::col(
                  m,
                  j + c0 + k);
              if (!reinterpret_cast<const col_st_t&>(c_v).nico_holds_an_operation()) {
                ok = false;
                break;
              }
              chunk_v.coeffRef(static_cast<Eigen::Index>(k))
                  = ::nico::auto_chunking::element_of_a_held_vector(
                      c_v,
                      static_cast<Eigen::Index>(i - 1));
            }
            if (ok) {
              acc = stan::math::append_row(
                  acc,
                  chunk_v);
            }
          }
          if (ok) {
            vec_t out = stan::math::tail(
                acc,
                static_cast<int>(ncols));
            if (reinterpret_cast<const col_st_t&>(out).nico_holds_an_operation()) {
              return rv_t(stan::math::transpose(out));
            }
          }
        }
        if (bounds_ok && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(ncols))) {
          if (m_in_rows
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.cols()))) {
            const vec_t r_i = to_vector(row(m, i));
            if (reinterpret_cast<const col_st_t&>(r_i).nico_holds_an_operation()) {
              rv_t out = ::nico::chunked_var::stans_own_body([&]() -> rv_t { return rv_t(static_cast<Eigen::Index>(ncols)); });
              for (size_t c = 0; c < ncols; c++) {
                out.coeffRef(static_cast<Eigen::Index>(c))
                    = ::nico::auto_chunking::element_of_a_held_vector(
                        r_i, static_cast<Eigen::Index>(j - 1 + c));
              }
              return out;
            }
          }
          if (m_in_cols
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.rows()))) {
            rv_t out = ::nico::chunked_var::stans_own_body([&]() -> rv_t { return rv_t(static_cast<Eigen::Index>(ncols)); });
            bool ok = true;
            for (size_t c = 0; c < ncols; c++) {
              const vec_t c_v = col(m, j + c);
              if (!reinterpret_cast<const col_st_t&>(c_v).nico_holds_an_operation()) {
                ok = false;
                break;
              }
              out.coeffRef(static_cast<Eigen::Index>(c))
                  = ::nico::auto_chunking::element_of_a_held_vector(
                      c_v, static_cast<Eigen::Index>(i - 1));
            }
            if (ok) {
              return out;
            }
          }
        }
      }
      //// (agent 087, 25 Nov: no chunked route took the call: Stan's own whole body never runs at min(49,
      ////  chunk_size) elements or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sub_row", static_cast<long>(ncols));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("sub_row", static_cast<long>(ncols));
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
