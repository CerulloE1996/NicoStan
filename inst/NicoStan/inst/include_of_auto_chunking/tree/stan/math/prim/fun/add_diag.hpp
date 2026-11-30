#ifndef STAN_MATH_PRIM_FUN_ADD_DIAG_HPP
#define STAN_MATH_PRIM_FUN_ADD_DIAG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/add_diag_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <stan/math/prim/fun/as_column_vector_or_scalar.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif
#include <algorithm>

namespace stan {
namespace math {

/**
 * Returns a Matrix with values added along the main diagonal
 *
 * @tparam T_m type of element in Eigen::Matrix
 * @tparam T_a Type of element(s) to add along the diagonal
 *
 * @param mat a matrix
 * @param to_add scalar value or column vector or row vector to add along the
 * diagonal
 * @return a matrix with to_add added along main diagonal
 */
template <typename T_m, typename T_a, typename = require_eigen_t<T_m>,
          typename = require_any_t<is_eigen_vector<T_a>, is_stan_scalar<T_a>>>
inline typename Eigen::Matrix<return_type_t<T_m, T_a>, -1,
                              -1>
add_diag(const T_m &mat, const T_a &to_add) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a plain column-major matrix of vars or numbers, not held by the engine, and a plain vector or a scalar, the
  ////  result vars and bigger than min(50, chunk_size) elements: Stan's own add_diag chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/add_diag.hpp; agent 024, 25 Nov. A matrix the engine holds in columns or
  ////  rows stays on the held-column route below. The result type is this function's own declared return type.)
  using nico_result_of_add_diag = decltype(add_diag(mat, to_add));
  using nico_mat_d = std::decay_t<T_m>;
  using nico_add_d = std::decay_t<T_a>;
  //// (add_diag(A, d), A a bounded matrix of vars held by the engine and d a data vector (an Eigen::Map of numbers, as
  ////  stanc gives data), reached the stop below on 961 elements (31 x 31, laptop batch 3): the Map is not its own plain
  ////  type, so this route was never compiled for it, and the held A was sent to the held-column route, which does not
  ////  take a matrix of 31 rows (rows_are_cut). Now (1) to_add may also be a vector of numbers read in place
  ////  (DirectAccessBit, inner stride 1 checked below), as operand_of reads a column of numbers
  ////  (functions/operands_of_a_function_run_by_chunks.hpp:489-492); (2) a held mat takes this route too, read a line
  ////  at a time by matrix_operand_of (W-ROUTES, operands_of_a_function_run_by_chunks.hpp:1314-1321), as the gate of
  ////  diag_pre_multiply (stan/math/rev/fun/diag_pre_multiply.hpp) sends a held matrix to its chunked file. One route
  ////  for every size; Stan's own body in every chunk, functions/add_diag.hpp. The gate of before is kept below, never
  ////  compiled.)
  constexpr bool nico_add_is_numbers_in_place = []() {
    if constexpr (is_eigen<nico_add_d>::value) {
      return std::is_same<typename nico_add_d::Scalar, double>::value
             && (static_cast<unsigned int>(nico_add_d::Flags) & Eigen::DirectAccessBit) != 0;
    } else {
      return false;
    }
  }();
  //// (cut AD1: a data matrix, an Eigen::Map of numbers as stanc gives data, takes the same route: the body reads a
  ////  matrix of numbers (m_has_vars false, functions/add_diag.hpp :37), matrix_operand_of in place or into the store
  ////  (functions/operands_of_a_function_run_by_chunks.hpp :1650-1659), in the forward only)
  constexpr bool nico_mat_is_numbers = []() {
    if constexpr (is_eigen<nico_mat_d>::value) {
      return std::is_same<typename nico_mat_d::Scalar, double>::value
             && (static_cast<unsigned int>(nico_mat_d::Flags) & Eigen::DirectAccessBit) != 0;
    } else {
      return false;
    }
  }();
  if constexpr (is_var<return_type_t<T_m, T_a>>::value
                && (std::is_same<nico_mat_d, plain_type_t<nico_mat_d>>::value || nico_mat_is_numbers)
                && !static_cast<bool>(nico_mat_d::IsRowMajor)
                && (is_stan_scalar<nico_add_d>::value
                    || std::is_same<nico_add_d, plain_type_t<nico_add_d>>::value
                    || nico_add_is_numbers_in_place)) {
    bool nico_add_is_read_in_place = true;
    if constexpr (nico_add_is_numbers_in_place && !std::is_same<nico_add_d, plain_type_t<nico_add_d>>::value) {
      nico_add_is_read_in_place = to_add.innerStride() == 1;
    }
    if (nico_add_is_read_in_place
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(mat.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(to_add)) {
      return ::nico::chunked_functions::add_diag_by_chunks<nico_result_of_add_diag>(mat, to_add);
    }
  }
#ifdef NICOSTAN_THE_GATE_OF_ADD_DIAG_OF_BEFORE_THE_MAP_AND_HELD_MATRIX_FIX
  if constexpr (is_var<return_type_t<T_m, T_a>>::value
                && std::is_same<nico_mat_d, plain_type_t<nico_mat_d>>::value
                && !static_cast<bool>(nico_mat_d::IsRowMajor)
                && (is_stan_scalar<nico_add_d>::value
                    || std::is_same<nico_add_d, plain_type_t<nico_add_d>>::value)) {
    bool nico_mat_is_held = false;
    if constexpr (std::is_same<nico_mat_d, nico_result_of_add_diag>::value) {
      const auto& nico_mst = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(mat);
      nico_mat_is_held = nico_mst.nico_in_columns() || nico_mst.nico_in_rows();
    }
    if (!nico_mat_is_held
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(mat.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(to_add)) {
      return ::nico::chunked_functions::add_diag_by_chunks<nico_result_of_add_diag>(mat, to_add);
    }
  }
#endif
  auto nico_body_of_the_call = [&]() -> typename Eigen::Matrix<return_type_t<T_m, T_a>, -1, -1> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
  ////  evaluation runs outside a chunk, B03 / G04; agent 024, 25 Nov)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("add_diag", static_cast<long>(mat.size()));
#endif
  if (is_vector<T_a>::value) {
    const size_t length_diag = std::min(mat.rows(), mat.cols());
    check_consistent_size("add_diag", "number of elements of to_add", to_add,
                          length_diag);
  }
  Eigen::Matrix<return_type_t<T_m, T_a>, -1, -1> out
      = mat;
  out.diagonal().array()
      += as_array_or_scalar(as_column_vector_or_scalar(to_add));
  return out;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(mat), decltype(to_add)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    bool nico_skip_held_diag = false;
    if constexpr (is_vector<T_a>::value
                  && std::is_same<std::decay_t<T_m>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
      using nico_vt = stan::math::var_value<double>;
      const auto& nico_mst = reinterpret_cast<const Eigen::DenseStorage<nico_vt, -1, -1, -1, 0>&>(mat);
      if (nico_mst.nico_in_columns() || nico_mst.nico_in_rows()) {
        if constexpr (std::is_same<std::decay_t<T_a>, Eigen::Matrix<nico_vt, -1, 1>>::value) {
          nico_skip_held_diag = reinterpret_cast<const Eigen::DenseStorage<nico_vt, -1, -1, 1, 0>&>(to_add).nico_holds_an_operation();
        } else if constexpr (std::is_same<std::decay_t<T_a>, Eigen::Matrix<nico_vt, 1, -1>>::value) {
          nico_skip_held_diag = reinterpret_cast<const Eigen::DenseStorage<nico_vt, -1, 1, -1, 0>&>(to_add).nico_holds_an_operation();
        }
      }
    }
    if (!nico_skip_held_diag
        && ::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add_diag>(mat, to_add)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_add_diag, false>(
          [](const auto&... nico_a) { return add_diag(nico_a...); }, mat, to_add);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(mat), decltype(to_add)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return add_diag(nico_a...); }(mat, to_add));
    } else {
      using v_t = return_type_t<T_m, T_a>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && (std::is_same<std::decay_t<T_m>, mat_t>::value
                        || std::is_same<std::decay_t<T_m>, Eigen::Matrix<double, -1, -1>>::value)
                    && std::is_same<nico_plain_of_the_call, mat_t>::value) {
        const Eigen::Index R = mat.rows();
        const Eigen::Index C = mat.cols();
        const Eigen::Index d = std::min(R, C);
        if constexpr (is_vector<T_a>::value) {
          check_consistent_size("add_diag", "number of elements of to_add", to_add,
                                static_cast<size_t>(d));
        }
        bool to_add_held = false;
        vec_t d_held_col;
        if constexpr (is_vector<T_a>::value) {
          if constexpr (std::is_same<std::decay_t<T_a>, vec_t>::value) {
            if (reinterpret_cast<const col_st_t&>(to_add).nico_holds_an_operation()) {
              to_add_held = true;
              d_held_col = to_add;
            }
          } else if constexpr (std::is_same<std::decay_t<T_a>, Eigen::Matrix<v_t, 1, -1>>::value) {
            using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 0>;
            if (reinterpret_cast<const row_st_t&>(to_add).nico_holds_an_operation()) {
              d_held_col = to_vector(to_add);
              to_add_held = reinterpret_cast<const col_st_t&>(d_held_col).nico_holds_an_operation();
            }
          }
        }
        auto get_plain_delta = [&](const Eigen::Index idx) -> v_t {
          if constexpr (is_vector<T_a>::value) {
            return v_t(to_add.coeff(idx));
          } else {
            return v_t(to_add);
          }
        };
        bool mat_in_cols = false;
        bool mat_in_rows = false;
        if constexpr (std::is_same<std::decay_t<T_m>, mat_t>::value) {
          const auto& mat_st = reinterpret_cast<const mat_st_t&>(mat);
          mat_in_cols = mat_st.nico_in_columns();
          mat_in_rows = mat_st.nico_in_rows();
        }
        const bool want_cols = (R > 0 && C > 0
                                && (((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || to_add_held) && R >= C && !mat_in_rows) || mat_in_cols)
                                && ::nico::auto_chunking::more_than_one_chunk()
                                && ::nico::auto_chunking::buffer_can_wait(R)
                                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R)));
        if (want_cols) {
          const Eigen::Index S = std::max<Eigen::Index>(65, R);
          vec_t z_full = rep_vector(v_t(0.0), static_cast<int>(S));
          if (reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()) {
            vec_t w_e = append_row(append_row(z_full, v_t(1.0)), z_full);
            vec_t d_pad;
            if (to_add_held) {
              d_pad = (R == d) ? d_held_col
                               : segment(append_row(d_held_col, z_full), 1, static_cast<size_t>(R));
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            bool out_init = false;
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
              vec_t c_j;
              if constexpr (std::is_same<std::decay_t<T_m>, mat_t>::value) {
                c_j = col(mat, static_cast<size_t>(j + 1));
              } else {
                c_j = add(mat.col(j), v_t(0.0));
              }
              if (!reinterpret_cast<const col_st_t&>(c_j).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (j < d) {
                vec_t ej = segment(w_e, static_cast<size_t>(S - j + 1), static_cast<size_t>(R));
                c_j = to_add_held ? add(c_j, elt_multiply(d_pad, ej))
                                  : add(c_j, multiply(ej, get_plain_delta(j)));
                if (!reinterpret_cast<const col_st_t&>(c_j).nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
              }
              if (!out_init) {
                out_st.nico_wait(R, C);
                out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(c_j).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held && out_init) {
              return out;
            }
          }
        }
        const bool want_rows = (C > 0 && R > 0
                                && (((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || to_add_held) && C > R && !mat_in_cols) || mat_in_rows)
                                && ::nico::auto_chunking::more_than_one_chunk()
                                && ::nico::auto_chunking::buffer_can_wait(C)
                                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C)));
        if (want_rows) {
          const Eigen::Index S = std::max<Eigen::Index>(65, C);
          vec_t z_full = rep_vector(v_t(0.0), static_cast<int>(S));
          if (reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()) {
            vec_t w_e = append_row(append_row(z_full, v_t(1.0)), z_full);
            vec_t d_pad;
            if (to_add_held) {
              d_pad = (C == d) ? d_held_col
                               : segment(append_row(d_held_col, z_full), 1, static_cast<size_t>(C));
            }
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            bool out_init = false;
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
              vec_t r_i;
              if constexpr (std::is_same<std::decay_t<T_m>, mat_t>::value) {
                r_i = to_vector(row(mat, static_cast<size_t>(i + 1)));
              } else {
                double* const rbuf = ::nico::auto_chunking::numbers_on_the_arena(C);
                for (Eigen::Index jj = 0; jj < C; jj++) {
                  rbuf[jj] = mat.coeff(i, jj);
                }
                Eigen::Map<const Eigen::Matrix<double, -1, 1>> drow(rbuf, C);
                r_i = add(drow, v_t(0.0));
              }
              if (!reinterpret_cast<const col_st_t&>(r_i).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (i < d) {
                vec_t ei = segment(w_e, static_cast<size_t>(S - i + 1), static_cast<size_t>(C));
                r_i = to_add_held ? add(r_i, elt_multiply(d_pad, ei))
                                  : add(r_i, multiply(ei, get_plain_delta(i)));
                if (!reinterpret_cast<const col_st_t&>(r_i).nico_holds_an_operation()) {
                  all_held = false;
                  break;
                }
              }
              if (!out_init) {
                out_st.nico_wait_in_rows(R, C);
                out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(r_i).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held && out_init) {
              return out;
            }
          }
        }
      }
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
