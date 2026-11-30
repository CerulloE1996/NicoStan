#ifndef STAN_MATH_PRIM_FUN_DIAG_PRE_MULTIPLY_HPP
#define STAN_MATH_PRIM_FUN_DIAG_PRE_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <cstring>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the product of the diagonal matrix formed from the vector
 * or row_vector and a matrix.
 *
 * @tparam T1 type of the vector/row_vector
 * @tparam T2 type of the matrix
 * @param m1 input vector/row_vector
 * @param m2 input matrix
 *
 * @return product of the diagonal matrix formed from the
 * vector or row_vector and a matrix.
 */
template <typename T1, typename T2, require_eigen_vector_t<T1>* = nullptr,
          require_eigen_t<T2>* = nullptr,
          require_all_not_st_var<T1, T2>* = nullptr>
auto diag_pre_multiply(const T1& m1, const T2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("diag_pre_multiply",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(m1),
                                                                           ::nico::chunked_functions::elements_of_an_operand(m2)));
#endif
  check_size_match("diag_pre_multiply", "m1.size()", m1.size(), "m2.rows()",
                   m2.rows());

  return m1.asDiagonal() * m2;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_pre_multiply>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_pre_multiply, false>(
          [](const auto&... nico_a) { return diag_pre_multiply(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return diag_pre_multiply(nico_a...); }(m1, m2));
    } else {
      using v_t = return_type_t<T1, T2>;
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using dvec_t = Eigen::Matrix<double, -1, 1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using dmat_t = Eigen::Matrix<double, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using row_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool v1_ok = std::is_same<d1_t, vec_t>::value || std::is_same<d1_t, rv_t>::value
                             || std::is_same<d1_t, dvec_t>::value || std::is_same<d1_t, drv_t>::value;
      constexpr bool m2_ok = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, dmat_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && v1_ok && m2_ok) {
        const Eigen::Index n_rows = m2.rows();
        const Eigen::Index n_cols = m2.cols();
        if (::nico::auto_chunking::more_than_one_chunk()
            && m1.size() == n_rows && n_rows > 0 && n_cols > 0) {
          bool m2_in_rows = false;
          bool m2_in_cols = false;
          if constexpr (std::is_same<d2_t, mat_t>::value) {
            const auto& m2_st = reinterpret_cast<const mat_st_t&>(m2);
            m2_in_rows = m2_st.nico_in_rows();
            m2_in_cols = m2_st.nico_in_columns();
          }
          bool m1_held = false;
          if constexpr (std::is_same<d1_t, vec_t>::value) {
            m1_held = reinterpret_cast<const col_st_t&>(m1).nico_holds_an_operation();
          } else if constexpr (std::is_same<d1_t, rv_t>::value) {
            m1_held = reinterpret_cast<const row_st_t&>(m1).nico_holds_an_operation();
          }
          if (!m2_in_rows
              && (m2_in_cols || m1_held
                  || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) && ::nico::auto_chunking::buffer_can_wait(n_rows)
                      && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))))) {
            auto v1_as_col = [&]() -> decltype(auto) {
              if constexpr (std::is_same<d1_t, rv_t>::value) {
                return to_vector(m1);
              } else if constexpr (std::is_same<d1_t, drv_t>::value) {
                return [&]() -> dvec_map_t { const Eigen::Index _n = static_cast<Eigen::Index>(m1.size()); double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n); std::memcpy(_b, m1.data(), static_cast<std::size_t>(_n) * sizeof(double)); return dvec_map_t(_b, _n); }();
              } else {
                return m1;
              }
            };
            const auto& v1_col = v1_as_col();
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (Eigen::Index j = 0; j < n_cols; j++) {
              vec_t col_j;
              if constexpr (std::is_same<d2_t, mat_t>::value) {
                col_j = elt_multiply(v1_col, col(m2, static_cast<size_t>(j + 1)));
              } else {
                col_j = elt_multiply(v1_col, m2.col(j));
              }
              if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait(n_rows, n_cols);
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          } else if (m2_in_rows
                     || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols)) && std::is_same<d2_t, dmat_t>::value && n_cols > n_rows
                         && ::nico::auto_chunking::buffer_can_wait(n_cols)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols)))) {
            vec_t m1_col_buf;
            if constexpr (std::is_same<d1_t, rv_t>::value) {
              if (m1_held) m1_col_buf = to_vector(m1);
            }
            auto get_m1 = [&](const Eigen::Index i) -> v_t {
              if constexpr (std::is_same<d1_t, vec_t>::value) {
                return m1_held ? ::nico::auto_chunking::element_of_a_held_vector(m1, i) : m1.coeff(i);
              } else if constexpr (std::is_same<d1_t, rv_t>::value) {
                return m1_held ? ::nico::auto_chunking::element_of_a_held_vector(m1_col_buf, i) : m1.coeff(i);
              } else {
                return v_t(m1.coeff(i));
              }
            };
            mat_t m2_wide;
            bool all_held = true;
            if constexpr (!std::is_same<d2_t, mat_t>::value) {
              if (n_cols > n_rows
                  && ::nico::auto_chunking::hold_a_constant_matrix(m2_wide, v_t(0.0), n_rows, n_cols)) {
                m2_wide = add(m2_wide, m2);
                all_held = reinterpret_cast<const mat_st_t&>(m2_wide).nico_in_rows();
              } else {
                all_held = false;
              }
            }
            mat_t out;
            bool nico_out_init = false;
            for (Eigen::Index i = 0; all_held && i < n_rows; i++) {
              vec_t row_i;
              const v_t s_i = get_m1(i);
              if constexpr (std::is_same<d2_t, mat_t>::value) {
                row_i = multiply(s_i, to_vector(row(m2, static_cast<size_t>(i + 1))));
              } else {
                row_i = multiply(s_i, to_vector(row(m2_wide, static_cast<size_t>(i + 1))));
              }
              if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait_in_rows(n_rows, n_cols);
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_i).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
        }
      }
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(m1)>, std::decay_t<decltype(m2)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("diag_pre_multiply", std::max(ncf::elements_of_an_operand(m1), ncf::elements_of_an_operand(m2)));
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
