#ifndef STAN_MATH_PRIM_FUN_DIAG_POST_MULTIPLY_HPP
#define STAN_MATH_PRIM_FUN_DIAG_POST_MULTIPLY_HPP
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
 * Return the product of the matrix and the diagonal matrix
 * formed from the vector or row_vector.
 *
 * @tparam T1 type of the matrix
 * @tparam T2 type of the vector/row_vector
 * @param m1 input matrix
 * @param m2 input vector/row_vector
 *
 * @return product of the matrix and the diagonal matrix formed from the
 * vector or row_vector.
 */
template <typename T1, typename T2, require_eigen_t<T1>* = nullptr,
          require_eigen_vector_t<T2>* = nullptr,
          require_all_not_st_var<T1, T2>* = nullptr>
auto diag_post_multiply(const T1& m1, const T2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("diag_post_multiply",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(m1),
                                                                           ::nico::chunked_functions::elements_of_an_operand(m2)));
#endif
  check_size_match("diag_post_multiply", "m2.size()", m2.size(), "m1.cols()",
                   m1.cols());
  return m1 * m2.asDiagonal();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_post_multiply>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diag_post_multiply, false>(
          [](const auto&... nico_a) { return diag_post_multiply(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return diag_post_multiply(nico_a...); }(m1, m2));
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
      constexpr bool m1_ok = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, dmat_t>::value;
      constexpr bool v2_ok = std::is_same<d2_t, vec_t>::value || std::is_same<d2_t, rv_t>::value
                             || std::is_same<d2_t, dvec_t>::value || std::is_same<d2_t, drv_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && m1_ok && v2_ok) {
        const Eigen::Index n_rows = m1.rows();
        const Eigen::Index n_cols = m1.cols();
        if (::nico::auto_chunking::more_than_one_chunk()
            && m2.size() == n_cols && n_rows > 0 && n_cols > 0) {
          bool m1_in_rows = false;
          bool m1_in_cols = false;
          if constexpr (std::is_same<d1_t, mat_t>::value) {
            const auto& m1_st = reinterpret_cast<const mat_st_t&>(m1);
            m1_in_rows = m1_st.nico_in_rows();
            m1_in_cols = m1_st.nico_in_columns();
          }
          bool m2_held = false;
          if constexpr (std::is_same<d2_t, vec_t>::value) {
            m2_held = reinterpret_cast<const col_st_t&>(m2).nico_holds_an_operation();
          } else if constexpr (std::is_same<d2_t, rv_t>::value) {
            m2_held = reinterpret_cast<const row_st_t&>(m2).nico_holds_an_operation();
          }
          if (!m1_in_rows
              && (m1_in_cols
                  || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) && ::nico::auto_chunking::buffer_can_wait(n_rows)
                      && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))))) {
            vec_t m2_col_buf;
            if constexpr (std::is_same<d2_t, rv_t>::value) {
              if (m2_held) m2_col_buf = to_vector(m2);
            }
            auto get_m2 = [&](const Eigen::Index j) -> v_t {
              if constexpr (std::is_same<d2_t, vec_t>::value) {
                return m2_held ? ::nico::auto_chunking::element_of_a_held_vector(m2, j) : m2.coeff(j);
              } else if constexpr (std::is_same<d2_t, rv_t>::value) {
                return m2_held ? ::nico::auto_chunking::element_of_a_held_vector(m2_col_buf, j) : m2.coeff(j);
              } else {
                return v_t(m2.coeff(j));
              }
            };
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (Eigen::Index j = 0; j < n_cols; j++) {
              vec_t col_j;
              const v_t s_j = get_m2(j);
              if constexpr (std::is_same<d1_t, mat_t>::value) {
                col_j = multiply(col(m1, static_cast<size_t>(j + 1)), s_j);
              } else {
                col_j = multiply(m1.col(j), s_j);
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
          } else if (m1_in_rows || m2_held
                     || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols))
                         && (std::is_same<d1_t, dmat_t>::value || std::is_same<d1_t, mat_t>::value)
                         && n_cols > n_rows
                         && ::nico::auto_chunking::buffer_can_wait(n_cols)
                         && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols)))) {
            auto v2_as_col = [&]() -> decltype(auto) {
              if constexpr (std::is_same<d2_t, rv_t>::value) {
                return stan::math::to_vector(m2);
              } else if constexpr (std::is_same<d2_t, drv_t>::value) {
                return [&]() -> dvec_map_t {
                  const Eigen::Index _n = static_cast<Eigen::Index>(m2.size());
                  double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n);
                  std::memcpy(
                      _b,
                      m2.data(),
                      static_cast<std::size_t>(_n) * sizeof(double));
                  return dvec_map_t(
                      _b,
                      _n);
                }();
              } else {
                return m2;
              }
            };
            const auto& v2_col = v2_as_col();
            mat_t m1_wide;
            bool m1_wide_ok = false;
            if constexpr (std::is_same<d1_t, dmat_t>::value) {
              if (n_cols > n_rows
                  && ::nico::auto_chunking::hold_a_constant_matrix(
                      m1_wide,
                      v_t(0.0),
                      n_rows,
                      n_cols)) {
                m1_wide = stan::math::add(
                    m1_wide,
                    m1);
                m1_wide_ok = reinterpret_cast<const mat_st_t&>(m1_wide).nico_in_rows();
              }
            }
            vec_t z_seed;
            bool have_seed = false;
            auto get_m1_row_vec = [&](const Eigen::Index i) -> vec_t {
              if constexpr (std::is_same<d1_t, mat_t>::value) {
                if (m1_in_rows) {
                  return stan::math::to_vector(stan::math::row(
                      m1,
                      static_cast<std::size_t>(i + 1)));
                }
              } else if (m1_wide_ok) {
                return stan::math::to_vector(stan::math::row(
                    m1_wide,
                    static_cast<std::size_t>(i + 1)));
              }
              if (!have_seed) {
                const Eigen::Index S = std::max<Eigen::Index>(
                    65,
                    n_cols);
                z_seed = stan::math::rep_vector(
                    v_t(0.0),
                    static_cast<int>(S));
                have_seed = reinterpret_cast<const col_st_t&>(z_seed).nico_holds_an_operation();
              }
              if (!have_seed) return vec_t();
              vec_t acc = z_seed;
              for (Eigen::Index c0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); c0 < n_cols; c0 += nico_piece) {
                const Eigen::Index blk = (n_cols - c0 < nico_piece) ? (n_cols - c0) : nico_piece;
                //// (HV1: the tile's blk vars, at most min(48, chunk_size - 1), from the tape's arena, the chunk's own
                ////  workspace, viewed by a Map; never a vector sized at run time)
                Eigen::Map<vec_t> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  tile.coeffRef(q) = v_t(m1.coeff(i, c0 + q));
                }
                acc = stan::math::append_row(
                    acc,
                    tile);
              }
              return stan::math::tail(
                  acc,
                  static_cast<int>(n_cols));
            };
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (Eigen::Index i = 0; all_held && i < n_rows; i++) {
              vec_t m1_ri = get_m1_row_vec(i);
              if (!reinterpret_cast<const col_st_t&>(m1_ri).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              vec_t row_i = stan::math::elt_multiply(
                  m1_ri,
                  v2_col);
              if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait_in_rows(
                    n_rows,
                    n_cols);
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_i).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(
                  i,
                  h);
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
        ncf::stop_if_stans_whole_body_would_run("diag_post_multiply", std::max(ncf::elements_of_an_operand(m1), ncf::elements_of_an_operand(m2)));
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
