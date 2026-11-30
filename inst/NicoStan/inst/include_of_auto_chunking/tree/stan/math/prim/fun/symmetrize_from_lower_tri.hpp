#ifndef STAN_MATH_PRIM_FUN_SYMMETRIZE_FROM_LOWER_TRI_HPP
#define STAN_MATH_PRIM_FUN_SYMMETRIZE_FROM_LOWER_TRI_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return a symmetric matrix using elements from the lower triangular part of
 * the input matrix.
 *
 * @tparam T type of elements in the matrix
 * @param m Matrix.
 * @throw std:invalid_argument if the matrix is not square.
 */
template <typename T, require_eigen_t<T>* = nullptr>
inline Eigen::Matrix<value_type_t<T>, -1, -1>
symmetrize_from_lower_tri(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (open rows batch 1, 25 Nov: more than min(50, chunk_size) elements, chunk by chunk,
  ////  functions/symmetrize_from_lower_tri.hpp; Stan's own check first)
  if constexpr (::nico::chunked_functions::a_rearrangement_takes<Eigen::Matrix<value_type_t<T>, -1, -1>, T>::value) {
    if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(m.size()), m)) {
      check_square("symmetrize_from_lower_tri", "m", m);
      return ::nico::chunked_functions::symmetrize_by_chunks<true, Eigen::Matrix<value_type_t<T>, -1, -1>>(m);
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<T>, -1, -1> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("symmetrize_from_lower_tri", static_cast<long>(m.size()));
#endif
  check_square("symmetrize_from_lower_tri", "m", m);
  return m.template selfadjointView<Eigen::Lower>();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_symmetrize_from_lower_tri>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_symmetrize_from_lower_tri, false>(
          [](const auto&... nico_a) { return symmetrize_from_lower_tri(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return symmetrize_from_lower_tri(nico_a...); }(m));
    } else {
      using v_t = value_type_t<T>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<T>, mat_t>::value) {
        const Eigen::Index k = m.rows();
        const auto& m_st = reinterpret_cast<const mat_st_t&>(m);
        const bool m_in_cols = m_st.nico_in_columns();
        const bool m_in_rows = m_st.nico_in_rows();
        if (::nico::auto_chunking::more_than_one_chunk() && k > 0 && m.cols() == k) {
          const bool cut_k = (::nico::auto_chunking::buffer_can_wait(k)
                              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(k)));
          //// (cut SY1, #3's DM1 form: the uncut arm only for at most 6 x 6 = 36 elements, held or not; a larger held k
          ////  reaches the named stop of Stan's body (:50), never a k x k made here)
          if (!cut_k && k <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(k * k))) {
            stan::math::check_square(
                "symmetrize_from_lower_tri",
                "m",
                m);
            Eigen::Matrix<stan::math::var_value<double>, -1, -1> out
                = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                      return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
                          k,
                          k);
                  });
            if (m_in_cols) {
              for (Eigen::Index j = 0; j < k; j++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> cj
                    = stan::math::col(
                        m,
                        static_cast<std::size_t>(j + 1));
                const bool cj_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(cj).nico_holds_an_operation();
                out.coeffRef(
                    j,
                    j)
                    = cj_held
                    ? ::nico::auto_chunking::element_of_a_held_vector(
                        cj,
                        j)
                    : cj.coeff(j);
                for (Eigen::Index i = j + 1; i < k; i++) {
                  const stan::math::var_value<double> val
                      = cj_held
                      ? ::nico::auto_chunking::element_of_a_held_vector(
                          cj,
                          i)
                      : cj.coeff(i);
                  out.coeffRef(
                      i,
                      j)
                      = val;
                  out.coeffRef(
                      j,
                      i)
                      = val;
                }
              }
            } else if (m_in_rows) {
              for (Eigen::Index i = 0; i < k; i++) {
                const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ri
                    = stan::math::to_vector(stan::math::row(
                        m,
                        static_cast<std::size_t>(i + 1)));
                const bool ri_held
                    = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(ri).nico_holds_an_operation();
                out.coeffRef(
                    i,
                    i)
                    = ri_held
                    ? ::nico::auto_chunking::element_of_a_held_vector(
                        ri,
                        i)
                    : ri.coeff(i);
                for (Eigen::Index j = 0; j < i; j++) {
                  const stan::math::var_value<double> val
                      = ri_held
                      ? ::nico::auto_chunking::element_of_a_held_vector(
                          ri,
                          j)
                      : ri.coeff(j);
                  out.coeffRef(
                      i,
                      j)
                      = val;
                  out.coeffRef(
                      j,
                      i)
                      = val;
                }
              }
            } else {
              for (Eigen::Index j = 0; j < k; j++) {
                out.coeffRef(
                    j,
                    j)
                    = m.coeff(
                        j,
                        j);
                for (Eigen::Index i = j + 1; i < k; i++) {
                  const stan::math::var_value<double> val = m.coeff(
                      i,
                      j);
                  out.coeffRef(
                      i,
                      j)
                      = val;
                  out.coeffRef(
                      j,
                      i)
                      = val;
                }
              }
            }
            return out;
          }
          if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(k)) || m_in_cols || m_in_rows) && cut_k) {
            check_square("symmetrize_from_lower_tri", "m", m);
            const Eigen::Index S = std::max<Eigen::Index>(65, k);
            vec_t z_full = rep_vector(v_t(0.0), static_cast<int>(S));
            vec_t o_full = rep_vector(v_t(1.0), static_cast<int>(S));
            if (reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()
                && reinterpret_cast<const col_st_t&>(o_full).nico_holds_an_operation()) {
              if (!m_in_rows) {
                vec_t w_ge = append_row(z_full, o_full);
                mat_t L_mat, Ls_mat;
                auto& l_st = reinterpret_cast<mat_st_t&>(L_mat);
                auto& ls_st = reinterpret_cast<mat_st_t&>(Ls_mat);
                bool init = false;
                bool ok = true;
                for (Eigen::Index j = 0; ok && j < k; j++) {
                  vec_t cj = col(m, static_cast<size_t>(j + 1));
                  if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
                    ok = false;
                    break;
                  }
                  vec_t m_ge = segment(w_ge, static_cast<size_t>(S - j + 1), static_cast<size_t>(k));
                  vec_t m_gt = (j + 1 < k)
                      ? segment(w_ge, static_cast<size_t>(S - j), static_cast<size_t>(k))
                      : segment(z_full, 1, static_cast<size_t>(k));
                  vec_t lj = elt_multiply(cj, m_ge);
                  vec_t lsj = elt_multiply(cj, m_gt);
                  if (!reinterpret_cast<const col_st_t&>(lj).nico_holds_an_operation()
                      || !reinterpret_cast<const col_st_t&>(lsj).nico_holds_an_operation()) {
                    ok = false;
                    break;
                  }
                  if (!init) {
                    l_st.nico_wait(k, k);
                    ls_st.nico_wait(k, k);
                    init = true;
                  }
                  const std::uintptr_t hl = reinterpret_cast<const col_st_t&>(lj).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(hl);
                  ::nico::auto_chunking::a_vector_holds_the_operation(hl);
                  l_st.nico_hold_the_column(j, hl);
                  const std::uintptr_t hls = reinterpret_cast<const col_st_t&>(lsj).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(hls);
                  ::nico::auto_chunking::a_vector_holds_the_operation(hls);
                  ls_st.nico_hold_the_column(j, hls);
                }
                if (ok && init) {
                  return add(L_mat, transpose(Ls_mat));
                }
              } else {
                vec_t w_le = append_row(o_full, z_full);
                mat_t L_mat, Ls_mat;
                auto& l_st = reinterpret_cast<mat_st_t&>(L_mat);
                auto& ls_st = reinterpret_cast<mat_st_t&>(Ls_mat);
                bool init = false;
                bool ok = true;
                for (Eigen::Index i = 0; ok && i < k; i++) {
                  vec_t ri = to_vector(row(m, static_cast<size_t>(i + 1)));
                  if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                    ok = false;
                    break;
                  }
                  vec_t m_le = segment(w_le, static_cast<size_t>(S - i), static_cast<size_t>(k));
                  vec_t m_lt = (i > 0)
                      ? segment(w_le, static_cast<size_t>(S - i + 1), static_cast<size_t>(k))
                      : segment(z_full, 1, static_cast<size_t>(k));
                  vec_t li = elt_multiply(ri, m_le);
                  vec_t lsi = elt_multiply(ri, m_lt);
                  if (!reinterpret_cast<const col_st_t&>(li).nico_holds_an_operation()
                      || !reinterpret_cast<const col_st_t&>(lsi).nico_holds_an_operation()) {
                    ok = false;
                    break;
                  }
                  if (!init) {
                    l_st.nico_wait_in_rows(k, k);
                    ls_st.nico_wait_in_rows(k, k);
                    init = true;
                  }
                  const std::uintptr_t hl = reinterpret_cast<const col_st_t&>(li).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(hl);
                  ::nico::auto_chunking::a_vector_holds_the_operation(hl);
                  l_st.nico_hold_the_row(i, hl);
                  const std::uintptr_t hls = reinterpret_cast<const col_st_t&>(lsi).nico_operation();
                  ::nico::auto_chunking::operation_is_shared(hls);
                  ::nico::auto_chunking::a_vector_holds_the_operation(hls);
                  ls_st.nico_hold_the_row(i, hls);
                }
                if (ok && init) {
                  return add(L_mat, transpose(Ls_mat));
                }
              }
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
