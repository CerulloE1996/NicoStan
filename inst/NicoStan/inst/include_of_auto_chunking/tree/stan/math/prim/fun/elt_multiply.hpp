#ifndef STAN_MATH_PRIM_FUN_ELT_MULTIPLY_HPP
#define STAN_MATH_PRIM_FUN_ELT_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <cstring>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the elementwise multiplication of the specified
 * matrices.
 *
 * @tparam Mat1 type of the first matrix or expression
 * @tparam Mat2 type of the second matrix or expression
 *
 * @param m1 First matrix or expression
 * @param m2 Second matrix or expression
 * @return Elementwise product of matrices.
 */
template <typename Mat1, typename Mat2,
          require_all_eigen_t<Mat1, Mat2>* = nullptr,
          require_all_not_st_var<Mat1, Mat2>* = nullptr>
auto elt_multiply(const Mat1& m1, const Mat2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): matrices of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "elt_multiply", static_cast<long>(m1.size() > m2.size() ? m1.size() : m2.size()));
#endif
  check_matching_dims("elt_multiply", "m1", m1, "m2", m2);
  return m1.cwiseProduct(m2);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply, false>(
          [](const auto&... nico_a) { return elt_multiply(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return elt_multiply(nico_a...); }(m1, m2));
    } else {
      using v_t = return_type_t<Mat1, Mat2>;
      using d1_t = std::decay_t<Mat1>;
      using d2_t = std::decay_t<Mat2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using dmat_t = Eigen::Matrix<double, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool rv1 = std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, drv_t>::value;
      constexpr bool rv2 = std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, drv_t>::value;
      constexpr bool mt1 = std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, dmat_t>::value;
      constexpr bool mt2 = std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, dmat_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if constexpr (rv1 && rv2) {
          using rv_st_t = Eigen::DenseStorage<v_t, -1, 1, -1, 0>;
          bool any_rv_held = false;
          if constexpr (std::is_same<d1_t, rv_t>::value) {
            any_rv_held = any_rv_held || reinterpret_cast<const rv_st_t&>(m1).nico_holds_an_operation();
          }
          if constexpr (std::is_same<d2_t, rv_t>::value) {
            any_rv_held = any_rv_held || reinterpret_cast<const rv_st_t&>(m2).nico_holds_an_operation();
          }
          if (::nico::auto_chunking::more_than_one_chunk()
              && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m1.size())) || any_rv_held)
              && m1.size() > 0 && m1.size() == m2.size()
              && ::nico::auto_chunking::buffer_can_wait(m1.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m1.size()))) {
            auto as_col = [](const auto& r) {
              if constexpr (std::is_same<std::decay_t<decltype(r)>, rv_t>::value) return to_vector(r);
              else return [&]() -> dvec_map_t { const Eigen::Index _n = static_cast<Eigen::Index>(r.size()); double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n); std::memcpy(_b, r.data(), static_cast<std::size_t>(_n) * sizeof(double)); return dvec_map_t(_b, _n); }();
            };
            vec_t res = elt_multiply(as_col(m1), as_col(m2));
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
              return nico_plain_of_the_call(transpose(res));
            }
          }
        } else if constexpr (mt1 && mt2) {
          const Eigen::Index n_rows = m1.rows();
          const Eigen::Index n_cols = m1.cols();
          if (::nico::auto_chunking::more_than_one_chunk()
              && n_rows > 0 && n_cols > 0 && n_rows == m2.rows() && n_cols == m2.cols()) {
            bool any_in_rows = false;
            if constexpr (std::is_same<d1_t, mat_t>::value) {
              any_in_rows = any_in_rows || reinterpret_cast<const mat_st_t&>(m1).nico_in_rows();
            }
            if constexpr (std::is_same<d2_t, mat_t>::value) {
              any_in_rows = any_in_rows || reinterpret_cast<const mat_st_t&>(m2).nico_in_rows();
            }
            if (any_in_rows
                && ::nico::auto_chunking::buffer_can_wait(n_cols)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
              mat_t m1_wide, m2_wide;
              auto prep_wide = [&](const auto& m_in, mat_t& buf) -> bool {
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  return true;
                } else {
                  if (n_cols > n_rows
                      && ::nico::auto_chunking::hold_a_constant_matrix(buf, v_t(0.0), n_rows, n_cols)) {
                    buf = add(buf, m_in);
                    return reinterpret_cast<const mat_st_t&>(buf).nico_in_rows();
                  }
                  return false;
                }
              };
              auto get_row = [](const auto& m_in, const mat_t& buf, const Eigen::Index i_in) {
                if constexpr (std::is_same<std::decay_t<decltype(m_in)>, mat_t>::value) {
                  return to_vector(row(m_in, static_cast<size_t>(i_in + 1)));
                } else {
                  return to_vector(row(buf, static_cast<size_t>(i_in + 1)));
                }
              };
              if (prep_wide(m1, m1_wide) && prep_wide(m2, m2_wide)) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < n_rows; i++) {
                vec_t row_i = elt_multiply(get_row(m1, m1_wide, i), get_row(m2, m2_wide, i));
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
        }
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the elementwise multiplication of the specified
 * scalars.
 *
 * @tparam Mat1 type of the first scalar
 * @tparam Mat2 type of the second scalar
 *
 * @param a First scalar
 * @param b Second scalar
 * @return Product of scalars
 */
template <typename Scalar1, typename Scalar2,
          require_all_stan_scalar_t<Scalar1, Scalar2>* = nullptr>
auto elt_multiply(const Scalar1& a, const Scalar2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return a * b;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply, false>(
          [](const auto&... nico_a) { return elt_multiply(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return elt_multiply(nico_a...); }(a, b));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return specified matrix multiplied by specified scalar.
 *
 * One argument is a matrix and one is a scalar.
 *
 * @tparam T1 type of the first argument
 * @tparam T2 type of the second argument
 *
 * @param A first argument
 * @param B second argument
 * @return product of matrix and scalar
 */
template <typename T1, typename T2, require_any_matrix_t<T1, T2>* = nullptr,
          require_any_stan_scalar_t<T1, T2>* = nullptr>
inline auto elt_multiply(const T1& A, const T2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return multiply(A, B);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_elt_multiply, false>(
          [](const auto&... nico_a) { return elt_multiply(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return elt_multiply(nico_a...); }(A, B));
    } else {
      using v_t = return_type_t<T1, T2>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          return nico_plain_of_the_call(multiply(A, B));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(A)>, std::decay_t<decltype(B)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("elt_multiply", std::max(::nico::chunked_functions::elements_of_an_operand(A), ::nico::chunked_functions::elements_of_an_operand(B)));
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
