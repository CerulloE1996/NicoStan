#ifndef STAN_MATH_PRIM_FUN_MULTIPLY_HPP
#define STAN_MATH_PRIM_FUN_MULTIPLY_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <cstring>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif
#include <stan/math/prim/fun/dot_product.hpp>
#include <type_traits>

namespace stan {
namespace math {

/**
 * Return specified matrix multiplied by specified scalar.
 *
 * @tparam Mat type of the matrix or expression
 * @tparam Scal type of the scalar
 *
 * @param m matrix
 * @param c scalar
 * @return product of matrix and scalar
 */
template <typename Mat, typename Scal, require_stan_scalar_t<Scal>* = nullptr,
          require_eigen_t<Mat>* = nullptr,
          require_all_not_st_var<Scal, Mat>* = nullptr,
          require_all_not_complex_t<Scal, value_type_t<Mat>>* = nullptr>
inline auto multiply(const Mat& m, Scal c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return c * m;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(m, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, m, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(m, c));
    } else {
      using v_t = return_type_t<Mat, Scal>;
      using dm_t = std::decay_t<Mat>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if constexpr (std::is_same<dm_t, rv_t>::value || std::is_same<dm_t, drv_t>::value) {
          if (::nico::auto_chunking::more_than_one_chunk() && m.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(m.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.size()))) {
            vec_t res = [&]() {
              if constexpr (std::is_same<dm_t, rv_t>::value) return multiply(to_vector(m), c);
              else return multiply([&]() -> dvec_map_t { const Eigen::Index _n = static_cast<Eigen::Index>(m.size()); double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n); std::memcpy(_b, m.data(), static_cast<std::size_t>(_n) * sizeof(double)); return dvec_map_t(_b, _n); }(), c);
            }();
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
              return nico_plain_of_the_call(transpose(res));
            }
          }
        } else if constexpr (std::is_same<dm_t, mat_t>::value || std::is_same<dm_t, Eigen::Matrix<double, -1, -1>>::value) {
          const Eigen::Index n_rows = m.rows();
          const Eigen::Index n_cols = m.cols();
          if constexpr (std::is_same<dm_t, Eigen::Matrix<double, -1, -1>>::value) {
            if (::nico::auto_chunking::more_than_one_chunk()
                && n_rows > 0 && n_cols > 0 && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                && ::nico::auto_chunking::buffer_can_wait(n_rows)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index j = 0; j < n_cols; j++) {
                vec_t col_j = multiply(m.col(j), c);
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
              }
            }
          }
          bool w_ok = true;
          if constexpr (std::is_same<dm_t, mat_t>::value) {
            w_ok = reinterpret_cast<const mat_st_t&>(m).nico_in_rows();
          }
          if (w_ok && ::nico::auto_chunking::more_than_one_chunk()
              && n_rows > 0 && n_cols > 0 && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols))
              && ::nico::auto_chunking::buffer_can_wait(n_cols)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
            mat_t m_wbuf;
            if constexpr (!std::is_same<dm_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(m_wbuf, v_t(0.0), n_rows, n_cols);
              m_wbuf = add(m_wbuf, m);
            }
            if (true) {
              mat_t out;
              bool nico_out_init = false;
              bool all_held = true;
              for (Eigen::Index i = 0; i < n_rows; i++) {
                vec_t row_i;
              if constexpr (std::is_same<dm_t, mat_t>::value) {
                row_i = multiply(to_vector(row(m, static_cast<size_t>(i + 1))), c);
              } else {
                row_i = multiply(to_vector(row(m_wbuf, static_cast<size_t>(i + 1))), c);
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
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the product of the specified matrix and scalar, one of which must have
 * a complex value type. The return type will be an expression template denoting
 * a complex matrix.
 *
 * @tparam Mat type of matrix argument
 * @tparam Scal type of scalar argument
 * @param m matrix argument
 * @param c scalar argument
 * @return expression template evaluating to the product of the matrix and
 * scalar arguments
 */
template <typename Mat, typename Scal,
          require_any_complex_t<value_type_t<Mat>, Scal>* = nullptr,
          require_eigen_t<Mat>* = nullptr, require_not_eigen_t<Scal>* = nullptr>
inline auto multiply(const Mat& m, Scal c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return m * c;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(m, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, m, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(m, c));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars;
      ////  a complex operand is tested by its base type, so a complex of numbers is never stopped)
      if constexpr (!stan::is_constant_all<stan::base_type_t<std::decay_t<decltype(m)>>, stan::base_type_t<std::decay_t<decltype(c)>>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multiply", std::max(::nico::chunked_functions::elements_of_an_operand(m), ::nico::chunked_functions::elements_of_an_operand(c)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the product of the specified matrix and scalar, one of which must have
 * a complex value type. The return type will be an expression template denoting
 * a complex matrix.
 *
 * @tparam Scal type of scalar argument
 * @tparam Mat type of matrix argument
 * @param c scalar argument
 * @param m matrix argument
 * @return expression template evaluating to the product of the matrix and
 * scalar arguments
 */
template <typename Mat, typename Scal,
          require_any_complex_t<value_type_t<Mat>, Scal>* = nullptr,
          require_eigen_t<Mat>* = nullptr, require_not_eigen_t<Scal>* = nullptr>
inline auto multiply(const Scal& m, const Mat& c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return m * c;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(m, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, m, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(m, c));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars;
      ////  a complex operand is tested by its base type, so a complex of numbers is never stopped)
      if constexpr (!stan::is_constant_all<stan::base_type_t<std::decay_t<decltype(m)>>, stan::base_type_t<std::decay_t<decltype(c)>>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multiply", std::max(::nico::chunked_functions::elements_of_an_operand(m), ::nico::chunked_functions::elements_of_an_operand(c)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return specified scalar multiplied by specified matrix.
 *
 * @tparam Scal type of the scalar
 * @tparam Mat type of the matrix or expression
 *
 * @param c scalar
 * @param m matrix
 * @return product of scalar and matrix
 */
template <typename Scal, typename Mat, require_stan_scalar_t<Scal>* = nullptr,
          require_eigen_t<Mat>* = nullptr,
          require_all_not_st_var<Scal, Mat>* = nullptr,
          require_all_not_complex_t<Scal, value_type_t<Mat>>* = nullptr>
inline auto multiply(Scal c, const Mat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return c * m;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(c), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(c, m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, c, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(c), decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(c, m));
    } else {
      using v_t = return_type_t<Mat, Scal>;
      using dm_t = std::decay_t<Mat>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if constexpr (std::is_same<dm_t, rv_t>::value || std::is_same<dm_t, drv_t>::value) {
          if (::nico::auto_chunking::more_than_one_chunk() && m.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(m.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.size()))) {
            vec_t res = [&]() {
              if constexpr (std::is_same<dm_t, rv_t>::value) return multiply(c, to_vector(m));
              else return multiply(c, [&]() -> dvec_map_t { const Eigen::Index _n = static_cast<Eigen::Index>(m.size()); double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n); std::memcpy(_b, m.data(), static_cast<std::size_t>(_n) * sizeof(double)); return dvec_map_t(_b, _n); }());
            }();
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
              return nico_plain_of_the_call(transpose(res));
            }
          }
        } else if constexpr (std::is_same<dm_t, mat_t>::value || std::is_same<dm_t, Eigen::Matrix<double, -1, -1>>::value) {
          const Eigen::Index n_rows = m.rows();
          const Eigen::Index n_cols = m.cols();
          if constexpr (std::is_same<dm_t, Eigen::Matrix<double, -1, -1>>::value) {
            if (::nico::auto_chunking::more_than_one_chunk()
                && n_rows > 0 && n_cols > 0 && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                && ::nico::auto_chunking::buffer_can_wait(n_rows)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index j = 0; j < n_cols; j++) {
                vec_t col_j = multiply(c, m.col(j));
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
              }
            }
          }
          bool w_ok = true;
          if constexpr (std::is_same<dm_t, mat_t>::value) {
            w_ok = reinterpret_cast<const mat_st_t&>(m).nico_in_rows();
          }
          if (w_ok && ::nico::auto_chunking::more_than_one_chunk()
              && n_rows > 0 && n_cols > 0 && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols))
              && ::nico::auto_chunking::buffer_can_wait(n_cols)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
            mat_t m_wbuf;
            if constexpr (!std::is_same<dm_t, mat_t>::value) {
              (void)::nico::auto_chunking::hold_a_constant_matrix(m_wbuf, v_t(0.0), n_rows, n_cols);
              m_wbuf = add(m_wbuf, m);
            }
            if (true) {
              mat_t out;
              bool nico_out_init = false;
              bool all_held = true;
              for (Eigen::Index i = 0; i < n_rows; i++) {
                vec_t row_i;
              if constexpr (std::is_same<dm_t, mat_t>::value) {
                row_i = multiply(c, to_vector(row(m, static_cast<size_t>(i + 1))));
              } else {
                row_i = multiply(c, to_vector(row(m_wbuf, static_cast<size_t>(i + 1))));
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
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the product of the specified matrices. The number of
 * columns in the first matrix must be the same as the number of rows
 * in the second matrix.
 *
 * @tparam Mat1 type of the first matrix or expression
 * @tparam Mat2 type of the second matrix or expression
 *
 * @param m1 first matrix or expression
 * @param m2 second matrix or expression
 * @return the product of the first and second matrices
 * @throw <code>std::invalid_argument</code> if the number of columns of m1 does
 * not match the number of rows of m2.
 */
template <typename Mat1, typename Mat2,
          require_all_eigen_vt<std::is_arithmetic, Mat1, Mat2>* = nullptr,
          require_not_eigen_row_and_col_t<Mat1, Mat2>* = nullptr>
inline auto multiply(const Mat1& m1, const Mat2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_size_match("multiply", "Columns of m1", m1.cols(), "Rows of m2",
                   m2.rows());
  return m1 * m2;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(m1, m2));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the product of the specified matrices. The number of
 * columns in the first matrix must be the same as the number of rows
 * in the second matrix.
 *
 * @tparam Mat1 type of the first matrix or expression
 * @tparam Mat2 type of the second matrix or expression
 *
 * @param m1 first matrix or expression
 * @param m2 second matrix or expression
 * @return the product of the first and second matrices
 * @throw <code>std::invalid_argument</code> if the number of columns of m1 does
 * not match the number of rows of m2.
 */
template <typename Mat1, typename Mat2,
          require_all_eigen_t<Mat1, Mat2>* = nullptr,
          require_t<is_complex<return_type_t<Mat1, Mat2>>>* = nullptr,
          require_not_eigen_row_and_col_t<Mat1, Mat2>* = nullptr>
inline auto multiply(const Mat1& m1, const Mat2& m2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_size_match("multiply", "Columns of m1", m1.cols(), "Rows of m2",
                   m2.rows());
  return m1.lazyProduct(m2).eval();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m1), decltype(m2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(m1, m2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, m1, m2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m1), decltype(m2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(m1, m2));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars;
      ////  a complex operand is tested by its base type, so a complex of numbers is never stopped)
      if constexpr (!stan::is_constant_all<stan::base_type_t<std::decay_t<decltype(m1)>>, stan::base_type_t<std::decay_t<decltype(m2)>>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multiply", std::max(::nico::chunked_functions::elements_of_an_operand(m1), ::nico::chunked_functions::elements_of_an_operand(m2)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the scalar product of the specified row vector and
 * specified column vector.  The return is the same as the dot
 * product.  The two vectors must be the same size.
 *
 * @tparam RowVec type of the row vector
 * @tparam ColVec type of the column vector
 *
 * @param rv row vector
 * @param v column vector
 * @return scalar result of multiplying row vector by column vector
 * @throw <code>std::invalid_argument</code> if rv and v are not the same size
 */
template <typename RowVec, typename ColVec,
          require_not_var_t<return_type_t<RowVec, ColVec>>* = nullptr,
          require_eigen_row_and_col_t<RowVec, ColVec>* = nullptr>
inline auto multiply(const RowVec& rv, const ColVec& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  check_multiplicable("multiply", "rv", rv, "v", v);
  return dot_product(rv, v);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(rv), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(rv, v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, rv, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(rv), decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(rv, v));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars;
      ////  this overload takes numbers only, so only a complex operand holding vars is tested, by its base type)
      if constexpr (!stan::is_constant_all<stan::base_type_t<std::decay_t<decltype(rv)>>, stan::base_type_t<std::decay_t<decltype(v)>>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("multiply", std::max(::nico::chunked_functions::elements_of_an_operand(rv), ::nico::chunked_functions::elements_of_an_operand(v)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return product of scalars.
 *
 * @tparam Scalar1 type of first scalar
 * @tparam Scalar2 type of second scalar
 * @param m scalar
 * @param c scalar
 * @return product
 */
template <typename Scalar1, typename Scalar2,
          require_all_stan_scalar_t<Scalar1, Scalar2>* = nullptr>
inline return_type_t<Scalar1, Scalar2> multiply(Scalar1 m, Scalar2 c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<Scalar1, Scalar2> {
#endif
  return c * m;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply>(m, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply, false>(
          [](const auto&... nico_a) { return multiply(nico_a...); }, m, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply(nico_a...); }(m, c));
    } else {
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
