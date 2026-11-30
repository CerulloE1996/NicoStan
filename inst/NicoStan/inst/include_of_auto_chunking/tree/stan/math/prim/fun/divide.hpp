#ifndef STAN_MATH_PRIM_FUN_DIVIDE_HPP
#define STAN_MATH_PRIM_FUN_DIVIDE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <cstring>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/as_array_or_scalar.hpp>
#include <cstddef>
#include <cstdlib>
#include <type_traits>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <array>
#include <cstdint>
#endif

namespace stan {
namespace math {

/**
 * Return the division of the first scalar by
 * the second scalar.
 * @param[in] x Specified scalar.
 * @param[in] y Specified scalar.
 * @return Scalar divided by the scalar.
 */
template <typename Scal1, typename Scal2,
          require_all_stan_scalar_t<Scal1, Scal2>* = nullptr>
inline return_type_t<Scal1, Scal2> divide(const Scal1& x, const Scal2& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<Scal1, Scal2> {
#endif
  return x / y;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide, false>(
          [](const auto&... nico_a) { return divide(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return divide(nico_a...); }(x, y));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

inline int divide(int x, int y) {
  if (unlikely(y == 0)) {
    throw_domain_error("divide", "denominator is", y, "");
  }
  return x / y;
}

/**
 * Return matrix divided by scalar.
 *
 * @tparam Mat type of the matrix or expression
 * @tparam Scal type of the scalar
 * @param[in] m specified matrix or expression
 * @param[in] c specified scalar
 * @return matrix divided by the scalar
 */
template <typename T1, typename T2, require_any_eigen_t<T1, T2>* = nullptr,
          require_all_not_st_var<T1, T2>* = nullptr>
inline auto divide(const T1& m, const T2& c) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("divide", std::max(::nico::chunked_functions::elements_of_an_operand(m),
                                                                                  ::nico::chunked_functions::elements_of_an_operand(c)));
#endif
  return (as_array_or_scalar(m) / as_array_or_scalar(c)).matrix();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(c)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide>(m, c)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_divide, false>(
          [](const auto&... nico_a) { return divide(nico_a...); }, m, c);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(c)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return divide(nico_a...); }(m, c));
    } else {
      using v_t = return_type_t<T1, T2>;
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using drv_t = Eigen::Matrix<double, 1, -1>;
      using dmat_t = Eigen::Matrix<double, -1, -1>;
      using dvec_map_t = Eigen::Map<const Eigen::Matrix<double, -1, 1>>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      constexpr bool s1 = std::is_same<d1_t, v_t>::value || std::is_arithmetic<d1_t>::value;
      constexpr bool s2 = std::is_same<d2_t, v_t>::value || std::is_arithmetic<d2_t>::value;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && s2) {
        if constexpr (std::is_same<d1_t, rv_t>::value || std::is_same<d1_t, drv_t>::value) {
          if (::nico::auto_chunking::more_than_one_chunk() && m.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(m.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.size()))) {
            vec_t res = [&]() {
              if constexpr (std::is_same<d1_t, rv_t>::value) return divide(to_vector(m), c);
              else return divide([&]() -> dvec_map_t { const Eigen::Index _n = static_cast<Eigen::Index>(m.size()); double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n); std::memcpy(_b, m.data(), static_cast<std::size_t>(_n) * sizeof(double)); return dvec_map_t(_b, _n); }(), c);
            }();
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
              return nico_plain_of_the_call(transpose(res));
            }
          }
        } else if constexpr (std::is_same<d1_t, mat_t>::value || std::is_same<d1_t, dmat_t>::value) {
          const Eigen::Index n_rows = m.rows();
          const Eigen::Index n_cols = m.cols();
          if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
            if constexpr (std::is_same<d1_t, dmat_t>::value) {
              if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                  && ::nico::auto_chunking::buffer_can_wait(n_rows)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
                if (true) {
                  mat_t out;
                  bool nico_out_init = false;
                  bool all_held = true;
                  for (Eigen::Index j = 0; j < n_cols; j++) {
                  vec_t col_j = divide(m.col(j), c);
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
            if constexpr (std::is_same<d1_t, mat_t>::value) {
              w_ok = reinterpret_cast<const mat_st_t&>(m).nico_in_rows();
            }
            if (w_ok
                && ::nico::auto_chunking::buffer_can_wait(n_cols)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
              mat_t m_wbuf;
              if constexpr (!std::is_same<d1_t, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(m_wbuf, v_t(0.0), n_rows, n_cols);
                m_wbuf = add(m_wbuf, m);
              }
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < n_rows; i++) {
                  vec_t row_i;
                if constexpr (std::is_same<d1_t, mat_t>::value) {
                  row_i = divide(to_vector(row(m, static_cast<size_t>(i + 1))), c);
                } else {
                  row_i = divide(to_vector(row(m_wbuf, static_cast<size_t>(i + 1))), c);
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
      } else if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && s1) {
        if constexpr (std::is_same<d2_t, rv_t>::value || std::is_same<d2_t, drv_t>::value) {
          if (::nico::auto_chunking::more_than_one_chunk() && c.size() > 0
              && ::nico::auto_chunking::buffer_can_wait(c.size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(c.size()))) {
            vec_t res = [&]() {
              if constexpr (std::is_same<d2_t, rv_t>::value) return divide(m, to_vector(c));
              else return divide(m, [&]() -> dvec_map_t { const Eigen::Index _n = static_cast<Eigen::Index>(c.size()); double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n); std::memcpy(_b, c.data(), static_cast<std::size_t>(_n) * sizeof(double)); return dvec_map_t(_b, _n); }());
            }();
            if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) {
              return nico_plain_of_the_call(transpose(res));
            }
          }
        } else if constexpr (std::is_same<d2_t, mat_t>::value || std::is_same<d2_t, dmat_t>::value) {
          const Eigen::Index n_rows = c.rows();
          const Eigen::Index n_cols = c.cols();
          if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
            if constexpr (std::is_same<d2_t, dmat_t>::value) {
              if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                  && ::nico::auto_chunking::buffer_can_wait(n_rows)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
                if (true) {
                  mat_t out;
                  bool nico_out_init = false;
                  bool all_held = true;
                  for (Eigen::Index j = 0; j < n_cols; j++) {
                  vec_t col_j = divide(m, c.col(j));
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
            if constexpr (std::is_same<d2_t, mat_t>::value) {
              w_ok = reinterpret_cast<const mat_st_t&>(c).nico_in_rows();
            }
            if (w_ok
                && ::nico::auto_chunking::buffer_can_wait(n_cols)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
              mat_t c_wbuf;
              if constexpr (!std::is_same<d2_t, mat_t>::value) {
                (void)::nico::auto_chunking::hold_a_constant_matrix(c_wbuf, v_t(0.0), n_rows, n_cols);
                c_wbuf = add(c_wbuf, c);
              }
              if (true) {
                mat_t out;
                bool nico_out_init = false;
                bool all_held = true;
                for (Eigen::Index i = 0; i < n_rows; i++) {
                  vec_t row_i;
                if constexpr (std::is_same<d2_t, mat_t>::value) {
                  row_i = divide(m, to_vector(row(c, static_cast<size_t>(i + 1))));
                } else {
                  row_i = divide(m, to_vector(row(c_wbuf, static_cast<size_t>(i + 1))));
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
