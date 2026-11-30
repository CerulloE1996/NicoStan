#ifndef STAN_MATH_PRIM_FUN_MAX_HPP
#define STAN_MATH_PRIM_FUN_MAX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/max_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <algorithm>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstddef>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the maximum value of the two specified
 * scalar arguments.
 *
 * @tparam T1 type of first argument (must be arithmetic)
 * @tparam T2 type of second argument (must be arithmetic)
 * @param x first argument
 * @param y second argument
 * @return maximum value of the two arguments
 */
template <typename T1, typename T2, require_all_arithmetic_t<T1, T2>* = nullptr>
auto max(T1 x, T2 y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return std::max(x, y);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_max>(x, y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_max, false>(
          [](const auto&... nico_a) { return max(nico_a...); }, x, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return max(nico_a...); }(x, y));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the maximum value in the specified
 * matrix, vector, row vector or std vector.
 *
 * @tparam T type of the container
 * @param m specified matrix, vector, row vector or std vector
 * @return maximum value in the container, or -infinity if the
 * container is size zero and the scalar type in container is floating point
 * number
 * @throws <code>std::invalid_argument</code> if the vector is size zero and the
 * scalar type in the container is integer
 */
template <typename T, require_container_t<T>* = nullptr>
inline value_type_t<T> max(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size): Stan's own maxCoeff chunk by chunk, functions/max.hpp)
  //// (cut MX1: a row of vars too, read through OP1's held-row tests)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                || std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                || std::is_same<std::decay_t<T>, std::vector<stan::math::var_value<double>>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::max_by_chunks(m);
    }
  }
  auto nico_body_of_the_call = [&]() -> value_type_t<T> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("max", ::nico::chunked_functions::elements_of_an_operand(m));
#endif
  if (std::is_integral<value_type_t<T>>::value) {
    check_nonzero_size("max", "int vector", m);
  } else if (m.size() == 0) {
    return NEGATIVE_INFTY;
  }
  return apply_vector_unary<T>::reduce(
      m, [](const auto& x) { return x.maxCoeff(); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_max>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_max, false>(
          [](const auto&... nico_a) { return max(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return max(nico_a...); }(m));
    } else {
      if constexpr (std::is_same<std::decay_t<T>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const bool m_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<T>, -1, 1, -1, 0>&>(m).nico_holds_an_operation();
        if (::nico::auto_chunking::more_than_one_chunk() && m.size() > 0
            && (m_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m.size())) && ::nico::auto_chunking::buffer_can_wait(m.size())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.size()))))) {
          return max(to_vector(m));
        }
      } else if constexpr (std::is_same<std::decay_t<T>,
                                        std::vector<stan::math::var_value<double>>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk() && m.size() > 0
            && (::nico::auto_chunking::is_a_held_op_array(m)
                || ::nico::auto_chunking::is_a_nuisance_array(m))) {
          return max(to_vector(m));
        }
      } else if constexpr (std::is_same<std::decay_t<T>,
                                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = value_type_t<T>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(m);
        const Eigen::Index n_rows = m.rows();
        const Eigen::Index n_cols = m.cols();
        if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
          if (st.nico_in_columns()
              || (!st.nico_in_rows() && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                  && ::nico::auto_chunking::buffer_can_wait(n_rows)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows)))) {
            v_t best = max(col(m, static_cast<size_t>(1)));
            for (Eigen::Index j = 1; j < n_cols; j++) {
              const v_t c = max(col(m, static_cast<size_t>(j + 1)));
              if (c > best || !(best == best)) {
                if (c == c) best = c;
              }
            }
            return best;
          }
          if (st.nico_in_rows()) {
            v_t best = max(to_vector(row(m, static_cast<size_t>(1))));
            for (Eigen::Index i = 1; i < n_rows; i++) {
              const v_t c = max(to_vector(row(m, static_cast<size_t>(i + 1))));
              if (c > best || !(best == best)) {
                if (c == c) best = c;
              }
            }
            return best;
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (stan::is_var<value_type_t<T>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("max", static_cast<long>(m.size()));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (stan::is_var<value_type_t<T>>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("max", static_cast<long>(m.size()));
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
