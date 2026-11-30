#ifndef STAN_MATH_PRIM_FUN_ACOS_HPP
#define STAN_MATH_PRIM_FUN_ACOS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct acos_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/asin.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/isinf.hpp>
#include <stan/math/prim/fun/isfinite.hpp>
#include <stan/math/prim/fun/isnan.hpp>
#include <stan/math/prim/fun/polar.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>
#include <stan/math/prim/functor/apply_vector_unary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#include <cmath>
#include <complex>

namespace stan {
namespace math {

/**
 * Return the arc cosine of the arithmetic argument.
 *
 * @tparam V An `Arithmetic` argument
 * @param[in] x argument
 * @return arc cosine of the argument
 */
template <typename T, require_arithmetic_t<T>* = nullptr>
inline auto acos(const T x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return std::acos(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos, false>(
          [](const auto&... nico_a) { return acos(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return acos(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the arc cosine of the complex argument.
 *
 * @tparam V `complex<Arithmetic>` argument
 * @param[in] x argument
 * @return arc cosine of the argument
 */
template <typename T, require_complex_bt<std::is_arithmetic, T>* = nullptr>
inline auto acos(const T x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return std::acos(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos, false>(
          [](const auto&... nico_a) { return acos(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return acos(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Structure to wrap `acos()` so it can be vectorized.
 *
 * @tparam T type of variable
 * @param x argument
 * @return Arc cosine of variable in radians.
 */
struct acos_fun {
  template <typename T>
  static inline auto fun(const T& x) {
    return acos(x);
  }
};

/**
 * Returns the elementwise `acos()` of the input,
 * which may be a scalar or any Stan container of numeric scalars.
 *
 * @tparam Container type of container
 * @param x argument
 * @return Arc cosine of each variable in the container, in radians.
 */
template <typename Container, require_ad_container_t<Container>* = nullptr>
inline auto acos(const Container& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own acos chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/acos.hpp)
  if constexpr (stan::is_eigen_col_vector<Container>::value && is_var<value_type_t<Container>>::value
                && std::is_same<std::decay_t<Container>, plain_type_t<Container>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return plain_type_t<Container>(
          ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::acos_run_by_chunks>(x));
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements whilst an
  ////  evaluation runs outside a chunk, B03 / G04; agent 024, 25 Nov)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "acos", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  return apply_scalar_unary<acos_fun, Container>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos, false>(
          [](const auto&... nico_a) { return acos(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return acos(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<Container>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || reinterpret_cast<const Eigen::DenseStorage<value_type_t<Container>, -1, 1, -1, 0>&>(x).nico_holds_an_operation()) && x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return transpose(acos(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<Container>, std::vector<stan::math::var_value<double>>>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_array_1d(acos(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<Container>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = value_type_t<Container>;
using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(x);
        const Eigen::Index R = x.rows();
        const Eigen::Index C = x.cols();
        if (R > 0 && C > 0 && st.nico_in_rows()
            && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          Eigen::Matrix<v_t, -1, 1> r0 = acos(to_vector(row(x, static_cast<size_t>(1))));
          if (reinterpret_cast<const col_st_t&>(r0).nico_holds_an_operation()) {
            Eigen::Matrix<v_t, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            const std::uintptr_t h0 = reinterpret_cast<const col_st_t&>(r0).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h0);
            ::nico::auto_chunking::a_vector_holds_the_operation(h0);
            out_st.nico_hold_the_row(0, h0);
            bool all_held = true;
            for (Eigen::Index i = 1; i < R; i++) {
              Eigen::Matrix<v_t, -1, 1> ri = acos(to_vector(row(x, static_cast<size_t>(i + 1))));
              if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(ri).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held) {
              return out;
            }
          }
        } else if (R > 0 && C > 0 && !st.nico_in_rows() && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || st.nico_in_columns())
                   && ::nico::auto_chunking::buffer_can_wait(R)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          Eigen::Matrix<v_t, -1, 1> c0 = acos(col(x, static_cast<size_t>(1)));
          if (reinterpret_cast<const col_st_t&>(c0).nico_holds_an_operation()) {
            Eigen::Matrix<v_t, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            const std::uintptr_t h0 = reinterpret_cast<const col_st_t&>(c0).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h0);
            ::nico::auto_chunking::a_vector_holds_the_operation(h0);
            out_st.nico_hold_the_column(0, h0);
            bool all_held = true;
            for (Eigen::Index j = 1; j < C; j++) {
              Eigen::Matrix<v_t, -1, 1> cj = acos(col(x, static_cast<size_t>(j + 1)));
              if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(cj).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held) {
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

/**
 * Version of `acos()` that accepts std::vectors, Eigen Matrix/Array objects
 *  or expressions, and containers of these.
 *
 * @tparam Container Type of x
 * @param x argument
 * @return Arc cosine of each variable in the container, in radians.
 */
template <typename Container,
          require_container_bt<std::is_arithmetic, Container>* = nullptr>
inline auto acos(const Container& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("acos", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  return apply_vector_unary<Container>::apply(
      x, [](const auto& v) { return v.array().acos(); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_acos, false>(
          [](const auto&... nico_a) { return acos(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return acos(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

namespace internal {
/**
 * Return the arc cosine of the complex argument.
 *
 * @tparam V value type of argument
 * @param[in] x argument
 * @return arc cosine of the argument
 */
template <typename V>
inline std::complex<V> complex_acos(const std::complex<V>& x) {
  return 0.5 * pi() - asin(x);
}
}  // namespace internal

}  // namespace math
}  // namespace stan

#endif
