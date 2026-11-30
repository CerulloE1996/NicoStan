#ifndef STAN_MATH_PRIM_FUN_INV_CLOGLOG_HPP
#define STAN_MATH_PRIM_FUN_INV_CLOGLOG_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct inv_cloglog_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/exp.hpp>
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

namespace stan {
namespace math {

/**
 * The inverse complementary log-log function.
 *
 * The function is defined by
 *
 * <code>inv_cloglog(x) = 1 - exp(-exp(x))</code>.
 *
 * This function can be used to implement the inverse link
 * function for complementary-log-log regression.
 *
 *
   \f[
   \mbox{inv\_cloglog}(y) =
   \begin{cases}
     \mbox{cloglog}^{-1}(y) & \mbox{if } -\infty\leq y \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } y = \textrm{NaN}
   \end{cases}
   \f]
   \f[
   \frac{\partial\, \mbox{inv\_cloglog}(y)}{\partial y} =
   \begin{cases}
     \frac{\partial\, \mbox{cloglog}^{-1}(y)}{\partial y} & \mbox{if }
 -\infty\leq y\leq \infty \\[6pt] \textrm{NaN} & \mbox{if } y = \textrm{NaN}
   \end{cases}
   \f]
   \f[
   \mbox{cloglog}^{-1}(y) = 1 - \exp \left( - \exp(y) \right)
   \f]
   \f[
   \frac{\partial \, \mbox{cloglog}^{-1}(y)}{\partial y} = \exp(y-\exp(y))
   \f]
 *
 * @param x Argument.
 * @return Inverse complementary log-log of the argument.
 */
template <typename T, require_arithmetic_t<T>* = nullptr>
inline auto inv_cloglog(const T x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return 1. - std::exp(-std::exp(x));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog, false>(
          [](const auto&... nico_a) { return inv_cloglog(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_cloglog(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * The inverse complementary log-log function.
 *
 * The function is defined by
 *
 * <code>inv_cloglog(x) = 1 - exp(-exp(x))</code>.
 *
 * This function can be used to implement the inverse link
 * function for complementary-log-log regression.
 *
 * @param x Argument.
 * @return Inverse complementary log-log of the argument.
 */
template <typename T, require_complex_t<T>* = nullptr>
inline auto inv_cloglog(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return 1. - exp(-exp(x));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog, false>(
          [](const auto&... nico_a) { return inv_cloglog(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_cloglog(nico_a...); }(x));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Structure to wrap inv_cloglog() so that it can be vectorized.
 *
 * @tparam T type of variable
 * @param x variable
 * @return 1 - exp(-exp(x)).
 */
struct inv_cloglog_fun {
  template <typename T>
  static inline auto fun(const T& x) {
    return inv_cloglog(x);
  }
};

/**
 * Vectorized version of inv_cloglog().
 *
 * @tparam Container type of container
 * @param x container
 * @return 1 - exp(-exp()) applied to each value in x.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
template <typename Container, require_container_bt<std::is_arithmetic, Container>* = nullptr>
inline auto inv_cloglog(const Container& x);
#endif
template <typename Container, require_ad_container_t<Container>* = nullptr>
inline auto inv_cloglog(const Container& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own inv_cloglog chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/inv_cloglog.hpp)
  if constexpr (stan::is_eigen_col_vector<Container>::value && is_var<value_type_t<Container>>::value
                && std::is_same<std::decay_t<Container>, plain_type_t<Container>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return plain_type_t<Container>(
          ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::inv_cloglog_run_by_chunks>(x));
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif
  return apply_scalar_unary<inv_cloglog_fun, Container>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog, false>(
          [](const auto&... nico_a) { return inv_cloglog(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_cloglog(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<Container>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || reinterpret_cast<const Eigen::DenseStorage<value_type_t<Container>, -1, 1, -1, 0>&>(x).nico_holds_an_operation()) && x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return transpose(inv_cloglog(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<Container>, std::vector<stan::math::var_value<double>>>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_array_1d(inv_cloglog(to_vector(x)));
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
          Eigen::Matrix<v_t, -1, 1> r0 = inv_cloglog(to_vector(row(x, static_cast<size_t>(1))));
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
              Eigen::Matrix<v_t, -1, 1> ri = inv_cloglog(to_vector(row(x, static_cast<size_t>(i + 1))));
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
          Eigen::Matrix<v_t, -1, 1> c0 = inv_cloglog(col(x, static_cast<size_t>(1)));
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
              Eigen::Matrix<v_t, -1, 1> cj = inv_cloglog(col(x, static_cast<size_t>(j + 1)));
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
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_cloglog", ::nico::chunked_functions::elements_of_an_operand(x));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Version of inv_cloglog() that accepts std::vectors, Eigen Matrix/Array
 * objects or expressions, and containers of these.
 *
 * @tparam Container Type of x
 * @param x Container
 * @return 1 - exp(-exp()) applied to each value in x.
 */
template <typename Container,
          require_container_bt<std::is_arithmetic, Container>* = nullptr>
inline auto inv_cloglog(const Container& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): a container of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("inv_cloglog", ::nico::chunked_functions::elements_of_an_operand(x));
#endif
  return apply_vector_unary<Container>::apply(
      x, [](const auto& v) { return 1 - (-v.array().exp()).exp(); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_inv_cloglog, false>(
          [](const auto&... nico_a) { return inv_cloglog(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return inv_cloglog(nico_a...); }(x));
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
