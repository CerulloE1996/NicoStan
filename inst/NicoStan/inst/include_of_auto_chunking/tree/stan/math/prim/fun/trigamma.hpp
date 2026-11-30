#ifndef STAN_MATH_PRIM_FUN_TRIGAMMA_HPP
#define STAN_MATH_PRIM_FUN_TRIGAMMA_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct trigamma_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/floor.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/inv_square.hpp>
#include <stan/math/prim/fun/sin.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#include <cmath>

// Reference:
//   BE Schneider,
//   Algorithm AS 121:
//   Trigamma Function,
//   Applied Statistics,
//   Volume 27, Number 1, pages 97-99, 1978.

namespace stan {
namespace math {

/**
 * Return the trigamma function applied to the argument.   The
 * trigamma function returns the second derivative of the
 * log Gamma function evaluated at the specified argument.
 * This base templated version is used in prim, fwd, and rev
 * implementations.
 *
 * @tparam T scalar argument type
 * @param x argument
 * @return second derivative of log Gamma function at argument
 *
 */
template <typename T>
inline T trigamma_impl(const T& x) {
  double small = 0.0001;
  double large = 5.0;
  T value;
  T y;
  T z;

  // bernoulli numbers
  double b2 = inv(6.0);
  double b4 = -inv(30.0);
  double b6 = inv(42.0);
  double b8 = -inv(30.0);

  // negative integers and zero return positive infinity
  // see http://mathworld.wolfram.com/PolygammaFunction.html
  if (x <= 0.0 && floor(x) == x) {
    value = positive_infinity();
    return value;
  }

  // negative non-integers: use the reflection formula
  // see http://mathworld.wolfram.com/PolygammaFunction.html
  if (x <= 0 && floor(x) != x) {
    value = -trigamma_impl(-x + 1.0) + square(pi() / sin(-pi() * x));
    return value;
  }

  // small value approximation if x <= small.
  if (x <= small) {
    return inv_square(x);
  }

  // use recurrence relation until x >= large
  // see http://mathworld.wolfram.com/PolygammaFunction.html
  z = x;
  value = 0.0;
  while (z < large) {
    value += inv_square(z);
    z += 1.0;
  }

  // asymptotic expansion as a Laurent series if x >= large
  // see http://en.wikipedia.org/wiki/Trigamma_function
  y = inv_square(z);
  value += 0.5 * y + (1.0 + y * (b2 + y * (b4 + y * (b6 + y * b8)))) / z;

  return value;
}

/**
 * Return the second derivative of the log Gamma function
 * evaluated at the specified argument.
 *
   \f[
   \mbox{trigamma}(x) =
   \begin{cases}
     \textrm{error} & \mbox{if } x\in \{\dots, -3, -2, -1, 0\}\\
     \Psi_1(x) & \mbox{if } x\not\in \{\dots, -3, -2, -1, 0\}\\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{trigamma}(x)}{\partial x} =
   \begin{cases}
     \textrm{error} & \mbox{if } x\in \{\dots, -3, -2, -1, 0\}\\
     \frac{\partial\, \Psi_1(x)}{\partial x} & \mbox{if } x\not\in \{\dots, -3,
 -2, -1, 0\}\\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN} \end{cases} \f]

   \f[
   \Psi_1(x)=\sum_{n=0}^\infty \frac{1}{(x+n)^2}
   \f]

   \f[
   \frac{\partial \, \Psi_1(x)}{\partial x} = -2\sum_{n=0}^\infty
 \frac{1}{(x+n)^3} \f]
 *
 * @param[in] u argument
 * @return second derivative of log Gamma function at argument
 */
inline double trigamma(double u) { return trigamma_impl(u); }

/**
 * Return the second derivative of the log Gamma function
 * evaluated at the specified argument.
 *
 * @param[in] u argument
 * @return second derivative of log Gamma function at argument
 */
inline double trigamma(int u) { return trigamma(static_cast<double>(u)); }

/**
 * Structure to wrap `trigamma()` so it can be vectorized.
 */
struct trigamma_fun {
  /**
   * Return the trigamma() function applied to
   * the argument.
   *
   * @tparam T type of argument
   * @param x argument
   * @return trigamma applied to argument.
   */
  template <typename T>
  static inline auto fun(const T& x) {
    return trigamma(x);
  }
};

/**
 * Return the elementwise application of `trigamma()` to
 * specified argument container.  The return type promotes the
 * underlying scalar argument type to double if it is an integer,
 * and otherwise is the argument type.
 *
 * @tparam T type of container
 * @param x container
 * @return elementwise trigamma of container elements
 */
template <typename T,
          require_not_nonscalar_prim_or_rev_kernel_expression_t<T>* = nullptr>
inline auto trigamma(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own trigamma chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/trigamma.hpp)
  if constexpr (stan::is_eigen_col_vector<T>::value && is_var<value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return plain_type_t<T>(
          ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::trigamma_run_by_chunks>(x));
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs on vars above min(50, chunk_size) elements)
  if constexpr (stan::is_eigen<T>::value && is_var<value_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trigamma", static_cast<long>(x.size()));
  }
  auto nico_body_of_the_call = [&]() {
#endif
  return apply_scalar_unary<trigamma_fun, T>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trigamma>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trigamma, false>(
          [](const auto&... nico_a) { return trigamma(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trigamma(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || reinterpret_cast<const Eigen::DenseStorage<value_type_t<T>, -1, 1, -1, 0>&>(x).nico_holds_an_operation()) && x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return transpose(trigamma(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<T>, std::vector<stan::math::var_value<double>>>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_array_1d(trigamma(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = value_type_t<T>;
using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(x);
        const Eigen::Index R = x.rows();
        const Eigen::Index C = x.cols();
        if (R > 0 && C > 0 && st.nico_in_rows()
            && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          Eigen::Matrix<v_t, -1, 1> r0 = trigamma(to_vector(row(x, static_cast<size_t>(1))));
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
              Eigen::Matrix<v_t, -1, 1> ri = trigamma(to_vector(row(x, static_cast<size_t>(i + 1))));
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
          Eigen::Matrix<v_t, -1, 1> c0 = trigamma(col(x, static_cast<size_t>(1)));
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
              Eigen::Matrix<v_t, -1, 1> cj = trigamma(col(x, static_cast<size_t>(j + 1)));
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

}  // namespace math
}  // namespace stan

#endif
