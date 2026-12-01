#ifndef STAN_MATH_PRIM_FUN_LOG_RISING_FACTORIAL_HPP
#define STAN_MATH_PRIM_FUN_LOG_RISING_FACTORIAL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_of_a_pair_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log_rising_factorial_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/is_any_nan.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
namespace stan {
namespace math {

/**
 * Return the natural logarithm of the rising factorial from the
 * first specified argument to the second.
 *
   \f[
   \mbox{log\_rising\_factorial}(x, n) =
   \begin{cases}
     \textrm{error} & \mbox{if } x \leq 0\\
     \ln x^{(n)} & \mbox{if } x > 0 \textrm{ and } -\infty \leq n \leq \infty
 \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } n = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log\_rising\_factorial}(x, n)}{\partial x} =
   \begin{cases}
     \textrm{error} & \mbox{if } x \leq 0\\
     \Psi(x+n) - \Psi(x) & \mbox{if } x > 0 \textrm{ and } -\infty \leq n \leq
 \infty \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } n = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log\_rising\_factorial}(x, n)}{\partial n} =
   \begin{cases}
     \textrm{error} & \mbox{if } x \leq 0\\
     \Psi(x+n) & \mbox{if } x > 0 \textrm{ and } -\infty \leq n \leq \infty
 \\[6pt] \textrm{NaN} & \mbox{if } x = \textrm{NaN or } n = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam T1 type of first argument x
 * @tparam T2 type of second argument n
 * @param[in] x first argument
 * @param[in] n second argument
 * @return natural logarithm of the rising factorial from x to n
 * @throw std::domain_error if the first argument is not positive
 */
template <typename T1, typename T2, require_all_arithmetic_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2> log_rising_factorial(const T1& x, const T2& n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  if (is_any_nan(x, n)) {
    return NOT_A_NUMBER;
  }
  static constexpr const char* function = "log_rising_factorial";
  check_positive(function, "first argument", x);
  return lgamma(x + n) - lgamma(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_rising_factorial>(x, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_rising_factorial, false>(
          [](const auto&... nico_a) { return log_rising_factorial(nico_a...); }, x, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_rising_factorial(nico_a...); }(x, n));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Enables the vectorized application of the log_rising_factorial
 * function, when the first and/or second arguments are containers.
 *
 * @tparam T1 type of first input
 * @tparam T2 type of second input
 * @param a First input
 * @param b Second input
 * @return log_rising_factorial function applied to the two inputs.
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr>
inline auto log_rising_factorial(const T1& a, const T2& b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut UAF2: numbers alone, no var: stock's own lazy expression, nothing made, as multiply_log ML_UAF1)
  if constexpr (stan::is_constant_all<T1, T2>::value) {
    return apply_scalar_binary(a, b, [&](const auto& c, const auto& d) { return log_rising_factorial(c, d); });
  } else {
  //// (a pair with a column of more than min(50, chunk_size) rows, read by chunks: Stan's own log_rising_factorial
  ////  chunk by chunk, NicoStan/auto_chunking_in_var/functions/log_rising_factorial.hpp)
  if constexpr (::nico::chunked_functions::is_a_pair_run_by_chunks<T1, T2>()) {
    if (::nico::chunked_functions::elementwise_of_a_pair_runs_by_chunks(a, b)) {
      return ::nico::chunked_functions::elementwise_of_a_pair_by_chunks<
          ::nico::chunked_functions::log_rising_factorial_run_by_chunks,
          ::nico::chunked_functions::result_of_a_pair_t<T1, T2>>(a, b);
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_rising_factorial",
                                                                std::max(::nico::chunked_functions::elements_of_an_operand(a),
                                                                         ::nico::chunked_functions::elements_of_an_operand(b)));
#endif
  return apply_scalar_binary(a, b, [&](const auto& c, const auto& d) {
    return log_rising_factorial(c, d);
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(a), decltype(b)>::value
                && !std::is_same<std::decay_t<T1>, std::vector<int>>::value
                && !std::is_same<std::decay_t<T2>, std::vector<int>>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_rising_factorial>(a, b)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_rising_factorial, false>(
          [](const auto&... nico_a) { return log_rising_factorial(nico_a...); }, a, b);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(a), decltype(b)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_rising_factorial(nico_a...); }(a, b));
    } else {
      //// (the held routes of a row vector, an array and a matrix (to_vector / transpose / to_array_1d copies, a
      ////  vector of vars for each slice, the held matrix's tables, a constant matrix as wide as the operand), which
      ////  made whole-size containers during sampling, are taken out; those shapes reach Stan's own body, where the
      ////  stop above stands)
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    using nico_plain_fb = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (an array of integers with a column of vars: the integers as numbers once, chunk by chunk, in the storage
    ////  made once (numbers_kept_for_a_read), then ONE call of the pair route on a Map of them; the row vector and
    ////  array forms, which went through to_vector / transpose / to_array_1d copies, are taken out and meet the stop)
    if constexpr (std::is_same<return_type_t<T1, T2>, stan::math::var_value<double>>::value
                  && std::is_same<std::decay_t<T1>, std::vector<int>>::value
                  && std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
      const Eigen::Index n = static_cast<Eigen::Index>(b.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(a.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))
          && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))
              || reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(b)
                     .nico_holds_an_operation())) {
        bool all_same = true;
        const int a0 = a[0];
        for (Eigen::Index k = 1; k < n; k++) {
          if (a[static_cast<std::size_t>(k)] != a0) { all_same = false; break; }
        }
        if (all_same) return nico_plain_fb(log_rising_factorial(static_cast<double>(a0), b));
        double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
        ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
          for (long k = first; k < first + rows; k++) {
            numbers_of_the_integers[k] = static_cast<double>(a[static_cast<std::size_t>(k)]);
          }
        });
        return nico_plain_fb(log_rising_factorial(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n),
                                                  b));
      }
    } else if constexpr (std::is_same<return_type_t<T1, T2>, stan::math::var_value<double>>::value
                         && std::is_same<std::decay_t<T2>, std::vector<int>>::value
                         && std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
      const Eigen::Index n = static_cast<Eigen::Index>(a.size());
      if (::nico::auto_chunking::more_than_one_chunk() && n > 0
          && static_cast<Eigen::Index>(b.size()) == n
          && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))
          && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))
              || reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(a)
                     .nico_holds_an_operation())) {
        bool all_same = true;
        const int b0 = b[0];
        for (Eigen::Index k = 1; k < n; k++) {
          if (b[static_cast<std::size_t>(k)] != b0) { all_same = false; break; }
        }
        if (all_same) return nico_plain_fb(log_rising_factorial(a, static_cast<double>(b0)));
        double* const numbers_of_the_integers = ::nico::auto_chunking::numbers_kept_for_a_read(static_cast<long>(n));
        ::nico::auto_chunking::for_each_chunk(static_cast<long>(n), [&](const long first, const long rows) {
          for (long k = first; k < first + rows; k++) {
            numbers_of_the_integers[k] = static_cast<double>(b[static_cast<std::size_t>(k)]);
          }
        });
        return nico_plain_fb(log_rising_factorial(a,
                                                  Eigen::Map<const Eigen::Matrix<double, -1, 1>>(numbers_of_the_integers, n)));
      }
    }
    return nico_plain_fb(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
  }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
