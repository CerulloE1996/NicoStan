#ifndef STAN_MATH_PRIM_FUN_REVERSE_HPP
#define STAN_MATH_PRIM_FUN_REVERSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return a copy of the specified array in reversed order.
 *
 * @tparam T type of elements in the array
 * @param x array to reverse
 * @return Array in reversed order.
 */
template <typename T>
inline std::vector<T> reverse(const std::vector<T>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<T> {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; agent 064)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("reverse", static_cast<long>(x.size()));
#endif
  std::vector<T> rev(x.size());
  std::reverse_copy(x.begin(), x.end(), rev.begin());
  return rev;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element k the
    ////  array's n - 1 - k, as std::reverse_copy gives it, more than min(50, chunk_size) during an evaluation)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, std::vector<T>>::value) {
      if (::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(x.size()))) {
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::gather_by_chunks(
            nico_result, x, static_cast<long>(x.size()), 1L,
            ::nico::chunked_functions::index_of_the_reversed_element{static_cast<long>(x.size())});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_reverse>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_reverse, false>(
          [](const auto&... nico_a) { return reverse(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return reverse(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<T, stan::math::var_value<double>>::value) {
        using v_t = T;
        const Eigen::Index R = static_cast<Eigen::Index>(x.size());
        if (R > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          //// (agent 064, 25 Nov: the line below copied the whole array twice (to_vector, then to_array_1d), a Rule 0
          ////  break above min(50, chunk_size); a held or nuisance array the gather route above did not take now stops
          ////  with the named error instead. The old line, kept as a comment:)
          //// return to_array_1d(reverse(to_vector(x)));
          ::nico::chunked_functions::stop_if_stans_whole_body_would_run("reverse", static_cast<long>(R));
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
 * Return a copy of the specified vector or row vector
 * in reversed order.
 *
 * @tparam T type of container (vector or row vector)
 * @param x vector or row vector to reverse
 * @return Vector or row vector in reversed order.
 */
template <typename T, typename = require_vector_t<T>>
inline auto reverse(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; agent 064)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("reverse", static_cast<long>(x.size()));
#endif
  return x.reverse();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element k the
    ////  vector's n - 1 - k, as x.reverse() gives it, more than min(50, chunk_size) during an evaluation; a vector the
    ////  engine holds for another operation is not read by chunks and keeps the route below)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, T>::value) {
      if (::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(x.size()))) {
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::gather_by_chunks(
            nico_result, x, static_cast<long>(x.rows()), static_cast<long>(x.cols()),
            ::nico::chunked_functions::index_of_the_reversed_element{static_cast<long>(x.size())});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_reverse>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_reverse, false>(
          [](const auto&... nico_a) { return reverse(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return reverse(nico_a...); }(x));
    } else {
      using v_t = value_type_t<T>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, 1, -1>>::value) {
        const Eigen::Index R = x.size();
        const bool x_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(x).nico_holds_an_operation();
        if (R > 0 && ::nico::auto_chunking::more_than_one_chunk()
            && (x_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && ::nico::auto_chunking::buffer_can_wait(R)
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))))) {
          return transpose(reverse(to_vector(x)));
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
