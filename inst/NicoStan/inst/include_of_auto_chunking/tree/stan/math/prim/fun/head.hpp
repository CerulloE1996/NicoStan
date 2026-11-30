#ifndef STAN_MATH_PRIM_FUN_HEAD_HPP
#define STAN_MATH_PRIM_FUN_HEAD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/head_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the specified number of elements as a vector or row vector (same as
 * input) from the front of the specified vector or row vector.
 *
 * @tparam T type of the vector
 * @param v Vector input.
 * @param n Size of return.
 * @return The first n elements of v.
 * @throw std::out_of_range if n is out of range.
 */
template <typename T, require_vector_t<T>* = nullptr>
inline auto head(const T& v, size_t n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type;
    ////  its body reads and makes n elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("head", static_cast<long>(n));
#endif
  if (n != 0) {
    check_vector_index("head", "n", v, n);
  }
  return v.head(n);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (agent 040, 25 Nov: more than min(50, chunk_size) elements, chunk by chunk, functions/head.hpp, the twin of
    ////  tail's route in prim/fun/tail.hpp)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<nico_plain_of_the_call, T>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(n), v)) {
        check_vector_index("head", "n", v, n);
        return ::nico::chunked_functions::head_by_chunks<nico_plain_of_the_call>(v, static_cast<long>(n));
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_head>(v, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_head, false>(
          [](const auto&... nico_a) { return head(nico_a...); }, v, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return head(nico_a...); }(v, n));
    } else {
      if constexpr (std::is_same<std::decay_t<T>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const bool v_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<T>, -1, 1, -1, 0>&>(v).nico_holds_an_operation();
        if (::nico::auto_chunking::more_than_one_chunk() && n > 0
            && (v_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(n))
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))))) {
          check_vector_index("head", "n", v, n);
          return nico_plain_of_the_call(transpose(head(to_vector(v), n)));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("head", static_cast<long>(n));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the specified number of elements as a standard vector
 * from the front of the specified standard vector.
 *
 * @tparam T type of elements in the vector
 * @param sv Standard vector.
 * @param n Size of return.
 * @return The first n elements of sv.
 * @throw std::out_of_range if n is out of range.
 */
template <typename T>
std::vector<T> head(const std::vector<T>& sv, size_t n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<T> {
    //// (cut SB6 (4): the named stop as the lambda's first statement; its body copies n elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("head", static_cast<long>(n));
#endif
  if (n != 0) {
    check_std_vector_index("head", "n", sv, n);
  }

  std::vector<T> s(sv.begin(), sv.begin() + n);
  return s;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(sv), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (agent 040, 25 Nov: more than min(50, chunk_size) elements, chunk by chunk, functions/head.hpp)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<nico_plain_of_the_call, std::vector<T>>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(n), sv)) {
        check_std_vector_index("head", "n", sv, n);
        return ::nico::chunked_functions::head_by_chunks<nico_plain_of_the_call>(sv, static_cast<long>(n));
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_head>(sv, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_head, false>(
          [](const auto&... nico_a) { return head(nico_a...); }, sv, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(sv), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return head(nico_a...); }(sv, n));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk() && n > 0
            && (::nico::auto_chunking::is_a_held_op_array(sv)
                || ::nico::auto_chunking::is_a_nuisance_array(sv))) {
          check_std_vector_index("head", "n", sv, n);
          return to_array_1d(head(to_vector(sv), n));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("head", static_cast<long>(n));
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
