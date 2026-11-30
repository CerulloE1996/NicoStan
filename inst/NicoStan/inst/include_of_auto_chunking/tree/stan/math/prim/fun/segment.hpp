#ifndef STAN_MATH_PRIM_FUN_SEGMENT_HPP
#define STAN_MATH_PRIM_FUN_SEGMENT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
//// (cut SG1: the named stop's declaration, as divide_columns.hpp has it)
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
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
 * Return the specified number of elements as a row/column vector starting
 * from the specified element - 1 of the specified row/column vector.
 *
 * @tparam T type of the vector
 */
template <typename Vec, require_vector_t<Vec>* = nullptr>
inline auto segment(const Vec& v, size_t i, size_t n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type;
    ////  its body reads and makes n elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("segment", static_cast<long>(n));
#endif
  check_greater("segment", "n", i, 0.0);
  check_less_or_equal("segment", "n", i, static_cast<size_t>(v.size()));
  if (n != 0) {
    check_greater("segment", "n", i + n - 1, 0.0);
    check_less_or_equal("segment", "n", i + n - 1,
                        static_cast<size_t>(v.size()));
  }
  return v.segment(i - 1, n);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v), decltype(i), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element k the
    ////  vector's i - 1 + k, as v.segment(i - 1, n) gives it, Stan's own checks first; the vector or the segment more
    ////  than min(50, chunk_size) during an evaluation; a vector the engine holds for another operation is not read
    ////  by chunks and keeps the route below)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, Vec>::value) {
      if (n > 0 && ::nico::chunked_functions::gather_runs_by_chunks(v, static_cast<long>(n))) {
        check_greater("segment", "n", i, 0.0);
        check_less_or_equal("segment", "n", i, static_cast<size_t>(v.size()));
        check_greater("segment", "n", i + n - 1, 0.0);
        check_less_or_equal("segment", "n", i + n - 1, static_cast<size_t>(v.size()));
        nico_plain_of_the_call nico_result;
        const long rows = nico_plain_of_the_call::RowsAtCompileTime == 1 ? 1L : static_cast<long>(n);
        const long cols = nico_plain_of_the_call::RowsAtCompileTime == 1 ? static_cast<long>(n) : 1L;
        ::nico::chunked_functions::gather_by_chunks(
            nico_result, v, rows, cols,
            ::nico::chunked_functions::index_of_an_element_of_a_segment{static_cast<long>(i) - 1});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_segment>(v, i, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_segment, false>(
          [](const auto&... nico_a) { return segment(nico_a...); }, v, i, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v), decltype(i), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return segment(nico_a...); }(v, i, n));
    } else {
      if constexpr (std::is_same<std::decay_t<Vec>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const bool v_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<Vec>, -1, 1, -1, 0>&>(v).nico_holds_an_operation();
        if (::nico::auto_chunking::more_than_one_chunk() && n > 0
            && (v_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(n))
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))))) {
          check_greater("segment", "n", i, 0.0);
          check_less_or_equal("segment", "n", i, static_cast<size_t>(v.size()));
          check_greater("segment", "n", i + n - 1, 0.0);
          check_less_or_equal("segment", "n", i + n - 1, static_cast<size_t>(v.size()));
          return nico_plain_of_the_call(transpose(segment(to_vector(v), i, n)));
        }
      }
      //// (cut SG1: no chunked route took the call: Stan's own whole body, a segment of n elements, never runs at
      ////  min(49, chunk_size) elements or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("segment", static_cast<long>(n));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

template <typename T>
std::vector<T> segment(const std::vector<T>& sv, size_t i, size_t n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::vector<T> {
    //// (cut SB6 (4): the named stop as the lambda's first statement; its body copies n elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("segment", static_cast<long>(n));
#endif
  check_greater("segment", "i", i, 0.0);
  check_less_or_equal("segment", "i", i, sv.size());
  if (n != 0) {
    check_greater("segment", "i+n-1", i + n - 1, 0.0);
    check_less_or_equal("segment", "i+n-1", i + n - 1,
                        static_cast<size_t>(sv.size()));
  }
  std::vector<T> s;
  for (size_t j = 0; j < n; ++j) {
    s.push_back(sv[i + j - 1]);
  }
  return s;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(sv), decltype(i), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element k the
    ////  array's i - 1 + k, as Stan's push_back loop gives it, Stan's own checks first; the array or the segment more
    ////  than min(50, chunk_size) during an evaluation)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, std::vector<T>>::value) {
      if (n > 0 && ::nico::chunked_functions::gather_runs_by_chunks(sv, static_cast<long>(n))) {
        check_greater("segment", "i", i, 0.0);
        check_less_or_equal("segment", "i", i, sv.size());
        check_greater("segment", "i+n-1", i + n - 1, 0.0);
        check_less_or_equal("segment", "i+n-1", i + n - 1, static_cast<size_t>(sv.size()));
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::gather_by_chunks(
            nico_result, sv, static_cast<long>(n), 1L,
            ::nico::chunked_functions::index_of_an_element_of_a_segment{static_cast<long>(i) - 1});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_segment>(sv, i, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_segment, false>(
          [](const auto&... nico_a) { return segment(nico_a...); }, sv, i, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(sv), decltype(i), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return segment(nico_a...); }(sv, i, n));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk() && n > 0
            && (::nico::auto_chunking::is_a_held_op_array(sv)
                || ::nico::auto_chunking::is_a_nuisance_array(sv))) {
          check_greater("segment", "i", i, 0.0);
          check_less_or_equal("segment", "i", i, sv.size());
          check_greater("segment", "i+n-1", i + n - 1, 0.0);
          check_less_or_equal("segment", "i+n-1", i + n - 1, static_cast<size_t>(sv.size()));
          return to_array_1d(segment(to_vector(sv), i, n));
        }
      }
      //// (cut SG1: no chunked route took the call: Stan's own whole body, n elements pushed back, never runs at
      ////  min(49, chunk_size) elements or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("segment", static_cast<long>(n));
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
