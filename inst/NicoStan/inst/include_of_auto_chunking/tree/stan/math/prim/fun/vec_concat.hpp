#ifndef STAN_MATH_PRIM_FUN_VEC_CONCAT_HPP
#define STAN_MATH_PRIM_FUN_VEC_CONCAT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <type_traits>
#include <vector>

namespace stan {
namespace math {
namespace internal {
inline auto sum_vector_sizes() { return 0; }
/**
 * Get the internal sizes of a pack of vectors.
 * @tparam Vec Type of first vector to count.
 * @tparam VecArgs Parameter pack of vector types to accumulate sizes of
 * @param x vector to start accumulation of sizes with.
 * @param args pack of vectors to accumulate sizes for.
 */
template <typename Vec, typename... VecArgs>
inline auto sum_vector_sizes(const Vec& x, const VecArgs&... args) {
  return x.size() + sum_vector_sizes(args...);
}
/**
 * End of recursion for appending to vector.
 */
template <typename VecInOut>
inline void append_vectors(VecInOut& x) {}
/**
 * Fill a vector with other vectors.
 * @tparam VecInOut Type of vector to be filled.
 * @tparam VecIn Type of the first vector to insert into the in/out vector.
 * @tparam VecArgs Parameter pack of other vectors to fill in the in/out vector.
 * @param x Vector to be filled.
 * @param y First vector to insert into the in/out vector.
 * @param args Pack of other vectors to fill in the in/out vector.
 */
template <typename VecInOut, typename VecIn, typename... VecArgs>
inline void append_vectors(VecInOut& x, const VecIn& y,
                           const VecArgs&... args) {
  for (auto& yy : y) {
    x.push_back(yy);
  }
  append_vectors(x, args...);
}
}  // namespace internal

/**
 * Get the event stack from a vector of events and other arguments.
 *
 * @tparam Vec type of elements in the array
 * @tparam Args types for variadic arguments
 * @param v1 event stack to roll up
 * @param args variadic arguments passed down to the next recursion
 * @return Vector of OpenCL events
 */
template <typename Vec, typename... Args>
inline auto vec_concat(const Vec& v1, const Args&... args) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  Vec vec;
  vec.reserve(internal::sum_vector_sizes(v1, args...));
  internal::append_vectors(vec, v1, args...);
  return vec;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(args)...>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (open rows batch 1, 25 Nov: more than min(50, chunk_size) elements, chunk by chunk, functions/vec_concat.hpp)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<nico_plain_of_the_call, Vec, Args...>::value
                  && sizeof...(Args) <= 7) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(
              static_cast<long>(internal::sum_vector_sizes(v1, args...)), v1, args...)) {
        return ::nico::chunked_functions::vec_concat_by_chunks<nico_plain_of_the_call>(v1, args...);
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_vec_concat>(v1, args...)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_vec_concat, false>(
          [](const auto&... nico_a) { return vec_concat(nico_a...); }, v1, args...);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(args)...>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return vec_concat(nico_a...); }(v1, args...));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs on vars above min(50, chunk_size) elements)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
          "vec_concat", static_cast<long>(internal::sum_vector_sizes(v1, args...)));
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
