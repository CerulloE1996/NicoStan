#ifndef STAN_MATH_PRIM_FUN_TRANSPOSE_HPP
#define STAN_MATH_PRIM_FUN_TRANSPOSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Transposes a matrix.
 * @tparam T type of the matrix or expression
 * @param m matrix or expression
 * @return transposed matrix
 */
template <typename T, require_matrix_t<T>* = nullptr>
auto inline transpose(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return m.transpose();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_transpose>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_transpose, false>(
          [](const auto&... nico_a) { return transpose(nico_a...); }, m);
    }
    //// (open rows batch 1: more than min(50, chunk_size) elements, chunk by chunk, functions/transpose.hpp. After the
    ////  engine's own route above: a connected vector's transpose is re-held there, a row for a column and a column for
    ////  a row, nothing made (vector_transpose_taken); the copy is for what that route does not take)
    if constexpr (::nico::chunked_functions::a_rearrangement_takes<nico_plain_of_the_call, T>::value) {
      if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(m.size()), m)) {
        return ::nico::chunked_functions::transpose_by_chunks<nico_plain_of_the_call>(m);
      }
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return transpose(nico_a...); }(m));
    } else {
      //// (cut SB2: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("transpose", static_cast<long>(m.size()));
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
