#ifndef STAN_MATH_PRIM_FUN_LOG_DETERMINANT_LDLT_HPP
#define STAN_MATH_PRIM_FUN_LOG_DETERMINANT_LDLT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/fun/LDLT_factor.hpp>

namespace stan {
namespace math {

/**
 * Returns log(abs(det(A))) given a LDLT_factor of A
 *
 * @tparam T type of elements in the LDLT_factor
 * @param A LDLT_factor
 * @return the log(abs(det(A))
 */
template <typename T, require_not_rev_matrix_t<T>* = nullptr>
inline value_type_t<T> log_determinant_ldlt(LDLT_factor<T>& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 090, 25 Nov: a factor of numbers of more than min(50, chunk_size) elements during an evaluation:
  ////  Stan's sum(log(A.ldlt().vectorD().array())) a chunk of the diagonal at a time, functions/log_determinant_ldlt.hpp)
  if constexpr (std::is_same<value_type_t<T>, double>::value) {
    if (A.matrix().size() > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.matrix().size()))) {
      return ::nico::chunked_functions::log_determinant_ldlt_by_chunks(A);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_determinant_ldlt",
                                                                static_cast<long>(A.matrix().size()));
  auto nico_body_of_the_call = [&]() -> value_type_t<T> {
#endif

  if (A.matrix().size() == 0) {
    return 0;
  }

  return sum(log(A.ldlt().vectorD().array()));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant_ldlt>(A)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant_ldlt, false>(
          [](const auto&... nico_a) { return log_determinant_ldlt(nico_a...); }, A);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_determinant_ldlt(nico_a...); }(A));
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
