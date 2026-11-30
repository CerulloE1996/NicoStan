#ifndef STAN_MATH_PRIM_FUN_LOG_DETERMINANT_HPP
#define STAN_MATH_PRIM_FUN_LOG_DETERMINANT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Returns the log absolute determinant of the specified square matrix.
 *
 * @tparam EigMat type of the matrix
 *
 * @param m Specified matrix.
 * @return log absolute determinant of the matrix.
 * @throw std::domain_error if matrix is not square.
 */
template <typename EigMat,
          require_eigen_vt<std::is_arithmetic, EigMat>* = nullptr>
inline value_type_t<EigMat> log_determinant(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/log_determinant.hpp (agent 047, 25 Nov): a square matrix of numbers of
  ////  more than min(50, chunk_size) elements during an evaluation; its values, Eigen's own in-place column-pivoting
  ////  Householder QR (Stan's colPivHouseholderQr) and its pieces in the store of the evaluation made once)
  if (m.size() > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
    return ::nico::chunked_functions::log_determinant_by_chunks(m);
  }
  auto nico_body_of_the_call = [&]() -> value_type_t<EigMat> {
    //// (cut SB6 (4), the named stop as the lambda's first statement, moved in from in front of the lambda; no chunked
    ////  route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_determinant", static_cast<long>(m.size()));
#endif

  if (m.size() == 0) {
    return 0;
  }
  check_square("log_determinant", "m", m);
  return m.colPivHouseholderQr().logAbsDeterminant();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant, false>(
          [](const auto&... nico_a) { return log_determinant(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_determinant(nico_a...); }(m));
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
