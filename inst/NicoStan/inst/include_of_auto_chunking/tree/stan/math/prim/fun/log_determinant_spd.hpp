#ifndef STAN_MATH_PRIM_FUN_LOG_DETERMINANT_SPD_HPP
#define STAN_MATH_PRIM_FUN_LOG_DETERMINANT_SPD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_spd_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * Returns the log absolute determinant of the specified square matrix.
 *
 * @tparam T type of the matrix
 *
 * @param m specified matrix
 * @return log absolute determinant of the matrix
 * @throw std::domain_error if matrix is not square and symmetric
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr,
          require_not_vt_var<EigMat>* = nullptr>
inline value_type_t<EigMat> log_determinant_spd(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 090, 25 Nov: a square matrix of numbers of more than min(50, chunk_size) elements during an evaluation:
  ////  Stan's check_symmetric and sum(log(m_ref.ldlt().vectorD().array())) on the store made once, the factor the tree's
  ////  ldlt_of_the_held_numbers, functions/log_determinant_spd.hpp)
  if constexpr (std::is_same<value_type_t<EigMat>, double>::value) {
    if (m.size() > 0 && m.rows() == m.cols()
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
      return ::nico::chunked_functions::log_determinant_spd_by_chunks(m);
    }
  }
  auto nico_body_of_the_call = [&]() -> value_type_t<EigMat> {
    //// (cut SB6 (4), the named stop as the lambda's first statement, moved in from in front of the lambda; no chunked
    ////  route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_determinant_spd", static_cast<long>(m.size()));
#endif

  const auto& m_ref = to_ref(m);
  check_symmetric("log_determinant_spd", "m", m_ref);
  if (m.size() == 0) {
    return 0;
  }
  return sum(log(m_ref.ldlt().vectorD().array()));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant_spd>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant_spd, false>(
          [](const auto&... nico_a) { return log_determinant_spd(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_determinant_spd(nico_a...); }(m));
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
