#ifndef STAN_MATH_PRIM_FUN_PSEUDO_EIGENVALUES_HPP
#define STAN_MATH_PRIM_FUN_PSEUDO_EIGENVALUES_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/pseudo_eigenvalues_declared.hpp>
#include <stan/math/prim/meta.hpp>
#include <complex>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/err.hpp>

namespace stan {
namespace math {

template <typename T>
Eigen::Matrix<T, -1, -1> pseudo_eigenvalues(const Eigen::Matrix<T, -1, -1>& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (W-EIG 26 Nov: a square matrix of vars of more than min(50, chunk_size) elements, read by chunks, runs Stan's own
  ////  body step for step over the store of the evaluation, functions/pseudo_eigenvalues.hpp; stock's own checks first,
  ////  as stock runs them before its solve)
  if constexpr (stan::is_var<T>::value) {
    check_nonzero_size("pseudo_eigenvalues", "m", m);
    check_square("pseudo_eigenvalues", "m", m);
    if (::nico::chunked_functions::square_matrix_runs_by_chunks(m)) {
      return ::nico::chunked_functions::pseudo_eigenvalues_by_steps(m);
    }
  }
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<T, -1, -1> {
  //// (no chunked route took a call that takes vars: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements; a call of numbers only has nothing to chunk)
  if constexpr (!std::is_arithmetic<stan::base_type_t<std::decay_t<decltype(m)>>>::value
                && !std::is_same<stan::base_type_t<std::decay_t<decltype(m)>>, std::complex<double>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("pseudo_eigenvalues", ::nico::chunked_functions::elements_of_an_operand(m));
  }
#endif

  check_nonzero_size("pseudo_eigenvalues", "m", m);
  check_square("pseudo_eigenvalues", "m", m);

  Eigen::EigenSolver<Eigen::Matrix<T, -1, -1>> solver(m);
  return solver.pseudoEigenvalueMatrix();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (agent 091, 25 Nov: the every_call split below is commented out, not removed. It passes Eigen::Map pieces back to
    ////  pseudo_eigenvalues, which takes only Eigen::Matrix<T, -1, -1>, so it does not compile for a matrix of vars; and an
    ////  eigen solve of the whole matrix has no pieces. A call of vars above min(50, chunk_size) stops by name at the top
    ////  of the body above.)
    // if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pseudo_eigenvalues>(m)) {
    //   return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_pseudo_eigenvalues, false>(
    //       [](const auto&... nico_a) { return pseudo_eigenvalues(nico_a...); }, m);
    // }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return pseudo_eigenvalues(nico_a...); }(m));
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
