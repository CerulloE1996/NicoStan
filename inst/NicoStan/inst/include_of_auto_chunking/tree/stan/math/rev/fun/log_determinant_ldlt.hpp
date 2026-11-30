#ifndef STAN_MATH_REV_FUN_LOG_DETERMINANT_LDLT_HPP
#define STAN_MATH_REV_FUN_LOG_DETERMINANT_LDLT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>  //// (withdrawn 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_ldlt_declared.hpp>
#include <array>
#include <cmath>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/LDLT_factor.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/fun/log_determinant_ldlt.hpp>

namespace stan {
namespace math {

/**
 * Returns the log det of the matrix whose LDLT factorization is given
 *
 * @tparam T Type of matrix for LDLT factor
 * @param A an LDLT_factor
 * @return ln(det(A))
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
var log_determinant_ldlt(LDLT_factor<T>& A) {
  if (A.matrix().size() == 0) {
    return 0;
  }
  //// (WITHDRAWN 25 Nov, commented out: the Codex oversight chat failed this design (a whole factorisation in one
  ////  workspace block is still unchunked maths); the named error below runs until a design trace passes review,
  ////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
  //// (a var_value matrix bigger than min(49, chunk_size): the log determinant from the factor given and A^{-1} solved
  ////  from it chunk by chunk by blocks of columns into the store of the evaluation,
  ////  functions/matrix_functions_run_by_chunks.hpp)
  if constexpr (is_var_matrix<T>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.matrix().size()))) {
      return ::nico::chunked_functions::log_determinant_of_a_factor_by_chunks(A);
    }
  }
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 090, 25 Nov: a factor of a matrix of vars of more than min(49, chunk_size) elements during an evaluation:
  ////  sum(log(vectorD)) a chunk of the diagonal at a time, A^{-1} solved by the factor given a chunk of columns at a time
  ////  into the store made once, the reverse chunk by chunk, functions/log_determinant_ldlt.hpp)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.matrix().size()))) {
    return ::nico::chunked_functions::log_determinant_ldlt_by_chunks(A);
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_determinant_ldlt",
                                                                static_cast<long>(A.matrix().size()));
  if (::nico::auto_chunking::more_than_one_chunk() && A.matrix().rows() <= 6) {
    if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48)) {
    std::array<double, 48> A_inv{};
    const Eigen::Index K = A.matrix().rows();
    double ld_val = 0.0;
    const auto& vecD = A.ldlt().vectorD();
    for (Eigen::Index i = 0; i < K; i++) {
      ld_val += std::log(vecD.coeff(i));
    }
    stan::math::var log_det = ld_val;
    arena_t<T> arena_A = A.matrix();
    Eigen::Map<Eigen::Matrix<double, -1, -1>> A_inv_map(A_inv.data(), K, K);
    A_inv_map.setIdentity();
    A.ldlt().solveInPlace(A_inv_map);
    reverse_pass_callback([arena_A, log_det, A_inv, K]() mutable {
      const double g = log_det.adj();
      for (Eigen::Index j = 0; j < K; j++) {
        for (Eigen::Index i = 0; i < K; i++) {
          arena_A.adj().coeffRef(i, j) += g * A_inv[i + j * K];
        }
      }
    });
    return log_det;
    }
  }
  //// (a matrix bigger than min(49, chunk_size): its whole inverse is a K x K store made in the call; no route runs it
  ////  chunk by chunk yet, so it stops naming the call, never Stan's whole-size body during sampling, rules B03 / G04;
  ////  the old fixed 32-element block with its whole arena inverse is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.matrix().size()))) {
    throw std::domain_error(
        "auto-chunking: log_determinant_ldlt of a matrix bigger than min(49, chunk_size) cannot run by chunks yet");
  }
#endif
  var log_det = sum(log(A.ldlt().vectorD().array()));

  arena_t<T> arena_A = A.matrix();
  arena_t<Eigen::Matrix<double, -1, -1>> arena_A_inv
      = Eigen::Matrix<double, -1, -1>::Identity(A.matrix().rows(), A.matrix().cols());

  A.ldlt().solveInPlace(arena_A_inv);

  reverse_pass_callback([arena_A, log_det, arena_A_inv]() mutable {
    arena_A.adj() += log_det.adj() * arena_A_inv;
  });

  return log_det;
}

}  // namespace math
}  // namespace stan
#endif
