#ifndef STAN_MATH_REV_FUN_LOG_DETERMINANT_SPD_HPP
#define STAN_MATH_REV_FUN_LOG_DETERMINANT_SPD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>  //// (withdrawn 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_spd_declared.hpp>
#include <type_traits>
#include <array>
#include <cmath>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/fun/log.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/log_determinant_spd.hpp>

namespace stan {
namespace math {

/**
 * Returns the log det of a symmetric, positive-definite matrix
 *
 * @tparam T Type is an Eigen Matrix or `var_value` with inner Eigen matrix type
 * @param M a symmetric, positive-definite matrix
 * @return The log determinant of the specified matrix
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline var log_determinant_spd(const T& M) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (WITHDRAWN 25 Nov, commented out: the Codex oversight chat failed this design (a whole factorisation in one
  ////  workspace block is still unchunked maths); the named error below runs until a design trace passes review,
  ////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
  //// (a var_value matrix of min(49, chunk_size) elements or more: its log determinant from the LLT and A^{-1} chunk by chunk by
  ////  blocks of columns, the factor and the inverse in the store of the evaluation,
  ////  functions/matrix_functions_run_by_chunks.hpp; Stan's own symmetric check first)
  if constexpr (is_var_matrix<T>::value && ::nico::chunked_functions::is_an_operand_of_a_product<T>()) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(M.size()))) {
      check_symmetric("log_determinant", "M", M.val());
      return ::nico::chunked_functions::log_determinant_by_chunks(
          M, ::nico::chunked_functions::symmetric_positive_definite_matrix);
    }
  }
#endif
  //// (a square matrix of vars of min(49, chunk_size) elements or more during an evaluation: its
  ////  values, Stan's own check and LDLT (the tree's ldlt_of_the_held_numbers), the inverse a chunk of columns at a time
  ////  and the reverse chunk by chunk, all in the store made once, functions/log_determinant_spd.hpp)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (M.size() > 0 && M.rows() == M.cols()
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(M.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(M)) {
      return ::nico::chunked_functions::log_determinant_spd_by_chunks(M);
    }
  } else if constexpr (is_var_matrix<T>::value) {
    if (M.size() > 0 && M.rows() == M.cols()
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(M.size()))) {
      return ::nico::chunked_functions::log_determinant_spd_by_chunks(M);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more; cut
  ////  SB6 (2), cdb946f3's 06:1x ruling: the stop is the lambda's first statement, so the engine's every_call route
  ////  after the lambda is reached first)
  auto nico_body_of_the_call = [&]() -> stan::math::var {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_determinant_spd", static_cast<long>(M.size()));
#endif

  if (M.size() == 0) {
    return var(0.0);
  }
  check_symmetric("log_determinant", "M", M);

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut LD1: the small route below is a hand Cholesky, not Stan's ldlt; kept, never built)
#if 0
  if (::nico::auto_chunking::more_than_one_chunk() && M.rows() <= 6)
  if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(36L)) {
    std::array<double, 36> L_buf;
    const Eigen::Index K = M.rows();
    std::array<double, 7> inv_diag;
    bool spd_ok = true;
    double log_det_val = 0.0;
    for (Eigen::Index i = 0; i < K && spd_ok; i++) {
      for (Eigen::Index j = 0; j <= i; j++) {
        double s = value_of(M).coeff(i, j);
        for (Eigen::Index k = 0; k < j; k++) {
          s -= L_buf[i + k * K] * L_buf[j + k * K];
        }
        if (i == j) {
          if (!(s > 1e-16)) {
            spd_ok = false;
            break;
          }
          const double diag = std::sqrt(s);
          L_buf[i + i * K] = diag;
          inv_diag[i] = 1.0 / diag;
          log_det_val += 2.0 * std::log(diag);
        } else {
          L_buf[i + j * K] = s * inv_diag[j];
        }
      }
    }
    if (spd_ok) {
      arena_t<T> arena_M = M;
      stan::math::var log_det = log_det_val;
      reverse_pass_callback([arena_M, log_det, K, L_buf, inv_diag]() mutable {
        const double scale = log_det.adj();
        double y[7];
        for (Eigen::Index r = 0; r < K; r++) {
          for (Eigen::Index i = 0; i < r; i++) {
            y[i] = 0.0;
          }
          y[r] = inv_diag[r];
          for (Eigen::Index i = r + 1; i < K; i++) {
            double s = 0.0;
            for (Eigen::Index k = r; k < i; k++) {
              s -= L_buf[i + k * K] * y[k];
            }
            y[i] = s * inv_diag[i];
          }
          for (Eigen::Index i = K - 1; i >= 0; --i) {
            double s = y[i];
            for (Eigen::Index k = i + 1; k < K; k++) {
              s -= L_buf[k + i * K] * y[k];
            }
            y[i] = s * inv_diag[i];
          }
          for (Eigen::Index c = 0; c < K; c++) {
            arena_M.adj().coeffRef(r, c) += scale * y[c];
          }
        }
      });
      return log_det;
    }
  }
#endif
  //// (a matrix of min(49, chunk_size) elements or more: its LDLT and its whole inverse are K x K stores made in the call; no
  ////  route runs them chunk by chunk yet, so it stops naming the call, never Stan's whole-size body during sampling,
  ////  rules B03 / G04; the old fixed 32-element block with its whole arena inverse is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(M.size()))) {
    throw std::domain_error(
        "auto-chunking: log_determinant_spd of a matrix of min(49, chunk_size) elements or more cannot run by chunks yet");
  }
#endif
  arena_t<T> arena_M = M;
  matrix_d M_d = arena_M.val();
  auto M_ldlt = M_d.ldlt();
  if (M_ldlt.info() != Eigen::Success) {
    constexpr double y = 0;
    throw_domain_error("log_determinant_spd", "matrix argument", y,
                       "failed LDLT factorization");
  }
  // compute the inverse of A (needed for the derivative)
  M_d.setIdentity(M.rows(), M.cols());
  M_ldlt.solveInPlace(M_d);
  auto arena_M_inv_transpose = to_arena(M_d.transpose());

  if (M_ldlt.isNegative() || (M_ldlt.vectorD().array() <= 1e-16).any()) {
    constexpr double y = 0;
    throw_domain_error("log_determinant_spd", "matrix argument", y,
                       "matrix is negative definite");
  }

  var log_det = sum(log(M_ldlt.vectorD()));

  reverse_pass_callback([arena_M, log_det, arena_M_inv_transpose]() mutable {
    arena_M.adj() += log_det.adj() * arena_M_inv_transpose;
  });
  return log_det;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(M)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant_spd>(M)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log_determinant_spd, false>(
          [](const auto&... nico_a) { return log_determinant_spd(nico_a...); }, M);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(M)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log_determinant_spd(nico_a...); }(M));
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
