#ifndef STAN_MATH_REV_FUN_LOG_DETERMINANT_HPP
#define STAN_MATH_REV_FUN_LOG_DETERMINANT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/log_determinant_declared.hpp>
#include <type_traits>
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>  //// (withdrawn 25 Nov)
#include <array>
#include <cmath>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/log_determinant.hpp>

namespace stan {
namespace math {

template <typename T, require_rev_matrix_t<T>* = nullptr>
inline var log_determinant(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/log_determinant.hpp (agent 047, 25 Nov): a square matrix of vars of more
  ////  than min(50, chunk_size) elements during an evaluation; its values, Eigen's own in-place column-pivoting
  ////  Householder QR (Stan's colPivHouseholderQr), its pieces and the inverse transpose in the store of the
  ////  evaluation made once)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (m.size() > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::log_determinant_by_chunks(m);
    }
  } else if constexpr (is_var_matrix<T>::value) {
    if (m.size() > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
      return ::nico::chunked_functions::log_determinant_by_chunks(m);
    }
  }
  //// (WITHDRAWN 25 Nov, commented out: the Codex oversight chat failed this design (a whole factorisation in one
  ////  workspace block is still unchunked maths); the named error below runs until a design trace passes review,
  ////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
  //// (a var_value matrix bigger than min(50, chunk_size): its log determinant and A^{-T} chunk by chunk by blocks of
  ////  columns, the LU and the inverse in the store of the evaluation,
  ////  functions/matrix_functions_run_by_chunks.hpp)
  if constexpr (is_var_matrix<T>::value && ::nico::chunked_functions::is_an_operand_of_a_product<T>()) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
      check_square("log_determinant", "m", m);
      return ::nico::chunked_functions::log_determinant_by_chunks(
          m, ::nico::chunked_functions::general_square_matrix);
    }
  }
#endif
  auto nico_body_of_the_call = [&]() -> stan::math::var {
    //// (cut SB6 (4), the named stop as the lambda's first statement, moved in from in front of the lambda; no chunked
    ////  route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log_determinant", static_cast<long>(m.size()));
#endif

  check_square("log_determinant", "m", m);

  if (m.size() == 0) {
    return var(0.0);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut LD1: the small route below is a hand LU, not Stan's colPivHouseholderQr; kept, never built)
#if 0
  if (::nico::auto_chunking::more_than_one_chunk() && m.rows() <= 6)
  if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
    std::array<double, 48> lu;
    const Eigen::Index K = m.rows();
    std::array<int, 7> piv;
    std::array<double, 7> inv_diag;
    for (Eigen::Index c = 0; c < K; c++) {
      piv[c] = static_cast<int>(c);
      for (Eigen::Index r = 0; r < K; r++) {
        lu[r + c * K] = value_of(m).coeff(r, c);
      }
    }
    bool lu_ok = true;
    double log_abs_det = 0.0;
    for (Eigen::Index k = 0; k < K; k++) {
      Eigen::Index max_r = k;
      double max_v = std::fabs(lu[k + k * K]);
      for (Eigen::Index r = k + 1; r < K; r++) {
        const double v = std::fabs(lu[r + k * K]);
        if (v > max_v) {
          max_v = v;
          max_r = r;
        }
      }
      if (!(max_v > 1e-15)) {
        lu_ok = false;
        break;
      }
      if (max_r != k) {
        const int tp = piv[k];
        piv[k] = piv[max_r];
        piv[max_r] = tp;
        for (Eigen::Index c = 0; c < K; c++) {
          const double tv = lu[k + c * K];
          lu[k + c * K] = lu[max_r + c * K];
          lu[max_r + c * K] = tv;
        }
      }
      const double diag = lu[k + k * K];
      const double inv_d = 1.0 / diag;
      inv_diag[k] = inv_d;
      log_abs_det += std::log(std::fabs(diag));
      for (Eigen::Index r = k + 1; r < K; r++) {
        const double mult = lu[r + k * K] * inv_d;
        lu[r + k * K] = mult;
        for (Eigen::Index c = k + 1; c < K; c++) {
          lu[r + c * K] -= mult * lu[k + c * K];
        }
      }
    }
    if (lu_ok) {
      arena_t<T> arena_m = m;
      stan::math::var log_det = log_abs_det;
      reverse_pass_callback([arena_m, log_det, K, lu, piv, inv_diag]() mutable {
        const double scale = log_det.adj();
        double x[7];
        for (Eigen::Index pos = 0; pos < K; pos++) {
          const Eigen::Index r = static_cast<Eigen::Index>(piv[pos]);
          for (Eigen::Index i = 0; i < pos; i++) {
            x[i] = 0.0;
          }
          x[pos] = 1.0;
          for (Eigen::Index i = pos + 1; i < K; i++) {
            double s = 0.0;
            for (Eigen::Index k = pos; k < i; k++) {
              s -= lu[i + k * K] * x[k];
            }
            x[i] = s;
          }
          for (Eigen::Index i = K - 1; i >= 0; --i) {
            double s = x[i];
            for (Eigen::Index k = i + 1; k < K; k++) {
              s -= lu[i + k * K] * x[k];
            }
            x[i] = s * inv_diag[i];
          }
          for (Eigen::Index c = 0; c < K; c++) {
            arena_m.adj().coeffRef(r, c) += scale * x[c];
          }
        }
      });
      return log_det;
    }
  }
#endif
  //// (a matrix bigger than min(50, chunk_size): its QR and its whole inverse are K x K stores made in the call; no route
  ////  runs them chunk by chunk yet, so it stops naming the call, never Stan's whole-size body during sampling, rules
  ////  B03 / G04; the old fixed 32-element reverse block is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
    throw std::domain_error(
        "auto-chunking: log_determinant of a matrix of min(49, chunk_size) elements or more cannot run by chunks yet");
  }
#endif
  arena_t<T> arena_m = m;
  auto m_hh = arena_m.val().colPivHouseholderQr();
  auto arena_m_inv_transpose = to_arena(m_hh.inverse().transpose());
  var log_det = m_hh.logAbsDeterminant();

  reverse_pass_callback([arena_m, log_det, arena_m_inv_transpose]() mutable {
    arena_m.adj() += log_det.adj() * arena_m_inv_transpose;
  });
  return log_det;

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
