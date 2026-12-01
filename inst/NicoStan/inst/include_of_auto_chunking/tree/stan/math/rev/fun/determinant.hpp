#ifndef STAN_MATH_REV_FUN_DETERMINANT_HPP
#define STAN_MATH_REV_FUN_DETERMINANT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/determinant_declared.hpp>
#include <type_traits>
#include <array>
#include <cmath>
#include <stdexcept>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/determinant.hpp>

namespace stan {
namespace math {

template <typename T, require_rev_matrix_t<T>* = nullptr>
inline var determinant(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/determinant.hpp (agent 031, 25 Nov): a square matrix of vars of more
  ////  than min(48, chunk_size - 1) elements during an evaluation; its values, Eigen's own in-place LU, its pivots and the
  ////  inverse transpose in the store of the evaluation made once)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    if (m.size() > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::determinant_by_chunks(m);
    }
  } else if constexpr (is_var_matrix<T>::value) {
    if (m.size() > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
      return ::nico::chunked_functions::determinant_by_chunks(m);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(48, chunk_size - 1) elements)
  auto nico_body_of_the_call = [&]() -> stan::math::var {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("determinant", static_cast<long>(m.size()));
#endif

  check_square("determinant", "m", m);

  if (m.size() == 0) {
    return var(1.0);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  if (::nico::auto_chunking::more_than_one_chunk() && m.rows() <= 6) {
    const Eigen::Index K = m.rows();
    //// (the small stores of at most 48 numbers, made only when chunk_size is above 48; else Stan's own path below)
    if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
    std::array<double, 48> lu;
    std::array<int, 7> piv;
    std::array<double, 7> inv_diag;
    for (Eigen::Index c = 0; c < K; c++) {
      piv[c] = static_cast<int>(c);
      for (Eigen::Index r = 0; r < K; r++) {
        lu[r + c * K] = value_of(m).coeff(r, c);
      }
    }
    bool lu_ok = true;
    double det_val = 1.0;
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
        det_val = -det_val;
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
      det_val *= diag;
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
      stan::math::var det = det_val;
      reverse_pass_callback([arena_m, det, K, lu, piv, inv_diag]() mutable {
        if (det.adj() == 0.0) {
          return;
        }
        const double scale = det.adj() * det.val();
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
      return det;
    }
    }
  }
  //// (NicoStan, 25 Nov: the old fixed 32-wide reverse block is removed. Stan's own body below makes the inverse of m,
  ////  a whole container of m's size, during the call; so a matrix of more than min(48, chunk_size - 1) elements is a named
  ////  error during an evaluation, never a whole-size store during sampling, his rules B03 / G04 (the small-matrix path
  ////  above, at most 6 x 6 in fixed small stores, stays). The copy of this file before the edit is in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
    throw std::domain_error(
        "auto-chunking: determinant of a matrix of more than min(48, chunk_size - 1) elements cannot run by chunks yet");
  }
#endif
  arena_t<T> arena_m = m;
  auto m_lu = arena_m.val().partialPivLu();
  auto arena_m_inv_transpose = to_arena(m_lu.inverse().transpose());
  var det = m_lu.determinant();

  reverse_pass_callback([arena_m, det, arena_m_inv_transpose]() mutable {
    arena_m.adj() += (det.adj() * det.val()) * arena_m_inv_transpose;
  });

  return det;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_determinant>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_determinant, false>(
          [](const auto&... nico_a) { return determinant(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return determinant(nico_a...); }(m));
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
