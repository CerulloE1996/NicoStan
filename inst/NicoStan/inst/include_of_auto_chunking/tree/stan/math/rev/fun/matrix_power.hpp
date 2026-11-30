#ifndef STAN_MATH_REV_FUN_MATRIX_POWER_HPP
#define STAN_MATH_REV_FUN_MATRIX_POWER_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>  //// (withdrawn 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/matrix_power_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/matrix_power.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Returns the nth power of the specific matrix. M^n = M * M * ... * M.
 *
 * @tparam R number of rows, can be -1
 * @tparam C number of columns, can be -1
 * @param[in] M a square matrix
 * @param[in] n exponent
 * @return nth power of M
 * @throw std::domain_error if the matrix contains NaNs or infinities.
 * @throw std::invalid_argument if the exponent is negative or the matrix is not
 * square.
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline plain_type_t<T> matrix_power(const T& M, const int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (WITHDRAWN 25 Nov, commented out: the Codex oversight chat failed the shared design of the dense functions; the
  ////  named error below runs until a design trace passes review,
  ////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
  //// (a var_value matrix bigger than min(48, chunk_size - 1), n >= 2: Stan's own powers and reverse chunk by chunk by
  ////  blocks of columns, every power in the store of the evaluation, functions/matrix_functions_run_by_chunks.hpp;
  ////  Stan's own checks first)
  if constexpr (is_var_matrix<T>::value && ::nico::chunked_functions::is_an_operand_of_a_product<T>()) {
    if (n >= 2 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(M.size()))) {
      check_square("matrix_power", "M", M);
      check_nonnegative("matrix_power", "n", n);
      check_finite("matrix_power", "M", M);
      return ::nico::chunked_functions::matrix_power_by_chunks(M, n);
    }
  }
#endif
  //// (agent 090, 25 Nov: a square matrix of vars of more than min(48, chunk_size - 1) elements, read by chunks: Stan's own
  ////  powers and reverse a chunk of columns at a time, every power in the store, functions/matrix_power.hpp)
  if (::nico::chunked_functions::square_matrix_runs_by_chunks(M)) {
    return ::nico::chunked_functions::matrix_power_by_chunks(M, n);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(48, chunk_size - 1) elements)
  auto nico_body_of_the_call = [&]() -> plain_type_t<T> {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("matrix_power", static_cast<long>(M.size()));
#endif

  check_square("matrix_power", "M", M);
  check_nonnegative("matrix_power", "n", n);

  if (M.size() == 0)
    return M;

  const auto& M_ref = to_ref(M);
  check_finite("matrix_power", "M", M_ref);

  size_t N = M.rows();

  if (n == 0)
    return Eigen::Matrix<double, -1, -1>::Identity(N, N);

  if (n == 1)
    return M_ref;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a matrix bigger than min(48, chunk_size - 1): its powers are whole K x K stores made in the call; no route runs them
  ////  chunk by chunk yet, so it stops naming the call, never Stan's whole-size body during sampling, rules B03 / G04;
  ////  the old fixed 32-element block for n = 2 with its whole arena result is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov; at most 6 x 6,
  ////  36 elements, below min(49, chunk_size), runs with its small buffers below)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(M_ref.size()))) {
    throw std::domain_error(
        "auto-chunking: matrix_power of a matrix bigger than min(48, chunk_size - 1) cannot run by chunks yet");
  }
  if (::nico::auto_chunking::more_than_one_chunk() && n >= 2 && N <= 6) {
    arena_t<plain_type_t<T>> arena_M = M_ref;
    const Eigen::Index dim = static_cast<Eigen::Index>(N);
    auto mat_mul = [dim](const double* A, const double* B, double* C) {
      for (Eigen::Index j = 0; j < dim; j++) {
        for (Eigen::Index i = 0; i < dim; i++) {
          double s = 0.0;
          for (Eigen::Index k = 0; k < dim; k++) {
            s += A[i + k * dim] * B[k + j * dim];
          }
          C[i + j * dim] = s;
        }
      }
    };
    auto mat_pow = [dim, &mat_mul](const double* M_src, int exp, double* out) {
      double base[49];
      double tmp[49];
      for (Eigen::Index p = 0; p < dim * dim; p++) {
        base[p] = M_src[p];
        out[p] = 0.0;
      }
      for (Eigen::Index i = 0; i < dim; i++) out[i + i * dim] = 1.0;
      int e = exp;
      while (e > 0) {
        if (e & 1) {
          mat_mul(out, base, tmp);
          for (Eigen::Index p = 0; p < dim * dim; p++) out[p] = tmp[p];
        }
        e >>= 1;
        if (e > 0) {
          mat_mul(base, base, tmp);
          for (Eigen::Index p = 0; p < dim * dim; p++) base[p] = tmp[p];
        }
      }
    };
    double m_buf[49];
    double res_buf[49];
    for (Eigen::Index j = 0; j < dim; j++) {
      for (Eigen::Index i = 0; i < dim; i++) {
        m_buf[i + j * dim] = arena_M.val().coeff(i, j);
      }
    }
    mat_pow(m_buf, n, res_buf);
    using ret_type = return_var_matrix_t<T>;
    arena_t<ret_type> res = Eigen::Map<const Eigen::Matrix<double, -1, -1>>(res_buf, dim, dim);
    reverse_pass_callback([arena_M, res, n, dim]() mutable {
      auto mul_nn = [dim](const double* A, const double* B, double* C) {
        for (Eigen::Index j = 0; j < dim; j++) {
          for (Eigen::Index i = 0; i < dim; i++) {
            double s = 0.0;
            for (Eigen::Index k = 0; k < dim; k++) {
              s += A[i + k * dim] * B[k + j * dim];
            }
            C[i + j * dim] = s;
          }
        }
      };
      auto pow_nn = [dim, &mul_nn](const double* M_src, int exp, double* out) {
        double base[49];
        double tmp[49];
        for (Eigen::Index p = 0; p < dim * dim; p++) {
          base[p] = M_src[p];
          out[p] = 0.0;
        }
        for (Eigen::Index i = 0; i < dim; i++) out[i + i * dim] = 1.0;
        int e = exp;
        while (e > 0) {
          if (e & 1) {
            mul_nn(out, base, tmp);
            for (Eigen::Index p = 0; p < dim * dim; p++) out[p] = tmp[p];
          }
          e >>= 1;
          if (e > 0) {
            mul_nn(base, base, tmp);
            for (Eigen::Index p = 0; p < dim * dim; p++) base[p] = tmp[p];
          }
        }
      };
      double mv[49];
      double g[49];
      double dm[49];
      double y[49];
      double g_next[49];
      bool any_nz = false;
      for (Eigen::Index j = 0; j < dim; j++) {
        for (Eigen::Index i = 0; i < dim; i++) {
          const double gij = res.adj().coeff(i, j);
          if (gij != 0.0) {
            any_nz = true;
          }
          mv[i + j * dim] = arena_M.val().coeff(i, j);
          g[i + j * dim] = gij;
          dm[i + j * dim] = 0.0;
        }
      }
      if (!any_nz) {
        return;
      }
      int k = n;
      while (k > 1) {
        if (k & 1) {
          pow_nn(mv, k - 1, y);
          for (Eigen::Index j = 0; j < dim; j++) {
            for (Eigen::Index i = 0; i < dim; i++) {
              double s = 0.0;
              for (Eigen::Index r = 0; r < dim; r++) {
                s += g[i + r * dim] * y[j + r * dim];
              }
              dm[i + j * dim] += s;
            }
          }
          for (Eigen::Index j = 0; j < dim; j++) {
            for (Eigen::Index i = 0; i < dim; i++) {
              double s = 0.0;
              for (Eigen::Index r = 0; r < dim; r++) {
                s += mv[r + i * dim] * g[r + j * dim];
              }
              g_next[i + j * dim] = s;
            }
          }
          for (Eigen::Index p = 0; p < dim * dim; p++) g[p] = g_next[p];
          k -= 1;
        } else {
          const int half = k >> 1;
          pow_nn(mv, half, y);
          for (Eigen::Index j = 0; j < dim; j++) {
            for (Eigen::Index i = 0; i < dim; i++) {
              double s = 0.0;
              for (Eigen::Index r = 0; r < dim; r++) {
                s += g[i + r * dim] * y[j + r * dim]
                     + y[r + i * dim] * g[r + j * dim];
              }
              g_next[i + j * dim] = s;
            }
          }
          for (Eigen::Index p = 0; p < dim * dim; p++) g[p] = g_next[p];
          k = half;
        }
      }
      for (Eigen::Index j = 0; j < dim; j++) {
        for (Eigen::Index i = 0; i < dim; i++) {
          arena_M.adj().coeffRef(i, j) += dm[i + j * dim] + g[i + j * dim];
        }
      }
    });
    return ret_type(res);
  }
#endif

  arena_t<std::vector<Eigen::Matrix<double, -1, -1>>> arena_powers(n + 1);
  arena_t<plain_type_t<T>> arena_M = M_ref;

  arena_powers[0] = Eigen::Matrix<double, -1, -1>::Identity(N, N);
  arena_powers[1] = M_ref.val();
  for (size_t i = 2; i <= n; ++i) {
    arena_powers[i] = arena_powers[1] * arena_powers[i - 1];
  }
  using ret_type = return_var_matrix_t<T>;
  arena_t<ret_type> res = arena_powers[arena_powers.size() - 1];

  reverse_pass_callback([arena_M, n, res, arena_powers]() mutable {
    const auto& M_val = arena_powers[1];
    Eigen::Matrix<double, -1, -1> adj_C = res.adj();
    Eigen::Matrix<double, -1, -1> adj_M = Eigen::Matrix<double, -1, -1>::Zero(M_val.rows(), M_val.cols());
    for (size_t i = n; i > 1; --i) {
      adj_M += adj_C * arena_powers[i - 1].transpose();
      adj_C = M_val.transpose() * adj_C;
    }
    arena_M.adj() += adj_M + adj_C;
  });

  return ret_type(res);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(M), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_power>(M, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_matrix_power, false>(
          [](const auto&... nico_a) { return matrix_power(nico_a...); }, M, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(M), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return matrix_power(nico_a...); }(M, n));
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
