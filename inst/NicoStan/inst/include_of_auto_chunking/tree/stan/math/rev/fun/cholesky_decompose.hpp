#ifndef STAN_MATH_REV_MAT_FUN_CHOLESKY_DECOMPOSE_HPP
#define STAN_MATH_REV_MAT_FUN_CHOLESKY_DECOMPOSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_decompose_by_columns_declared.hpp>
#include <array>
#include <cmath>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/cholesky_decompose.hpp>
#include <stan/math/prim/err/check_pos_definite.hpp>
#include <stan/math/prim/err/check_square.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <algorithm>
#include <vector>

namespace stan {
namespace math {

namespace internal {
template <typename LMat, typename LAMat>
inline void initialize_return(LMat& L, const LAMat& L_A, vari*& dummy) {
  for (Eigen::Index j = 0; j < L_A.rows(); ++j) {
    for (Eigen::Index i = 0; i < L_A.rows(); ++i) {
      if (j > i) {
        L.coeffRef(i, j) = dummy;
      } else {
        L.coeffRef(i, j) = new vari(L_A.coeffRef(i, j), false);
      }
    }
  }
}

/**
 * Reverse mode differentiation algorithm reference:
 *
 * Mike Giles. An extended collection of matrix derivative results for
 * forward and reverse mode AD.  Jan. 2008.
 *
 * Note algorithm  as laid out in Giles is row-major, so Eigen::Matrices
 * are explicitly storage order RowMajor, whereas Eigen defaults to
 * ColumnMajor. Also note algorithm starts by calculating the adjoint for
 * A(M_ - 1, M_ - 1), hence pos on line 94 is decremented to start at pos
 * = M_ * (M_ + 1) / 2.
 */
#ifdef NICOSTAN_AUTO_CHUNKING
//// (the buffer of adjL of a chain: numbers taken from the one workspace of the chain, made once before sampling, at
////  the largest N of the sizing evaluations)
struct buffer_of_adjL_of_the_chain {
  double* numbers = nullptr;
  std::size_t size = 0;
  ~buffer_of_adjL_of_the_chain() {
    ::nico::made_once_per_chain::release(numbers);
  }
};
struct the_buffer_of_adjL_of_the_chain {};
#endif
template <typename T1, typename T2, typename T3>
inline auto unblocked_cholesky_lambda(T1& L_A, T2& L, T3& A) {
  return [L_A, L, A]() mutable {
    const size_t N = A.rows();
    // Algorithm is in rowmajor so we make the adjoint copy rowmajor
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::auto_chunking::more_than_one_chunk()) {
      if (N <= 6) {
        //// (the two N x N buffers of at most 48 numbers only when 48 is under the chunk size; else the route below)
        if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
        double adjL_buf[48];  //// (adjL of the unblocked reverse)
        if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
        double L_buf[48];  //// (L of the unblocked reverse)
        double inv_diag[7];
        bool any_nz = false;
        for (size_t i = 0; i < N; i++) {
          for (size_t j = 0; j <= i; j++) {
            const double gij = L.adj().coeff(static_cast<Eigen::Index>(i),
                                             static_cast<Eigen::Index>(j));
            if (gij != 0.0) {
              any_nz = true;
            }
            adjL_buf[i * N + j] = gij;
          }
        }
        (void)any_nz;  //// (cut ZL4: no zero-adjoint return, the reverse runs at an all-zero adjL as stock's)
        for (size_t i = 0; i < N; i++) {
          inv_diag[i] = 1.0 / L_A.coeff(static_cast<Eigen::Index>(i),
                                        static_cast<Eigen::Index>(i));
          for (size_t j = 0; j <= i; j++) {
            L_buf[i * N + j] = L_A.coeff(static_cast<Eigen::Index>(i),
                                         static_cast<Eigen::Index>(j));
          }
        }
        for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
          for (int j = i; j >= 0; --j) {
            double a_ij = 0.0;
            if (i == j) {
              a_ij = 0.5 * adjL_buf[i * N + j] * inv_diag[j];
            } else {
              a_ij = adjL_buf[i * N + j] * inv_diag[j];
              adjL_buf[j * N + j] -= a_ij * L_buf[i * N + j];
            }
            A.adj().coeffRef(i, j) += a_ij;
            for (int k = j - 1; k >= 0; --k) {
              adjL_buf[i * N + k] -= a_ij * L_buf[j * N + k];
              adjL_buf[j * N + k] -= a_ij * L_buf[i * N + k];
            }
          }
        }
        return;
        }
        }
      }
      double inv_diag_s[36];
      const bool use_inv = (N <= 36);
      if (use_inv) {
        for (size_t d = 0; d < N; d++) {
          inv_diag_s[d] = 1.0 / L_A.coeff(static_cast<Eigen::Index>(d),
                                          static_cast<Eigen::Index>(d));
        }
      }
      //// (adjL, N x N: one buffer of the chain, made once and grown only the first time a larger N is met, not a
      ////  new matrix, and the same buffer in a nested gradient; the loop below reads and writes its lower triangle
      ////  only, filled from L.adj() first)
      buffer_of_adjL_of_the_chain& buffer_of_adjL = ::nico::made_once_per_chain::object_made_once<
          buffer_of_adjL_of_the_chain, the_buffer_of_adjL_of_the_chain>();
      if (buffer_of_adjL.size < N * N) {
        //// (the new numbers taken first, so a refused take leaves the old ones in place)
        double* const numbers = static_cast<double*>(::nico::made_once_per_chain::take(64,
                                                                                         N * N * sizeof(double),
                                                                                         "the buffer of adjL of cholesky_decompose"));
        ::nico::made_once_per_chain::release(buffer_of_adjL.numbers);
        buffer_of_adjL.numbers = numbers;
        buffer_of_adjL.size = N * N;
      }
      Eigen::Map<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> adjL(buffer_of_adjL.numbers, L.rows(), L.cols());
      adjL.template triangularView<Eigen::Lower>() = L.adj();
      for (int i = static_cast<int>(N) - 1; i >= 0; --i) {
        for (int j = i; j >= 0; --j) {
          double a_ij = 0.0;
          if (i == j) {
            a_ij = use_inv ? (0.5 * adjL.coeff(i, j) * inv_diag_s[j])
                           : (0.5 * adjL.coeff(i, j) / L_A.coeff(i, j));
          } else {
            a_ij = use_inv ? (adjL.coeff(i, j) * inv_diag_s[j])
                           : (adjL.coeff(i, j) / L_A.coeff(j, j));
            adjL.coeffRef(j, j) -= a_ij * L_A.coeff(i, j);
          }
          A.adj().coeffRef(i, j) += a_ij;
          for (int k = j - 1; k >= 0; --k) {
            adjL.coeffRef(i, k) -= a_ij * L_A.coeff(j, k);
            adjL.coeffRef(j, k) -= a_ij * L_A.coeff(i, k);
          }
        }
      }
      return;
    }
#endif
    Eigen::Matrix<double, -1, -1, Eigen::RowMajor> adjL(L.rows(), L.cols());
    Eigen::Matrix<double, -1, -1> adjA = Eigen::Matrix<double, -1, -1>::Zero(L.rows(), L.cols());
    adjL.template triangularView<Eigen::Lower>() = L.adj();
    for (int i = N - 1; i >= 0; --i) {
      for (int j = i; j >= 0; --j) {
        if (i == j) {
          adjA.coeffRef(i, j) = 0.5 * adjL.coeff(i, j) / L_A.coeff(i, j);
        } else {
          adjA.coeffRef(i, j) = adjL.coeff(i, j) / L_A.coeff(j, j);
          adjL.coeffRef(j, j)
              -= adjL.coeff(i, j) * L_A.coeff(i, j) / L_A.coeff(j, j);
        }
        for (int k = j - 1; k >= 0; --k) {
          adjL.coeffRef(i, k) -= adjA.coeff(i, j) * L_A.coeff(j, k);
          adjL.coeffRef(j, k) -= adjA.coeff(i, j) * L_A.coeff(i, k);
        }
      }
    }
    A.adj() += adjA;
  };
}

/**
 * Reverse mode differentiation algorithm reference:
 *
 * Iain Murray: Differentiation of the Cholesky decomposition, 2016.
 *
 */
template <typename T1, typename T2, typename T3>
inline auto cholesky_lambda(T1& L_A, T2& L, T3& A) {
  return [L_A, L, A]() mutable {
    using Eigen::Lower;
    using Eigen::StrictlyUpper;
    using Eigen::Upper;
    Eigen::Matrix<double, -1, -1> L_adj = Eigen::Matrix<double, -1, -1>::Zero(L.rows(), L.cols());
    L_adj.template triangularView<Eigen::Lower>() = L.adj();
    const int M_ = L_A.rows();
    int block_size_ = std::max(M_ / 8, 8);
#ifdef NICOSTAN_AUTO_CHUNKING
    block_size_ = std::min(block_size_,
                           ::nico::auto_chunking::more_than_one_chunk() ? 32 : 128);
#else
    block_size_ = std::min(block_size_, 128);
#endif
    for (int k = M_; k > 0; k -= block_size_) {
      int j = std::max(0, k - block_size_);
      auto R = L_A.block(j, 0, k - j, j);
      auto D = L_A.block(j, j, k - j, k - j).eval();
      auto B = L_A.block(k, 0, M_ - k, j);
      auto C = L_A.block(k, j, M_ - k, k - j);
      auto R_adj = L_adj.block(j, 0, k - j, j);
      auto D_adj = L_adj.block(j, j, k - j, k - j);
      auto B_adj = L_adj.block(k, 0, M_ - k, j);
      auto C_adj = L_adj.block(k, j, M_ - k, k - j);
      D.transposeInPlace();
      if (C_adj.size() > 0) {
        C_adj = D.template triangularView<Upper>()
                    .solve(C_adj.transpose())
                    .transpose();
        B_adj.noalias() -= C_adj * R;
        D_adj.noalias() -= C_adj.transpose() * C;
      }
      D_adj = (D * D_adj.template triangularView<Lower>()).eval();
      D_adj.template triangularView<StrictlyUpper>()
          = D_adj.adjoint().template triangularView<StrictlyUpper>();
      D.template triangularView<Upper>().solveInPlace(D_adj);
      D.template triangularView<Upper>().solveInPlace(D_adj.transpose());
      R_adj.noalias() -= C_adj.transpose() * B;
      R_adj.noalias() -= D_adj.template selfadjointView<Lower>() * R;
      D_adj.diagonal() *= 0.5;
    }
    A.adj().template triangularView<Eigen::Lower>() += L_adj;
  };
}
}  // namespace internal

/**
 * Reverse mode specialization of cholesky decomposition
 *
 * Internally calls Eigen::LLT rather than using
 * stan::math::cholesky_decompose in order to use an inplace decomposition.
 *
 * Note chainable stack varis are created below in Matrix<var, -1, -1>
 *
 * @param A Matrix
 * @return L cholesky factor of A
 */
template <typename EigMat, require_eigen_vt<is_var, EigMat>* = nullptr>
inline auto cholesky_decompose(const EigMat& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (W-ROUTES 26 Nov: a square matrix of vars of min(49, chunk_size) elements or more, read by chunks: Stan's own
  ////  cholesky_decompose by chunks of columns, NicoStan/auto_chunking_in_var/functions/cholesky_decompose_by_columns.hpp)
  if constexpr (std::is_same<std::decay_t<EigMat>, Eigen::Matrix<var, -1, -1>>::value) {
    if (::nico::chunked_functions::square_matrix_runs_by_chunks(A)) {
      return plain_type_t<EigMat>(::nico::chunked_functions::cholesky_decompose_by_chunks(A));
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cholesky_decompose", ::nico::chunked_functions::elements_of_an_operand(A));
#endif

  check_square("cholesky_decompose", "A", A);
  arena_t<EigMat> arena_A = A;
#ifdef NICOSTAN_AUTO_CHUNKING
  check_symmetric("cholesky_decompose", "A", A);
  if (::nico::auto_chunking::more_than_one_chunk() && arena_A.rows() <= 6) {
    const Eigen::Index N = arena_A.rows();
    if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
    std::array<double, 48> L_buf{};  //// (L of a matrix of vars)
    std::array<double, 7> inv_diag{};
    bool spd_ok = true;
    for (Eigen::Index i = 0; i < N && spd_ok; i++) {
      for (Eigen::Index j = 0; j <= i; j++) {
        double s = arena_A.val().coeff(i, j);
        for (Eigen::Index k = 0; k < j; k++) {
          s -= L_buf[i * N + k] * L_buf[j * N + k];
        }
        if (i == j) {
          if (!(s > 0.0)) {
            spd_ok = false;
            break;
          }
          const double d_ii = std::sqrt(s);
          L_buf[i * N + i] = d_ii;
          inv_diag[static_cast<std::size_t>(i)] = 1.0 / d_ii;
        } else {
          L_buf[i * N + j] = s * inv_diag[static_cast<std::size_t>(j)];
        }
      }
    }
    if (spd_ok) {
      vari* dummy = new vari(0.0, false);
      arena_t<EigMat> L(N, N);
      for (Eigen::Index j = 0; j < N; j++) {
        for (Eigen::Index i = 0; i < N; i++) {
          if (j > i) {
            L.coeffRef(i, j) = dummy;
          } else {
            L.coeffRef(i, j) = new vari(L_buf[i * N + j], false);
          }
        }
      }
      //// (cut CD1, #3's design from 3010afb6's read: L and 1 / diag kept on Stan's arena at the matrix's own sizes,
      ////  N * N <= 36 and N <= 6 numbers, so the callback holds two pointers, not 55 numbers in one arena object of
      ////  about 65 units a call; the reverse reads the same numbers in the same order)
      double* const L_place = ChainableStack::instance_->memalloc_.alloc_array<double>(static_cast<std::size_t>(N * N));
      double* const inv_place = ChainableStack::instance_->memalloc_.alloc_array<double>(static_cast<std::size_t>(N));
      for (Eigen::Index k = 0; k < N * N; k++) {
        L_place[k] = L_buf[static_cast<std::size_t>(k)];
      }
      for (Eigen::Index k = 0; k < N; k++) {
        inv_place[k] = inv_diag[static_cast<std::size_t>(k)];
      }
      // reverse_pass_callback([L_buf, inv_diag, L, arena_A, N]() mutable {
      reverse_pass_callback([L_place, inv_place, L, arena_A, N]() mutable {
        //// (the same test as the forward above, which held: the chunk size is fixed for the gradient)
        if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
        double adjL_buf[48];  //// (adjL of the reverse of a matrix of vars)
        bool any_nz = false;
        for (Eigen::Index i = 0; i < N; i++) {
          for (Eigen::Index j = 0; j <= i; j++) {
            const double gij = L.adj().coeff(i, j);
            if (gij != 0.0) {
              any_nz = true;
            }
            adjL_buf[i * N + j] = gij;
          }
        }
        (void)any_nz;  //// (cut ZL4: no zero-adjoint return, the reverse runs at an all-zero adjL as stock's)
        for (Eigen::Index i = N - 1; i >= 0; --i) {
          for (Eigen::Index j = i; j >= 0; --j) {
            // const double inv_j = inv_diag[static_cast<std::size_t>(j)];
            const double inv_j = inv_place[j];
            double a_ij = 0.0;
            if (i == j) {
              a_ij = 0.5 * adjL_buf[i * N + j] * inv_j;
            } else {
              a_ij = adjL_buf[i * N + j] * inv_j;
              // adjL_buf[j * N + j] -= a_ij * L_buf[i * N + j];
              adjL_buf[j * N + j] -= a_ij * L_place[i * N + j];
            }
            arena_A.adj().coeffRef(i, j) += a_ij;
            for (Eigen::Index k = j - 1; k >= 0; --k) {
              // adjL_buf[i * N + k] -= a_ij * L_buf[j * N + k];
              // adjL_buf[j * N + k] -= a_ij * L_buf[i * N + k];
              adjL_buf[i * N + k] -= a_ij * L_place[j * N + k];
              adjL_buf[j * N + k] -= a_ij * L_place[i * N + k];
            }
          }
        }
        }
      });
      return plain_type_t<EigMat>(L);
    }
    }
  }
#endif
  arena_t<Eigen::Matrix<double, -1, -1>> L_A(arena_A.val());

  check_symmetric("cholesky_decompose", "A", A);
  Eigen::LLT<Eigen::Ref<Eigen::Matrix<double, -1, -1>>, Eigen::Lower> L_factor(L_A);
  check_pos_definite("cholesky_decompose", "m", L_factor);

  L_A.template triangularView<Eigen::StrictlyUpper>().setZero();
  // looping gradient calcs faster for small matrices compared to
  // cholesky_block
  vari* dummy = new vari(0.0, false);
  arena_t<EigMat> L(L_A.rows(), L_A.cols());
  if (L_A.rows() <= 35) {
    internal::initialize_return(L, L_A, dummy);
    reverse_pass_callback(internal::unblocked_cholesky_lambda(L_A, L, arena_A));
  } else {
    internal::initialize_return(L, L_A, dummy);
    reverse_pass_callback(internal::cholesky_lambda(L_A, L, arena_A));
  }
  return plain_type_t<EigMat>(L);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cholesky_decompose>(A)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cholesky_decompose, false>(
          [](const auto&... nico_a) { return cholesky_decompose(nico_a...); }, A);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cholesky_decompose(nico_a...); }(A));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Reverse mode specialization of Cholesky decomposition
 *
 * Internally calls Eigen::LLT rather than using
 * stan::math::cholesky_decompose in order to use an inplace decomposition.
 *
 * Note chainable stack varis are created below in Matrix<var, -1, -1>
 * @tparam T A `var_value` holding an inner eigen type.
 * @param A A square positive definite matrix with no nan values.
 * @return L Cholesky factor of A
 */
template <typename T, require_var_matrix_t<T>* = nullptr>
inline auto cholesky_decompose(const T& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (W-ROUTES 26 Nov: a square var_value matrix of min(49, chunk_size) elements or more: Stan's own
  ////  cholesky_decompose by chunks of columns, NicoStan/auto_chunking_in_var/functions/cholesky_decompose_by_columns.hpp)
  if (::nico::chunked_functions::square_matrix_runs_by_chunks(A)) {
    return plain_type_t<T>(::nico::chunked_functions::cholesky_decompose_by_chunks(A));
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cholesky_decompose", ::nico::chunked_functions::elements_of_an_operand(A));
#endif

  check_symmetric("cholesky_decompose", "A", A.val());
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut CD2: the total elements, and :274's guard on its two fixed arrays, as the matrix-of-vars route)
  if (::nico::auto_chunking::more_than_one_chunk() && A.rows() <= 6
      && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.rows() * A.rows()))) {
    const Eigen::Index N = A.rows();
    if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
    std::array<double, 48> L_buf{};  //// (L of a var_value matrix)
    std::array<double, 7> inv_diag{};
    bool spd_ok = true;
    for (Eigen::Index i = 0; i < N && spd_ok; i++) {
      for (Eigen::Index j = 0; j <= i; j++) {
        double s = A.val().coeff(i, j);
        for (Eigen::Index k = 0; k < j; k++) {
          s -= L_buf[i * N + k] * L_buf[j * N + k];
        }
        if (i == j) {
          if (!(s > 0.0)) {
            spd_ok = false;
            break;
          }
          const double d_ii = std::sqrt(s);
          L_buf[i * N + i] = d_ii;
          inv_diag[static_cast<std::size_t>(i)] = 1.0 / d_ii;
        } else {
          L_buf[i * N + j] = s * inv_diag[static_cast<std::size_t>(j)];
        }
      }
    }
    if (spd_ok) {
      using val_mat_t = plain_type_t<decltype(A.val())>;
      arena_t<val_mat_t> L_val(N, N);
      arena_t<val_mat_t> L_adj(N, N);
      for (Eigen::Index j = 0; j < N; j++) {
        for (Eigen::Index i = 0; i < N; i++) {
          L_val.coeffRef(i, j) = (j > i) ? 0.0 : L_buf[i * N + j];
          L_adj.coeffRef(i, j) = 0.0;
        }
      }
      plain_type_t<T> L(L_val, L_adj);
      reverse_pass_callback([L_buf, inv_diag, L, A, N]() mutable {
        //// (the same test as the forward above, which held: the chunk size is fixed for the gradient)
        double adjL_buf[48];  //// (adjL of the reverse of a var_value matrix)
        bool any_nz = false;
        for (Eigen::Index i = 0; i < N; i++) {
          for (Eigen::Index j = 0; j <= i; j++) {
            const double gij = L.adj().coeff(i, j);
            if (gij != 0.0) {
              any_nz = true;
            }
            adjL_buf[i * N + j] = gij;
          }
        }
        (void)any_nz;  //// (cut ZL4: no zero-adjoint return, the reverse runs at an all-zero adjL as stock's)
        for (Eigen::Index i = N - 1; i >= 0; --i) {
          for (Eigen::Index j = i; j >= 0; --j) {
            const double inv_j = inv_diag[static_cast<std::size_t>(j)];
            double a_ij = 0.0;
            if (i == j) {
              a_ij = 0.5 * adjL_buf[i * N + j] * inv_j;
            } else {
              a_ij = adjL_buf[i * N + j] * inv_j;
              adjL_buf[j * N + j] -= a_ij * L_buf[i * N + j];
            }
            A.adj().coeffRef(i, j) += a_ij;
            for (Eigen::Index k = j - 1; k >= 0; --k) {
              adjL_buf[i * N + k] -= a_ij * L_buf[j * N + k];
              adjL_buf[j * N + k] -= a_ij * L_buf[i * N + k];
            }
          }
        }
      });
      return L;
    }
    }
  }
#endif
  plain_type_t<T> L = cholesky_decompose(A.val());
  if (A.rows() <= 35) {
    reverse_pass_callback(internal::unblocked_cholesky_lambda(L.val(), L, A));
  } else {
    reverse_pass_callback(internal::cholesky_lambda(L.val(), L, A));
  }
  return L;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cholesky_decompose>(A)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cholesky_decompose, false>(
          [](const auto&... nico_a) { return cholesky_decompose(nico_a...); }, A);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cholesky_decompose(nico_a...); }(A));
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
