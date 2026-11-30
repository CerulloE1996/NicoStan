#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_TRI_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_LEFT_TRI_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the solution of the system Ax=b when A is triangular.
 *
 * @tparam TriView Specifies whether A is upper (Eigen::Upper)
 * or lower triangular (Eigen::Lower).
 * @tparam T1 type of the triangular matrix
 * @tparam T2 type of the right-hand side matrix or vector
 *
 * @param A Triangular matrix.
 * @param b Right hand side matrix or vector.
 * @return x = A^-1 b, solution of the linear system.
 * @throws std::domain_error if A is not square or the rows of b don't
 * match the size of A.
 */
template <Eigen::UpLoType TriView, typename T1, typename T2,
          require_all_eigen_t<T1, T2> * = nullptr,
          require_all_not_eigen_vt<is_var, T1, T2> * = nullptr>
inline auto mdivide_left_tri(const T1 &A, const T2 &b) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: numbers or fvars, no chunked route: Stan's own whole body never runs at min(49, chunk_size) or more
  ////  elements whilst an evaluation's tape is open outside a chunk)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left_tri", static_cast<long>(A.size() > b.size() ? A.size() : b.size()));
#endif
  using T_return = return_type_t<T1, T2>;
  using ret_type = Eigen::Matrix<T_return, -1, -1>;
  check_square("mdivide_left_tri", "A", A);
  check_multiplicable("mdivide_left_tri", "A", A, "b", b);
  if (A.rows() == 0) {
    return ret_type(0, b.cols());
  }

  return ret_type(A)
      .template triangularView<TriView>()
      .solve(ret_type(b))
      .eval();
}

/**
 * Returns the solution of the system Ax=b when A is triangular and b=I.
 *
 * @tparam T type of the matrix
 *
 * @param A Triangular matrix.
 * @return x = A^-1 .
 * @throws std::domain_error if A is not square
 */
template <Eigen::UpLoType TriView, typename T, require_eigen_t<T> * = nullptr>
inline plain_type_t<T> mdivide_left_tri(const T &A) {
  check_square("mdivide_left_tri", "A", A);
  if (A.rows() == 0) {
    return {};
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  using v_t = value_type_t<T>;
  if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                && std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, -1, -1>>::value
                && (TriView == Eigen::Lower || TriView == Eigen::Upper)) {
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using mat_t = Eigen::Matrix<v_t, -1, -1>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
    const Eigen::Index n = A.rows();
    const auto &a_st = reinterpret_cast<const mat_st_t &>(A);
    const bool a_in_cols = a_st.nico_in_columns();
    const bool a_in_rows = a_st.nico_in_rows();
    if (n > 0 && (a_in_cols || a_in_rows)
        && ::nico::auto_chunking::more_than_one_chunk()
        && ::nico::auto_chunking::buffer_can_wait(n)
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
      if constexpr (TriView == Eigen::Upper) {
        return transpose(mdivide_left_tri<Eigen::Lower>(transpose(A)));
      } else {
        const Eigen::Index S = std::max<Eigen::Index>(65, n);
        vec_t z_full = rep_vector(v_t(0.0), static_cast<int>(S));
        if (reinterpret_cast<const col_st_t &>(z_full).nico_holds_an_operation()) {
          vec_t w_e = append_row(append_row(z_full, v_t(1.0)), z_full);
          if (a_in_cols) {
            mat_t out;
            auto &out_st = reinterpret_cast<mat_st_t &>(out);
            bool out_init = false;
            bool all_held = true;
            for (Eigen::Index j = 0; j < n; j++) {
              vec_t r = segment(w_e, static_cast<int>(S - j + 1), static_cast<int>(n));
              vec_t acc = z_full;
              //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
              for (Eigen::Index k0 = j, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k0 < n; k0 += nico_piece) {
                const Eigen::Index blk = (n - k0 < nico_piece) ? (n - k0) : nico_piece;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  const Eigen::Index k = k0 + q;
                  vec_t col_k = col(A, static_cast<size_t>(k + 1));
                  const v_t r_k = ::nico::auto_chunking::element_of_a_held_vector(r, k);
                  const v_t d_k = ::nico::auto_chunking::element_of_a_held_vector(col_k, k);
                  const v_t x_kj = r_k / d_k;
                  chunk_v.coeffRef(q) = x_kj;
                  if (k + 1 < n) {
                    r = subtract(r, multiply(col_k, x_kj));
                  }
                }
                acc = append_row(acc, chunk_v);
              }
              vec_t x_j = tail(acc, static_cast<int>(n));
              if (!reinterpret_cast<const col_st_t &>(x_j).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (!out_init) {
                out_st.nico_wait(n, n);
                out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t &>(x_j).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held && out_init) {
              return out;
            }
          } else if (a_in_rows) {
            mat_t out;
            auto &out_st = reinterpret_cast<mat_st_t &>(out);
            bool out_init = false;
            bool all_held = true;
            for (Eigen::Index i = 0; i < n; i++) {
              vec_t r = segment(w_e, static_cast<int>(S - i + 1), static_cast<int>(n));
              vec_t acc = z_full;
              //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
              for (Eigen::Index k_hi = i, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k_hi >= 0; k_hi -= nico_piece) {
                const Eigen::Index blk = (k_hi + 1 < nico_piece) ? (k_hi + 1) : nico_piece;
                const Eigen::Index k_lo = k_hi - blk + 1;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index k = k_hi; k >= k_lo; k--) {
                  vec_t row_k = to_vector(row(A, static_cast<size_t>(k + 1)));
                  const v_t r_k = ::nico::auto_chunking::element_of_a_held_vector(r, k);
                  const v_t d_k = ::nico::auto_chunking::element_of_a_held_vector(row_k, k);
                  const v_t x_ik = r_k / d_k;
                  chunk_v.coeffRef(k - k_lo) = x_ik;
                  if (k > 0) {
                    r = subtract(r, multiply(row_k, x_ik));
                  }
                }
                acc = append_row(chunk_v, acc);
              }
              vec_t x_i = head(acc, static_cast<int>(n));
              if (!reinterpret_cast<const col_st_t &>(x_i).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              if (!out_init) {
                out_st.nico_wait_in_rows(n, n);
                out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t &>(x_i).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held && out_init) {
              return out;
            }
          }
        }
      }
    }
    if (!a_in_cols && !a_in_rows && n > 0 && n <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n * n))) {
      std::array<v_t, 7> inv_diag;
      for (Eigen::Index i = 0; i < n; i++) {
        inv_diag[static_cast<std::size_t>(i)] = inv(A.coeff(i, i));
      }
      plain_type_t<T> b = ::nico::chunked_var::stans_own_body([&]() { return plain_type_t<T>(n, n); });
      if constexpr (TriView == Eigen::Lower) {
        for (Eigen::Index j = 1; j < n; j++) {
          for (Eigen::Index i = 0; i < j; i++) {
            b.coeffRef(i, j) = v_t(0.0);
          }
        }
        for (Eigen::Index j = 0; j < n; j++) {
          b.coeffRef(j, j) = inv_diag[static_cast<std::size_t>(j)];
          for (Eigen::Index i = j + 1; i < n; i++) {
            v_t s(0.0);
            for (Eigen::Index k = j; k < i; k++) {
              s += A.coeff(i, k) * b.coeff(k, j);
            }
            b.coeffRef(i, j) = -s * inv_diag[static_cast<std::size_t>(i)];
          }
        }
      } else {
        for (Eigen::Index j = 0; j < n; j++) {
          for (Eigen::Index i = j + 1; i < n; i++) {
            b.coeffRef(i, j) = v_t(0.0);
          }
        }
        for (Eigen::Index j = 0; j < n; j++) {
          b.coeffRef(j, j) = inv_diag[static_cast<std::size_t>(j)];
          for (Eigen::Index i = j - 1; i >= 0; --i) {
            v_t s(0.0);
            for (Eigen::Index k = i + 1; k <= j; k++) {
              s += A.coeff(i, k) * b.coeff(k, j);
            }
            b.coeffRef(i, j) = -s * inv_diag[static_cast<std::size_t>(i)];
          }
        }
      }
      return b;
    }
    if ((a_in_cols || a_in_rows)
        && n > 0
        && !(::nico::auto_chunking::buffer_can_wait(n)
             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n)))) {
      Eigen::Matrix<stan::math::var_value<double>, -1, -1> out
          = ::nico::chunked_var::stans_own_body([&]() -> Eigen::Matrix<stan::math::var_value<double>, -1, -1> {
                return Eigen::Matrix<stan::math::var_value<double>, -1, -1>(
                    n,
                    n);
            });
      if (a_in_cols) {
        for (Eigen::Index j = 0; j < n; j++) {
          const Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j
              = stan::math::col(
                  A,
                  static_cast<std::size_t>(j + 1));
          const bool col_held
              = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(col_j).nico_holds_an_operation();
          for (Eigen::Index i = 0; i < n; i++) {
            const bool in_tri = (TriView == Eigen::Lower) ? (i >= j) : (i <= j);
            if (in_tri) {
              out.coeffRef(
                  i,
                  j)
                  = col_held
                  ? ::nico::auto_chunking::element_of_a_held_vector(
                      col_j,
                      i)
                  : col_j.coeff(i);
            } else {
              out.coeffRef(
                  i,
                  j)
                  = stan::math::var_value<double>(0.0);
            }
          }
        }
      } else {
        for (Eigen::Index i = 0; i < n; i++) {
          const Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_i
              = stan::math::to_vector(stan::math::row(
                  A,
                  static_cast<std::size_t>(i + 1)));
          const bool row_held
              = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(row_i).nico_holds_an_operation();
          for (Eigen::Index j = 0; j < n; j++) {
            const bool in_tri = (TriView == Eigen::Lower) ? (i >= j) : (i <= j);
            if (in_tri) {
              out.coeffRef(
                  i,
                  j)
                  = row_held
                  ? ::nico::auto_chunking::element_of_a_held_vector(
                      row_i,
                      j)
                  : row_i.coeff(j);
            } else {
              out.coeffRef(
                  i,
                  j)
                  = stan::math::var_value<double>(0.0);
            }
          }
        }
      }
      for (Eigen::Index j = 0; j < n; j++) {
        out.coeffRef(
            j,
            j)
            = stan::math::var_value<double>(1.0)
              / out.coeff(
                  j,
                  j);
      }
      if constexpr (TriView == Eigen::Lower) {
        for (Eigen::Index i = 1; i < n; i++) {
          for (Eigen::Index j = 0; j < i; j++) {
            stan::math::var_value<double> sum_val
                = out.coeff(
                      i,
                      j)
                  * out.coeff(
                      j,
                      j);
            for (Eigen::Index k = j + 1; k < i; k++) {
              sum_val = sum_val
                        + out.coeff(
                              i,
                              k)
                              * out.coeff(
                                  k,
                                  j);
            }
            out.coeffRef(
                i,
                j)
                = -out.coeff(
                      i,
                      i)
                  * sum_val;
          }
        }
      } else {
        for (Eigen::Index i = n - 2; i >= 0; i--) {
          for (Eigen::Index j = n - 1; j >= i + 1; j--) {
            stan::math::var_value<double> sum_val
                = out.coeff(
                      i,
                      j)
                  * out.coeff(
                      j,
                      j);
            for (Eigen::Index k = i + 1; k < j; k++) {
              sum_val = sum_val
                        + out.coeff(
                              i,
                              k)
                              * out.coeff(
                                  k,
                                  j);
            }
            out.coeffRef(
                i,
                j)
                = -out.coeff(
                      i,
                      i)
                  * sum_val;
          }
        }
      }
      return out;
    }
  }
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 089, 25 Nov: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) or more
  ////  elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_left_tri", static_cast<long>(A.size()));
#endif
  int n = A.rows();
  plain_type_t<T> b = plain_type_t<T>::Identity(n, n);
  A.template triangularView<TriView>().solveInPlace(b);
  return b;
}

}  // namespace math
}  // namespace stan

#endif
