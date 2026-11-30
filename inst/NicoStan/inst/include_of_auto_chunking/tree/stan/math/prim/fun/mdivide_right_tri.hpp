#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_TRI_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_TRI_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_tri_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <utility>
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/mdivide_left_tri.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/to_ref.hpp>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

//// -------------------------------------------------------------------------------------
template <typename T_Vec, typename T_Scal>
inline T_Vec mdivide_right_tri_scale_vec(
    const T_Vec& vec_val,
    const T_Scal& scal_val) {

      return multiply(
          vec_val,
          scal_val);
}

//// -------------------------------------------------------------------------------------
template <typename T_Mat1, typename T_Mat2>
inline Eigen::Matrix<
    typename stan::return_type<T_Mat1, T_Mat2>::type,
    T_Mat1::RowsAtCompileTime,
    T_Mat2::ColsAtCompileTime>
mdivide_right_tri_mat_multiply(
    const T_Mat1& lhs,
    const T_Mat2& rhs) {

      return multiply(
          lhs,
          rhs);
}

//// -------------------------------------------------------------------------------------
template <typename EigMat2>
inline Eigen::Matrix<stan::math::var, -1, 1> mdivide_right_tri_pack_unheld_col(
    const EigMat2& A,
    const Eigen::Matrix<stan::math::var, -1, 1>& z_full,
    const Eigen::Index k,
    const Eigen::Index K) {

      Eigen::Matrix<stan::math::var, -1, 1> acc = z_full;
      //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tiles Maps over the tape's arena)
      for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < K; pos += nico_piece) {
            const Eigen::Index blk = (K - pos < nico_piece) ? (K - pos) : nico_piece;
            Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
            for (Eigen::Index idx = 0; idx < blk; idx++) {
                  tile.coeffRef(idx) = stan::math::var(
                      A.coeff(
                          pos + idx,
                          k));
            }
            acc = stan::math::append_row(
                acc,
                tile);
      }
      return stan::math::tail(
          acc,
          static_cast<int>(K));
}

//// -------------------------------------------------------------------------------------
template <Eigen::UpLoType TriView, typename EigMat2, typename GetBFn>
inline Eigen::Matrix<stan::math::var, -1, 1> mdivide_right_tri_solve_one_row(
    const EigMat2& A,
    const Eigen::Matrix<stan::math::var, -1, 1>& z_full,
    const Eigen::Matrix<stan::math::var, -1, 1>& b_row_col,
    const bool b_row_held,
    const bool a_held,
    const bool a_in_rows,
    const Eigen::Index K,
    const Eigen::Index S,
    const GetBFn& get_b_rk) {

      if (a_held && a_in_rows) {
            if constexpr (std::is_same<
                              typename std::decay<EigMat2>::type,
                              Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                  Eigen::Matrix<stan::math::var, -1, 1> r;
                  if (b_row_held) {
                        r = b_row_col;
                  } else {
                        Eigen::Matrix<stan::math::var, -1, 1> acc_b = z_full;
                        for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < K; i0 += nico_piece) {
                              const Eigen::Index blk = (K - i0 < nico_piece) ? (K - i0) : nico_piece;
                              Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> bv(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                              for (Eigen::Index q = 0; q < blk; q++) {
                                    bv.coeffRef(q) = get_b_rk(i0 + q);
                              }
                              acc_b = stan::math::append_row(
                                  acc_b,
                                  bv);
                        }
                        r = stan::math::tail(
                            acc_b,
                            static_cast<int>(K));
                  }
                  if (!reinterpret_cast<const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                          r).nico_holds_an_operation()) {
                        return Eigen::Matrix<stan::math::var, -1, 1>();
                  }
                  if constexpr (TriView == Eigen::Lower) {
                        Eigen::Matrix<stan::math::var, -1, 1> acc = z_full;
                        for (Eigen::Index k_hi = K - 1, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k_hi >= 0; k_hi -= nico_piece) {
                              const Eigen::Index blk = (k_hi + 1 < nico_piece) ? (k_hi + 1) : nico_piece;
                              const Eigen::Index k_lo = k_hi - blk + 1;
                              Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                              for (Eigen::Index k = k_hi; k >= k_lo; k--) {
                                    Eigen::Matrix<stan::math::var, -1, 1> row_k
                                        = stan::math::to_vector(
                                            stan::math::row(
                                                A,
                                                static_cast<std::size_t>(k + 1)));
                                    const stan::math::var r_k
                                        = ::nico::auto_chunking::element_of_a_held_vector(
                                            r,
                                            k);
                                    const stan::math::var d_k
                                        = ::nico::auto_chunking::element_of_a_held_vector(
                                            row_k,
                                            k);
                                    const stan::math::var x_k = r_k / d_k;
                                    chunk_v.coeffRef(k - k_lo) = x_k;
                                    if (k > 0) {
                                          r = stan::math::subtract(
                                              r,
                                              internal::mdivide_right_tri_scale_vec(
                                                  row_k,
                                                  x_k));
                                    }
                              }
                              acc = stan::math::append_row(
                                  chunk_v,
                                  acc);
                        }
                        return stan::math::head(
                            acc,
                            static_cast<int>(K));
                  } else {
                        Eigen::Matrix<stan::math::var, -1, 1> acc = z_full;
                        for (Eigen::Index k0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k0 < K; k0 += nico_piece) {
                              const Eigen::Index blk = (K - k0 < nico_piece) ? (K - k0) : nico_piece;
                              Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                              for (Eigen::Index q = 0; q < blk; q++) {
                                    const Eigen::Index k = k0 + q;
                                    Eigen::Matrix<stan::math::var, -1, 1> row_k
                                        = stan::math::to_vector(
                                            stan::math::row(
                                                A,
                                                static_cast<std::size_t>(k + 1)));
                                    const stan::math::var r_k
                                        = ::nico::auto_chunking::element_of_a_held_vector(
                                            r,
                                            k);
                                    const stan::math::var d_k
                                        = ::nico::auto_chunking::element_of_a_held_vector(
                                            row_k,
                                            k);
                                    const stan::math::var x_k = r_k / d_k;
                                    chunk_v.coeffRef(q) = x_k;
                                    if (k + 1 < K) {
                                          r = stan::math::subtract(
                                              r,
                                              internal::mdivide_right_tri_scale_vec(
                                                  row_k,
                                                  x_k));
                                    }
                              }
                              acc = stan::math::append_row(
                                  acc,
                                  chunk_v);
                        }
                        return stan::math::tail(
                            acc,
                            static_cast<int>(K));
                  }
            }
      }
      if constexpr (TriView == Eigen::Lower) {
            Eigen::Matrix<stan::math::var, -1, 1> acc = z_full;
            for (Eigen::Index k_hi = K - 1, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k_hi >= 0; k_hi -= nico_piece) {
                  const Eigen::Index blk = (k_hi + 1 < nico_piece) ? (k_hi + 1) : nico_piece;
                  const Eigen::Index k_lo = k_hi - blk + 1;
                  const bool has_prev = (k_hi + 1 < K);
                  Eigen::Matrix<stan::math::var, -1, 1> x_pad;
                  if (has_prev) {
                        x_pad = stan::math::segment(
                            stan::math::append_row(
                                z_full,
                                acc),
                            static_cast<std::size_t>(S - (k_hi + 1) + 1),
                            static_cast<std::size_t>(K));
                  }
                  Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index k = k_hi; k >= k_lo; k--) {
                        const stan::math::var b_k = get_b_rk(k);
                        if (a_held) {
                              if constexpr (std::is_same<
                                                typename std::decay<EigMat2>::type,
                                                Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                                    Eigen::Matrix<stan::math::var, -1, 1> col_k
                                        = stan::math::col(
                                            A,
                                            static_cast<std::size_t>(k + 1));
                                    const stan::math::var d_k
                                        = ::nico::auto_chunking::element_of_a_held_vector(
                                            col_k,
                                            k);
                                    stan::math::var s_k
                                        = has_prev
                                            ? stan::math::dot_product(
                                                col_k,
                                                x_pad)
                                            : stan::math::var(0.0);
                                    for (Eigen::Index q = k + 1; q <= k_hi; q++) {
                                          s_k += ::nico::auto_chunking::element_of_a_held_vector(
                                                     col_k,
                                                     q)
                                                 * chunk_v.coeff(q - k_lo);
                                    }
                                    chunk_v.coeffRef(k - k_lo) = (b_k - s_k) / d_k;
                              }
                        } else {
                              const stan::math::var d_k(
                                  A.coeff(
                                      k,
                                      k));
                              stan::math::var s_k = stan::math::var(0.0);
                              if (has_prev) {
                                    if constexpr (std::is_same<typename EigMat2::Scalar, double>::value) {
                                          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> col_k(
                                              A.data() + k * K,
                                              K);
                                          s_k = stan::math::dot_product(
                                              col_k,
                                              x_pad);
                                    } else {
                                          const Eigen::Matrix<stan::math::var, -1, 1> col_k
                                              = internal::mdivide_right_tri_pack_unheld_col(
                                                  A,
                                                  z_full,
                                                  k,
                                                  K);
                                          s_k = stan::math::dot_product(
                                              col_k,
                                              x_pad);
                                    }
                              }
                              for (Eigen::Index q = k + 1; q <= k_hi; q++) {
                                    s_k += A.coeff(
                                               q,
                                               k)
                                           * chunk_v.coeff(q - k_lo);
                              }
                              chunk_v.coeffRef(k - k_lo) = (b_k - s_k) / d_k;
                        }
                  }
                  acc = stan::math::append_row(
                      chunk_v,
                      acc);
            }
            return stan::math::head(
                acc,
                static_cast<int>(K));
      } else {
            Eigen::Matrix<stan::math::var, -1, 1> acc = z_full;
            for (Eigen::Index k0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k0 < K; k0 += nico_piece) {
                  const Eigen::Index blk = (K - k0 < nico_piece) ? (K - k0) : nico_piece;
                  const bool has_prev = (k0 > 0);
                  Eigen::Matrix<stan::math::var, -1, 1> x_pad;
                  if (has_prev) {
                        x_pad = stan::math::segment(
                            stan::math::append_row(
                                acc,
                                z_full),
                            static_cast<std::size_t>(S + 1),
                            static_cast<std::size_t>(K));
                  }
                  Eigen::Map<Eigen::Matrix<stan::math::var, -1, 1>> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index q = 0; q < blk; q++) {
                        const Eigen::Index k = k0 + q;
                        const stan::math::var b_k = get_b_rk(k);
                        if (a_held) {
                              if constexpr (std::is_same<
                                                typename std::decay<EigMat2>::type,
                                                Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                                    Eigen::Matrix<stan::math::var, -1, 1> col_k
                                        = stan::math::col(
                                            A,
                                            static_cast<std::size_t>(k + 1));
                                    const stan::math::var d_k
                                        = ::nico::auto_chunking::element_of_a_held_vector(
                                            col_k,
                                            k);
                                    stan::math::var s_k
                                        = has_prev
                                            ? stan::math::dot_product(
                                                col_k,
                                                x_pad)
                                            : stan::math::var(0.0);
                                    for (Eigen::Index p = 0; p < q; p++) {
                                          s_k += ::nico::auto_chunking::element_of_a_held_vector(
                                                     col_k,
                                                     k0 + p)
                                                 * chunk_v.coeff(p);
                                    }
                                    chunk_v.coeffRef(q) = (b_k - s_k) / d_k;
                              }
                        } else {
                              const stan::math::var d_k(
                                  A.coeff(
                                      k,
                                      k));
                              stan::math::var s_k = stan::math::var(0.0);
                              if (has_prev) {
                                    if constexpr (std::is_same<typename EigMat2::Scalar, double>::value) {
                                          const Eigen::Map<const Eigen::Matrix<double, -1, 1>> col_k(
                                              A.data() + k * K,
                                              K);
                                          s_k = stan::math::dot_product(
                                              col_k,
                                              x_pad);
                                    } else {
                                          const Eigen::Matrix<stan::math::var, -1, 1> col_k
                                              = internal::mdivide_right_tri_pack_unheld_col(
                                                  A,
                                                  z_full,
                                                  k,
                                                  K);
                                          s_k = stan::math::dot_product(
                                              col_k,
                                              x_pad);
                                    }
                              }
                              for (Eigen::Index p = 0; p < q; p++) {
                                    s_k += A.coeff(
                                               k0 + p,
                                               k)
                                           * chunk_v.coeff(p);
                              }
                              chunk_v.coeffRef(q) = (b_k - s_k) / d_k;
                        }
                  }
                  acc = stan::math::append_row(
                      acc,
                      chunk_v);
            }
            return stan::math::tail(
                acc,
                static_cast<int>(K));
      }
}

}  // namespace internal
#endif

/**
 * Returns the solution of the system xA=b when A is triangular
 *
 * @tparam TriView Specifies whether A is upper (Eigen::Upper)
 * or lower triangular (Eigen::Lower).
 * @tparam EigMat1 type of the right-hand side matrix or vector
 * @tparam EigMat2 type of the triangular matrix
 *
 * @param A Triangular matrix.  Specify upper or lower with TriView
 * being Eigen::Upper or Eigen::Lower.
 * @param b Right hand side matrix or vector.
 * @return x = b A^-1, solution of the linear system.
 * @throws std::domain_error if A is not square or the rows of b don't
 * match the size of A.
 */
template <Eigen::UpLoType TriView, typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr>
inline auto mdivide_right_tri(const EigMat1& b, const EigMat2& A) {
  check_square("mdivide_right_tri", "A", A);
  check_multiplicable("mdivide_right_tri", "b", b, "A", A);
  if (TriView != Eigen::Lower && TriView != Eigen::Upper) {
    throw_domain_error("mdivide_right_tri",
                       "triangular view must be Eigen::Lower or Eigen::Upper",
                       "", "");
  }
  using T_return = return_type_t<EigMat1, EigMat2>;
  using ret_type = Eigen::Matrix<T_return, -1, -1>;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 101, 25 Nov: the rows of b solved through A's triangle held once, functions/mdivide_right_tri.hpp; a result
  ////  of numbers is a view of its numbers in the storage made once, as tcrossprod's are; a result of vars is stock's own
  ////  type, the plain type of b * A)
  using nico_plain_of_the_result = plain_type_t<decltype(std::declval<const EigMat1&>() * std::declval<const EigMat2&>())>;
  const long nico_elements = ::nico::chunked_functions::elements_of_rows_solved(
      static_cast<long>(b.rows()), static_cast<long>(A.rows()));
  if constexpr (::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat1>()
                && ::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat2>()
                && std::decay_t<EigMat2>::RowsAtCompileTime == -1) {
    if (::nico::chunked_functions::runs_by_chunks(nico_elements)
        && ::nico::chunked_functions::is_read_in_place_by_rows(b)
        && ::nico::chunked_functions::is_read_in_place_by_rows(A)
        && b.rows() > 0 && A.rows() > 0) {
      return ::nico::chunked_functions::mdivide_right_tri_by_chunks<TriView, nico_plain_of_the_result>(b, A);
    }
  }
  if constexpr (std::is_same<T_return, double>::value) {
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri", nico_elements);
    //// (at most min(48, chunk_size - 1) elements, or no evaluation runs: Stan's own body, its result given in the storage
    ////  made once, as tcrossprod does)
    Eigen::Map<nico_plain_of_the_result> nico_view
        = ::nico::chunked_functions::eigen_of_draws_in_storage_made_once<nico_plain_of_the_result>(
            b.rows(), A.rows());
    if (A.rows() == 0) {
      return nico_view;
    }
    nico_view = ret_type(A)
                    .template triangularView<TriView>()
                    .transpose()
                    .solve(ret_type(b).transpose())
                    .transpose();
    return nico_view;
  } else {
  if constexpr (EigMat1::RowsAtCompileTime == 1) {
        if (A.rows() == 0) {
              return Eigen::Matrix<T_return, 1, -1>(
                  1,
                  0);
        }
        if constexpr (std::is_same<T_return, stan::math::var>::value
                      && (std::is_same<typename std::decay<EigMat1>::type,
                                       Eigen::Matrix<stan::math::var, 1, -1>>::value
                          || std::is_same<typename std::decay<EigMat1>::type,
                                          Eigen::Matrix<double, 1, -1>>::value)
                      && (std::is_same<typename std::decay<EigMat2>::type,
                                       Eigen::Matrix<stan::math::var, -1, -1>>::value
                          || std::is_same<typename std::decay<EigMat2>::type,
                                          Eigen::Matrix<double, -1, -1>>::value)) {
              const Eigen::Index K = A.rows();
              bool b_held = false;
              if constexpr (std::is_same<
                                typename std::decay<EigMat1>::type,
                                Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                    b_held = reinterpret_cast<
                                 const Eigen::DenseStorage<stan::math::var, -1, 1, -1, 0>&>(
                                 b).nico_holds_an_operation();
              }
              bool a_in_cols = false;
              bool a_in_rows = false;
              if constexpr (std::is_same<
                                typename std::decay<EigMat2>::type,
                                Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                    const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& a_st
                        = reinterpret_cast<
                              const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(A);
                    a_in_cols = a_st.nico_in_columns();
                    a_in_rows = a_st.nico_in_rows();
              }
              const bool a_held = a_in_cols || a_in_rows;
              if ((a_held || b_held)
                  && K > 0
                  && (TriView == Eigen::Lower || TriView == Eigen::Upper)
                  && ::nico::auto_chunking::more_than_one_chunk()) {
                    if (::nico::auto_chunking::buffer_can_wait(K)
                        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K))) {
                          const Eigen::Index S = std::max<Eigen::Index>(
                              65,
                              K);
                          const Eigen::Matrix<stan::math::var, -1, 1> z_full
                              = stan::math::rep_vector(
                                  stan::math::var(0.0),
                                  static_cast<int>(S));
                          if (reinterpret_cast<
                                  const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                  z_full).nico_holds_an_operation()) {
                                Eigen::Matrix<stan::math::var, -1, 1> b_col;
                                bool b_col_held = false;
                                if constexpr (std::is_same<
                                                  typename std::decay<EigMat1>::type,
                                                  Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                                      if (b_held) {
                                            b_col = stan::math::to_vector(b);
                                            b_col_held = reinterpret_cast<
                                                             const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                                             b_col).nico_holds_an_operation();
                                      }
                                }
                                auto get_b_rk = [&](const Eigen::Index k) -> stan::math::var {
                                      if constexpr (std::is_same<
                                                        typename std::decay<EigMat1>::type,
                                                        Eigen::Matrix<stan::math::var, 1, -1>>::value) {
                                            if (b_col_held) {
                                                  return ::nico::auto_chunking::element_of_a_held_vector(
                                                      b_col,
                                                      k);
                                            }
                                            return b.coeff(k);
                                      } else {
                                            return stan::math::var(b.coeff(k));
                                      }
                                };
                                const Eigen::Matrix<stan::math::var, -1, 1> out_col
                                    = internal::mdivide_right_tri_solve_one_row<TriView>(
                                        A,
                                        z_full,
                                        b_col,
                                        b_col_held,
                                        a_held,
                                        a_in_rows,
                                        K,
                                        S,
                                        get_b_rk);
                                if (reinterpret_cast<
                                        const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                        out_col).nico_holds_an_operation()) {
                                      return stan::math::transpose(out_col);
                                }
                          }
                    }
                    Eigen::Matrix<stan::math::var, 1, -1> r_res = internal::mdivide_right_tri_mat_multiply(
                        b,
                        stan::math::mdivide_left_tri<TriView>(A));
                    if (reinterpret_cast<
                            const Eigen::DenseStorage<stan::math::var, -1, 1, -1, 0>&>(
                            r_res).nico_holds_an_operation()) {
                          return r_res;
                    }
                    return Eigen::Matrix<stan::math::var, 1, -1>(
                        stan::math::transpose(
                            stan::math::to_vector(r_res)));
              }
        }
        //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri", nico_elements);
        return Eigen::Matrix<T_return, 1, -1>(
            Eigen::Matrix<T_return, -1, -1>(A)
                .template triangularView<TriView>()
                .transpose()
                .solve(Eigen::Matrix<T_return, -1, -1>(b).transpose())
                .transpose()
                .eval());
  } else {
#endif
  if (A.rows() == 0) {
    return ret_type(b.rows(), 0);
  }
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T_return, stan::math::var>::value
                && (std::is_same<typename std::decay<EigMat1>::type,
                                 Eigen::Matrix<stan::math::var, -1, -1>>::value
                    || std::is_same<typename std::decay<EigMat1>::type,
                                    Eigen::Matrix<double, -1, -1>>::value)
                && (std::is_same<typename std::decay<EigMat2>::type,
                                 Eigen::Matrix<stan::math::var, -1, -1>>::value
                    || std::is_same<typename std::decay<EigMat2>::type,
                                    Eigen::Matrix<double, -1, -1>>::value)) {
        const Eigen::Index R = b.rows();
        const Eigen::Index K = A.rows();
        bool a_held = false;
        bool a_in_cols = false;
        bool a_in_rows = false;
        if constexpr (std::is_same<
                          typename std::decay<EigMat2>::type,
                          Eigen::Matrix<stan::math::var, -1, -1>>::value) {
              const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& a_st
                  = reinterpret_cast<
                        const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(A);
              a_in_cols = a_st.nico_in_columns();
              a_in_rows = a_st.nico_in_rows();
              a_held = a_in_cols || a_in_rows;
        }
        bool b_in_cols = false;
        bool b_in_rows = false;
        if constexpr (std::is_same<
                          typename std::decay<EigMat1>::type,
                          Eigen::Matrix<stan::math::var, -1, -1>>::value) {
              const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& b_st
                  = reinterpret_cast<
                        const Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(b);
              b_in_cols = b_st.nico_in_columns();
              b_in_rows = b_st.nico_in_rows();
        }
        if ((a_held || b_in_rows)
            && R > 0
            && K > 0
            && (TriView == Eigen::Lower || TriView == Eigen::Upper)
            && ::nico::auto_chunking::more_than_one_chunk()) {
              if ((!b_in_cols || R <= K)
                  && ::nico::auto_chunking::buffer_can_wait(K)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K))) {
                    const Eigen::Index S = std::max<Eigen::Index>(
                        65,
                        K);
                    const Eigen::Matrix<stan::math::var, -1, 1> z_full
                        = stan::math::rep_vector(
                            stan::math::var(0.0),
                            static_cast<int>(S));
                    if (reinterpret_cast<
                            const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                            z_full).nico_holds_an_operation()) {
                          Eigen::Matrix<stan::math::var, -1, -1> out;
                          Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& out_st
                              = reinterpret_cast<
                                    Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(out);
                          bool out_init = false;
                          bool all_ok = true;
                          for (Eigen::Index r_idx = 0; r_idx < R; r_idx++) {
                                Eigen::Matrix<stan::math::var, -1, 1> b_row_col;
                                bool b_row_held = false;
                                if constexpr (std::is_same<
                                                  typename std::decay<EigMat1>::type,
                                                  Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                                      if (b_in_rows) {
                                            b_row_col = stan::math::to_vector(
                                                stan::math::row(
                                                    b,
                                                    static_cast<std::size_t>(r_idx + 1)));
                                            b_row_held = reinterpret_cast<
                                                             const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                                             b_row_col).nico_holds_an_operation();
                                      }
                                }
                                auto get_b_rk = [&](const Eigen::Index k) -> stan::math::var {
                                      if constexpr (std::is_same<
                                                        typename std::decay<EigMat1>::type,
                                                        Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                                            if (b_row_held) {
                                                  return ::nico::auto_chunking::element_of_a_held_vector(
                                                      b_row_col,
                                                      k);
                                            }
                                            if (b_in_cols) {
                                                  const Eigen::Matrix<stan::math::var, -1, 1> bc
                                                      = stan::math::col(
                                                          b,
                                                          static_cast<std::size_t>(k + 1));
                                                  return ::nico::auto_chunking::element_of_a_held_vector(
                                                      bc,
                                                      r_idx);
                                            }
                                            return b.coeff(
                                                r_idx,
                                                k);
                                      } else {
                                            return stan::math::var(
                                                b.coeff(
                                                    r_idx,
                                                    k));
                                      }
                                };
                                const Eigen::Matrix<stan::math::var, -1, 1> out_col
                                    = internal::mdivide_right_tri_solve_one_row<TriView>(
                                        A,
                                        z_full,
                                        b_row_col,
                                        b_row_held,
                                        a_held,
                                        a_in_rows,
                                        K,
                                        S,
                                        get_b_rk);
                                if (!reinterpret_cast<
                                        const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                        out_col).nico_holds_an_operation()) {
                                      all_ok = false;
                                      break;
                                }
                                if (!out_init) {
                                      out_st.nico_wait_in_rows(
                                          R,
                                          K);
                                      out_init = true;
                                }
                                const std::uintptr_t h
                                    = reinterpret_cast<
                                          const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                          out_col).nico_operation();
                                ::nico::auto_chunking::operation_is_shared(h);
                                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                                out_st.nico_hold_the_row(
                                    r_idx,
                                    h);
                          }
                          if (all_ok && out_init) {
                                return out;
                          }
                    }
              }
              return internal::mdivide_right_tri_mat_multiply(
                  b,
                  stan::math::mdivide_left_tri<TriView>(A));
        }
        if (!a_held
            && R > 0
            && K > 0
            && !b_in_rows
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || b_in_cols)
            && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
              auto get_b_col = [&](const Eigen::Index j) -> Eigen::Matrix<stan::math::var, -1, 1> {
                    if constexpr (std::is_same<
                                      typename std::decay<EigMat1>::type,
                                      Eigen::Matrix<stan::math::var, -1, -1>>::value) {
                          return stan::math::col(
                              b,
                              static_cast<std::size_t>(j + 1));
                    } else {
                          return stan::math::add(
                              b.col(j),
                              stan::math::var(0.0));
                    }
              };
              Eigen::Matrix<stan::math::var, -1, -1> out;
              Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>& out_st
                  = reinterpret_cast<
                        Eigen::DenseStorage<stan::math::var, -1, -1, -1, 0>&>(out);
              bool out_init = false;
              bool all_held = true;
              if constexpr (TriView == Eigen::Lower) {
                    for (Eigen::Index j = K - 1; j >= 0; j--) {
                          Eigen::Matrix<stan::math::var, -1, 1> rhs = get_b_col(j);
                          if (!reinterpret_cast<
                                  const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                  rhs).nico_holds_an_operation()) {
                                all_held = false;
                                break;
                          }
                          for (Eigen::Index m = j + 1; m < K; m++) {
                                rhs = stan::math::subtract(
                                    rhs,
                                    internal::mdivide_right_tri_scale_vec(
                                        stan::math::col(
                                            out,
                                            static_cast<std::size_t>(m + 1)),
                                        A.coeff(
                                            m,
                                            j)));
                          }
                          const Eigen::Matrix<stan::math::var, -1, 1> xj
                              = internal::mdivide_right_tri_scale_vec(
                                  rhs,
                                  stan::math::inv(
                                      A.coeff(
                                          j,
                                          j)));
                          if (!reinterpret_cast<
                                  const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                  xj).nico_holds_an_operation()) {
                                all_held = false;
                                break;
                          }
                          if (!out_init) {
                                out_st.nico_wait(
                                    R,
                                    K);
                                out_init = true;
                          }
                          const std::uintptr_t h
                              = reinterpret_cast<
                                    const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                    xj).nico_operation();
                          ::nico::auto_chunking::operation_is_shared(h);
                          ::nico::auto_chunking::a_vector_holds_the_operation(h);
                          out_st.nico_hold_the_column(
                              j,
                              h);
                    }
              } else if constexpr (TriView == Eigen::Upper) {
                    for (Eigen::Index j = 0; j < K; j++) {
                          Eigen::Matrix<stan::math::var, -1, 1> rhs = get_b_col(j);
                          if (!reinterpret_cast<
                                  const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                  rhs).nico_holds_an_operation()) {
                                all_held = false;
                                break;
                          }
                          for (Eigen::Index m = 0; m < j; m++) {
                                rhs = stan::math::subtract(
                                    rhs,
                                    internal::mdivide_right_tri_scale_vec(
                                        stan::math::col(
                                            out,
                                            static_cast<std::size_t>(m + 1)),
                                        A.coeff(
                                            m,
                                            j)));
                          }
                          const Eigen::Matrix<stan::math::var, -1, 1> xj
                              = internal::mdivide_right_tri_scale_vec(
                                  rhs,
                                  stan::math::inv(
                                      A.coeff(
                                          j,
                                          j)));
                          if (!reinterpret_cast<
                                  const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                  xj).nico_holds_an_operation()) {
                                all_held = false;
                                break;
                          }
                          if (!out_init) {
                                out_st.nico_wait(
                                    R,
                                    K);
                                out_init = true;
                          }
                          const std::uintptr_t h
                              = reinterpret_cast<
                                    const Eigen::DenseStorage<stan::math::var, -1, -1, 1, 0>&>(
                                    xj).nico_operation();
                          ::nico::auto_chunking::operation_is_shared(h);
                          ::nico::auto_chunking::a_vector_holds_the_operation(h);
                          out_st.nico_hold_the_column(
                              j,
                              h);
                    }
              } else {
                    all_held = false;
              }
              if (all_held && out_init) {
                    return out;
              }
        }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri", nico_elements);
#endif

  return ret_type(A)
      .template triangularView<TriView>()
      .transpose()
      .solve(ret_type(b).transpose())
      .transpose()
      .eval();
#ifdef NICOSTAN_AUTO_CHUNKING
  }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
