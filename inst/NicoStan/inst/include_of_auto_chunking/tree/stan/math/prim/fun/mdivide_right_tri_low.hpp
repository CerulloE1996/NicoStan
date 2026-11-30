#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_TRI_LOW_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_TRI_LOW_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_tri_low_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <utility>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/mdivide_right_tri.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/head.hpp>
#include <stan/math/prim/fun/mdivide_left_tri_low.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/segment.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <algorithm>
#include <cstddef>
#include <type_traits>
#endif

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename M>
inline void mdivide_right_tri_low_prewhole(const M& m) {
  using d_t = std::decay_t<M>;
  using v_t = stan::math::var_value<double>;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using rv_t = Eigen::Matrix<v_t, 1, -1>;
  using mat_t = Eigen::Matrix<v_t, -1, -1>;
  if constexpr (std::is_same<d_t, vec_t>::value) {
    if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(m).nico_holds_an_operation()) {
      (void)m.data();
    }
  } else if constexpr (std::is_same<d_t, rv_t>::value) {
    if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(m).nico_holds_an_operation()) {
      (void)m.data();
    }
  } else if constexpr (std::is_same<d_t, mat_t>::value) {
    const auto& st = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(m);
    if (st.nico_in_columns() || st.nico_in_rows()) {
      (void)m.data();
    }
  }
}

}  // namespace internal
#endif

/**
 * Returns the solution of the system x tri(A) = b when tri(A) is a
 * lower triangular view of the matrix A.
 *
 * @tparam EigMat1 type of the right-hand side matrix or vector
 * @tparam EigMat2 type of the second matrix
 *
 * @param b right-hand side matrix or vector
 * @param A matrix
 * @return x = b * tri(A)^-1, solution of the linear system.
 * @throws std::domain_error if A is not square or the rows of b don't
 * match the size of A.
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr,
          require_all_not_vt_fvar<EigMat1, EigMat2>* = nullptr>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (agent 101, 25 Nov: a result of numbers is a view of its numbers in the storage made once; a result of vars is
////  stock's own type, the plain type of b * A)
inline ::nico::chunked_functions::result_of_rows_solved_t<
    plain_type_t<decltype(std::declval<const EigMat1&>() * std::declval<const EigMat2&>())>>
#else
inline Eigen::Matrix<return_type_t<EigMat1, EigMat2>,
                     EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime>
#endif
mdivide_right_tri_low(const EigMat1& b, const EigMat2& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<EigMat1, EigMat2>, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime> {
#endif
  return mdivide_right_tri<Eigen::Lower>(b, A);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (agent 101, 25 Nov: the rows of b solved through A's lower triangle held once, functions/mdivide_right_tri_low.hpp)
  using nico_plain_of_the_result = std::decay_t<decltype(nico_body_of_the_call())>;
  const long nico_elements = ::nico::chunked_functions::elements_of_rows_solved(
      static_cast<long>(b.rows()), static_cast<long>(A.rows()));
  //// (a Map of a matrix of numbers, the form stanc gives data in, is read in place too, by matrix_operand_of)
  if constexpr ((::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat1>()
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
                 //// (cut MG5: stanc's data row, read in place as the plain row is)
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value)
                && (::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat2>()
                    || std::is_same<std::decay_t<EigMat2>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                    || std::is_same<std::decay_t<EigMat2>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value)
                && std::decay_t<EigMat2>::RowsAtCompileTime == -1) {
    //// (a plain matrix of vars the engine holds in columns or rows, e.g. a parameter matrix read from the nuisance
    ////  block, is read too: matrix_operand_of reads it one line after another into the store, never whole,
    ////  operands_of_a_function_run_by_chunks.hpp:1039-1088)
    if (::nico::chunked_functions::runs_by_chunks(nico_elements)
        && (::nico::chunked_functions::is_read_in_place_by_rows(b)
            || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var, -1, -1>>::value)
        && (::nico::chunked_functions::is_read_in_place_by_rows(A)
            || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var, -1, -1>>::value)
        && b.rows() > 0 && A.rows() > 0) {
      return ::nico::chunked_functions::mdivide_right_tri_low_by_chunks<nico_plain_of_the_result>(b, A);
    }
  }
  if constexpr (std::is_same<return_type_t<EigMat1, EigMat2>, double>::value) {
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri_low", nico_elements);
    //// (at most min(48, chunk_size - 1) elements, or no evaluation runs: Stan's own body, its result given in the storage
    ////  made once, as tcrossprod does)
    const nico_plain_of_the_result nico_result = ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    Eigen::Map<nico_plain_of_the_result> nico_view
        = ::nico::chunked_functions::eigen_of_draws_in_storage_made_once<nico_plain_of_the_result>(
            nico_result.rows(), nico_result.cols());
    nico_view = nico_result;
    return nico_view;
  } else {
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(b), decltype(A)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_right_tri_low>(b, A)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_right_tri_low, false>(
          [](const auto&... nico_a) { return mdivide_right_tri_low(nico_a...); }, b, A);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(b), decltype(A)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_right_tri_low(nico_a...); }(b, A));
    } else {
      using v_t = return_type_t<EigMat1, EigMat2>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, 1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<v_t, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
        using vec_t = Eigen::Matrix<v_t, -1, 1>;
        using mat_t = Eigen::Matrix<v_t, -1, -1>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        const Eigen::Index K = A.rows();
        bool b_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value) {
          b_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(b).nico_holds_an_operation();
        }
        bool a_in_cols = false;
        bool a_in_rows = false;
        if constexpr (std::is_same<std::decay_t<EigMat2>, mat_t>::value) {
          const auto& ast = reinterpret_cast<const mat_st_t&>(A);
          a_in_cols = ast.nico_in_columns();
          a_in_rows = ast.nico_in_rows();
        }
        if (::nico::auto_chunking::more_than_one_chunk()
            && K > 0 && A.cols() == K && b.cols() == K
            && (a_in_cols || a_in_rows || b_held)) {
          if constexpr (std::is_same<std::decay_t<EigMat2>, mat_t>::value) {
            if ((a_in_rows || a_in_cols)
                && ::nico::auto_chunking::buffer_can_wait(K)
                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(K))) {
              const Eigen::Index S = std::max<Eigen::Index>(65, K);
              vec_t z_full = rep_vector(v_t(0.0), static_cast<int>(S));
              if (reinterpret_cast<const col_st_t&>(z_full).nico_holds_an_operation()) {
                if (a_in_rows) {
                  vec_t r;
                  bool r_ok = false;
                  if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value) {
                    if (b_held) { r = to_vector(b); r_ok = reinterpret_cast<const col_st_t&>(r).nico_holds_an_operation(); }
                  }
                  if (!r_ok) {
                    vec_t acc_b = z_full;
                    for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < K; i0 += nico_piece) {
                      const Eigen::Index blk = (K - i0 < nico_piece) ? (K - i0) : nico_piece;
                      //// (HV1: the piece's blk vars, at most min(48, chunk_size - 1), from the tape's arena, the chunk's
                      ////  own workspace, viewed by a Map; never a vector sized at run time)
                      Eigen::Map<vec_t> bv(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                      for (Eigen::Index q = 0; q < blk; q++) {
                        bv.coeffRef(q) = v_t(b.coeff(i0 + q));
                      }
                      acc_b = stan::math::append_row(
                          acc_b,
                          bv);
                    }
                    r = stan::math::tail(
                        acc_b,
                        static_cast<int>(K));
                    r_ok = reinterpret_cast<const col_st_t&>(r).nico_holds_an_operation();
                  }
                  if (r_ok) {
                    vec_t acc = z_full;
                    for (Eigen::Index k_hi = K - 1, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k_hi >= 0; k_hi -= nico_piece) {
                      const Eigen::Index blk = (k_hi + 1 < nico_piece) ? (k_hi + 1) : nico_piece;
                      const Eigen::Index k_lo = k_hi - blk + 1;
                      Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                      for (Eigen::Index k = k_hi; k >= k_lo; k--) {
                        vec_t row_k = stan::math::to_vector(stan::math::row(
                            A,
                            static_cast<std::size_t>(k + 1)));
                        //// (HV1: the row is read only when the engine holds it, as z_full is tested; else the named
                        ////  stop, never a whole row of K elements read)
                        if (!reinterpret_cast<const col_st_t&>(row_k).nico_holds_an_operation()) {
                          ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri_low", static_cast<long>(K));
                        }
                        const v_t r_k = ::nico::auto_chunking::element_of_a_held_vector(
                            r,
                            k);
                        const v_t d_k = ::nico::auto_chunking::element_of_a_held_vector(
                            row_k,
                            k);
                        const v_t x_k = r_k / d_k;
                        chunk_v.coeffRef(k - k_lo) = x_k;
                        if (k > 0) {
                          r = stan::math::subtract(
                              r,
                              stan::math::multiply(
                                  row_k,
                                  x_k));
                        }
                      }
                      acc = stan::math::append_row(
                          chunk_v,
                          acc);
                    }
                    vec_t out_col = stan::math::head(
                        acc,
                        static_cast<int>(K));
                    if (reinterpret_cast<const col_st_t&>(out_col).nico_holds_an_operation()) {
                      return nico_plain_of_the_call(stan::math::transpose(out_col));
                    }
                  }
                } else if (a_in_cols) {
                  vec_t b_col;
                  if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value) {
                    if (b_held) b_col = stan::math::to_vector(b);
                  }
                  vec_t acc = z_full;
                  for (Eigen::Index k_hi = K - 1, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); k_hi >= 0; k_hi -= nico_piece) {
                    const Eigen::Index blk = (k_hi + 1 < nico_piece) ? (k_hi + 1) : nico_piece;
                    const Eigen::Index k_lo = k_hi - blk + 1;
                    const bool has_prev = (k_hi + 1 < K);
                    vec_t x_pad;
                    if (has_prev) {
                      x_pad = segment(append_row(z_full, acc), static_cast<size_t>(S - (k_hi + 1) + 1), static_cast<size_t>(K));
                    }
                    Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                    for (Eigen::Index k = k_hi; k >= k_lo; --k) {
                      vec_t col_k = col(A, static_cast<size_t>(k + 1));
                      //// (HV1: the column is read only when the engine holds it, as z_full is tested; else the named
                      ////  stop, never a whole column of K elements made and read)
                      if (!reinterpret_cast<const col_st_t&>(col_k).nico_holds_an_operation()) {
                        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri_low", static_cast<long>(K));
                      }
                      const v_t d_k = ::nico::auto_chunking::element_of_a_held_vector(col_k, k);
                      v_t b_k;
                      if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value) {
                        b_k = b_held ? ::nico::auto_chunking::element_of_a_held_vector(b_col, k) : b.coeff(k);
                      } else {
                        b_k = v_t(b.coeff(k));
                      }
                      v_t s_k = has_prev ? dot_product(col_k, x_pad) : v_t(0.0);
                      for (Eigen::Index q = k + 1; q <= k_hi; q++) {
                        s_k += ::nico::auto_chunking::element_of_a_held_vector(col_k, q) * chunk_v.coeff(q - k_lo);
                      }
                      const v_t x_k = (b_k - s_k) / d_k;
                      chunk_v.coeffRef(k - k_lo) = x_k;
                    }
                    acc = append_row(chunk_v, acc);
                  }
                  vec_t out_col = head(acc, static_cast<int>(K));
                  if (reinterpret_cast<const col_st_t&>(out_col).nico_holds_an_operation()) {
                    return nico_plain_of_the_call(transpose(out_col));
                  }
                }
              }
            }
          }
          return nico_plain_of_the_call(multiply(b, mdivide_left_tri_low(A)));
        }
      }
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)) {
        const Eigen::Index n_rows = b.rows();
        const Eigen::Index n_cols = b.cols();
        bool b_in_cols = false;
        bool b_in_rows = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& bst = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(b);
          b_in_cols = bst.nico_in_columns();
          b_in_rows = bst.nico_in_rows();
        }
        bool a_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& ast = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(A);
          a_held = ast.nico_in_columns() || ast.nico_in_rows();
        }
        const bool b_chunked = (!b_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) || b_in_cols)
                                && ::nico::auto_chunking::buffer_can_wait(n_rows)
                                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows)));
        if (::nico::auto_chunking::more_than_one_chunk()
            && n_rows > 0 && n_cols > 0
            && A.rows() == n_cols && A.cols() == n_cols) {
          if (b_in_rows && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))) {
            using vec_t = Eigen::Matrix<v_t, -1, 1>;
            using mat_t = Eigen::Matrix<v_t, -1, -1>;
            using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
            using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            bool nico_out_init = false;
            bool all_ok = true;
            for (Eigen::Index i = 0; i < n_rows; i++) {
              vec_t row_arg = to_vector(row(b, static_cast<size_t>(i + 1)));
              Eigen::Matrix<v_t, 1, -1> rv_res = mdivide_right_tri_low(transpose(row_arg), A);
              vec_t col_res = to_vector(rv_res);
              if (!reinterpret_cast<const col_st_t&>(col_res).nico_holds_an_operation()) {
                all_ok = false;
                break;
              }
              if (!nico_out_init) {
                out_st.nico_wait_in_rows(n_rows, n_cols);
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_res).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_ok && nico_out_init) {
              return nico_plain_of_the_call(std::move(out));
            }
          }
          if (b_chunked || a_held) {
            return mdivide_right_tri<Eigen::Lower>(b, A);
          }
        }
      }
      internal::mdivide_right_tri_low_prewhole(A);
      internal::mdivide_right_tri_low_prewhole(b);
      //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri_low", nico_elements);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_tri_low", nico_elements);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
