#ifndef STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_SPD_HPP
#define STAN_MATH_PRIM_FUN_MDIVIDE_RIGHT_SPD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mdivide_right_spd_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <utility>
#include <stan/math/prim/fun/min.hpp>
#include <cmath>
#include <stan/math/prim/fun/inverse_spd.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/mdivide_left_spd.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/prim/fun/to_ref.hpp>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

//// -------------------------------------------------------------------------------------
inline void mdivide_right_spd_check_held_symmetric(
    const Eigen::Matrix<stan::math::var_value<double>, -1, -1>& a_mat) {

      const Eigen::Index k_dim = a_mat.rows();
      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& a_st
          = reinterpret_cast<
                const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(a_mat);
      const bool a_in_cols_gp = a_st.nico_in_columns()
          && a_mat.cols() > 0
          && (a_st.nico_operation_of_the_column(0)
              & (static_cast<std::uintptr_t>(1) << 50)) != 0;
      if (a_in_cols_gp) {
            return;
      }
      const bool a_in_rows = a_st.nico_in_rows();
      const Eigen::Matrix<stan::math::var_value<double>, -1, -1> a_cols
          = a_in_rows ? stan::math::transpose(a_mat) : a_mat;
      const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& a_cols_st
          = reinterpret_cast<
                const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(a_cols);
      const auto max_abs_val = [](const auto& v_in) -> double {
            const double hi = std::fabs(stan::math::max(v_in).val());
            const double lo = std::fabs(stan::math::min(v_in).val());
            return (hi > lo) ? hi : lo;
      };
      const Eigen::Index s_seed = std::max<Eigen::Index>(
          static_cast<Eigen::Index>(65),
          k_dim);
      const Eigen::Matrix<stan::math::var_value<double>, -1, 1> z_seed
          = stan::math::rep_vector(
                stan::math::var_value<double>(0.0),
                static_cast<int>(s_seed));
      double asym = 0.0;
      if (reinterpret_cast<
              const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
              z_seed).nico_holds_an_operation()) {
            for (Eigen::Index j = 0; j < k_dim; j++) {
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_j;
                  const std::uintptr_t h_col = a_cols_st.nico_operation_of_the_column(j);
                  ::nico::auto_chunking::operation_is_shared(h_col);
                  reinterpret_cast<
                      Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
                      col_j).nico_hold(
                          h_col,
                          k_dim);
                  Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_acc = z_seed;
                  for (Eigen::Index pos = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); pos < k_dim; pos += nico_piece) {
                        const Eigen::Index blk = (k_dim - pos < nico_piece) ? (k_dim - pos) : nico_piece;
                        //// (HV1: the tile's blk vars, at most min(48, chunk_size - 1), from the tape's arena, the
                        ////  chunk's own workspace, viewed by a Map; never a vector sized at run time)
                        Eigen::Map<Eigen::Matrix<stan::math::var_value<double>, -1, 1>> tile(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                        for (Eigen::Index q = 0; q < blk; q++) {
                              Eigen::Matrix<stan::math::var_value<double>, -1, 1> col_q;
                              const std::uintptr_t h_q
                                  = a_cols_st.nico_operation_of_the_column(pos + q);
                              ::nico::auto_chunking::operation_is_shared(h_q);
                              reinterpret_cast<
                                  Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(
                                  col_q).nico_hold(
                                      h_q,
                                      k_dim);
                              tile.coeffRef(q) = ::nico::auto_chunking::element_of_a_held_vector(
                                  col_q,
                                  j);
                        }
                        row_acc = stan::math::append_row(
                            row_acc,
                            tile);
                  }
                  const Eigen::Matrix<stan::math::var_value<double>, -1, 1> row_j_t
                      = stan::math::tail(
                            row_acc,
                            static_cast<int>(k_dim));
                  const double col_asym = max_abs_val(
                                              stan::math::subtract(
                                                  col_j,
                                                  row_j_t));
                  if (!(col_asym <= asym)) {
                        asym = col_asym;
                  }
            }
      } else {
            asym = max_abs_val(
                       stan::math::subtract(
                           a_mat,
                           stan::math::transpose(a_mat)));
      }
      if (!(asym <= 1e-8)) {
            Eigen::Matrix<double, 2, 2> bad;
            bad(
                0,
                0)
                = 0.0;
            bad(
                0,
                1)
                = asym;
            bad(
                1,
                0)
                = 0.0;
            bad(
                1,
                1)
                = 0.0;
            stan::math::check_symmetric(
                "mdivide_right_spd",
                "A",
                bad);
      }
      stan::math::check_not_nan(
          "mdivide_right_spd",
          "A",
          stan::math::sum(a_mat));
}

}  // namespace internal
#endif

/**
 * Returns the solution of the system xA=b where A is symmetric
 * positive definite.
 *
 * @tparam EigMat1 type of the right-hand side matrix or vector
 * @tparam EigMat2 type of the second matrix
 *
 * @param b right-hand side matrix or vector
 * @param A matrix
 * @return x = b A^-1, solution of the linear system.
 * @throws std::domain_error if A is not square or the rows of b don't
 * match the size of A.
 */
template <typename EigMat1, typename EigMat2,
          require_all_eigen_t<EigMat1, EigMat2>* = nullptr>
#ifdef NICOSTAN_AUTO_CHUNKING
//// (agent 101, 25 Nov: a result of numbers is a view of its numbers in the storage made once, as tcrossprod's and the
////  _rng results of numbers are, so no R x K matrix is made; a result of vars is stock's own type, the plain type of
////  b * A, Matrix<return_type_t, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime>)
inline ::nico::chunked_functions::result_of_rows_solved_t<
    plain_type_t<decltype(std::declval<const EigMat1&>() * std::declval<const EigMat2&>())>>
#else
inline Eigen::Matrix<return_type_t<EigMat1, EigMat2>,
                     EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime>
#endif
mdivide_right_spd(const EigMat1& b, const EigMat2& A) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<EigMat1, EigMat2>, EigMat1::RowsAtCompileTime, EigMat2::ColsAtCompileTime> {
#endif
  static constexpr const char* function = "mdivide_right_spd";
  check_multiplicable(function, "b", b, "A", A);
  const auto& A_ref = to_ref(A);
  check_symmetric(function, "A", A_ref);
  check_not_nan(function, "A", A_ref);
  if (A.size() == 0) {
    return {b.rows(), 0};
  }

  return mdivide_left_spd(A_ref, b.transpose()).transpose();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (agent 101, 25 Nov: the rows of b solved through A's LLT held once, functions/mdivide_right_spd.hpp)
  using nico_plain_of_the_result = std::decay_t<decltype(nico_body_of_the_call())>;
  const long nico_elements = ::nico::chunked_functions::elements_of_rows_solved(
      static_cast<long>(b.rows()), static_cast<long>(A.rows()));
  //// (a Map of a matrix of numbers, the form stanc gives data in, is read in place too, by matrix_operand_of)
  if constexpr ((::nico::chunked_functions::is_an_operand_of_rows_solved<EigMat1>()
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                 || std::is_same<std::decay_t<EigMat1>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value
                 //// (cut MG7: stanc's data row, read in place as the plain row is)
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
        && b.rows() > 0 && A.rows() > 0 && A.rows() == A.cols() && b.cols() == A.rows()) {
      return ::nico::chunked_functions::mdivide_right_spd_by_chunks<nico_plain_of_the_result>(b, A);
    }
  }
  if constexpr (std::is_same<return_type_t<EigMat1, EigMat2>, double>::value) {
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_spd", nico_elements);
    //// (fewer than min(49, chunk_size) elements, or no evaluation runs: Stan's own body, its result given in the storage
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
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_right_spd>(b, A)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_right_spd, false>(
          [](const auto&... nico_a) { return mdivide_right_spd(nico_a...); }, b, A);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(b), decltype(A)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_right_spd(nico_a...); }(b, A));
    } else {
      using v_t = return_type_t<EigMat1, EigMat2>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, 1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<v_t, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
        const Eigen::Index K = A.rows();
        bool b_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<v_t, 1, -1>>::value) {
          b_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(b).nico_holds_an_operation();
        }
        bool a_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<v_t, -1, -1>>::value) {
          const auto& ast = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(A);
          a_held = ast.nico_in_columns() || ast.nico_in_rows();
        }
        if (::nico::auto_chunking::more_than_one_chunk()
            && K > 0 && A.cols() == K && b.cols() == K && (b_held || a_held)) {
          if (a_held) {
            if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<v_t, -1, -1>>::value) {
              stan::math::internal::mdivide_right_spd_check_held_symmetric(A);
            }
          } else {
            check_symmetric("mdivide_right_spd", "A", A);
            check_not_nan("mdivide_right_spd", "A", A);
          }
          return nico_plain_of_the_call(transpose(mdivide_left_spd(A, transpose(b))));
        }
      }
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value)) {
        bool b_in_cols = false;
        bool b_in_rows = false;
        if constexpr (std::is_same<std::decay_t<EigMat1>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
          const auto& b_st = reinterpret_cast<const mat_st_t&>(b);
          b_in_cols = b_st.nico_in_columns();
          b_in_rows = b_st.nico_in_rows();
        }
        bool a_held = false;
        if constexpr (std::is_same<std::decay_t<EigMat2>,
                                   Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
          const auto& a_st = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(A);
          a_held = a_st.nico_in_columns() || a_st.nico_in_rows();
        }
        const bool b_chunked = (!b_in_rows && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(b.rows())) || b_in_cols)
                                && ::nico::auto_chunking::buffer_can_wait(b.rows())
                                && ::nico::auto_chunking::rows_are_cut(static_cast<long>(b.rows())));
        const bool a_chunked = (a_held && ::nico::auto_chunking::more_than_one_chunk());
        if (A.rows() == A.cols() && b.cols() == A.rows() && A.rows() > 0 && b.rows() > 0
            && (b_chunked || a_chunked || (b_in_rows && ::nico::auto_chunking::more_than_one_chunk()))) {
          if (a_held) {
            if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<v_t, -1, -1>>::value) {
              stan::math::internal::mdivide_right_spd_check_held_symmetric(A);
            }
          } else {
            check_symmetric("mdivide_right_spd", "A", A);
            check_not_nan("mdivide_right_spd", "A", A);
          }
          if (b_in_rows && !a_held && ::nico::auto_chunking::buffer_can_wait(A.rows())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(A.rows()))) {
            if constexpr (std::is_same<std::decay_t<EigMat2>, Eigen::Matrix<double, -1, -1>>::value) {
              using vec_t = Eigen::Matrix<v_t, -1, 1>;
              using mat_t = Eigen::Matrix<v_t, -1, -1>;
              using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
              using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
              const Eigen::Index R = b.rows();
              const Eigen::Index K = A.rows();
              mat_t out;
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              bool out_init = false;
              bool all_held = true;
              const auto& b_st_r = reinterpret_cast<const mat_st_t&>(b);
              for (Eigen::Index i = 0; i < R; i++) {
                const std::uintptr_t rh = b_st_r.nico_operation_of_the_row(i);
                vec_t b_row_i;
                ::nico::auto_chunking::operation_is_shared(rh);
                reinterpret_cast<col_st_t&>(b_row_i).nico_hold(rh, K);
                vec_t ri = mdivide_left_spd(A, b_row_i);
                if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                  all_held = false; break;
                }
                if (!out_init) { out_st.nico_wait_in_rows(R, K); out_init = true; }
                const std::uintptr_t h = reinterpret_cast<const col_st_t&>(ri).nico_operation();
                ::nico::auto_chunking::operation_is_shared(h);
                ::nico::auto_chunking::a_vector_holds_the_operation(h);
                out_st.nico_hold_the_row(i, h);
              }
              if (all_held && out_init) return out;
            }
          }
          return multiply(b, inverse_spd(A));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_spd", nico_elements);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mdivide_right_spd", nico_elements);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
