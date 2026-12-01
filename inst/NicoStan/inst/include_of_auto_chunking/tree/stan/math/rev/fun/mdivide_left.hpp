#ifndef STAN_MATH_REV_FUN_MDIVIDE_LEFT_HPP
#define STAN_MATH_REV_FUN_MDIVIDE_LEFT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>  //// (withdrawn 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/solve_of_a_column_through_a_factor_held_once_declared.hpp>
#include <array>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/rev/core/chainable_object.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/mdivide_left.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/rev/fun/inverse.hpp>
#include <stan/math/rev/fun/multiply.hpp>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Return the solution `X` of `AX = B`.
 *
 * A must be a square matrix, but B can be a matrix or a vector
 *
 * @tparam T1 type of first matrix
 * @tparam T2 type of second matrix
 *
 * @param[in] A square matrix
 * @param[in] B right hand side
 * @return solution of AX = B
 */
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {
template <typename MatA>
inline bool mdivide_left_lu_factor_k7(const MatA& A_val, Eigen::Index K,
                                      std::array<double, 48>& lu,
                                      std::array<int, 7>& piv,
                                      std::array<double, 7>& inv_diag) {
  if (K * K > 48) {
    return false;
  }
  for (Eigen::Index c = 0; c < K; c++) {
    piv[c] = static_cast<int>(c);
    for (Eigen::Index r = 0; r < K; r++) {
      lu[r + c * K] = A_val.coeff(r, c);
    }
  }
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
      return false;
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
    const double inv_d = 1.0 / lu[k + k * K];
    inv_diag[k] = inv_d;
    for (Eigen::Index r = k + 1; r < K; r++) {
      const double mult = lu[r + k * K] * inv_d;
      lu[r + k * K] = mult;
      for (Eigen::Index c = k + 1; c < K; c++) {
        lu[r + c * K] -= mult * lu[k + c * K];
      }
    }
  }
  return true;
}

inline void mdivide_left_lu_solve_t_col(const std::array<double, 48>& lu,
                                        const std::array<int, 7>& piv,
                                        const std::array<double, 7>& inv_diag,
                                        Eigen::Index K, const double* g,
                                        double* y) {
  double z[7];
  for (Eigen::Index r = 0; r < K; r++) {
    double s = g[r];
    for (Eigen::Index k = 0; k < r; k++) {
      s -= lu[k + r * K] * z[k];
    }
    z[r] = s * inv_diag[r];
  }
  for (Eigen::Index r = K - 1; r >= 0; --r) {
    double s = z[r];
    for (Eigen::Index k = r + 1; k < K; k++) {
      s -= lu[k + r * K] * z[k];
    }
    z[r] = s;
  }
  for (Eigen::Index i = 0; i < K; i++) {
    y[piv[i]] = z[i];
  }
}
}  // namespace internal
#endif
template <typename T1, typename T2, require_all_matrix_t<T1, T2>* = nullptr,
          require_any_st_var<T1, T2>* = nullptr>
inline auto mdivide_left(const T1& A, const T2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix or right-hand side, A or B of min(49, chunk_size) elements or more: X = A^{-1} B by blocks of columns
  ////  of B at the calculator's chunk size, A^{-1} from Eigen's own partial-pivot LU run in place in the store a block of
  ////  columns at a time, X and the reverse's blocks in the store of the evaluation,
  ////  functions/matrix_functions_run_by_chunks.hpp; Stan's own reverse adjB = A^{-T} adjX, adjA -= adjB X^T; Stan's own
  ////  checks first; the old fixed 32-column blocks with whole arena results are gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  //// (WITHDRAWN 25 Nov, commented out: the Codex oversight chat failed this design (a whole factorisation in one
  ////  workspace block is still unchunked maths, and stock's mdivide_left is Householder QR, not a pivoted LU); the named
  ////  error below runs until a design trace passes review, /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
  if constexpr (::nico::chunked_functions::both_are_operands_of_a_matrix_function<T1, T2>()) {
    if (A.size() > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
      check_square("mdivide_left", "A", A);
      check_multiplicable("mdivide_left", "A", A, "B", B);
      return ::nico::chunked_functions::left_division_by_chunks(A, B, ::nico::chunked_functions::general_square_matrix);
    }
  }
#endif
  //// (agent 089, 25 Nov: a plain matrix A (vars or numbers) and a plain column b (vars or numbers), not both numbers:
  ////  stock's checks, then Eigen's own Householder QR of A in place in a block of the storage made once and the column
  ////  solved through it by blocks of the calculator's chunk length, Stan's own reverse through the same held factor,
  ////  functions/solve_of_a_column_through_a_factor_held_once.hpp)
  ////  (A may be any Eigen object of vars or numbers, a transpose included, as prim/fun/mdivide_right.hpp passes it: its
  ////  elements are read through matrix_operand_of / fill_the_elements_of, element k in column-major order)
  if constexpr (is_eigen<std::decay_t<T1>>::value
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<var, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                    //// (cut MG1: stanc's data column, read in place as a plain one; MG1 b: the const Map too)
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
    if constexpr ((std::is_same<typename std::decay_t<T1>::Scalar, var>::value
                   || (std::is_same<typename std::decay_t<T1>::Scalar, double>::value
                       && std::is_same<std::decay_t<T2>, Eigen::Matrix<var, -1, 1>>::value))
                  && std::decay_t<T1>::ColsAtCompileTime == -1 && std::decay_t<T1>::RowsAtCompileTime == -1) {
      if (A.size() > 0
          && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))
          && ::nico::chunked_functions::rows_are_read_by_chunks(B)) {
        return ::nico::chunked_functions::mdivide_left_by_chunks<Eigen::Matrix<var, -1, 1>>(A, B);
      }
    }
  }
  //// (cut MDL1: a var_value operand (A a var_value, plain or Map of a matrix of numbers; B a var_value, plain or Map of a
  ////  column of numbers), B one column: the column route above through the Householder QR held once, its result a
  ////  var_value over the solve's two stores, stock's ret_type; stock's check_square and check_multiplicable inside it)
  if constexpr (is_var_matrix<T1>::value || is_var_matrix<T2>::value) {
    //// (cut MDL1 b, 849593e4's catch on MSV1: the const Map too)
    constexpr bool nico_A_is_read_in_place = std::is_same<std::decay_t<T1>, plain_type_t<std::decay_t<T1>>>::value
                                             || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, -1>>>::value
                                             || std::is_same<std::decay_t<T1>, Eigen::Map<const Eigen::Matrix<double, -1, -1>>>::value;
    constexpr bool nico_B_is_read_in_place = std::is_same<std::decay_t<T2>, plain_type_t<std::decay_t<T2>>>::value
                                             || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                                             || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value;
    if constexpr (nico_A_is_read_in_place && nico_B_is_read_in_place) {
      if (A.size() > 0 && B.cols() == 1
          && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
        return ::nico::chunked_functions::mdivide_left_by_chunks<var_value<plain_type_t<decltype(value_of(A) * value_of(B))>>>(A, B);
      }
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  auto nico_body_of_the_call = [&]() {
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "mdivide_left", static_cast<long>(A.size() > B.size() ? A.size() : B.size()));
#endif

  using ret_val_type = plain_type_t<decltype(value_of(A) * value_of(B))>;
  using ret_type = promote_var_matrix_t<ret_val_type, T1, T2>;

  check_square("mdivide_left", "A", A);
  check_multiplicable("mdivide_left", "A", A, "B", B);

  if (A.size() == 0) {
    return ret_type(ret_val_type(0, B.cols()));
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (any other operand, a matrix of vars, of min(49, chunk_size) elements or more: no route runs it chunk by chunk yet, so it
  ////  stops naming the call, never Stan's whole-size body during sampling, rules B03 / G04)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() > B.size() ? A.size() : B.size()))) {
    throw std::domain_error(
        "auto-chunking: mdivide_left of a matrix of vars of min(49, chunk_size) elements or more cannot run by chunks yet");
  }
#endif
  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<var, T2>> arena_B = B;

    auto hqr_A_ptr = make_chainable_ptr(arena_A.val().householderQr());
    arena_t<ret_type> res = hqr_A_ptr->solve(arena_B.val());
    reverse_pass_callback([arena_A, arena_B, hqr_A_ptr, res]() mutable {
      promote_scalar_t<double, T2> adjB
          = hqr_A_ptr->householderQ()
            * hqr_A_ptr->matrixQR()
                  .template triangularView<Eigen::Upper>()
                  .transpose()
                  .solve(res.adj());
      arena_A.adj() -= adjB * res.val_op().transpose();
      arena_B.adj() += adjB;
    });

    return ret_type(res);
  } else if (!is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T2>> arena_B = B;

    auto hqr_A_ptr = make_chainable_ptr(value_of(A).householderQr());
    arena_t<ret_type> res = hqr_A_ptr->solve(arena_B.val());
    reverse_pass_callback([arena_B, hqr_A_ptr, res]() mutable {
      arena_B.adj() += hqr_A_ptr->householderQ()
                       * hqr_A_ptr->matrixQR()
                             .template triangularView<Eigen::Upper>()
                             .transpose()
                             .solve(res.adj());
    });
    return ret_type(res);
  } else {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;

    auto hqr_A_ptr = make_chainable_ptr(arena_A.val().householderQr());
    arena_t<ret_type> res = hqr_A_ptr->solve(value_of(B));
    reverse_pass_callback([arena_A, hqr_A_ptr, res]() mutable {
      arena_A.adj() -= hqr_A_ptr->householderQ()
                       * hqr_A_ptr->matrixQR()
                             .template triangularView<Eigen::Upper>()
                             .transpose()
                             .solve(res.adj())
                       * res.val_op().transpose();
    });
    return ret_type(res);
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mdivide_left, false>(
          [](const auto&... nico_a) { return mdivide_left(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mdivide_left(nico_a...); }(A, B));
    } else {
      if constexpr (std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, -1>>::value)
                    && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                        || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, -1>>::value)) {
        //// (COMMENTED OUT 25 Nov, the Codex Stan Math review, refs -02 / -03: this small path, multiply(inverse(A), B)
        ////  for A up to 7 x 7 with a wide or held B, was reached through the dispatcher above before the named stop in
        ////  the body; with it under #if 0 every large mdivide_left call reaches the named stop)
#if 0
        auto nico_is_held = [](const auto& obj) -> bool {
          using Obj = std::decay_t<decltype(obj)>;
          if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_holds_an_operation() || st.nico_is_a_nuisance_row() || st.nico_waits();
          } else if constexpr (std::is_same<Obj, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
            using st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
            const auto& st = reinterpret_cast<const st_t&>(obj);
            return st.nico_in_columns() || st.nico_in_rows();
          } else {
            return false;
          }
        };
        if (A.rows() == A.cols() && A.cols() == B.rows() && A.rows() > 0 && A.rows() <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(A.rows() * A.rows())) && B.cols() > 0
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(B.cols())) || nico_is_held(A) || nico_is_held(B))
            && ::nico::auto_chunking::buffer_can_wait(B.cols())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(B.cols()))) {
          return stan::math::multiply(stan::math::inverse(A), B);
        }
#endif
      }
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
