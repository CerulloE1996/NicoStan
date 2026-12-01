#ifndef STAN_MATH_REV_FUN_APPEND_COL_HPP
#define STAN_MATH_REV_FUN_APPEND_COL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#include <stdexcept>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/append_col.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Return the result of appending the second argument matrix after the
 * first argument matrix, that is, putting them side by side, with
 * the first matrix followed by the second matrix.
 *
 * Given input types result in following outputs:
 * (matrix, matrix) -> matrix,
 * (matrix, vector) -> matrix,
 * (vector, matrix) -> matrix,
 * (vector, vector) -> matrix,
 * (row vector, row vector) -> row_vector.
 *
 * @tparam T1 A `var_value` with inner matrix type.
 * @tparam T1 A `var_value` with inner matrix type.
 *
 * @param A First matrix.
 * @param B Second matrix.
 * @return Result of appending the first matrix followed by the
 * second matrix side by side.
 */
template <typename T1, typename T2, require_any_var_matrix_t<T1, T2>* = nullptr>
inline auto append_col(const T1& A, const T2& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): the stop first, before stock's arena copies of A and B, counting the result's A and B together)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("append_col", static_cast<long>(A.size() + B.size()));
#endif

  check_size_match("append_col", "columns of A", A.rows(), "columns of B",
                   B.rows());
  if (!is_constant<T1>::value && !is_constant<T2>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
#ifdef NICOSTAN_AUTO_CHUNKING
    //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never
    ////  Stan's whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole
    ////  arena results is gone (25 Nov), here and in the four branches below; the copy of this file before the edit is
    ////  in /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_A.size() + arena_B.size()))) {
      throw std::domain_error(
          "auto-chunking: append_col of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    return make_callback_var(
        append_col(value_of(arena_A), value_of(arena_B)),
        [arena_A, arena_B](auto& vi) mutable {
          arena_A.adj() += vi.adj().leftCols(arena_A.cols());
          arena_B.adj() += vi.adj().rightCols(arena_B.cols());
        });
  } else if (!is_constant<T1>::value) {
    arena_t<promote_scalar_t<var, T1>> arena_A = A;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_A.size() + B.size()))) {
      throw std::domain_error(
          "auto-chunking: append_col of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    return make_callback_var(append_col(value_of(arena_A), value_of(B)),
                             [arena_A](auto& vi) mutable {
                               arena_A.adj()
                                   += vi.adj().leftCols(arena_A.cols());
                             });
  } else {
    arena_t<promote_scalar_t<var, T2>> arena_B = B;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() + arena_B.size()))) {
      throw std::domain_error(
          "auto-chunking: append_col of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    return make_callback_var(append_col(value_of(A), value_of(arena_B)),
                             [arena_B](auto& vi) mutable {
                               arena_B.adj()
                                   += vi.adj().rightCols(arena_B.cols());
                             });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (chunk by chunk in its own file, functions/append_col.hpp: more than min(50, chunk_size) elements during an
  ////  evaluation; the result's values and adjoints in the store of the evaluation made once, the elements cut by the
  ////  calculator; the result's type Stan's own body's; Stan's own check first)
  if constexpr (::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<T1>::value
                && ::nico::chunked_functions::is_a_matrix_operand_read_by_chunks<T2>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() + B.size()))) {
      check_size_match("append_col", "columns of A", A.rows(), "columns of B",
                       B.rows());
      using nico_result_of_stans_body = std::decay_t<decltype(nico_body_of_the_call())>;
      return ::nico::chunked_functions::append_col_of_matrices_by_chunks<
          typename nico_result_of_stans_body::value_type>(A, B);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col, false>(
          [](const auto&... nico_a) { return append_col(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_col(nico_a...); }(A, B));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the result of stacking an scalar on top of the
 * a row vector, with the result being a row vector.
 *
 * This function applies to (scalar, row vector) and returns a
 * row vector.
 *
 * @tparam Scal type of the scalar
 * @tparam RowVec A `var_value` with an inner type of row vector.
 *
 * @param A scalar.
 * @param B row vector.
 * @return Result of stacking the scalar on top of the row vector.
 */
template <typename Scal, typename RowVec,
          require_stan_scalar_t<Scal>* = nullptr,
          require_t<is_eigen_row_vector<RowVec>>* = nullptr>
inline auto append_col(const Scal& A, const var_value<RowVec>& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  if (!is_constant<Scal>::value && !is_constant<RowVec>::value) {
    var arena_A = A;
#ifdef NICOSTAN_AUTO_CHUNKING
    var_value<RowVec> arena_B = B;
#else
    arena_t<promote_scalar_t<var, RowVec>> arena_B = B;
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_B.size() + 1))) {
      throw std::domain_error(
          "auto-chunking: append_col of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    return make_callback_var(append_col(value_of(arena_A), value_of(arena_B)),
                             [arena_A, arena_B](auto& vi) mutable {
                               arena_A.adj() += vi.adj().coeff(0);
                               arena_B.adj() += vi.adj().tail(arena_B.size());
                             });
  } else if (!is_constant<Scal>::value) {
    var arena_A = A;
    return make_callback_var(
        append_col(value_of(arena_A), value_of(B)),
        [arena_A](auto& vi) mutable { arena_A.adj() += vi.adj().coeff(0); });
  } else {
#ifdef NICOSTAN_AUTO_CHUNKING
    var_value<RowVec> arena_B = B;
#else
    arena_t<promote_scalar_t<var, RowVec>> arena_B = B;
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_B.size() + 1))) {
      throw std::domain_error(
          "auto-chunking: append_col of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    return make_callback_var(append_col(value_of(A), value_of(arena_B)),
                             [arena_B](auto& vi) mutable {
                               arena_B.adj() += vi.adj().tail(arena_B.size());
                             });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (cut AR1: the scalar read in place as a one-element matrix, a Map of it, nothing made; then the two matrices'
  ////  route, functions/append_col.hpp, its result's type Stan's own body's; stock's overload has no checks)
  if constexpr (std::is_same<Scal, double>::value || std::is_same<Scal, stan::math::var>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(B.size() + 1))) {
      const Eigen::Map<const Eigen::Matrix<Scal, 1, 1>> nico_A_as_one_element(&A);
      return ::nico::chunked_functions::append_col_of_matrices_by_chunks<
          typename std::decay_t<decltype(nico_body_of_the_call())>::value_type>(nico_A_as_one_element, B);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col, false>(
          [](const auto&... nico_a) { return append_col(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_col(nico_a...); }(A, B));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the result of stacking a row vector on top of the
 * an scalar, with the result being a row vector.
 *
 * This function applies to (row vector, scalar) and returns a
 * row vector.
 *
 * @tparam RowVec A `var_value` with an inner type of row vector.
 * @tparam Scal type of the scalar
 *
 * @param A row vector.
 * @param B scalar.
 * @return Result of stacking the row vector on top of the scalar.
 */
template <typename RowVec, typename Scal,
          require_t<is_eigen_row_vector<RowVec>>* = nullptr,
          require_stan_scalar_t<Scal>* = nullptr>
inline auto append_col(const var_value<RowVec>& A, const Scal& B) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  if (!is_constant<RowVec>::value && !is_constant<Scal>::value) {
#ifdef NICOSTAN_AUTO_CHUNKING
    var_value<RowVec> arena_A = A;
#else
    arena_t<promote_scalar_t<var, RowVec>> arena_A = A;
#endif
    var arena_B = B;
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_A.size() + 1))) {
      throw std::domain_error(
          "auto-chunking: append_col of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    return make_callback_var(append_col(value_of(arena_A), value_of(arena_B)),
                             [arena_A, arena_B](auto& vi) mutable {
                               arena_A.adj() += vi.adj().head(arena_A.size());
                               arena_B.adj()
                                   += vi.adj().coeff(vi.adj().size() - 1);
                             });
  } else if (!is_constant<RowVec>::value) {
#ifdef NICOSTAN_AUTO_CHUNKING
    var_value<RowVec> arena_A = A;
#else
    arena_t<promote_scalar_t<var, RowVec>> arena_A = A;
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(arena_A.size() + 1))) {
      throw std::domain_error(
          "auto-chunking: append_col of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
    }
#endif
    return make_callback_var(append_col(value_of(arena_A), value_of(B)),
                             [arena_A](auto& vi) mutable {
                               arena_A.adj() += vi.adj().head(arena_A.size());
                             });
  } else {
    var arena_B = B;
    return make_callback_var(append_col(value_of(A), value_of(arena_B)),
                             [arena_B](auto& vi) mutable {
                               arena_B.adj()
                                   += vi.adj().coeff(vi.adj().size() - 1);
                             });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  //// (cut AR1: the scalar read in place as a one-element matrix, a Map of it, nothing made, right of the row; then the
  ////  two matrices' route, functions/append_col.hpp, its result's type Stan's own body's; stock's overload has no checks)
  if constexpr (std::is_same<Scal, double>::value || std::is_same<Scal, stan::math::var>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(A.size() + 1))) {
      const Eigen::Map<const Eigen::Matrix<Scal, 1, 1>> nico_B_as_one_element(&B);
      return ::nico::chunked_functions::append_col_of_matrices_by_chunks<
          typename std::decay_t<decltype(nico_body_of_the_call())>::value_type>(A, nico_B_as_one_element);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(A), decltype(B)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col>(A, B)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_append_col, false>(
          [](const auto&... nico_a) { return append_col(nico_a...); }, A, B);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(A), decltype(B)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return append_col(nico_a...); }(A, B));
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
