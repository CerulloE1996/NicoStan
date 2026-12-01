#ifndef STAN_MATH_REV_FUN_REP_MATRIX_HPP
#define STAN_MATH_REV_FUN_REP_MATRIX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rep_row_vector_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rep_matrix_var_vec_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/rep_matrix.hpp>

namespace stan {
namespace math {

/**
 * Impl of rep_matrix returning an `var_value<Eigen::Matrix>` with a var scalar
 * type.
 * @tparam Ret A `var_value` with inner Eigen type.
 * @tparam T A Scalar type.
 * @param x A Scalar whose values are propogated to all values in the return
 * matrix.
 * @param m Number or rows.
 * @param n Number of columns.
 */
template <typename Ret, typename T, require_var_matrix_t<Ret>* = nullptr,
          require_var_t<T>* = nullptr>
inline auto rep_matrix(const T& x, int m, int n) {
  check_nonnegative("rep_matrix", "rows", m);
  check_nonnegative("rep_matrix", "cols", n);
#ifdef NICOSTAN_AUTO_CHUNKING
  if (m > 0 && n > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m) * static_cast<long>(n))) {
    return ::nico::chunked_functions::rep_of_a_var_by_chunks<value_type_t<Ret>>(x, static_cast<long>(m), static_cast<long>(n));
  }
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix's result is itself a whole container,
  ////  so above min(50, chunk_size) it stops with the error naming it)
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: rep_matrix of a var into a var_value matrix bigger than min(50, chunk_size) cannot run by "
      "chunks yet", static_cast<long>(m) * static_cast<long>(n));
#endif
  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
  ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  return make_callback_var(
      value_type_t<Ret>::Constant(m, n, x.val()),
      [x](auto& rep) mutable { x.adj() += rep.adj().sum(); });
}

/**
 * Impl of rep_matrix returning a `var_value<Eigen::Matrix>` from a `var_value`
 * with an inner Eigen vector type.
 * @tparam Ret A `var_value` with inner Eigen dynamic matrix type.
 * @tparam Vec A `var_value` with an inner Eigen vector type.
 * @param x A `var_value` with inner Eigen vector type. For Row vectors the
 * values are replacated rowwise and for column vectors the values are
 * repliacated colwise.
 * @param n Number of rows or columns.
 */
template <typename Ret, typename Vec, require_var_matrix_t<Ret>* = nullptr,
          require_var_matrix_t<Vec>* = nullptr>
inline auto rep_matrix(const Vec& x, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix's result is itself a whole container,
  ////  so above min(50, chunk_size) it stops with the error naming it)
  if constexpr (is_row_vector<Vec>::value) {
    check_nonnegative("rep_matrix", "rows", n);
  } else {
    check_nonnegative("rep_matrix", "cols", n);
  }
  if (n > 0 && x.size() > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()) * static_cast<long>(n))) {
    return ::nico::chunked_functions::rep_var_vec_to_matrix_by_chunks<value_type_t<Ret>>(x, static_cast<long>(n));
  }
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: rep_matrix of a var_value vector bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(x.size()) * static_cast<long>(n));
#endif
  if (is_row_vector<Vec>::value) {
    check_nonnegative("rep_matrix", "rows", n);
    //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
    ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    return make_callback_var(x.val().replicate(n, 1), [x](auto& rep) mutable {
      x.adj() += rep.adj().colwise().sum();
    });
  } else {
    check_nonnegative("rep_matrix", "cols", n);
    //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
    ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
    return make_callback_var(x.val().replicate(1, n), [x](auto& rep) mutable {
      x.adj() += rep.adj().rowwise().sum();
    });
  }
}

}  // namespace math
}  // namespace stan

#endif
