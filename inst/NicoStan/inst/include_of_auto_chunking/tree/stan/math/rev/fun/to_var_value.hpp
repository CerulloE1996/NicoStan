#ifndef STAN_MATH_REV_FUN_TO_VAR_VALUE_HPP
#define STAN_MATH_REV_FUN_TO_VAR_VALUE_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/to_var_value_declared.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Converts an Eigen matrix (or vector or row_vector) or expression of `var`s
 * into `var_value`. Adjoint is propagated back to argument in the reverse
 * pass.
 *
 * @tparam T type of the input
 * @param a matrix to convert
 */
template <typename T, require_eigen_vt<is_var, T>* = nullptr>
inline var_value<
    Eigen::Matrix<double, T::RowsAtCompileTime, T::ColsAtCompileTime>>
to_var_value(const T& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 088, 25 Nov: a plain column, row vector or matrix of vars bigger than min(50, chunk_size): the result's values
  ////  and adjoints in the store of the evaluation, a's adjoints added chunk by chunk, functions/to_var_value.hpp)
  if constexpr (std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::to_var_value_runs_by_chunks(a)) {
      return ::nico::chunked_functions::to_var_value_by_chunks(a);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_var_value", static_cast<long>(a.size()));
#endif
  arena_matrix<plain_type_t<T>> a_arena = a;
  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
  ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value matrix's result is itself a whole container,
  ////  so above min(50, chunk_size) it stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: to_var_value of vars bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(a_arena.size()));
#endif
  var_value<promote_scalar_t<double, T>> res(a_arena.val());
  reverse_pass_callback(
      [res, a_arena]() mutable { a_arena.adj() += res.adj(); });
  return res;
}

/**
 * This is a no-op for var_values.
 *
 * @tparam T type of the input
 * @param a matrix to convert
 */
template <typename T, require_var_t<T>* = nullptr>
inline T to_var_value(T&& a) {
  return std::forward<T>(a);
}

/**
 * Convert the elements of the `std::vector` input to `var_value` types
 * if possible
 *
 * @tparam T type of elemnts of the input vector
 * @param a std::vector of elements to convert
 */
template <typename T>
inline auto to_var_value(const std::vector<T>& a) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 088, 25 Nov: the array of results is itself a container of a.size() var_values; each element's own
  ////  to_var_value takes its route above; an array bigger than min(50, chunk_size) stops with the error naming it)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_var_value", static_cast<long>(a.size()));
#endif
  std::vector<decltype(to_var_value(std::declval<T>()))> out;
  out.reserve(a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    out.emplace_back(to_var_value(a[i]));
  }
  return out;
}

}  // namespace math
}  // namespace stan

#endif
