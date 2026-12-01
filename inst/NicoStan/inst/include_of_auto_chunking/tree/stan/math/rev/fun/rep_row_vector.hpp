#ifndef STAN_MATH_REV_FUN_REP_ROW_VECTOR_HPP
#define STAN_MATH_REV_FUN_REP_ROW_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rep_row_vector_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/rep_row_vector.hpp>

namespace stan {
namespace math {

/**
 * Overload for `var_value<Vector>`.
 * @tparam T_ret The user supplied return type.
 * @tparam T A double or var type
 * @param x The type to be propogated through the new vector.
 * @param n The size of the new vector.
 */
template <typename T_ret, require_var_matrix_t<T_ret>* = nullptr,
          require_eigen_row_vector_t<value_type_t<T_ret>>* = nullptr>
inline auto rep_row_vector(var x, int n) {
  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
  ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: a var_value row vector's result is itself a whole
  ////  container, so above min(50, chunk_size) it stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut RP1: above min(48, chunk_size - 1), stock's lines below chunk by chunk, the result's values and adjoints in
  ////  the store of the evaluation made once, functions/rep_row_vector.hpp rep_of_a_var_by_chunks)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(n))) {
    return ::nico::chunked_functions::rep_of_a_var_by_chunks<value_type_t<T_ret>>(x, 1L, static_cast<long>(n));
  }
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: rep_row_vector of a var_value row vector bigger than min(50, chunk_size) cannot run by chunks "
      "yet", static_cast<long>(n));
#endif
  return make_callback_var(rep_row_vector(x.val(), n), [x](auto& vi) mutable {
    forward_as<var>(x).adj() += vi.adj().sum();
  });
}

}  // namespace math
}  // namespace stan

#endif
