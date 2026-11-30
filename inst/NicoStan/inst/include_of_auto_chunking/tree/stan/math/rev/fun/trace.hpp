#ifndef STAN_MATH_REV_FUN_TRACE_HPP
#define STAN_MATH_REV_FUN_TRACE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <algorithm>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/trace.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#endif

namespace stan {
namespace math {

/**
 * Returns the trace of the specified matrix.  The trace
 * is defined as the sum of the elements on the diagonal.
 * The matrix is not required to be square.  Returns 0 if
 * matrix is empty.
 *
 * @tparam T type of the elements in the matrix
 * @param[in] m Specified matrix.
 * @return Trace of the matrix.
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline auto trace(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/trace.hpp: a plain matrix of vars of more than min(50, chunk_size)
  ////  elements that the engine does not hold in columns or rows; a held one goes to the engine's route below)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
    const auto& nico_st = reinterpret_cast<const mat_st_t&>(m);
    if (m.rows() > 0 && m.cols() > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && !nico_st.nico_in_columns() && !nico_st.nico_in_rows()) {
      return ::nico::chunked_functions::trace_by_chunks(m);
    }
  }
  //// (open rows batch 1, 25 Nov: a plain var_value matrix of more than min(50, chunk_size) elements, its diagonal read
  ////  where the var_value keeps it, functions/trace.hpp)
  if constexpr (is_var_matrix<T>::value) {
    if constexpr (std::is_same<typename std::decay_t<T>::value_type,
                               plain_type_t<typename std::decay_t<T>::value_type>>::value) {
      if (m.rows() > 0 && m.cols() > 0 && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))) {
        return ::nico::chunked_functions::trace_of_a_var_value_by_chunks(m);
      }
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif

  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov; the file
  ////  before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov. No fallback, his rules
  ////  B03 / G04: what reaches Stan's own body below bigger than min(50, chunk_size) stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: trace of a var_value matrix (or of a matrix of vars no route takes) bigger than "
      "min(50, chunk_size) cannot run by chunks yet", static_cast<long>(m.size()));
#endif
  arena_t<T> arena_m = m;

  return make_callback_var(arena_m.val_op().trace(),
                           [arena_m](const auto& vi) mutable {
                             arena_m.adj().diagonal().array() += vi.adj();
                           });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_trace, false>(
          [](const auto&... nico_a) { return trace(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return trace(nico_a...); }(m));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using mat_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>;
        const Eigen::Index R = m.rows();
        const Eigen::Index C = m.cols();
        const Eigen::Index k_dim = (R < C) ? R : C;
        if (k_dim > 0) {
          if (::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))
              && reinterpret_cast<const mat_st_t&>(m).nico_in_columns()) {
            stan::math::var tr(0.0);
            for (Eigen::Index i = 0; i < k_dim; i++) {
              const auto ci = stan::math::col(m, static_cast<int>(i + 1));
              if (::nico::auto_chunking::element_is_the_engines(ci)) {
                tr += ::nico::auto_chunking::element_of_a_held_vector(ci, i);
              } else {
                tr += ci.coeff(i);
              }
            }
            return tr;
          } else if (::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                     && reinterpret_cast<const mat_st_t&>(m).nico_in_rows()) {
            stan::math::var tr(0.0);
            for (Eigen::Index i = 0; i < k_dim; i++) {
              const auto ri = stan::math::to_vector(stan::math::row(m, static_cast<int>(i + 1)));
              if (::nico::auto_chunking::element_is_the_engines(ri)) {
                tr += ::nico::auto_chunking::element_of_a_held_vector(ri, i);
              } else {
                tr += ri.coeff(i);
              }
            }
            return tr;
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(m)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("trace", ncf::elements_of_an_operand(m));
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
