#ifndef STAN_MATH_REV_FUN_CUMULATIVE_SUM_HPP
#define STAN_MATH_REV_FUN_CUMULATIVE_SUM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cumulative_sum_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stdexcept>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/fun/cumulative_sum.hpp>
#include <vector>
#include <numeric>
#include <functional>

namespace stan {
namespace math {

/**
 * Return the cumulative sum of the specified vector.
 *
 * The cumulative sum is of the same type as the input and
 * has values defined by
 *
 * \code x(0), x(1) + x(2), ..., x(1) + , ..., + x(x.size()-1) @endcode
 *
 * @tparam EigVec type derived from `Eigen::EigenBase` or a `var_value<T>` with
 *  `T` deriving from `Eigen::EigenBase` with one compile time dimension
 *   equal to 1
 *
 * @param x Vector of values.
 * @return Cumulative sum of values.
 */
template <typename EigVec, require_rev_vector_t<EigVec>* = nullptr>
inline auto cumulative_sum(const EigVec& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/cumulative_sum.hpp: more than min(50, chunk_size) elements during an
  ////  evaluation; a plain column of vars read by chunks, or a var_value vector; the result's values and adjoints in the
  ////  store of the evaluation made once, the rows cut by the calculator)
  if constexpr (is_var_matrix<EigVec>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
      return ::nico::chunked_functions::cumulative_sum_of_a_var_value_by_chunks(x);
    }
  //// (cut RV1: a row of vars too, the same gate and route, read through OP1's held-row tests; its result is the
  ////  row's plain type)
  } else if constexpr (std::is_same<std::decay_t<EigVec>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                       || std::is_same<std::decay_t<EigVec>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    //// (agent 031, 25 Nov: the recipe's gate, the elements against min(50, chunk_size) and the column read by chunks)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x)) {
      return ::nico::chunked_functions::cumulative_sum_by_chunks(x);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; cut SB6
  ////  (2), cdb946f3's 06:1x ruling: the stop is the lambda's first statement, so the engine's every_call route after
  ////  the lambda is reached first)
  auto nico_body_of_the_call = [&]() {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cumulative_sum", static_cast<long>(x.size()));
#endif

  arena_t<EigVec> x_arena(x);
  using return_t = return_var_matrix_t<EigVec>;
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (NicoStan, 25 Nov: the old fixed 32-row block, with its whole arena results made in the call, is removed; the
  ////  result is itself a whole container, so above min(50, chunk_size) during an evaluation a named error, never
  ////  Stan's whole-size body, his rules B03 / G04; a call the engine takes (every_call_is_taken below) never reaches
  ////  here. The copy of this file before the edit is in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
    throw std::domain_error(
        "auto-chunking: cumulative_sum of more than min(50, chunk_size) elements cannot run by chunks yet");
  }
#endif
  arena_t<return_t> res = cumulative_sum(x_arena.val()).eval();
  if (unlikely(x.size() == 0)) {
    return return_t(res);
  }
  reverse_pass_callback([x_arena, res]() mutable {
    for (Eigen::Index i = x_arena.size() - 1; i > 0; --i) {
      x_arena.adj().coeffRef(i) += res.adj().coeffRef(i);
      res.adj().coeffRef(i - 1) += res.adj().coeffRef(i);
    }
    x_arena.adj().coeffRef(0) += res.adj().coeffRef(0);
  });
  return return_t(res);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cumulative_sum>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_cumulative_sum, false>(
          [](const auto&... nico_a) { return cumulative_sum(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return cumulative_sum(nico_a...); }(x));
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
