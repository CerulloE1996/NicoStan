#ifndef STAN_MATH_REV_FUN_SOFTMAX_HPP
#define STAN_MATH_REV_FUN_SOFTMAX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_3.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <cmath>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/core/reverse_pass_callback.hpp>
#include <stan/math/rev/core/arena_matrix.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/softmax.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/divide.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/rev/fun/exp.hpp>
#include <stan/math/rev/fun/sum.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#endif
#include <tuple>
#include <vector>

namespace stan {
namespace math {

/**
 * Return the softmax of the specified Eigen vector.  Softmax is
 * guaranteed to return a simplex.
 *
 * @param alpha Unconstrained input vector.
 * @return Softmax of the input.
 * @throw std::domain_error If the input vector is size 0.
 */
template <typename Mat, require_rev_matrix_t<Mat>* = nullptr>
inline auto softmax(const Mat& alpha) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (open rows batch 1, 25 Nov: a column of vars or a var_value column of more than min(50, chunk_size) elements,
  ////  chunk by chunk, functions/softmax.hpp)
  if constexpr (std::is_same<std::decay_t<Mat>, Eigen::Matrix<var, -1, 1>>::value
                || std::is_same<std::decay_t<Mat>, var_value<Eigen::Matrix<double, -1, 1>>>::value) {
    if (::nico::chunked_functions::softmax_runs_by_chunks(alpha)) {
      return ::nico::chunked_functions::softmax_by_chunks<return_var_matrix_t<Mat>>(alpha);
    }
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("softmax", ::nico::chunked_functions::elements_of_an_operand(alpha));
#endif

  using mat_plain = plain_type_t<Mat>;
  using ret_type = return_var_matrix_t<Mat>;
  if (alpha.size() == 0) {
    return ret_type(alpha);
  }
  //// (the old route of a fixed width of 32, with stores of every row made in the call, removed 25 Nov: Stan's own
  ////  body below; the file before the edit: fixed_width_part_3_copies_of_the_32_files_before_the_edits_25_Nov)
  //// (corrected 25 Nov, no fallback, his rules B03 / G04: softmax's result is a whole vector; no chunked route of it
  ////  exists yet, so above min(50, chunk_size) it stops with the error naming it)
#ifdef NICOSTAN_AUTO_CHUNKING
  ::nico::chunked_functions::stop_when_it_cannot_run_by_chunks_yet(
      "auto-chunking: softmax of vars bigger than min(50, chunk_size) cannot run by chunks yet",
      static_cast<long>(alpha.size()));
#endif
  arena_t<mat_plain> alpha_arena = alpha;
  arena_t<Eigen::Matrix<double, -1, 1>> res_val = softmax(value_of(alpha_arena));
  arena_t<ret_type> res = res_val;

  reverse_pass_callback([res_val, res, alpha_arena]() mutable {
    const auto& res_adj = to_ref(res.adj());
    alpha_arena.adj()
        += -res_val * res_adj.dot(res_val) + res_val.cwiseProduct(res_adj);
  });

  return ret_type(res);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(alpha)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_softmax>(alpha)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_softmax, false>(
          [](const auto&... nico_a) { return softmax(nico_a...); }, alpha);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(alpha)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return softmax(nico_a...); }(alpha));
    } else {
      if constexpr (std::is_same<std::decay_t<Mat>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
        using col_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>;
        const auto& nico_st = reinterpret_cast<const col_st_t&>(alpha);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance() || nico_st.nico_waits();
        if (alpha.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(alpha.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(alpha.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(alpha.size()))) {
          const stan::math::var m = stan::math::max(alpha);
          const Eigen::Matrix<stan::math::var_value<double>, -1, 1> shifted = stan::math::subtract(alpha, m);
          const Eigen::Matrix<stan::math::var_value<double>, -1, 1> ex = stan::math::exp(shifted);
          return stan::math::divide(ex, stan::math::sum(ex));
        }
      } else if constexpr (std::is_same<std::decay_t<Mat>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value
                           && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        using row_st_t = Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 0>;
        const auto& nico_st = reinterpret_cast<const row_st_t&>(alpha);
        const bool nico_held = nico_st.nico_holds_an_operation() || nico_st.nico_is_a_nuisance_row() || nico_st.nico_waits();
        if (alpha.size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(alpha.size())) || nico_held)
            && ::nico::auto_chunking::buffer_can_wait(alpha.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(alpha.size()))) {
          return stan::math::transpose(stan::math::softmax(stan::math::to_vector(alpha)));
        }
      }
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(alpha)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("softmax", ::nico::chunked_functions::elements_of_an_operand(alpha));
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
