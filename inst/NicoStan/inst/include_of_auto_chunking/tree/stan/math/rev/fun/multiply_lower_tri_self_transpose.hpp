#ifndef STAN_MATH_REV_FUN_MULTIPLY_LOWER_TRI_SELF_TRANSPOSE_HPP
#define STAN_MATH_REV_FUN_MULTIPLY_LOWER_TRI_SELF_TRANSPOSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
// #include <NicoStan/auto_chunking_in_var/functions/matrix_functions_run_by_chunks_declared.hpp>  //// (withdrawn 25 Nov)
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply_lower_tri_self_transpose_declared.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/dot_product.hpp>
#include <stan/math/rev/fun/dot_self.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/fun/to_ref.hpp>
#include <stan/math/prim/fun/multiply_lower_tri_self_transpose.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/block.hpp>
#endif

namespace stan {
namespace math {

template <typename T, require_rev_matrix_t<T>* = nullptr>
inline auto multiply_lower_tri_self_transpose(const T& L) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (WITHDRAWN 25 Nov, commented out: the Codex oversight chat failed the shared design of the dense functions; the
  ////  named error below runs until a design trace passes review,
  ////  /tmp/chat_d_task1/stan_functions/design_traces_of_part_2.md)
#if 0
  //// (a var_value matrix whose operand or R x R result is bigger than min(50, chunk_size): Stan's own tril(L) tril(L)^T
  ////  and reverse chunk by chunk, the result and tril(L) in the store of the evaluation,
  ////  functions/matrix_functions_run_by_chunks.hpp)
  if constexpr (is_var_matrix<T>::value && ::nico::chunked_functions::is_an_operand_of_a_product<T>()) {
    if (L.size() > 0
        && ::nico::chunked_functions::runs_by_chunks(static_cast<long>(
            L.rows() * L.rows() > L.size() ? L.rows() * L.rows() : L.size()))) {
      return ::nico::chunked_functions::multiply_lower_tri_self_transpose_by_chunks(L);
    }
  }
#endif
  //// (agent 102, 25 Nov: a plain K x J matrix of vars, Stan's own tril(L) tril(L)^T and its reverse chunk by chunk
  ////  over the K K elements, the result held in the store, functions/multiply_lower_tri_self_transpose.hpp; a
  ////  var_value L reaches the stop below)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                || std::is_same<std::decay_t<T>, stan::math::var_value<Eigen::Matrix<double, -1, -1>>>::value) {
    if (::nico::chunked_functions::multiply_lower_tri_self_transpose_runs_by_chunks(L)) {
      return ::nico::chunked_functions::multiply_lower_tri_self_transpose_by_chunks<return_var_matrix_t<T>>(L);
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "multiply_lower_tri_self_transpose",
      static_cast<long>(L.rows() * L.rows() > L.size() ? L.rows() * L.rows() : L.size()));
#endif

  using ret_type = return_var_matrix_t<T>;
  if (L.size() == 0) {
    return ret_type(decltype(multiply_lower_tri_self_transpose(value_of(L)))());
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (an operand or a result (R x R) bigger than min(50, chunk_size): no route runs it chunk by chunk yet, so it stops
  ////  naming the call, never Stan's whole-size body during sampling, rules B03 / G04; the old fixed 32-row block with
  ////  its whole arena result is gone (25 Nov), copy in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_2_copies_of_the_33_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(
          L.rows() * L.rows() > L.size() ? L.rows() * L.rows() : L.size()))) {
    throw std::domain_error(
        "auto-chunking: multiply_lower_tri_self_transpose bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif
  arena_t<T> arena_L = L;
  arena_t<promote_scalar_t<double, T>> arena_L_val
      = arena_L.val().template triangularView<Eigen::Lower>();

  arena_t<ret_type> res = arena_L_val.template triangularView<Eigen::Lower>()
                          * arena_L_val.transpose();

  reverse_pass_callback([res, arena_L, arena_L_val]() mutable {
    arena_L.adj() += ((res.adj().transpose() + res.adj())
                      * arena_L_val.template triangularView<Eigen::Lower>())
                         .template triangularView<Eigen::Lower>();
  });

  return ret_type(res);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(L)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply_lower_tri_self_transpose>(L)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_multiply_lower_tri_self_transpose, false>(
          [](const auto&... nico_a) { return multiply_lower_tri_self_transpose(nico_a...); }, L);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(L)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return multiply_lower_tri_self_transpose(nico_a...); }(L));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value
                    && std::is_same<nico_plain_of_the_call, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        //// (COMMENTED OUT 25 Nov, the same bypass the Codex review (refs -02 / -03) found in mdivide_left: this path,
        ////  multiply_lower_tri_self_transpose(block(L, 1, 1, K, K)) for K up to 7 with a wide or held L, was reached through
        ////  the dispatcher before the named stop in the body; with it under #if 0 every large call reaches the named stop)
#if 0
        const Eigen::Index K = L.rows();
        const Eigen::Index J = L.cols();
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
        if (K > 0 && K <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K * K)) && J > K && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(J)) || nico_is_held(L))
            && ::nico::auto_chunking::buffer_can_wait(J)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(J))) {
          return stan::math::multiply_lower_tri_self_transpose(
              stan::math::block(L, 1, 1, static_cast<size_t>(K), static_cast<size_t>(K)));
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
