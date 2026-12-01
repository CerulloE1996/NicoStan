#ifndef STAN_MATH_REV_FUN_BINARY_LOG_LOSS_HPP
#define STAN_MATH_REV_FUN_BINARY_LOG_LOSS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <stdexcept>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/log1p.hpp>
#include <stan/math/prim/fun/binary_log_loss.hpp>
#include <cmath>

namespace stan {
namespace math {

/**
 * The log loss function for variables (stan).
 *
 * See binary_log_loss() for the double-based version.
 *
 * The derivative with respect to the variable \f$\hat{y}\f$ is
 *
 * \f$\frac{d}{d\hat{y}} \mbox{logloss}(1, \hat{y}) = - \frac{1}{\hat{y}}\f$,
 and
 *
 * \f$\frac{d}{d\hat{y}} \mbox{logloss}(0, \hat{y}) = \frac{1}{1 - \hat{y}}\f$.
 *
 *
   \f[
   \mbox{binary\_log\_loss}(y, \hat{y}) =
   \begin{cases}
     y \log \hat{y} + (1 - y) \log (1 - \hat{y}) & \mbox{if } 0\leq \hat{y}\leq
 1, y\in\{ 0, 1 \}\\[6pt] \textrm{NaN} & \mbox{if } \hat{y} = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{binary\_log\_loss}(y, \hat{y})}{\partial \hat{y}} =
   \begin{cases}
     \frac{y}{\hat{y}}-\frac{1-y}{1-\hat{y}} & \mbox{if } 0\leq \hat{y}\leq 1,
     y\in\{ 0, 1 \}\\[6pt]
     \textrm{NaN} & \mbox{if } \hat{y} = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @param y Reference value.
 * @param y_hat Response variable.
 * @return Log loss of response versus reference value.
 */
inline var binary_log_loss(int y, const var& y_hat) {
  if (y == 0) {
    return make_callback_var(-log1p(-y_hat.val()), [y_hat](auto& vi) mutable {
      y_hat.adj() += vi.adj() / (1.0 - y_hat.val());
    });
  } else {
    return make_callback_var(-std::log(y_hat.val()), [y_hat](auto& vi) mutable {
      y_hat.adj() -= vi.adj() / y_hat.val();
    });
  }
}

/**
 * Overload with `int` and `var_value<Matrix>`
 */
template <typename Mat, require_eigen_t<Mat>* = nullptr>
inline auto binary_log_loss(int y, const var_value<Mat>& y_hat) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut BL1: the pair route of a var_value matrix, the int y one number, binary_log_loss_run_by_chunks's own adds as
  ////  stock's two lines above; stock returns a var_value of the Array, so the route's two stores are held as that type,
  ////  a view, nothing copied; the route's reverse is on the tape before this node, after every reader of it)
  if (::nico::chunked_functions::var_matrix_pair_runs_by_chunks(y, y_hat)) {
    const auto r = ::nico::chunked_functions::var_matrix_elementwise_of_a_pair_by_chunks<
        ::nico::chunked_functions::binary_log_loss_run_by_chunks>(y, y_hat);
    return ::nico::chunked_functions::var_matrix_over_two_stores_of_the_evaluation<
        stan::plain_type_t<decltype(-y_hat.val().array().log())>>(r.vi_->val_.data(), r.vi_->adj_.data(),
                                                                   static_cast<long>(r.rows()),
                                                                   static_cast<long>(r.cols()));
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("binary_log_loss",
                                                                  ::nico::chunked_functions::elements_of_an_operand(y_hat));
#endif

#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a var_value matrix's result is itself a whole container: above min(50, chunk_size) a named error, never Stan's
  ////  whole-size body during sampling, his rules B03 / G04; the old fixed 32-row block with its two whole arena results
  ////  is gone (25 Nov); the copy of this file before the edit is in
  ////  /tmp/chat_d_task1/stan_functions/fixed_width_part_0_copies_of_the_31_files_before_the_edits_25_Nov)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y_hat.size()))) {
    throw std::domain_error(
        "auto-chunking: binary_log_loss of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif
  if (y == 0) {
    return make_callback_var(
        -(-y_hat.val().array()).log1p(), [y_hat](auto& vi) mutable {
          y_hat.adj().array() += vi.adj().array() / (1.0 - y_hat.val().array());
        });
  } else {
    return make_callback_var(
        -y_hat.val().array().log(), [y_hat](auto& vi) mutable {
          y_hat.adj().array() -= vi.adj().array() / y_hat.val().array();
        });
  }

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_hat)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binary_log_loss>(y, y_hat)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binary_log_loss, false>(
          [](const auto&... nico_a) { return binary_log_loss(nico_a...); }, y, y_hat);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_hat)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binary_log_loss(nico_a...); }(y, y_hat));
    } else {
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(y)>, std::decay_t<decltype(y_hat)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("binary_log_loss", std::max(ncf::elements_of_an_operand(y), ncf::elements_of_an_operand(y_hat)));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Overload with `var_value<Matrix>` for `std::vector<int>` and
 * `std::vector<std::vector<int>>`
 */
template <typename StdVec, typename Mat, require_eigen_t<Mat>* = nullptr,
          require_st_integral<StdVec>* = nullptr>
inline auto binary_log_loss(const StdVec& y, const var_value<Mat>& y_hat) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, in front of to_arena(y))
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("binary_log_loss",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(y),
                                                                           ::nico::chunked_functions::elements_of_an_operand(y_hat)));
#endif

  auto arena_y = to_arena(as_array_or_scalar(y).template cast<bool>());
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (as the overload above: a named error above min(50, chunk_size); the old fixed 32-row block is gone (25 Nov))
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y_hat.size()))) {
    throw std::domain_error(
        "auto-chunking: binary_log_loss of a var_value matrix bigger than min(50, chunk_size) cannot run by chunks yet");
  }
#endif
  auto ret_val
      = -(arena_y == 0)
             .select((-y_hat.val().array()).log1p(), y_hat.val().array().log());
  return make_callback_var(ret_val, [y_hat, arena_y](auto& vi) mutable {
    y_hat.adj().array()
        += vi.adj().array()
           / (arena_y == 0)
                 .select((1.0 - y_hat.val().array()), -y_hat.val().array());
  });

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y), decltype(y_hat)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binary_log_loss>(y, y_hat)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_binary_log_loss, false>(
          [](const auto&... nico_a) { return binary_log_loss(nico_a...); }, y, y_hat);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y), decltype(y_hat)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return binary_log_loss(nico_a...); }(y, y_hat));
    } else {
      //// (ST1: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(y)>, std::decay_t<decltype(y_hat)>>::value) {
        namespace ncf = ::nico::chunked_functions;
        ncf::stop_if_stans_whole_body_would_run("binary_log_loss", std::max(ncf::elements_of_an_operand(y), ncf::elements_of_an_operand(y_hat)));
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
