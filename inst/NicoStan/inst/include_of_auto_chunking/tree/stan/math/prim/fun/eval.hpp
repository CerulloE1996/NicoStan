#ifndef STAN_MATH_PRIM_FUN_EVAL_HPP
#define STAN_MATH_PRIM_FUN_EVAL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
namespace nico {
namespace chunked_functions {
struct eval_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Inputs which have a plain_type equal to the own time are forwarded
 * unmodified (for Eigen expressions these types are different)
 *
 * @tparam T Input type
 * @param[in] arg Input argument
 * @return Forwarded input argument
 **/
template <typename T,
          require_same_t<std::decay_t<T>, plain_type_t<T>>* = nullptr>
inline T eval(T&& arg) {
  return std::forward<T>(arg);
}

/**
 * Inputs which have a plain_type different from their own type are
 * Eval'd (this catches Eigen expressions)
 *
 * @tparam T Input type
 * @param[in] arg Input argument
 * @return Eval'd argument
 **/
template <typename T,
          require_not_same_t<std::decay_t<T>, plain_type_t<T>>* = nullptr>
inline decltype(auto) eval(const T& arg) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (an expression that is a column of vars read in place, bigger than min(50, chunk_size): Stan's own eval, the
  ////  copy of each element, chunk by chunk, NicoStan/auto_chunking_in_var/functions/eval.hpp)
  //// (the traits are read only for an Eigen column of vars: a condition of one if constexpr is instantiated whole)
  if constexpr (stan::is_eigen_col_vector<T>::value && is_var<value_type_t<T>>::value) {
    if constexpr (static_cast<bool>(Eigen::internal::traits<std::decay_t<T>>::Flags & Eigen::DirectAccessBit)
                  && std::decay_t<T>::InnerStrideAtCompileTime == 1) {
      const long nico_rows = static_cast<long>(arg.size());
      if (nico_rows > 0 && ::nico::chunked_functions::runs_by_chunks(nico_rows)
          && ::nico::auto_chunking::rows_are_cut(nico_rows)
          && ::nico::chunked_functions::rows_are_read_by_chunks(arg)) {
        return plain_type_t<T>(
            ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::eval_run_by_chunks>(arg));
      }
    }
  }
  auto nico_body_of_the_call = [&]() -> decltype(auto) {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  if constexpr (is_var<scalar_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eval", ::nico::chunked_functions::elements_of_an_operand(arg));
  }
#endif
  return arg.eval();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(arg)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eval>(arg)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eval, false>(
          [](const auto&... nico_a) { return eval(nico_a...); }, arg);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(arg)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eval(nico_a...); }(arg));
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
