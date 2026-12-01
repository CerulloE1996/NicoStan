#ifndef STAN_MATH_PRIM_FUN_REP_ROW_VECTOR_HPP
#define STAN_MATH_PRIM_FUN_REP_ROW_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif
#include <stan/math/prim/err.hpp>

namespace stan {
namespace math {

template <typename T_ret, typename T,
          require_eigen_row_vector_t<T_ret>* = nullptr,
          require_stan_scalar_t<T>* = nullptr>
inline auto rep_row_vector(const T& x, int n) {
  check_nonnegative("rep_vector", "n", n);
  return T_ret::Constant(n, x);
}
template <typename T, require_stan_scalar_t<T>* = nullptr>
inline auto rep_row_vector(const T& x, int n) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; agent 064)
    if constexpr (!stan::is_constant_all<std::decay_t<T>>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rep_row_vector", static_cast<long>(n));
    }
#endif
  return rep_row_vector<Eigen::Matrix<return_type_t<T>, 1, -1>>(x,
                                                                            n);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(n)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: only when the engine's
    ////  deferred scalar-repeat kernel (kernel_of_rep_scalar, zero N-sized buffers) does not take the call below)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, T>::value) {
      if (!::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_row_vector>(x, n)
          && ::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(n))) {
        check_nonnegative("rep_vector", "n", n);
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::gather_by_chunks(nico_result, x, 1L, static_cast<long>(n),
                                                    ::nico::chunked_functions::index_of_the_one_element{});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_row_vector>(x, n)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rep_row_vector, false>(
          [](const auto&... nico_a) { return rep_row_vector(nico_a...); }, x, n);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(n)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rep_row_vector(nico_a...); }(x, n));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
      using v_t = std::decay_t<T>;
      if (::nico::auto_chunking::more_than_one_chunk() && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n))
          && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(n))
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        Eigen::Matrix<v_t, 1, -1> out;
        if (::nico::auto_chunking::hold_a_constant_vector(out, x, static_cast<Eigen::Index>(n))) {
          return out;
        }
      }
      return Eigen::Matrix<v_t, 1, -1>(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    } else {
      return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    }
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
