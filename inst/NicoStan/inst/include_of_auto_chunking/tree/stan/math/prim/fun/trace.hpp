#ifndef STAN_MATH_PRIM_FUN_TRACE_HPP
#define STAN_MATH_PRIM_FUN_TRACE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <algorithm>
#include <type_traits>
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
template <typename T, require_eigen_t<T>* = nullptr,
          require_not_st_var<T>* = nullptr>
inline value_type_t<T> trace(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> value_type_t<T> {
#endif
  return m.trace();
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
      if constexpr (std::is_same<std::decay_t<T>,
                                 Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = value_type_t<T>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(m);
        const Eigen::Index n_rows = m.rows();
        const Eigen::Index n_cols = m.cols();
        if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
          const Eigen::Index k_dim = std::min(n_rows, n_cols);
          using vec_t = Eigen::Matrix<v_t, -1, 1>;
          using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
          const bool tall_cut = st.nico_in_columns()
                                || (!st.nico_in_rows() && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                                    && ::nico::auto_chunking::buffer_can_wait(n_rows)
                                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows)));
          const bool wide_cut = st.nico_in_rows();
          if (tall_cut) {
            v_t acc(0.0);
            bool all_ok = true;
            for (Eigen::Index k = 0; k < k_dim; k++) {
              vec_t ck = col(m, static_cast<size_t>(k + 1));
              if (!reinterpret_cast<const col_st_t&>(ck).nico_holds_an_operation()) {
                all_ok = false;
                break;
              }
              acc += ::nico::auto_chunking::element_of_a_held_vector(ck, k);
            }
            if (all_ok) return acc;
          }
          if (wide_cut) {
            v_t acc(0.0);
            bool all_ok = true;
            for (Eigen::Index k = 0; k < k_dim; k++) {
              vec_t rk = to_vector(row(m, static_cast<size_t>(k + 1)));
              if (!reinterpret_cast<const col_st_t&>(rk).nico_holds_an_operation()) {
                all_ok = false;
                break;
              }
              acc += ::nico::auto_chunking::element_of_a_held_vector(rk, k);
            }
            if (all_ok) return acc;
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(m)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("trace", ::nico::chunked_functions::elements_of_an_operand(m));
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
