#ifndef STAN_MATH_PRIM_FUN_STEP_HPP
#define STAN_MATH_PRIM_FUN_STEP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct step_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif

namespace stan {
namespace math {

/**
 * The step, or Heaviside, function.
 *
 * The function is defined by
 *
 * <code>step(y) = (y < 0.0) ? 0 : 1</code>.
 *
   \f[
   \mbox{step}(x) =
   \begin{cases}
     0 & \mbox{if } x \le 0 \\
     1 & \mbox{if } x \ge 0  \\[6pt]
     0 & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 * @tparam T type of value
 * @param y value
 * @return zero if the value is less than zero, and one otherwise
 */
template <typename T, require_stan_scalar_t<T>* = nullptr>
inline T step(const T& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T {
#endif
  return y < 0.0 ? 0 : 1;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(y)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_step>(y)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_step, false>(
          [](const auto&... nico_a) { return step(nico_a...); }, y);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(y)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return step(nico_a...); }(y));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Structure to wrap `step()` so it can be vectorized.
 */
struct step_fun {
  /**
   * Return zero if the value is less than zero and one otherwise
   *
   * @tparam T type of argument
   * @param y argument
   * @return step(y)
   */
  template <typename T>
  static inline auto fun(const T& y) {
    return step(y);
  }
};

/**
 * Return the elementwise application of `step()` to
 * specified argument container.
 *
 * @tparam T type of container
 * @param x container
 * @return Elementwise step of members of container.
 */
template <typename T, require_container_t<T>* = nullptr>
inline auto step(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own step chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/step.hpp)
  if constexpr (stan::is_eigen_col_vector<T>::value && is_var<value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return plain_type_t<T>(
          ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::step_run_by_chunks>(x));
    }
  }
  auto nico_body_of_the_call = [&]() {
  //// (agent 088, 25 Nov: no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements of vars)
  if constexpr (is_var<scalar_type_t<T>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("step", ::nico::chunked_functions::elements_of_an_operand(x));
  }
#endif
  return apply_scalar_unary<step_fun, T>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_step>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_step, false>(
          [](const auto&... nico_a) { return step(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return step(nico_a...); }(x));
    } else {
      using d_t = std::decay_t<T>;
      using v_t = value_type_t<T>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      if constexpr (std::is_same<d_t, rv_t>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          vec_t res = step(to_vector(x));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return transpose(res);
        }
      } else if constexpr (std::is_same<d_t, arr_t>::value) {
        const Eigen::Index N = static_cast<Eigen::Index>(x.size());
        if (N > 0 && ::nico::auto_chunking::buffer_can_wait(N)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          vec_t res = step(to_vector(x));
          if (reinterpret_cast<const col_st_t&>(res).nico_holds_an_operation()) return to_array_1d(res);
        }
      } else if constexpr (std::is_same<d_t, mat_t>::value) {
        const Eigen::Index R = x.rows();
        const Eigen::Index C = x.cols();
        if (R > 0 && C > 0 && !reinterpret_cast<const mat_st_t&>(x).nico_in_rows() && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          if (true) {
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (Eigen::Index j = 0; j < C; j++) {
            vec_t col_j = step(col(x, static_cast<size_t>(j + 1)));
              if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait(R, C);
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
        }
        if (R > 0 && C > 0 && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))
                   && reinterpret_cast<const mat_st_t&>(x).nico_in_rows()) {
          if (true) {
            mat_t out;
            bool nico_out_init = false;
            bool all_held = true;
            for (Eigen::Index i = 0; i < R; i++) {
            vec_t row_i = step(to_vector(row(x, static_cast<size_t>(i + 1))));
              if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait_in_rows(R, C);
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_i).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
        }
      }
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
