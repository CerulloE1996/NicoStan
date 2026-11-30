#ifndef STAN_MATH_PRIM_FUN_LOG1P_EXP_HPP
#define STAN_MATH_PRIM_FUN_LOG1P_EXP_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct log1p_exp_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/log.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
#include <cmath>

namespace stan {
namespace math {

/**
 * Calculates the log of 1 plus the exponential of the specified
 * value without overflow.
 *
 * This function is related to other special functions by:
 *
 * <code>log1p_exp(x) </code>
 *
 * <code> = log1p(exp(a))</code>
 *
 * <code> = log(1 + exp(x))</code>
 *
 * <code> = log_sum_exp(0, x)</code>.
 *
   \f[
   \mbox{log1p\_exp}(x) =
   \begin{cases}
     \ln(1+\exp(x)) & \mbox{if } -\infty\leq x \leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]

   \f[
   \frac{\partial\, \mbox{log1p\_exp}(x)}{\partial x} =
   \begin{cases}
     \frac{\exp(x)}{1+\exp(x)} & \mbox{if } -\infty\leq x\leq \infty \\[6pt]
     \textrm{NaN} & \mbox{if } x = \textrm{NaN}
   \end{cases}
   \f]
 *
 */
inline double log1p_exp(double a) {
  using std::exp;
  // like log_sum_exp below with b=0.0; prevents underflow
  if (a > 0.0) {
    return a + log1p(exp(-a));
  }
  return log1p(exp(a));
}

/**
 * Structure to wrap log1p_exp() so that it can be vectorized.
 *
 * @tparam T type of variable
 * @param x variable
 * @return Natural log of (1 + exp(x)).
 */
struct log1p_exp_fun {
  template <typename T>
  static inline auto fun(const T& x) {
    return log1p_exp(x);
  }
};

/**
 * Vectorized version of log1p_exp().
 *
 * @tparam T type of container
 * @param x container
 * @return Natural log of (1 + exp()) applied to each value in x.
 */
template <typename T,
          require_not_nonscalar_prim_or_rev_kernel_expression_t<T>* = nullptr,
          require_not_var_matrix_t<T>* = nullptr>
inline auto log1p_exp(const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own log1p_exp chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/log1p_exp.hpp)
  if constexpr (stan::is_eigen_col_vector<T>::value && is_var<value_type_t<T>>::value
                && std::is_same<std::decay_t<T>, plain_type_t<T>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return plain_type_t<T>(
          ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::log1p_exp_run_by_chunks>(x));
    }
  }
  auto nico_body_of_the_call = [&]() {
#endif
  return apply_scalar_unary<log1p_exp_fun, T>::apply(x);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1p_exp>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_log1p_exp, false>(
          [](const auto&... nico_a) { return log1p_exp(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return log1p_exp(nico_a...); }(x));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || reinterpret_cast<const Eigen::DenseStorage<value_type_t<T>, -1, 1, -1, 0>&>(x).nico_holds_an_operation()) && x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(x.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
          return transpose(log1p_exp(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<T>, std::vector<stan::math::var_value<double>>>::value) {
        if (x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
            && (::nico::auto_chunking::is_a_held_op_array(x)
                || ::nico::auto_chunking::is_a_nuisance_array(x))) {
          return to_array_1d(log1p_exp(to_vector(x)));
        }
      } else if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = value_type_t<T>;
using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(x);
        const Eigen::Index R = x.rows();
        const Eigen::Index C = x.cols();
        if (R > 0 && C > 0 && st.nico_in_rows()
            && ::nico::auto_chunking::buffer_can_wait(C)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          Eigen::Matrix<v_t, -1, 1> r0 = log1p_exp(to_vector(row(x, static_cast<size_t>(1))));
          if (reinterpret_cast<const col_st_t&>(r0).nico_holds_an_operation()) {
            Eigen::Matrix<v_t, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            const std::uintptr_t h0 = reinterpret_cast<const col_st_t&>(r0).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h0);
            ::nico::auto_chunking::a_vector_holds_the_operation(h0);
            out_st.nico_hold_the_row(0, h0);
            bool all_held = true;
            for (Eigen::Index i = 1; i < R; i++) {
              Eigen::Matrix<v_t, -1, 1> ri = log1p_exp(to_vector(row(x, static_cast<size_t>(i + 1))));
              if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(ri).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            if (all_held) {
              return out;
            }
          }
        } else if (R > 0 && C > 0 && !st.nico_in_rows() && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) || st.nico_in_columns())
                   && ::nico::auto_chunking::buffer_can_wait(R)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          Eigen::Matrix<v_t, -1, 1> c0 = log1p_exp(col(x, static_cast<size_t>(1)));
          if (reinterpret_cast<const col_st_t&>(c0).nico_holds_an_operation()) {
            Eigen::Matrix<v_t, -1, -1> out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            const std::uintptr_t h0 = reinterpret_cast<const col_st_t&>(c0).nico_operation();
            ::nico::auto_chunking::operation_is_shared(h0);
            ::nico::auto_chunking::a_vector_holds_the_operation(h0);
            out_st.nico_hold_the_column(0, h0);
            bool all_held = true;
            for (Eigen::Index j = 1; j < C; j++) {
              Eigen::Matrix<v_t, -1, 1> cj = log1p_exp(col(x, static_cast<size_t>(j + 1)));
              if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(cj).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held) {
              return out;
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
      if constexpr (is_var<scalar_type_t<T>>::value && (is_eigen<T>::value || is_std_vector<T>::value)) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log1p_exp", static_cast<long>(x.size()));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    if constexpr (is_var<scalar_type_t<T>>::value && (is_eigen<T>::value || is_std_vector<T>::value)) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("log1p_exp", static_cast<long>(x.size()));
    }
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
