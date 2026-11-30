#ifndef STAN_MATH_PRIM_FUN_FABS_HPP
#define STAN_MATH_PRIM_FUN_FABS_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/functor/apply_scalar_unary.hpp>
#include <stan/math/prim/functor/apply_vector_unary.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/elementwise_function_run_by_chunks_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
namespace nico {
namespace chunked_functions {
struct fabs_run_by_chunks;
}  // namespace chunked_functions
}  // namespace nico
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#endif

namespace stan {
namespace math {

template <typename T, require_arithmetic_t<T>* = nullptr>
inline auto fabs(T x) {
  return std::abs(x);
}

template <typename T, require_complex_t<T>* = nullptr>
inline auto fabs(T x) {
  return std::hypot(x.real(), x.imag());
}

/**
 * Structure to wrap `fabs()` so that it can be vectorized.
 *
 * @tparam T type of variable
 * @param x variable
 * @return Absolute value of x.
 */
struct fabs_fun {
  template <typename T>
  static inline auto fun(const T& x) {
    return fabs(x);
  }
};

/**
 * Returns the elementwise `fabs()` of the input,
 * which may be a scalar or any Stan container of numeric scalars.
 *
 * @tparam Container type of container
 * @param x container
 * @return Absolute value of each value in x.
 */
template <typename Container,
          require_not_container_st<std::is_arithmetic, Container>* = nullptr,
          require_not_var_matrix_t<Container>* = nullptr,
          require_all_not_nonscalar_prim_or_rev_kernel_expression_t<
              Container>* = nullptr,
          require_not_stan_scalar_t<Container>* = nullptr>
inline auto fabs(const Container& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars bigger than min(50, chunk_size), read by chunks: Stan's own fabs chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/fabs.hpp)
  if constexpr (stan::is_eigen_col_vector<Container>::value && is_var<value_type_t<Container>>::value
                && std::is_same<std::decay_t<Container>, plain_type_t<Container>>::value) {
    if (::nico::chunked_functions::elementwise_runs_by_chunks(x)) {
      return plain_type_t<Container>(
          ::nico::chunked_functions::elementwise_by_chunks<::nico::chunked_functions::fabs_run_by_chunks>(x));
    }
  }
  if constexpr (std::is_same<std::decay_t<Container>,
                             Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    using vec_st_t = Eigen::DenseStorage<value_type_t<Container>, -1, -1, 1, 0>;
    const bool x_held = reinterpret_cast<const vec_st_t&>(x).nico_holds_an_operation();
    if (::nico::auto_chunking::more_than_one_chunk()
        && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || x_held)
        && x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(x.size())
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
      return abs(x);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("fabs", static_cast<long>(x.size()));
    return std::decay_t<Container>(apply_scalar_unary<fabs_fun, Container>::apply(x));
  } else if constexpr (std::is_same<std::decay_t<Container>,
                                    Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
    using rv_st_t = Eigen::DenseStorage<value_type_t<Container>, -1, 1, -1, 0>;
    const bool x_held = reinterpret_cast<const rv_st_t&>(x).nico_holds_an_operation();
    if (::nico::auto_chunking::more_than_one_chunk()
        && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) || x_held)
        && x.size() > 0 && ::nico::auto_chunking::buffer_can_wait(x.size())
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
      return std::decay_t<Container>(transpose(abs(to_vector(x))));
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("fabs", static_cast<long>(x.size()));
    return std::decay_t<Container>(apply_scalar_unary<fabs_fun, Container>::apply(x));
  } else if constexpr (std::is_same<std::decay_t<Container>,
                                    std::vector<stan::math::var_value<double>>>::value) {
    if (::nico::auto_chunking::more_than_one_chunk()
        && x.size() > 0
        && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(x.size()))
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))
        && (::nico::auto_chunking::is_a_held_op_array(x)
            || ::nico::auto_chunking::is_a_nuisance_array(x))) {
      return to_array_1d(abs(to_vector(x)));
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("fabs", static_cast<long>(x.size()));
    return apply_scalar_unary<fabs_fun, Container>::apply(x);
  } else if constexpr (std::is_same<std::decay_t<Container>,
                                    Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
    using v_t = value_type_t<Container>;
    using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    const auto& st = reinterpret_cast<const mat_st_t&>(x);
    const Eigen::Index n_rows = x.rows();
    const Eigen::Index n_cols = x.cols();
    if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
      const bool x_held = (st.nico_in_columns() || st.nico_in_rows());
      if (!st.nico_in_rows()
          && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) || x_held)
          && ::nico::auto_chunking::buffer_can_wait(n_rows)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
        return std::decay_t<Container>(abs(x));
      }
      if (st.nico_in_rows()
          && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols)) || x_held)
          && ::nico::auto_chunking::buffer_can_wait(n_cols)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
        if (true) {
          Eigen::Matrix<v_t, -1, -1> out;
          bool nico_out_init = false;
          bool all_held = true;
          for (Eigen::Index i = 0; i < n_rows; i++) {
          Eigen::Matrix<v_t, -1, 1> row_i = abs(to_vector(row(x, static_cast<size_t>(i + 1))));
            if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
              all_held = false;
              break;
            }
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            if (!nico_out_init) {
              out_st.nico_wait_in_rows(n_rows, n_cols);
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
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("fabs", static_cast<long>(x.size()));
    return std::decay_t<Container>(apply_scalar_unary<fabs_fun, Container>::apply(x));
  } else {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
        "fabs", ::nico::chunked_functions::elements_of_an_operand(x));
    return apply_scalar_unary<fabs_fun, Container>::apply(x);
  }
#else
  return apply_scalar_unary<fabs_fun, Container>::apply(x);
#endif
}

/**
 * Version of `fabs()` that accepts std::vectors, Eigen Matrix/Array objects
 *  or expressions, and containers of these.
 *
 * @tparam Container Type of x
 * @param x Container
 * @return Absolute value of each value in x.
 */
template <typename Container,
          require_container_st<std::is_arithmetic, Container>* = nullptr>
inline auto fabs(const Container& x) {
  return apply_vector_unary<Container>::apply(
      x, [](const auto& v) { return v.array().abs(); });
}

}  // namespace math
}  // namespace stan

#endif
