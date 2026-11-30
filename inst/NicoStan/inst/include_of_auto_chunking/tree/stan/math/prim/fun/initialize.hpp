#ifndef STAN_MATH_PRIM_FUN_INITIALIZE_HPP
#define STAN_MATH_PRIM_FUN_INITIALIZE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <cmath>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <vector>
#include <type_traits>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstdint>
#include <utility>
#endif
namespace stan {
namespace math {

// initializations called for local variables generate in Stan
// code; fills in all cells in first arg with second arg

template <typename T, typename V, require_all_stan_scalar_t<T, V>* = nullptr,
          require_convertible_t<V, T>* = nullptr>
inline void initialize(T& x, V v) {
  x = v;
}

template <typename T, int R, int C, typename V>
inline void initialize(Eigen::Matrix<T, R, C>& x, const V& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, stan::math::var_value<double>>::value) {
  using v_t = T;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using rv_t = Eigen::Matrix<v_t, 1, -1>;
  using mat_t = Eigen::Matrix<v_t, -1, -1>;
  using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
  using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
  using x_t = std::decay_t<decltype(x)>;
  if constexpr (std::is_same<x_t, vec_t>::value || std::is_same<x_t, rv_t>::value
                || std::is_same<x_t, mat_t>::value) {
    if (!std::isnan(value_of(v))) {
      auto make_const_col = [](const v_t& val, const Eigen::Index len) -> vec_t {
        vec_t col_v;
        (void)::nico::auto_chunking::hold_a_constant_vector(col_v, val, len);
        return col_v;
      };
      if constexpr (std::is_same<x_t, vec_t>::value) {
        const Eigen::Index len = x.size();
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
          x = make_const_col(v_t(v), len);
          return;
        }
      } else if constexpr (std::is_same<x_t, rv_t>::value) {
        const Eigen::Index len = x.size();
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
          x = transpose(make_const_col(v_t(v), len));
          return;
        }
      } else if constexpr (std::is_same<x_t, mat_t>::value) {
        const Eigen::Index n_rows = x.rows();
        const Eigen::Index n_cols = x.cols();
        if (n_rows > 0 && n_cols > 0) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols)) || n_rows >= n_cols) && ::nico::auto_chunking::buffer_can_wait(n_rows)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
            vec_t col_v = make_const_col(v_t(v), n_rows);
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_v).nico_operation();
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(n_rows, n_cols);
            for (Eigen::Index j = 0; j < n_cols; j++) {
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            x = std::move(out);
            return;
          } else if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols)) && ::nico::auto_chunking::buffer_can_wait(n_cols)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
            vec_t row_v = make_const_col(v_t(v), n_cols);
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_v).nico_operation();
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(n_rows, n_cols);
            for (Eigen::Index i = 0; i < n_rows; i++) {
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_row(i, h);
            }
            x = std::move(out);
            return;
          }
        }
      }
    }
  }
  }
#endif
  x.fill(v);
}

template <typename T, typename V>
inline void initialize(std::vector<T>& x, const V& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<T, stan::math::var_value<double>>::value
                && is_stan_scalar<std::decay_t<decltype(v)>>::value) {
    using v_t = T;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    const Eigen::Index len = static_cast<Eigen::Index>(x.size());
    if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && !std::isnan(value_of(v))
        && ::nico::auto_chunking::buffer_can_wait(len)
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
      const v_t val(v);
      vec_t col_v;
      (void)::nico::auto_chunking::hold_a_constant_vector(col_v, val, len);
      x = to_array_1d(col_v);
      return;
    }
  }
#endif
  for (size_t i = 0; i < x.size(); ++i) {
    initialize(x[i], v);
  }
}

}  // namespace math
}  // namespace stan
#endif
