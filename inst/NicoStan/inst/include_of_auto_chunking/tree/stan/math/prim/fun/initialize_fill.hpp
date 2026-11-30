#ifndef STAN_MATH_PRIM_FUN_INITIALIZE_FILL_HPP
#define STAN_MATH_PRIM_FUN_INITIALIZE_FILL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/to_array_1d.hpp>
#include <stan/math/prim/fun/transpose.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <cmath>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <vector>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstdint>
#include <type_traits>
#include <utility>
#endif
namespace stan {
namespace math {

/**
 * Fill the specified container with the specified value.
 *
 * The specified matrix is filled by element.
 *
 * @tparam EigMat Type inheriting from `EigenBase`
 * @tparam S Type of value.
 *
 * @param x Container.
 * @param y Value.
 */
template <typename EigMat, typename S, require_eigen_t<EigMat>* = nullptr,
          require_stan_scalar_t<S>* = nullptr>
inline void initialize_fill(EigMat& x, const S& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  using v_t = value_type_t<EigMat>;
  if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using rv_t = Eigen::Matrix<v_t, 1, -1>;
  using mat_t = Eigen::Matrix<v_t, -1, -1>;
  using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
  using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
  using x_t = std::decay_t<decltype(x)>;
  if constexpr (std::is_same<x_t, vec_t>::value || std::is_same<x_t, rv_t>::value
                || std::is_same<x_t, mat_t>::value) {
    if (!std::isnan(value_of(y))) {
      auto make_const_col = [](const v_t& val, const Eigen::Index len) -> vec_t {
        vec_t col_v;
      (void)::nico::auto_chunking::hold_a_constant_vector(col_v, val, len);
        return col_v;
      };
      if constexpr (std::is_same<x_t, vec_t>::value) {
        const Eigen::Index len = x.size();
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
          x = make_const_col(v_t(y), len);
          return;
        }
      } else if constexpr (std::is_same<x_t, rv_t>::value) {
        const Eigen::Index len = x.size();
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
          x = transpose(make_const_col(v_t(y), len));
          return;
        }
      } else if constexpr (std::is_same<x_t, mat_t>::value) {
        const Eigen::Index R = x.rows();
        const Eigen::Index C = x.cols();
        if (R > 0 && C > 0) {
          if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || R >= C) && ::nico::auto_chunking::buffer_can_wait(R)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
            vec_t col_v = make_const_col(v_t(y), R);
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_v).nico_operation();
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait(R, C);
            for (Eigen::Index j = 0; j < C; j++) {
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            x = std::move(out);
            return;
          } else if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && ::nico::auto_chunking::buffer_can_wait(C)
                     && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
            vec_t row_v = make_const_col(v_t(y), C);
            const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_v).nico_operation();
            mat_t out;
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            out_st.nico_wait_in_rows(R, C);
            for (Eigen::Index i = 0; i < R; i++) {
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
  x.fill(y);
}

/**
 * Fill the specified container with the specified value.
 *
 * This base case simply assigns the value to the container.
 *
 * @tparam T Type of reference container.
 * @tparam S Type of value.
 * @param x Container.
 * @param y Value.
 */
template <
    typename T, typename S,
    require_t<std::is_assignable<std::decay_t<T>&, std::decay_t<S>>>* = nullptr>
inline void initialize_fill(T& x, S&& y) {
  x = std::forward<S>(y);
}

/**
 * Fill the specified container with the specified value.
 *
 * Each container in the specified standard vector is filled
 * recursively by calling <code>fill</code>.
 *
 * @tparam Vec A standard vector
 * @tparam S type of value
 * @param[in] x Container.
 * @param[in, out] y Value.
 */
template <typename Vec, typename S, require_std_vector_t<Vec>* = nullptr>
inline void initialize_fill(Vec& x, S&& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  using v_t = value_type_t<Vec>;
  if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                && std::is_same<std::decay_t<decltype(x)>, std::vector<v_t>>::value
                && is_stan_scalar<std::decay_t<decltype(y)>>::value) {
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    const Eigen::Index len = static_cast<Eigen::Index>(x.size());
    if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && !std::isnan(value_of(y))
        && ::nico::auto_chunking::buffer_can_wait(len)
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
      const v_t val(y);
      vec_t col_v;
      (void)::nico::auto_chunking::hold_a_constant_vector(col_v, val, len);
      x = to_array_1d(col_v);
      return;
    }
  }
#endif
  for (auto& x_val : x) {
    initialize_fill(x_val, y);
  }
}

}  // namespace math
}  // namespace stan

#endif
