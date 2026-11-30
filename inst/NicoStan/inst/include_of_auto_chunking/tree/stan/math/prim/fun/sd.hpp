#ifndef STAN_MATH_PRIM_FUN_SD_HPP
#define STAN_MATH_PRIM_FUN_SD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <cstddef>
#include <type_traits>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/variance.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/mean.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <cstddef>
#include <type_traits>
#endif
#include <vector>
#include <cmath>

namespace stan {
namespace math {

/**
 * Returns the unbiased sample standard deviation of the
 * coefficients in the specified std vector, column vector, row vector, or
 * matrix.
 *
 * @tparam T type of the container
 *
 * @param m Specified container.
 * @return Sample variance.
 */
template <typename T, require_container_t<T>* = nullptr,
          require_not_st_var<T>* = nullptr>
inline auto sd(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  using std::sqrt;

  return apply_vector_unary<T>::reduce(m, [](const auto& x) {
    check_nonzero_size("sd", "x", x);

    if (x.size() == 1) {
      return scalar_type_t<T>(0.0);
    }

    return sqrt(variance(x));
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_sd, false>(
          [](const auto&... nico_a) { return sd(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return sd(nico_a...); }(m));
    } else {
      using v_t = scalar_type_t<T>;
      using dm_t = std::decay_t<T>;
      using rv_t = Eigen::Matrix<v_t, 1, -1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using arr_t = std::vector<v_t>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk()) {
          if constexpr (std::is_same<dm_t, rv_t>::value) {
            const bool m_held = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(m).nico_holds_an_operation();
            if (m.size() > 1
                && (m_held
                    || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m.size())) && ::nico::auto_chunking::buffer_can_wait(m.size())
                        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.size()))))) {
              return nico_plain_of_the_call(sd(to_vector(m)));
            }
          } else if constexpr (std::is_same<dm_t, arr_t>::value) {
            if (m.size() > 1
                && (::nico::auto_chunking::is_a_held_op_array(m) || ::nico::auto_chunking::is_a_nuisance_array(m))) {
              return nico_plain_of_the_call(sd(to_vector(m)));
            }
          } else if constexpr (std::is_same<dm_t, mat_t>::value) {
            const Eigen::Index n_rows = m.rows();
            const Eigen::Index n_cols = m.cols();
            if (n_rows > 0 && n_cols > 0 && n_rows * n_cols > 1) {
              const auto& st = reinterpret_cast<const mat_st_t&>(m);
              if (st.nico_in_columns()
                  || (!st.nico_in_rows() && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                      && ::nico::auto_chunking::buffer_can_wait(n_rows)
                      && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows)))) {
                const v_t mu = mean(m);
                v_t ss(0.0);
                for (Eigen::Index j = 0; j < n_cols; j++) {
                  ss += dot_self(subtract(col(m, static_cast<size_t>(j + 1)), mu));
                }
                return nico_plain_of_the_call(sqrt(ss * (1.0 / static_cast<double>(n_rows * n_cols - 1))));
              }
              if (st.nico_in_rows()) {
                const v_t mu = mean(m);
                v_t ss(0.0);
                for (Eigen::Index i = 0; i < n_rows; i++) {
                  ss += dot_self(subtract(to_vector(row(m, static_cast<size_t>(i + 1))), mu));
                }
                return nico_plain_of_the_call(sqrt(ss * (1.0 / static_cast<double>(n_rows * n_cols - 1))));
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
