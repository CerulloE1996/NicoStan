#ifndef STAN_MATH_PRIM_FUN_MEAN_HPP
#define STAN_MATH_PRIM_FUN_MEAN_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/mean_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/functor/apply_vector_unary.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/sum.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <cstddef>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the sample mean (i.e., average) of the coefficients
 * in the specified std vector, vector, row vector, or matrix.
 *
 * @tparam T type of the matrix
 *
 * @param m Specified std vector, vector, row vector, or matrix.
 * @return Sample mean of container coefficients.
 */
template <typename T, require_container_t<T>* = nullptr>
inline return_type_t<T> mean(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a column of vars of more than min(50, chunk_size) rows, read by chunks: Stan's own mean chunk by chunk,
  ////  NicoStan/auto_chunking_in_var/functions/mean.hpp)
  if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(m.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(m)) {
      return ::nico::chunked_functions::mean_by_chunks(m);
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("mean", static_cast<long>(m.size()));
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T> {
#endif
  check_nonzero_size("mean", "m", m);
  return apply_vector_unary<T>::reduce(m,
                                       [](const auto& a) { return a.mean(); });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mean>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_mean, false>(
          [](const auto&... nico_a) { return mean(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return mean(nico_a...); }(m));
    } else {
      if constexpr (std::is_same<std::decay_t<T>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const bool m_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<T>, -1, 1, -1, 0>&>(m).nico_holds_an_operation();
        if (::nico::auto_chunking::more_than_one_chunk() && m.size() > 0
            && (m_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(m.size())) && ::nico::auto_chunking::buffer_can_wait(m.size())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(m.size()))))) {
          return mean(to_vector(m));
        }
      } else if constexpr (std::is_same<std::decay_t<T>,
                                        std::vector<stan::math::var_value<double>>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk() && m.size() > 0
            && (::nico::auto_chunking::is_a_held_op_array(m)
                || ::nico::auto_chunking::is_a_nuisance_array(m))) {
          return mean(to_vector(m));
        }
      } else if constexpr (std::is_same<std::decay_t<T>,
                                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = return_type_t<T>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(m);
        const Eigen::Index n_rows = m.rows();
        const Eigen::Index n_cols = m.cols();
        if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
          if (st.nico_in_columns()
              || (!st.nico_in_rows() && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                  && ::nico::auto_chunking::buffer_can_wait(n_rows)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows)))) {
            v_t acc(0.0);
            for (Eigen::Index j = 0; j < n_cols; j++) {
              acc += sum(col(m, static_cast<size_t>(j + 1)));
            }
            return acc * (1.0 / static_cast<double>(n_rows * n_cols));
          }
          if (st.nico_in_rows()) {
            v_t acc(0.0);
            for (Eigen::Index i = 0; i < n_rows; i++) {
              acc += sum(to_vector(row(m, static_cast<size_t>(i + 1))));
            }
            return acc * (1.0 / static_cast<double>(n_rows * n_cols));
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
