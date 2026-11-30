#ifndef STAN_MATH_PRIM_FUN_COL_HPP
#define STAN_MATH_PRIM_FUN_COL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return the specified column of the specified matrix
 * using start-at-1 indexing.
 *
 * This is equivalent to calling <code>m.col(i - 1)</code> and
 * assigning the resulting template expression to a column vector.
 *
 * @tparam T type of the matrix
 * @param m Matrix.
 * @param j Column index (count from 1).
 * @return Specified column of the matrix.
 * @throw std::out_of_range if j is out of range.
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline auto col(const T& m, size_t j) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  check_column_index("col", "j", m, j);
  return m.col(j - 1);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(j)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (cut CL1: the engine pool's route asked AFTER the held routes below, so a matrix held by columns gives column
    ////  j's own operation as the result, held in place, which sum and every reader by chunks take; nothing moved
    ////  in the maths)
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(j)>::value) {
      if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_col>(m, j)) {
        return ::nico::chunked_var::every_call_taken<
            nico_plain_of_the_call, ::nico::chunked_var::call::of_col, false>([](const auto&... nico_a) { return col(nico_a...); },
                                                                              m,
                                                                              j);
      }
      return nico_plain_of_the_call([](const auto&... nico_a) { return col(nico_a...); }(m, j));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& m_st
            = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
        if (m_st.nico_in_columns()) {
          stan::math::check_column_index(
              "col",
              "j",
              m,
              j);
          const std::uintptr_t entry = m_st.nico_table()[static_cast<Eigen::Index>(j - 1)];
          const std::uintptr_t h = entry >> 3;
          if ((entry & 7) == 1 && h > 0 && (h & (static_cast<std::uintptr_t>(1) << 50)) == 0) {
            ::nico::auto_chunking::operation_is_shared(h);
            Eigen::Matrix<stan::math::var_value<double>, -1, 1> out;
            reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, 1, 0>&>(out).nico_hold(
                h,
                m.rows());
            return out;
          }
        }
        if (m_st.nico_in_rows()) {
          stan::math::check_column_index(
              "col",
              "j",
              m,
              j);
          auto call_sub_col = [](
              const auto& m_arg,
              const std::size_t r_arg,
              const std::size_t c_arg,
              const std::size_t n_arg) {
            return sub_col(
                m_arg,
                r_arg,
                c_arg,
                n_arg);
          };
          return call_sub_col(
              m,
              static_cast<std::size_t>(1),
              j,
              static_cast<std::size_t>(m.rows()));
        }
      }
      if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_col>(m, j)) {
        return ::nico::chunked_var::every_call_taken<
            nico_plain_of_the_call, ::nico::chunked_var::call::of_col, false>([](const auto&... nico_a) { return col(nico_a...); },
                                                                              m,
                                                                              j);
      }
      //// (cut SB2: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("col", static_cast<long>(m.rows()));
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
