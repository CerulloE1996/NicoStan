#ifndef STAN_MATH_PRIM_FUN_ROW_HPP
#define STAN_MATH_PRIM_FUN_ROW_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return the specified row of the specified matrix, using
 * start-at-1 indexing.
 *
 * This is equivalent to calling <code>m.row(i - 1)</code> and
 * assigning the resulting template expression to a row vector.
 *
 * @tparam T type of the matrix
 * @param m Matrix.
 * @param i Row index (count from 1).
 * @return Specified row of the matrix.
 * @throw std::out_of_range if i is out of range.
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline auto row(const T& m, size_t i) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  check_row_index("row", "i", m, i);

  return m.row(i - 1);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m), decltype(i)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element k the
    ////  matrix's (i - 1, k), at i - 1 + k R in column-major order, as m.row(i - 1) gives it; the matrix (R x C, more
    ////  than min(50, chunk_size) elements) read during an evaluation; a matrix the engine holds in columns or rows
    ////  is not read by chunks and keeps the route below)
    if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_plain_of_the_call, T>::value) {
      if (::nico::chunked_functions::gather_runs_by_chunks(m, static_cast<long>(m.cols()))) {
        check_row_index("row", "i", m, i);
        nico_plain_of_the_call nico_result;
        ::nico::chunked_functions::gather_by_chunks(
            nico_result, m, 1L, static_cast<long>(m.cols()),
            ::nico::chunked_functions::index_of_an_element_of_a_row{static_cast<long>(i) - 1,
                                                                    static_cast<long>(m.rows())});
        return nico_result;
      }
    }
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_row>(m, i)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_row, false>(
          [](const auto&... nico_a) { return row(nico_a...); }, m, i);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m), decltype(i)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return row(nico_a...); }(m, i));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>& m_st
            = reinterpret_cast<const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
        if (m_st.nico_in_rows()) {
          stan::math::check_row_index(
              "row",
              "i",
              m,
              i);
          const std::uintptr_t entry = m_st.nico_table()[static_cast<Eigen::Index>(i - 1)];
          const std::uintptr_t h = entry >> 3;
          if ((entry & 7) == 1 && h > 0 && (h & (static_cast<std::uintptr_t>(1) << 50)) == 0) {
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            Eigen::Matrix<stan::math::var_value<double>, 1, -1> out;
            reinterpret_cast<Eigen::DenseStorage<stan::math::var_value<double>, -1, 1, -1, 1>&>(out).nico_hold(
                h,
                m.cols());
            return out;
          }
        }
        if (m_st.nico_in_columns()) {
          stan::math::check_row_index(
              "row",
              "i",
              m,
              i);
          auto call_sub_row = [](
              const auto& m_arg,
              const std::size_t r_arg,
              const std::size_t c_arg,
              const std::size_t n_arg) {
            return sub_row(
                m_arg,
                r_arg,
                c_arg,
                n_arg);
          };
          return call_sub_row(
              m,
              i,
              static_cast<std::size_t>(1),
              static_cast<std::size_t>(m.cols()));
        }
      }
      //// (cut SB2: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("row", static_cast<long>(m.cols()));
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
