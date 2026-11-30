#ifndef STAN_MATH_PRIM_FUN_ROWS_DOT_SELF_HPP
#define STAN_MATH_PRIM_FUN_ROWS_DOT_SELF_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <cstddef>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <algorithm>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/square.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#endif

namespace stan {
namespace math {

/**
 * Returns the dot product of each row of a matrix with itself.
 *
 * @tparam T type of the matrix (must be derived from \c
 * Eigen::MatrixBase)
 *
 * @param x matrix
 */
template <typename T, require_eigen_t<T>* = nullptr,
          require_not_st_var<T>* = nullptr>
inline Eigen::Matrix<value_type_t<T>, T::RowsAtCompileTime, 1> rows_dot_self(
    const T& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<value_type_t<T>, T::RowsAtCompileTime, 1> {
#endif
  return x.rowwise().squaredNorm();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rows_dot_self>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_rows_dot_self, false>(
          [](const auto&... nico_a) { return rows_dot_self(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return rows_dot_self(nico_a...); }(x));
    } else {
      using v_t = value_type_t<T>;
      using dx_t = std::decay_t<T>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using mat_t = Eigen::Matrix<v_t, -1, -1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<dx_t, mat_t>::value) {
        if (::nico::auto_chunking::more_than_one_chunk() && x.rows() > 0 && x.cols() > 0) {
          const Eigen::Index n_rows = x.rows();
          const Eigen::Index n_cols = x.cols();
          const auto& st = reinterpret_cast<const mat_st_t&>(x);
          if (st.nico_in_rows()
              && ::nico::auto_chunking::buffer_can_wait(n_cols)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
            if (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))) {
              vec_t out = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(n_rows); });
              for (Eigen::Index i = 0; i < n_rows; i++) {
                out.coeffRef(i) = dot_self(to_vector(row(x, static_cast<size_t>(i + 1))));
              }
              return nico_plain_of_the_call(out);
            }
            if (::nico::auto_chunking::buffer_can_wait(n_rows)) {
              const Eigen::Index s_len = std::max<Eigen::Index>(
                  n_rows,
                  n_cols);
              vec_t acc = stan::math::rep_vector(
                  v_t(0.0),
                  static_cast<int>(s_len));
              if (reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation()) {
                //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
                for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n_rows; i0 += nico_piece) {
                  const Eigen::Index blk = (n_rows - i0 < nico_piece) ? (n_rows - i0) : nico_piece;
                  Eigen::Map<vec_t> blk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index q = 0; q < blk; q++) {
                    blk_v.coeffRef(q) = stan::math::dot_self(
                        stan::math::to_vector(
                            stan::math::row(
                                x,
                                static_cast<std::size_t>(i0 + q + 1))));
                  }
                  acc = stan::math::append_row(
                      acc,
                      blk_v);
                }
                return nico_plain_of_the_call(stan::math::tail(
                    acc,
                    static_cast<int>(n_rows)));
              }
            }
          }
          if (!st.nico_in_rows() && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) || st.nico_in_columns())
              && ::nico::auto_chunking::buffer_can_wait(n_rows)
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
            vec_t acc = square(col(x, static_cast<size_t>(1)));
            bool ok = reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation();
            for (Eigen::Index j = 1; ok && j < n_cols; j++) {
              acc = add(acc, square(col(x, static_cast<size_t>(j + 1))));
              ok = reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation();
            }
            if (ok) {
              return nico_plain_of_the_call(acc);
            }
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(x)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("rows_dot_self", ::nico::chunked_functions::elements_of_an_operand(x));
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
