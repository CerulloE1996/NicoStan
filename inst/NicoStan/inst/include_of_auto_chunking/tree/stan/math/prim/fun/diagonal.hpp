#ifndef STAN_MATH_PRIM_FUN_DIAGONAL_HPP
#define STAN_MATH_PRIM_FUN_DIAGONAL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/row.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <algorithm>
#include <type_traits>
#endif

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename M>
inline void diagonal_pre_eval(const M& m) {
  using d_t = std::decay_t<M>;
  using v_t = stan::math::var_value<double>;
  if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, -1>>::value) {
    const auto& st
        = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(m);
    if (st.nico_in_columns() || st.nico_in_rows()) {
      (void)m.data();
    }
  }
}

}  // namespace internal
#endif

/**
 * Return a column vector of the diagonal elements of the
 * specified matrix.  The matrix is not required to be square.
 *
 * @tparam T type of the matrix
 * @param m Specified matrix.
 * @return Diagonal of the matrix.
 */
template <typename T, require_matrix_t<T>* = nullptr>
inline auto diagonal(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return m.diagonal();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diagonal>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_diagonal, false>(
          [](const auto&... nico_a) { return diagonal(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return diagonal(nico_a...); }(m));
    } else {
      using v_t = value_type_t<T>;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && std::is_same<std::decay_t<T>, Eigen::Matrix<v_t, -1, -1>>::value) {
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(m);
        const Eigen::Index R = m.rows();
        const Eigen::Index C = m.cols();
        const Eigen::Index K = std::min(R, C);
        if (K > 0 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K))) {
          if (st.nico_in_columns()) {
            vec_t out = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(K); });
            bool ok = true;
            for (Eigen::Index k = 0; k < K; k++) {
              vec_t ck = col(m, static_cast<size_t>(k + 1));
              if (!::nico::auto_chunking::element_is_the_engines(ck)) {
                ok = false;
                break;
              }
              out.coeffRef(k) = ::nico::auto_chunking::element_of_a_held_vector(ck, k);
            }
            if (ok) {
              return out;
            }
          }
          if (st.nico_in_rows()) {
            vec_t out = ::nico::chunked_var::stans_own_body([&]() -> vec_t { return vec_t(K); });
            bool ok = true;
            for (Eigen::Index k = 0; k < K; k++) {
              vec_t rk = to_vector(row(m, static_cast<size_t>(k + 1)));
              if (!::nico::auto_chunking::element_is_the_engines(rk)) {
                ok = false;
                break;
              }
              out.coeffRef(k) = ::nico::auto_chunking::element_of_a_held_vector(rk, k);
            }
            if (ok) {
              return out;
            }
          }
        }
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(K))) {
          const bool use_cols = st.nico_in_columns();
          const bool use_rows = !use_cols && st.nico_in_rows();
          if (use_cols || use_rows) {
            vec_t acc = use_cols ? col(m, static_cast<size_t>(1))
                                 : to_vector(row(m, static_cast<size_t>(1)));
            bool ok = reinterpret_cast<const col_st_t&>(acc).nico_holds_an_operation();
            //// (cut HV1: the piece from the calculator, min(48, chunk_size - 1), and the tile a Map over the tape's arena)
            for (Eigen::Index k0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); ok && k0 < K; k0 += nico_piece) {
              const Eigen::Index blk = (K - k0 < nico_piece) ? (K - k0) : nico_piece;
              Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
              for (Eigen::Index j = 0; j < blk; j++) {
                const Eigen::Index idx = k0 + j;
                vec_t slice = use_cols
                    ? stan::math::col(
                          m,
                          static_cast<std::size_t>(idx + 1))
                    : stan::math::to_vector(stan::math::row(
                          m,
                          static_cast<std::size_t>(idx + 1)));
                if (!::nico::auto_chunking::element_is_the_engines(slice)) {
                  ok = false;
                  break;
                }
                chunk_v.coeffRef(j) = ::nico::auto_chunking::element_of_a_held_vector(
                    slice,
                    idx);
              }
              if (ok) {
                acc = stan::math::append_row(
                    acc,
                    chunk_v);
              }
            }
            if (ok) {
              vec_t out = stan::math::tail(
                  acc,
                  static_cast<int>(K));
              if (reinterpret_cast<const col_st_t&>(out).nico_holds_an_operation()
                  || !::nico::auto_chunking::rows_are_cut(static_cast<long>(K))) {
                return out;
              }
            }
          }
        }
      }
      internal::diagonal_pre_eval(m);
      //// (cut SB2: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("diagonal", static_cast<long>(m.rows() < m.cols() ? m.rows() : m.cols()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::diagonal_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
