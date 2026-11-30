#ifndef STAN_MATH_PRIM_FUN_PROMOTE_ELEMENTS_HPP
#define STAN_MATH_PRIM_FUN_PROMOTE_ELEMENTS_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <cstddef>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Struct with static function for elementwise type promotion.
 *
 * <p>This base implementation promotes one scalar value to another.
 *
 * @tparam T type of promoted element
 * @tparam S type of input element, must be assignable to T
 */
template <typename T, typename S>
struct promote_elements {
  /**
   * Return input element.
   *
   * @param u input of type S, assignable to type T
   * @returns input as type T
   */
  inline static T promote(const S& u) { return u; }
};

/**
 * Struct with static function for elementwise type promotion.
 *
 * <p>This specialization promotes scalar values of the same type.
 *
 * @tparam T type of elements
 */
template <typename T>
struct promote_elements<T, T> {
  /**
   * Return input element.
   *
   * @param u input of type T
   * @returns input as type T
   */
  inline static const T& promote(const T& u) { return u; }
};

/**
 * Struct with static function for elementwise type promotion.
 *
 * <p>This specialization promotes vector elements of different types
 * which must be compatible with promotion.
 *
 * @tparam T type of promoted elements
 * @tparam S type of input elements, must be assignable to T
 */
template <typename T, typename S>
struct promote_elements<std::vector<T>, std::vector<S> > {
  /**
   * Return input vector of type S as vector of type T.
   *
   * @param u vector of type S, assignable to type T
   * @returns vector of type T
   */
  inline static std::vector<T> promote(const std::vector<S>& u) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<T, stan::math::var_value<double>>::value && std::is_same<S, double>::value) {
      using v_t = T;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index N = static_cast<Eigen::Index>(u.size());
      //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element i a var of
      ////  u's i, as Stan's push_back loop makes it, more than min(50, chunk_size) during an evaluation; numbers only,
      ////  so no node; the result an empty array the engine then holds over two stores of the evaluation, no element
      ////  of its own)
      using nico_result_of_the_promotion = std::decay_t<decltype(promote(u))>;
      if (::nico::chunked_functions::gather_runs_by_chunks(u, static_cast<long>(N))) {
        nico_result_of_the_promotion nico_result;
        ::nico::chunked_functions::gather_by_chunks(nico_result, u, static_cast<long>(N), 1L,
                                                    ::nico::chunked_functions::index_of_the_same_element{});
        return nico_result;
      }
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) && ::nico::auto_chunking::buffer_can_wait(N)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
        double* const arena_u = ::nico::auto_chunking::numbers_on_the_arena(N);
        std::memcpy(arena_u, u.data(), static_cast<std::size_t>(N) * sizeof(double));
        Eigen::Map<const Eigen::Matrix<double, -1, 1>> dmap(arena_u, N);
        vec_t out = add(dmap, v_t(0.0));
        if (reinterpret_cast<const col_st_t&>(out).nico_holds_an_operation()) {
          return to_array_1d(out);
        }
      }
    }
#endif
    std::vector<T> t;
    t.reserve(u.size());
    for (size_t i = 0; i < u.size(); ++i) {
      t.push_back(promote_elements<T, S>::promote(u[i]));
    }
    return t;
  }
};

/**
 * Struct with static function for elementwise type promotion.
 *
 * <p>This specialization promotes vector elements of the same type.
 *
 * @tparam T type of elements
 */
template <typename T>
struct promote_elements<std::vector<T>, std::vector<T> > {
  /**
   * Return input vector.
   *
   * @param u vector of type T
   * @returns vector of type T
   */
  inline static const std::vector<T>& promote(const std::vector<T>& u) {
    return u;
  }
};

/**
 * Struct with static function for elementwise type promotion.
 *
 * <p>This specialization promotes matrix elements of different types
 * which must be compatible with promotion.
 *
 * @tparam T type of promoted elements
 * @tparam S type of input elements, must be assignable to T
 * @tparam R number of rows, can be -1
 * @tparam C number of columns, can be -1
 */
template <typename T, typename S, int R, int C>
struct promote_elements<Eigen::Matrix<T, R, C>, Eigen::Matrix<S, R, C> > {
  /**
   * Return input matrix of type S as matrix of type T.
   *
   * @param u matrix of type S, assignable to type T
   * @returns matrix of type T
   */
  inline static Eigen::Matrix<T, R, C> promote(
      const Eigen::Matrix<S, R, C>& u) {
#ifdef NICOSTAN_AUTO_CHUNKING
    if constexpr (std::is_same<T, stan::math::var_value<double>>::value && std::is_same<S, double>::value) {
      using v_t = T;
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
      //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element k a var of
      ////  u's k, column-major, as Stan's element loop makes it, more than min(50, chunk_size) during an evaluation;
      ////  numbers only, so no node; a column, a row or a matrix held over two stores of the evaluation)
      using nico_result_of_the_promotion = std::decay_t<decltype(promote(u))>;
      if constexpr (::nico::chunked_functions::gather_has_a_chunked_route<nico_result_of_the_promotion,
                                                                          Eigen::Matrix<S, R, C>>::value) {
        if (::nico::chunked_functions::gather_runs_by_chunks(u, static_cast<long>(u.size()))) {
          nico_result_of_the_promotion nico_result;
          ::nico::chunked_functions::gather_by_chunks(nico_result, u, static_cast<long>(u.rows()),
                                                      static_cast<long>(u.cols()),
                                                      ::nico::chunked_functions::index_of_the_same_element{});
          return nico_result;
        }
      }
      if constexpr (R == -1 && C == 1) {
        const Eigen::Index N = u.size();
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) && ::nico::auto_chunking::buffer_can_wait(N)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
          double* const arena_u = ::nico::auto_chunking::numbers_on_the_arena(N);
          std::memcpy(arena_u, u.data(), static_cast<std::size_t>(N) * sizeof(double));
          Eigen::Map<const Eigen::Matrix<double, -1, 1>> dmap(arena_u, N);
          vec_t out = add(dmap, v_t(0.0));
          if (reinterpret_cast<const col_st_t&>(out).nico_holds_an_operation()) return out;
        }
      } else if constexpr (R == 1 && C == -1) {
        const Eigen::Index N = u.size();
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N)) && ::nico::auto_chunking::buffer_can_wait(N)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(N))) {
          double* const arena_u = ::nico::auto_chunking::numbers_on_the_arena(N);
          std::memcpy(arena_u, u.data(), static_cast<std::size_t>(N) * sizeof(double));
          Eigen::Map<const Eigen::Matrix<double, -1, 1>> dmap(arena_u, N);
          vec_t out = add(dmap, v_t(0.0));
          if (reinterpret_cast<const col_st_t&>(out).nico_holds_an_operation()) return transpose(out);
        }
      } else if constexpr (R == -1 && C == -1) {
        const Eigen::Index nr = u.rows();
        const Eigen::Index nc = u.cols();
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nr)) && nc > 0 && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nc)) || nr >= nc) && ::nico::auto_chunking::buffer_can_wait(nr)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(nr))) {
          if (true) {
            Eigen::Matrix<v_t, -1, -1> out;
            bool nico_out_init = false;
            bool all_held = true;
            for (Eigen::Index j = 0; j < nc; j++) {
            double* const arena_c = ::nico::auto_chunking::numbers_on_the_arena(nr);
            std::memcpy(arena_c, u.data() + j * nr, static_cast<std::size_t>(nr) * sizeof(double));
            Eigen::Map<const Eigen::Matrix<double, -1, 1>> dcol(arena_c, nr);
            vec_t col_j = add(dcol, v_t(0.0));
              if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait(nr, nc);
                nico_out_init = true;
              }
              const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_j).nico_operation();
              ::nico::auto_chunking::operation_is_shared(h);
              ::nico::auto_chunking::a_vector_holds_the_operation(h);
              out_st.nico_hold_the_column(j, h);
            }
            if (all_held && nico_out_init) {
              return out;
            }
          }
        } else if (nr > 0 && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(nc)) && ::nico::auto_chunking::buffer_can_wait(nc)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(nc))) {
          if (true) {
            Eigen::Matrix<v_t, -1, -1> out;
            bool nico_out_init = false;
            bool all_held = true;
            for (Eigen::Index i = 0; i < nr; i++) {
            double* const arena_r = ::nico::auto_chunking::numbers_on_the_arena(nc);
            for (Eigen::Index j = 0; j < nc; j++) {
              arena_r[j] = u.coeff(i, j);
            }
            Eigen::Map<const Eigen::Matrix<double, -1, 1>> drow(arena_r, nc);
            vec_t row_i = add(drow, v_t(0.0));
              if (!reinterpret_cast<const col_st_t&>(row_i).nico_holds_an_operation()) {
                all_held = false;
                break;
              }
              auto& out_st = reinterpret_cast<mat_st_t&>(out);
              if (!nico_out_init) {
                out_st.nico_wait_in_rows(nr, nc);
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
    }
#endif
    Eigen::Matrix<T, -1, -1> t(u.rows(), u.cols());
    for (int i = 0; i < u.size(); ++i) {
      t(i) = promote_elements<T, S>::promote(u(i));
    }
    return t;
  }
};

/**
 * Struct with static function for elementwise type promotion.
 *
 * <p>This specialization promotes matrix elements of the same type.
 *
 * @tparam T type of elements in the matrices
 * @tparam R number of rows, can be -1
 * @tparam C number of columns, can be -1
 */
template <typename T, int R, int C>
struct promote_elements<Eigen::Matrix<T, R, C>, Eigen::Matrix<T, R, C> > {
  /**
   * Return input matrix.
   *
   * @param u matrix of type T
   * @returns matrix of type T
   */
  inline static const Eigen::Matrix<T, R, C>& promote(
      const Eigen::Matrix<T, R, C>& u) {
    return u;
  }
};

}  // namespace math
}  // namespace stan

#endif
