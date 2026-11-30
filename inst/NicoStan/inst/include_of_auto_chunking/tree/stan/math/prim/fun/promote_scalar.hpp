#ifndef STAN_MATH_PRIM_FUN_PROMOTE_SCALAR_HPP
#define STAN_MATH_PRIM_FUN_PROMOTE_SCALAR_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_0.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#endif
#include <tuple>
#include <type_traits>

namespace stan {
namespace math {

/**
 * Promote a scalar to another scalar type
 *
 * @tparam PromotionScalar scalar type of output.
 * @tparam UnPromotedType input type. `UnPromotedType` must be constructible
 * from `PromotionScalar`
 * @param x input scalar to be promoted to `PromotionScalar` type
 */
template <typename PromotionScalar, typename UnPromotedType,
          require_constructible_t<PromotionScalar, UnPromotedType>* = nullptr,
          require_not_same_t<PromotionScalar, UnPromotedType>* = nullptr,
          require_all_not_tuple_t<PromotionScalar, UnPromotedType>* = nullptr>
inline constexpr auto promote_scalar(UnPromotedType&& x) {
  return PromotionScalar(std::forward<UnPromotedType>(x));
}

/**
 * No-op overload when promoting a type's scalar to the type it already has.
 *
 * @tparam PromotionScalar scalar type of output.
 * @tparam UnPromotedType input type. `UnPromotedType`'s `scalar_type` must be
 * equal to `PromotionScalar`
 * @param x input
 */
template <
    typename PromotionScalar, typename UnPromotedType,
    require_same_t<PromotionScalar, scalar_type_t<UnPromotedType>>* = nullptr>
inline constexpr auto promote_scalar(UnPromotedType&& x) noexcept {
  return std::forward<UnPromotedType>(x);
}

/**
 * Promote the scalar type of an eigen matrix to the requested type.
 *
 * @tparam PromotionScalar scalar type of output.
 * @tparam UnPromotedType input type. The `PromotionScalar` type must be
 * constructible from `UnPromotedType`'s `scalar_type`
 * @param x input
 */
template <typename PromotionScalar, typename UnPromotedType,
          require_eigen_t<UnPromotedType>* = nullptr,
          require_not_same_t<PromotionScalar,
                             value_type_t<UnPromotedType>>* = nullptr>
inline auto promote_scalar(UnPromotedType&& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<PromotionScalar, stan::math::var_value<double>>::value
                && std::is_same<std::decay_t<UnPromotedType>,
                                Eigen::Matrix<double, -1, 1>>::value) {
    using v_t = PromotionScalar;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    //// (chunk by chunk, the gather route of functions/gather_of_a_container_run_by_chunks.hpp: element k a var of
    ////  x's k, as x.cast<var>() makes it, more than min(50, chunk_size) during an evaluation; numbers only, so no
    ////  node; the result held over two stores of the evaluation)
    if (::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(x.size()))) {
      vec_t nico_result;
      ::nico::chunked_functions::gather_by_chunks(nico_result, x, static_cast<long>(x.size()), 1L,
                                                  ::nico::chunked_functions::index_of_the_same_element{});
      return nico_result;
    }
    if (::nico::auto_chunking::more_than_one_chunk()
        && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) && ::nico::auto_chunking::buffer_can_wait(x.size())
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
      const Eigen::Index n = x.size();
      double* const arena_x = ::nico::auto_chunking::numbers_on_the_arena(n);
      std::memcpy(arena_x, x.data(), static_cast<std::size_t>(n) * sizeof(double));
      Eigen::Map<const Eigen::Matrix<double, -1, 1>> dmap(arena_x, n);
      vec_t out = add(dmap, v_t(0.0));
      if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(out)
              .nico_holds_an_operation()) {
        return out;
      }
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("promote_scalar", static_cast<long>(x.size()));
    return vec_t(x.template cast<v_t>());
  } else if constexpr (std::is_same<PromotionScalar, stan::math::var_value<double>>::value
                       && std::is_same<std::decay_t<UnPromotedType>,
                                       Eigen::Matrix<double, 1, -1>>::value) {
    using v_t = PromotionScalar;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using rv_t = Eigen::Matrix<v_t, 1, -1>;
    //// (the same gather route for a row vector of numbers)
    if (::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(x.size()))) {
      rv_t nico_result;
      ::nico::chunked_functions::gather_by_chunks(nico_result, x, 1L, static_cast<long>(x.size()),
                                                  ::nico::chunked_functions::index_of_the_same_element{});
      return nico_result;
    }
    if (::nico::auto_chunking::more_than_one_chunk()
        && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size())) && ::nico::auto_chunking::buffer_can_wait(x.size())
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x.size()))) {
      const Eigen::Index n = x.size();
      double* const arena_x = ::nico::auto_chunking::numbers_on_the_arena(n);
      std::memcpy(arena_x, x.data(), static_cast<std::size_t>(n) * sizeof(double));
      Eigen::Map<const Eigen::Matrix<double, -1, 1>> dmap(arena_x, n);
      vec_t out = add(dmap, v_t(0.0));
      if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(out)
              .nico_holds_an_operation()) {
        return rv_t(transpose(out));
      }
    }
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("promote_scalar", static_cast<long>(x.size()));
    return rv_t(x.template cast<v_t>());
  } else if constexpr (std::is_same<PromotionScalar, stan::math::var_value<double>>::value
                       && std::is_same<std::decay_t<UnPromotedType>,
                                       Eigen::Matrix<double, -1, -1>>::value) {
    using v_t = PromotionScalar;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using mat_t = Eigen::Matrix<v_t, -1, -1>;
    using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    const Eigen::Index n_rows = x.rows();
    const Eigen::Index n_cols = x.cols();
    //// (the same gather route for a matrix of numbers, R x C elements, column-major)
    if (::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(x.size()))) {
      mat_t nico_result;
      ::nico::chunked_functions::gather_by_chunks(nico_result, x, static_cast<long>(n_rows), static_cast<long>(n_cols),
                                                  ::nico::chunked_functions::index_of_the_same_element{});
      return nico_result;
    }
    if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows)) && ::nico::auto_chunking::buffer_can_wait(n_rows)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows))) {
        if (true) {
          mat_t out;
          bool nico_out_init = false;
          bool all_held = true;
          for (Eigen::Index j = 0; j < n_cols; j++) {
          double* const arena_c = ::nico::auto_chunking::numbers_on_the_arena(n_rows);
          std::memcpy(arena_c, x.col(j).data(), static_cast<std::size_t>(n_rows) * sizeof(double));
          Eigen::Map<const Eigen::Matrix<double, -1, 1>> dcol(arena_c, n_rows);
          vec_t col_j = add(dcol, v_t(0.0));
            if (!reinterpret_cast<const col_st_t&>(col_j).nico_holds_an_operation()) {
              all_held = false;
              break;
            }
            auto& out_st = reinterpret_cast<mat_st_t&>(out);
            if (!nico_out_init) {
              out_st.nico_wait(n_rows, n_cols);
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
      } else if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_cols)) && ::nico::auto_chunking::buffer_can_wait(n_cols)
                 && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_cols))) {
        if (true) {
          mat_t out;
          bool nico_out_init = false;
          bool all_held = true;
          for (Eigen::Index i = 0; i < n_rows; i++) {
          double* const arena_r = ::nico::auto_chunking::numbers_on_the_arena(n_cols);
          for (Eigen::Index j = 0; j < n_cols; j++) {
            arena_r[j] = x.coeff(i, j);
          }
          Eigen::Map<const Eigen::Matrix<double, -1, 1>> drow(arena_r, n_cols);
          vec_t row_i = add(drow, v_t(0.0));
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
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("promote_scalar", static_cast<long>(x.size()));
    return mat_t(x.template cast<v_t>());
  } else {
    //// (any other promotion to vars: no chunked route takes it yet; numbers stay numbers and are never stopped)
    if constexpr (is_var<PromotionScalar>::value) {
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("promote_scalar", static_cast<long>(x.size()));
    }
    return x.template cast<PromotionScalar>();
  }
#else
  return x.template cast<PromotionScalar>();
#endif
}

// Forward decl for iterating over tuples used in std::vector<tuple>
template <typename PromotionScalars, typename UnPromotedTypes,
          require_all_tuple_t<PromotionScalars, UnPromotedTypes>* = nullptr,
          require_not_same_t<PromotionScalars, UnPromotedTypes>* = nullptr>
inline constexpr promote_scalar_t<PromotionScalars, UnPromotedTypes>
promote_scalar(UnPromotedTypes&& x);

/**
 * Promote the scalar type of an standard vector to the requested type.
 *
 * @tparam PromotionScalar scalar type of output.
 * @tparam UnPromotedType input type. The `PromotionScalar` type must be
 * constructible from `UnPromotedType`'s `scalar_type`
 * @param x input
 */
template <typename PromotionScalar, typename UnPromotedType,
          require_std_vector_t<UnPromotedType>* = nullptr,
          require_not_same_t<PromotionScalar,
                             scalar_type_t<UnPromotedType>>* = nullptr>
inline auto promote_scalar(UnPromotedType&& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<PromotionScalar, stan::math::var_value<double>>::value
                && std::is_same<std::decay_t<UnPromotedType>,
                                std::vector<double>>::value) {
    using v_t = PromotionScalar;
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    const Eigen::Index n = static_cast<Eigen::Index>(x.size());
    //// (the same gather route for an array of numbers: the engine's held array over two stores)
    if (::nico::chunked_functions::gather_runs_by_chunks(x, static_cast<long>(n))) {
      promote_scalar_t<PromotionScalar, UnPromotedType> nico_result;
      ::nico::chunked_functions::gather_by_chunks(nico_result, x, static_cast<long>(n), 1L,
                                                  ::nico::chunked_functions::index_of_the_same_element{});
      return nico_result;
    }
    if (::nico::auto_chunking::more_than_one_chunk()
        && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) && ::nico::auto_chunking::buffer_can_wait(n)
        && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
      double* const arena_x = ::nico::auto_chunking::numbers_on_the_arena(n);
      std::memcpy(arena_x, x.data(), static_cast<std::size_t>(n) * sizeof(double));
      Eigen::Map<const Eigen::Matrix<double, -1, 1>> dmap(arena_x, n);
      vec_t out = add(dmap, v_t(0.0));
      if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(out)
              .nico_holds_an_operation()) {
        return to_array_1d(out);
      }
    }
  }
  if constexpr (is_var<PromotionScalar>::value) {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; an
    ////  array of arrays or of vectors is counted by its own elements, each inner call stopped or chunked itself)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("promote_scalar", static_cast<long>(x.size()));
  }
#endif
  const auto x_size = x.size();
  promote_scalar_t<PromotionScalar, UnPromotedType> ret(x_size);
  for (size_t i = 0; i < x_size; ++i) {
    ret[i] = promote_scalar<PromotionScalar>(x[i]);
  }
  return ret;
}

/**
 * Promote the scalar type of a tuples elements to the requested types.
 *
 * @tparam PromotionScalars A tuple of scalar types that is the same size as the
 * tuple of `UnPromotedTypes`.
 * @tparam UnPromotedTypes tuple input. Each `PromotionScalars` element must be
 * constructible from it's associated element of `UnPromotedTypes` `scalar_type`
 * @param x input
 */
template <typename PromotionScalars, typename UnPromotedTypes,
          require_all_tuple_t<PromotionScalars, UnPromotedTypes>*,
          require_not_same_t<PromotionScalars, UnPromotedTypes>*>
inline constexpr promote_scalar_t<PromotionScalars, UnPromotedTypes>
promote_scalar(UnPromotedTypes&& x) {
  return index_apply<std::tuple_size<std::decay_t<UnPromotedTypes>>::value>(
      [&x](auto... Is) {
        return std::make_tuple(
            promote_scalar<std::decay_t<decltype(std::get<Is>(
                std::declval<PromotionScalars>()))>>(std::get<Is>(x))...);
      });
}

}  // namespace math
}  // namespace stan

#endif
