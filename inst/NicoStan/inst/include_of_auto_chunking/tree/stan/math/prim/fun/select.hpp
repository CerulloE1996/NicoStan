#ifndef STAN_MATH_PRIM_FUN_SELECT_HPP
#define STAN_MATH_PRIM_FUN_SELECT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_open_rows_batch_1.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/functor/apply_scalar_binary.hpp>

#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstdint>
#include <type_traits>
#include <vector>
#endif
namespace stan {
namespace math {

/**
 * If first argument is true return the second argument,
 * else return the third argument.
 *
 * `select(c, y1, y0) = c ? y1 : y0`.
 *
 * @tparam T_true A stan `Scalar` type
 * @tparam T_false A stan `Scalar` type
 * @param c Boolean condition value.
 * @param y_true Value to return if condition is true.
 * @param y_false Value to return if condition is false.
 */
template <typename T_true, typename T_false,
          typename ReturnT = return_type_t<T_true, T_false>,
          require_all_stan_scalar_t<T_true, T_false>* = nullptr>
inline ReturnT select(const bool c, const T_true y_true,
                      const T_false y_false) {
  return c ? ReturnT(y_true) : ReturnT(y_false);
}

/**
 * If first argument is true return the second argument,
 * else return the third argument. Eigen expressions are
 * evaluated so that the return type is the same for both branches.
 *
 * Both containers must have the same plain type. The scalar type
 * of the return is determined by the return_type_t<> type trait.
 *
 * Overload for use with two containers.
 *
 * @tparam T_true A container of stan `Scalar` types
 * @tparam T_false A container of stan `Scalar` types
 * @param c Boolean condition value.
 * @param y_true Value to return if condition is true.
 * @param y_false Value to return if condition is false.
 */
template <
    typename T_true, typename T_false,
    typename T_return = return_type_t<T_true, T_false>,
    typename T_true_plain = promote_scalar_t<T_return, plain_type_t<T_true>>,
    typename T_false_plain = promote_scalar_t<T_return, plain_type_t<T_false>>,
    require_all_container_t<T_true, T_false>* = nullptr,
    require_all_same_t<T_true_plain, T_false_plain>* = nullptr>
inline T_true_plain select(const bool c, T_true&& y_true, T_false&& y_false) {
  check_matching_dims("select", "left hand side", y_true, "right hand side",
                      y_false);
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (open rows batch 1, 25 Nov: a copy of more than min(50, chunk_size) elements, chunk by chunk,
  ////  functions/select.hpp's copy_by_chunks; Stan's own check above)
  if constexpr (::nico::chunked_functions::a_rearrangement_takes<T_true_plain, std::decay_t<T_true>,
                                                                 std::decay_t<T_false>>::value) {
    if (::nico::chunked_functions::rearrangement_runs_by_chunks(static_cast<long>(stan::math::size(y_true)), y_true,
                                                                y_false)) {
      long nico_rows = static_cast<long>(stan::math::size(y_true));
      long nico_cols = 1;
      if constexpr (is_eigen<std::decay_t<T_true>>::value) {
        nico_rows = static_cast<long>(y_true.rows());
        nico_cols = static_cast<long>(y_true.cols());
      }
      return c ? ::nico::chunked_functions::copy_by_chunks<T_true_plain>(y_true, nico_rows, nico_cols)
               : ::nico::chunked_functions::copy_by_chunks<T_true_plain>(y_false, nico_rows, nico_cols);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("select", static_cast<long>(stan::math::size(y_true)));
#endif
  return c ? T_true_plain(std::forward<T_true>(y_true))
           : T_true_plain(std::forward<T_false>(y_false));
}

/**
 * If first argument is true return the second argument,
 * else return the third argument.
 *
 * Overload for use when the 'true' return is a container and the 'false'
 * return is a scalar
 *
 * If chosen, the scalar is returned as a container of the same size and
 * plain type as the provided argument. Consequently, any Eigen expressions are
 * evaluated.
 *
 * @tparam T_true A container of stan `Scalar` types
 * @tparam T_false A stan `Scalar` type
 * @param c Boolean condition value.
 * @param y_true Value to return if condition is true.
 * @param y_false Value to return if condition is false.
 */
template <typename T_true, typename T_false,
          typename ReturnT = promote_scalar_t<return_type_t<T_true, T_false>,
                                              plain_type_t<T_true>>,
          require_container_t<T_true>* = nullptr,
          require_stan_scalar_t<T_false>* = nullptr>
inline ReturnT select(const bool c, const T_true& y_true,
                      const T_false& y_false) {
  if (c) {
    return y_true;
  } else {
#ifdef NICOSTAN_AUTO_CHUNKING
    using v_t = scalar_type_t<ReturnT>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using rv_t = Eigen::Matrix<v_t, 1, -1>;
    using mat_t = Eigen::Matrix<v_t, -1, -1>;
    using arr_t = std::vector<v_t>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
    auto make_const_col = [](const v_t& val, const Eigen::Index len) -> vec_t {
      vec_t col_v;
      (void)::nico::auto_chunking::hold_a_constant_vector(col_v, val, len);
      return col_v;
    };
    if constexpr (std::is_same<ReturnT, vec_t>::value) {
      const Eigen::Index len = y_true.size();
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
        return make_const_col(v_t(y_false), len);
      }
    } else if constexpr (std::is_same<ReturnT, rv_t>::value) {
      const Eigen::Index len = y_true.size();
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
        return transpose(make_const_col(v_t(y_false), len));
      }
    } else if constexpr (std::is_same<ReturnT, arr_t>::value) {
      const Eigen::Index len = static_cast<Eigen::Index>(y_true.size());
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
        return to_array_1d(make_const_col(v_t(y_false), len));
      }
    } else if constexpr (std::is_same<ReturnT, mat_t>::value) {
      const Eigen::Index R = y_true.rows();
      const Eigen::Index C = y_true.cols();
      if (R > 0 && C > 0) {
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || R >= C) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          vec_t col_v = make_const_col(v_t(y_false), R);
          const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_v).nico_operation();
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          out_st.nico_wait(R, C);
          for (Eigen::Index j = 0; j < C; j++) {
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_column(j, h);
          }
          return out;
        } else if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          vec_t row_v = make_const_col(v_t(y_false), C);
          const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_v).nico_operation();
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          out_st.nico_wait_in_rows(R, C);
          for (Eigen::Index i = 0; i < R; i++) {
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_row(i, h);
          }
          return out;
        }
      }
    }
    }
#endif
    return apply_scalar_binary(
        y_true, y_false,
        [](const auto& y_true_inner, const auto& y_false_inner) {
          return y_false_inner;
        });
  }
}

/**
 * If first argument is true return the second argument,
 * else return the third argument.
 *
 * Overload for use when the 'true' return is a scalar and the 'false'
 * return is a container
 *
 * If chosen, the scalar is returned as a container of the same size and
 * plain type as the provided argument. Consequently, any Eigen expressions are
 * evaluated.
 *
 * @tparam T_true A stan `Scalar` type
 * @tparam T_false A container of stan `Scalar` types
 * @param c Boolean condition value.
 * @param y_true Value to return if condition is true.
 * @param y_false Value to return if condition is false.
 */
template <typename T_true, typename T_false,
          typename ReturnT = promote_scalar_t<return_type_t<T_true, T_false>,
                                              plain_type_t<T_false>>,
          require_stan_scalar_t<T_true>* = nullptr,
          require_container_t<T_false>* = nullptr>
inline ReturnT select(const bool c, const T_true y_true,
                      const T_false y_false) {
  if (c) {
#ifdef NICOSTAN_AUTO_CHUNKING
    using v_t = scalar_type_t<ReturnT>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
    using vec_t = Eigen::Matrix<v_t, -1, 1>;
    using rv_t = Eigen::Matrix<v_t, 1, -1>;
    using mat_t = Eigen::Matrix<v_t, -1, -1>;
    using arr_t = std::vector<v_t>;
    using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
    using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
    auto make_const_col = [](const v_t& val, const Eigen::Index len) -> vec_t {
      vec_t col_v;
      (void)::nico::auto_chunking::hold_a_constant_vector(col_v, val, len);
      return col_v;
    };
    if constexpr (std::is_same<ReturnT, vec_t>::value) {
      const Eigen::Index len = y_false.size();
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
        return make_const_col(v_t(y_true), len);
      }
    } else if constexpr (std::is_same<ReturnT, rv_t>::value) {
      const Eigen::Index len = y_false.size();
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
        return transpose(make_const_col(v_t(y_true), len));
      }
    } else if constexpr (std::is_same<ReturnT, arr_t>::value) {
      const Eigen::Index len = static_cast<Eigen::Index>(y_false.size());
      if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(len)) && ::nico::auto_chunking::buffer_can_wait(len)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(len))) {
        return to_array_1d(make_const_col(v_t(y_true), len));
      }
    } else if constexpr (std::is_same<ReturnT, mat_t>::value) {
      const Eigen::Index R = y_false.rows();
      const Eigen::Index C = y_false.cols();
      if (R > 0 && C > 0) {
        if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(R)) && (!::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) || R >= C) && ::nico::auto_chunking::buffer_can_wait(R)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(R))) {
          vec_t col_v = make_const_col(v_t(y_true), R);
          const std::uintptr_t h = reinterpret_cast<const col_st_t&>(col_v).nico_operation();
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          out_st.nico_wait(R, C);
          for (Eigen::Index j = 0; j < C; j++) {
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_column(j, h);
          }
          return out;
        } else if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(C)) && ::nico::auto_chunking::buffer_can_wait(C)
                   && ::nico::auto_chunking::rows_are_cut(static_cast<long>(C))) {
          vec_t row_v = make_const_col(v_t(y_true), C);
          const std::uintptr_t h = reinterpret_cast<const col_st_t&>(row_v).nico_operation();
          mat_t out;
          auto& out_st = reinterpret_cast<mat_st_t&>(out);
          out_st.nico_wait_in_rows(R, C);
          for (Eigen::Index i = 0; i < R; i++) {
            ::nico::auto_chunking::operation_is_shared(h);
            ::nico::auto_chunking::a_vector_holds_the_operation(h);
            out_st.nico_hold_the_row(i, h);
          }
          return out;
        }
      }
    }
    }
#endif
    return apply_scalar_binary(
        y_true, y_false,
        [](const auto& y_true_inner, const auto& y_false_inner) {
          return y_true_inner;
        });
  } else {
    return y_false;
  }
}

/**
 * If first argument is true return the second argument,
 * else return the third argument. Overload for use with an Eigen
 * object of booleans, and two scalars.
 *
 * The chosen scalar is returned as an Eigen object of the same dimension
 * as the input Eigen argument
 *
 * @tparam T_bool type of Eigen boolean object
 * @tparam T_true A stan `Scalar` type
 * @tparam T_false A stan `Scalar` type
 * @param c Eigen object of boolean condition values.
 * @param y_true Value to return if condition is true.
 * @param y_false Value to return if condition is false.
 */
template <typename T_bool, typename T_true, typename T_false,
          require_eigen_array_vt<std::is_integral, T_bool>* = nullptr,
          require_all_stan_scalar_t<T_true, T_false>* = nullptr>
inline auto select(const T_bool c, const T_true y_true, const T_false y_false) {
  using ret_t = return_type_t<T_true, T_false>;
  return c
      .unaryExpr([y_true, y_false](bool cond) {
        return cond ? ret_t(y_true) : ret_t(y_false);
      })
      .eval();
}

/**
 * If first argument is true return the second argument,
 * else return the third argument. Overload for use with an Eigen
 * array of booleans, one Eigen array and a scalar as input.
 *
 * @tparam T_bool type of Eigen boolean object
 * @tparam T_true A stan `Scalar` type or Eigen Array type
 * @tparam T_false A stan `Scalar` type or Eigen Array type
 * @param c Eigen object of boolean condition values.
 * @param y_true Value to return if condition is true.
 * @param y_false Value to return if condition is false.
 */
template <typename T_bool, typename T_true, typename T_false,
          require_eigen_array_t<T_bool>* = nullptr,
          require_any_eigen_array_t<T_true, T_false>* = nullptr>
inline auto select(const T_bool c, const T_true y_true, const T_false y_false) {
  check_consistent_sizes("select", "boolean", c, "left hand side", y_true,
                         "right hand side", y_false);
  using ret_t = return_type_t<T_true, T_false>;
  return c.select(y_true, y_false).template cast<ret_t>().eval();
}

}  // namespace math
}  // namespace stan

#endif
