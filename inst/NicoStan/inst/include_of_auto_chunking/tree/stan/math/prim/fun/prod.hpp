#ifndef STAN_MATH_PRIM_FUN_PROD_HPP
#define STAN_MATH_PRIM_FUN_PROD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <cstddef>
#include <type_traits>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_agent_1_of_autochunking_2.hpp>
#endif

namespace stan {
namespace math {

/**
 * Returns the product of given scalar. This is a no-op.
 *
 * @tparam T type of the scalar
 * @param v specified scalar
 * @return the scalar
 */
template <typename T, require_stan_scalar_t<T>* = nullptr>
T prod(const T& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> T {
#endif
  return v;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_prod>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_prod, false>(
          [](const auto&... nico_a) { return prod(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return prod(nico_a...); }(v));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the product of the coefficients of the specified
 * standard vector.
 *
 * @tparam T type of elements in the vector
 * @param v Specified vector.
 * @return Product of coefficients of vector.
 */
template <typename T>
inline T prod(const std::vector<T>& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/prod.hpp: an array of vars of more than min(50, chunk_size) rows)
  if constexpr (::nico::chunked_functions::takes_plain_operands<std::vector<T>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
      return ::nico::chunked_functions::prod_by_chunks(v);
    }
  }
  auto nico_body_of_the_call = [&]() -> T {
#endif
  if (v.size() == 0) {
    return 1;
  }
  Eigen::Map<const Eigen::Matrix<T, -1, 1>> m(&v[0], v.size());
  return m.prod();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_prod>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_prod, false>(
          [](const auto&... nico_a) { return prod(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return prod(nico_a...); }(v));
    } else {
      if constexpr (std::is_same<std::decay_t<T>, stan::math::var_value<double>>::value) {
        if (::nico::auto_chunking::more_than_one_chunk() && v.size() > 0
            && (::nico::auto_chunking::is_a_held_op_array(v)
                || ::nico::auto_chunking::is_a_nuisance_array(v))) {
          return prod(to_vector(v));
        }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("prod", static_cast<long>(v.size()));
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the product of the coefficients of the specified
 * column vector.
 *
 * @tparam T type of elements in the vector
 * @param v Specified vector.
 * @return Product of coefficients of vector.
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline value_type_t<EigMat> prod(const EigMat& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/prod.hpp: a plain vector of vars of more than min(50, chunk_size) rows)
  if constexpr (::nico::chunked_functions::takes_plain_operands<EigMat>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(v.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(v)) {
      return ::nico::chunked_functions::prod_by_chunks(v);
    }
  }
  auto nico_body_of_the_call = [&]() -> value_type_t<EigMat> {
#endif
  if (v.size() == 0) {
    return 1.0;
  }
  return v.prod();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_prod>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_prod, false>(
          [](const auto&... nico_a) { return prod(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return prod(nico_a...); }(v));
    } else {
      if constexpr (std::is_same<std::decay_t<EigMat>,
                                 Eigen::Matrix<stan::math::var_value<double>, 1, -1>>::value) {
        const bool v_held = reinterpret_cast<const Eigen::DenseStorage<value_type_t<EigMat>, -1, 1, -1, 0>&>(v).nico_holds_an_operation();
        if (::nico::auto_chunking::more_than_one_chunk() && v.size() > 0
            && (v_held
                || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(v.size())) && ::nico::auto_chunking::buffer_can_wait(v.size())
                    && ::nico::auto_chunking::rows_are_cut(static_cast<long>(v.size()))))) {
          return prod(to_vector(v));
        }
      } else if constexpr (std::is_same<std::decay_t<EigMat>,
                                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        using v_t = value_type_t<EigMat>;
        using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
        const auto& st = reinterpret_cast<const mat_st_t&>(v);
        const Eigen::Index n_rows = v.rows();
        const Eigen::Index n_cols = v.cols();
        if (::nico::auto_chunking::more_than_one_chunk() && n_rows > 0 && n_cols > 0) {
          if (st.nico_in_columns()
              || (!st.nico_in_rows() && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n_rows))
                  && ::nico::auto_chunking::buffer_can_wait(n_rows)
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n_rows)))) {
            v_t acc(1.0);
            for (Eigen::Index j = 0; j < n_cols; j++) {
              acc *= prod(col(v, static_cast<size_t>(j + 1)));
            }
            return acc;
          }
          if (st.nico_in_rows()) {
            v_t acc(1.0);
            for (Eigen::Index i = 0; i < n_rows; i++) {
              acc *= prod(to_vector(row(v, static_cast<size_t>(i + 1))));
            }
            return acc;
          }
        }
      }
      //// (cut SB3: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("prod", static_cast<long>(v.size()));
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
