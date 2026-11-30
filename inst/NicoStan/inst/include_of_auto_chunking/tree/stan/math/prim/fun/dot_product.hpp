#ifndef STAN_MATH_PRIM_FUN_DOT_PRODUCT_HPP
#define STAN_MATH_PRIM_FUN_DOT_PRODUCT_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <cstring>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <vector>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the dot product of the specified vectors.
 *
 * @param v1 First vector.
 * @param v2 Second vector.
 * @return Dot product of the vectors.
 * @throw std::invalid_argument If the vectors are not the same
 * size or if they are both not vector dimensioned.
 */
template <typename Vec1, typename Vec2,
          require_all_eigen_vector_t<Vec1, Vec2> * = nullptr,
          require_not_var_t<return_type_t<Vec1, Vec2>> * = nullptr>
inline auto dot_product(const Vec1 &v1, const Vec2 &v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
  //// (cut SB6 (4): vectors of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run(
      "dot_product", static_cast<long>(v1.size() > v2.size() ? v1.size() : v2.size()));
#endif
  check_matching_sizes("dot_product", "v1", v1, "v2", v2);
  return v1.dot(v2);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product, false>(
          [](const auto&... nico_a) { return dot_product(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dot_product(nico_a...); }(v1, v2));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the dot product of the specified arrays.
 *
 * @param v1 First array.
 * @param v2 Second array.
 * @param length Length of both arrays.
 */
template <typename Scalar1, typename Scalar2,
          require_all_stan_scalar_t<Scalar1, Scalar2> * = nullptr,
          require_all_not_var_t<Scalar1, Scalar2> * = nullptr>
inline auto dot_product(const Scalar1 *v1, const Scalar2 *v2, size_t length) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif
  return_type_t<Scalar1, Scalar2> result = 0;
  for (size_t i = 0; i < length; i++) {
    result += v1[i] * v2[i];
  }
  return result;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2), decltype(length)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product>(v1, v2, length)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product, false>(
          [](const auto&... nico_a) { return dot_product(nico_a...); }, v1, v2, length);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2), decltype(length)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dot_product(nico_a...); }(v1, v2, length));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the dot product of the specified arrays.
 *
 * @param v1 First array.
 * @param v2 Second array.
 * @throw std::domain_error if the vectors are not the same size.
 */
template <typename Scalar1, typename Scalar2, typename Alloc1, typename Alloc2,
          require_all_stan_scalar_t<Scalar1, Scalar2> * = nullptr>
inline return_type_t<Scalar1, Scalar2> dot_product(
    const std::vector<Scalar1, Alloc1> &v1,
    const std::vector<Scalar2, Alloc2> &v2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<Scalar1, Scalar2> {
#endif
  check_matching_sizes("dot_product", "v1", v1, "v2", v2);

  if (v1.size() == 0) {
    return 0.0;
  }

  return dot_product(as_column_vector_or_scalar(v1),
                     as_column_vector_or_scalar(v2));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v1), decltype(v2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product>(v1, v2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_dot_product, false>(
          [](const auto&... nico_a) { return dot_product(nico_a...); }, v1, v2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v1), decltype(v2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return dot_product(nico_a...); }(v1, v2));
    } else {
      using v_t = return_type_t<Scalar1, Scalar2>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    && (std::is_same<Scalar1, v_t>::value || std::is_same<Scalar1, double>::value)
                    && (std::is_same<Scalar2, v_t>::value || std::is_same<Scalar2, double>::value)) {
        const Eigen::Index n = static_cast<Eigen::Index>(v1.size());
        if (::nico::auto_chunking::more_than_one_chunk()
            && ::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n)) && v1.size() == v2.size()
            && ::nico::auto_chunking::buffer_can_wait(n)
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
          bool ok1 = true;
          bool ok2 = true;
          if constexpr (std::is_same<Scalar1, v_t>::value) {
            ok1 = ::nico::auto_chunking::is_a_held_op_array(v1)
                  || ::nico::auto_chunking::is_a_nuisance_array(v1);
          }
          if constexpr (std::is_same<Scalar2, v_t>::value) {
            ok2 = ::nico::auto_chunking::is_a_held_op_array(v2)
                  || ::nico::auto_chunking::is_a_nuisance_array(v2);
          }
          if (ok1 && ok2) {
            auto as_col = [](const auto& arr) {
              using sc_t = typename std::decay_t<decltype(arr)>::value_type;
              if constexpr (std::is_same<sc_t, v_t>::value) {
                return to_vector(arr);
              } else {
                //// (the array's own numbers, read where they are: nothing copied)
                return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(arr.data(), static_cast<Eigen::Index>(arr.size()));
              }
            };
            return dot_product(as_col(v1), as_col(v2));
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(v1)>, std::decay_t<decltype(v2)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("dot_product", std::max(::nico::chunked_functions::elements_of_an_operand(v1), ::nico::chunked_functions::elements_of_an_operand(v2)));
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
