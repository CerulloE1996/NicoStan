#ifndef STAN_MATH_PRIM_FUN_DISTANCE_HPP
#define STAN_MATH_PRIM_FUN_DISTANCE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/distance_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <cstring>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/squared_distance.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <cmath>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Returns the distance between two scalars.
 *
 * @tparam T1 type of first scalar.
 * @tparam T2 type of second scalar
 * @param x1 First scalar.
 * @param x2 Second scalar.
 * @return Distance between two scalars
 * @throw std::domain_error If the arguments are not finite.
 */
template <typename T1, typename T2,
          require_all_stan_scalar_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2> distance(const T1& x1, const T2& x2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
#endif
  check_finite("distance", "x1", x1);
  check_finite("distance", "x2", x2);
  return abs(x1 - x2);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_distance>(x1, x2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_distance, false>(
          [](const auto&... nico_a) { return distance(nico_a...); }, x1, x2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return distance(nico_a...); }(x1, x2));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the distance between the specified vectors.
 *
 * @tparam T1 type of the first vector (must be derived from \c
 * Eigen::MatrixBase and have one compile time dimension equal to 1)
 * @tparam T2 type of the second vector (must be derived from \c
 * Eigen::MatrixBase and have one compile time dimension equal to 1)
 * @param x1 First vector.
 * @param x2 Second vector.
 * @return Distance between the vectors.
 * @throw std::domain_error If the vectors are not the same
 * size.
 */
template <typename T1, typename T2, require_all_vector_t<T1, T2>* = nullptr>
inline return_type_t<T1, T2> distance(const T1& x1, const T2& x2) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (two columns, of vars or numbers, at least one of vars, bigger than min(50, chunk_size): Stan's own
  ////  sqrt(squared_distance(x1, x2)) chunk by chunk, functions/distance.hpp; agent 032, 25 Nov)
  if constexpr (std::is_same<return_type_t<T1, T2>, stan::math::var_value<double>>::value
                //// (cut DM2: stanc's data vector, Eigen::Map<Eigen::Matrix<double, -1, 1>>, read in place as a plain one)
                && (std::is_same<std::decay_t<T1>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<stan::math::var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value)) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x1.size()))
        && ::nico::chunked_functions::rows_are_read_by_chunks(x1)
        && ::nico::chunked_functions::rows_are_read_by_chunks(x2)) {
      return ::nico::chunked_functions::distance_by_chunks(x1, x2);
    }
  }
  auto nico_body_of_the_call = [&]() -> return_type_t<T1, T2> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("distance",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(x1),
                                                                           ::nico::chunked_functions::elements_of_an_operand(x2)));
#endif
  using std::sqrt;
  check_matching_sizes("distance", "x1", x1, "x2", x2);
  return sqrt(squared_distance(x1, x2));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_distance>(x1, x2)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_distance, false>(
          [](const auto&... nico_a) { return distance(nico_a...); }, x1, x2);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return distance(nico_a...); }(x1, x2));
    } else {
      using d1_t = std::decay_t<T1>;
      using d2_t = std::decay_t<T2>;
      using v_t = return_type_t<T1, T2>;
      if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                    //// (cut DM5b: stanc's data row Map, as the plain row)
                    && (std::is_same<d1_t, Eigen::Matrix<v_t, 1, -1>>::value
                        || std::is_same<d2_t, Eigen::Matrix<v_t, 1, -1>>::value
                        || std::is_same<d1_t, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<d2_t, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<d1_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
                        || std::is_same<d2_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value)) {
        if (::nico::auto_chunking::more_than_one_chunk()
            && x1.size() > 0 && x1.size() == x2.size()
            && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x1.size())) || ::nico::auto_chunking::element_is_the_engines(x1) || ::nico::auto_chunking::element_is_the_engines(x2))
            && ::nico::auto_chunking::buffer_can_wait(x1.size())
            && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x1.size()))) {
          check_matching_sizes("distance", "x1", x1, "x2", x2);
          auto as_col = [](const auto& x) -> decltype(auto) {
            using xd_t = std::decay_t<decltype(x)>;
            if constexpr (std::is_same<xd_t, Eigen::Matrix<v_t, 1, -1>>::value) {
              return to_vector(x);
            } else if constexpr (std::is_same<xd_t, Eigen::Matrix<double, 1, -1>>::value) {
              const Eigen::Index _n = x.size();
              double* const _b = ::nico::auto_chunking::numbers_on_the_arena(_n);
              std::memcpy(_b, x.data(), static_cast<std::size_t>(_n) * sizeof(double));
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(_b, _n);
            } else if constexpr (std::is_same<xd_t, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value) {
              //// (cut DM5: stanc's data row lives for the model, so its numbers are read in place as a column Map)
              return Eigen::Map<const Eigen::Matrix<double, -1, 1>>(x.data(), x.size());
            } else {
              return x;
            }
          };
          return sqrt(squared_distance(as_col(x1), as_col(x2)));
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; agent 032)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("distance", static_cast<long>(x1.size()));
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
