#ifndef STAN_MATH_PRIM_FUN_GET_REAL_HPP
#define STAN_MATH_PRIM_FUN_GET_REAL_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <complex>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/real_and_imaginary_parts_of_an_array_of_complex_vars_declared.hpp>
#include <type_traits>
#endif

namespace stan {
namespace math {

/**
 * Return the real component of the complex argument.
 *
 * @tparam T value type of complex argument
 * @param[in] z complex value whose real component is extracted
 * @return real component of argument
 */
template <typename T>
inline T get_real(const std::complex<T>& z) {
  return z.real();
}

/**
 * Return the real component of the complex argument.
 *
 * @tparam Eig A type derived from `Eigen::EigenBase`
 * @param[in] z complex value whose real component is extracted
 * @return real component of argument
 */
template <typename Eig, require_eigen_vt<is_complex, Eig>* = nullptr>
inline auto get_real(const Eig& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a plain column or row of complex vars, chunk by chunk: the route of the std::vector overload below,
  ////  functions/real_and_imaginary_parts_of_an_array_of_complex_vars.hpp, z read in place as 2n vars and its real
  ////  parts gathered into the store of the evaluation; at every size, as the route's plain result and Stan's own
  ////  expression z.real() cannot be one auto return type; every other type: Stan's own body in the else below)
  if constexpr (std::is_same<std::decay_t<Eig>, Eigen::Matrix<std::complex<var_value<double>>, -1, 1>>::value
                || std::is_same<std::decay_t<Eig>, Eigen::Matrix<std::complex<var_value<double>>, 1, -1>>::value) {
    //// (a column of complex autodiff variables held as its two parts (a chunked to_complex,
    ////  storage_of_a_vector_of_var.hpp nico_storage_of_a_vector_of_complex_vars): its real part IS the real source's
    ////  operation, so the result is a column holding that operation, read in place, nothing made)
    if constexpr (std::is_same<std::decay_t<Eig>, Eigen::Matrix<std::complex<var_value<double>>, -1, 1>>::value) {
      const std::uintptr_t nico_real_part
          = reinterpret_cast<const Eigen::DenseStorage<std::complex<var_value<double>>, -1, -1, 1, 0>&>(z).nico_real_part();
      if (nico_real_part != 0) {
        return ::nico::chunked_functions::part_of_a_complex_column_held_as_its_two_parts<
            Eigen::Matrix<var_value<double>, -1, 1>>(nico_real_part, static_cast<long>(z.size()));
      }
    }
    return ::nico::chunked_functions::get_real_by_chunks<
        Eigen::Matrix<var_value<double>, std::decay_t<Eig>::RowsAtCompileTime, std::decay_t<Eig>::ColsAtCompileTime>>(z);
  } else {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements; cut SB6
  ////  (4), the checker's 08:4x point: the stop is the lambda's first statement, for vars and numbers alike)
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("get_real", ::nico::chunked_functions::elements_of_an_operand(z));
#endif

  return z.real();

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_get_real>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_get_real, false>(
          [](const auto&... nico_a) { return get_real(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return get_real(nico_a...); }(z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
  }
#endif
}

/**
 * Return the real component of the complex argument.
 *
 * @tparam StdVec A `std::vector` type with complex scalar type
 * @param[in] z complex value whose real component is extracted
 * @return real component of argument
 */
template <typename StdVec, require_std_vector_st<is_complex, StdVec>* = nullptr>
inline auto get_real(const StdVec& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  using nico_part_t = base_type_t<StdVec>;
  if constexpr (is_var<nico_part_t>::value
                && std::is_same<std::decay_t<StdVec>, std::vector<std::complex<nico_part_t>>>::value) {
    //// (chunk by chunk: functions/real_and_imaginary_parts_of_an_array_of_complex_vars.hpp, the gather of the real parts)
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(z.size()))) {
      return ::nico::chunked_functions::get_real_by_chunks<std::vector<nico_part_t>>(z);
    }
  }
  if constexpr (is_var<nico_part_t>::value) {
    //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("get_real", static_cast<long>(z.size()));
  }
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("get_real", ::nico::chunked_functions::elements_of_an_operand(z));
#endif

  promote_scalar_t<base_type_t<StdVec>, StdVec> result(z.size());
  std::transform(z.begin(), z.end(), result.begin(),
                 [](auto&& x) { return get_real(x); });
  return result;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_get_real>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_get_real, false>(
          [](const auto&... nico_a) { return get_real(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return get_real(nico_a...); }(z));
    } else {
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
