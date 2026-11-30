#ifndef STAN_MATH_PRIM_FUN_CONJ_HPP
#define STAN_MATH_PRIM_FUN_CONJ_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <complex>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

namespace stan {
namespace math {

/**
 * Return the complex conjugate the complex argument.
 *
 * @tparam V value type of argument
 * @param[in] z argument
 * @return complex conjugate of the argument
 */
template <typename V, require_complex_bt<std::is_arithmetic, V>* = nullptr>
inline auto conj(const V& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  return std::conj(z);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj, false>(
          [](const auto&... nico_a) { return conj(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return conj(nico_a...); }(z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the complex conjugate the complex argument.
 *
 * @tparam V value type of argument
 * @param[in] z argument
 * @return complex conjugate of the argument
 */
template <typename V, require_complex_bt<is_autodiff, V>* = nullptr>
inline V conj(const V& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> V {
#endif

  return {z.real(), -z.imag()};

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj, false>(
          [](const auto&... nico_a) { return conj(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return conj(nico_a...); }(z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the complex conjugate the Eigen object.
 *
 * @tparam Eig A type derived from `Eigen::EigenBase` with an inner complex
 * autodiff type.
 * @param[in] z argument
 * @return complex conjugate of the argument
 */
template <typename Eig, require_eigen_vt<is_complex, Eig>* = nullptr>
inline auto conj(Eig&& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (is_var<base_type_t<Eig>>::value) {
    //// (no chunked route takes a matrix of complex vars yet: each element's conj makes a new var, -z.imag(); Stan's
    ////  own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("conj", static_cast<long>(z.size()));
  }
  auto nico_body_of_the_call = [&]() {
#endif

  return make_holder(
      [](auto&& z_inner) {
        return z_inner.unaryExpr([](auto&& z_i) { return conj(z_i); });
      },
      std::forward<Eig>(z));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj, false>(
          [](const auto&... nico_a) { return conj(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return conj(nico_a...); }(z));
    } else {
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the complex conjugate the vector with complex scalar components.
 *
 * @tparam StdVec A `std::vector` type with complex scalar type
 * @param[in] z argument
 * @return complex conjugate of the argument
 */
template <typename StdVec, require_std_vector_st<is_complex, StdVec>* = nullptr>
inline auto conj(const StdVec& z) {
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (is_var<base_type_t<StdVec>>::value) {
    //// (no chunked route takes an array of complex vars yet: its result is an array of complex vars, which the
    ////  engine cannot hold over its stores; Stan's own whole body never runs above min(50, chunk_size) elements)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("conj", static_cast<long>(z.size()));
  }
  auto nico_body_of_the_call = [&]() {
#endif

  const auto z_size = z.size();
  promote_scalar_t<scalar_type_t<StdVec>, StdVec> result(z_size);
  for (std::size_t i = 0; i < z_size; ++i) {
    result[i] = conj(z[i]);
  }
  return result;

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(z)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj>(z)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_conj, false>(
          [](const auto&... nico_a) { return conj(nico_a...); }, z);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(z)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return conj(nico_a...); }(z));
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
