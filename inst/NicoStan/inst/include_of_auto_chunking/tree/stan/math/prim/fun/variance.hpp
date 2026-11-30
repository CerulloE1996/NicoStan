#ifndef STAN_MATH_PRIM_FUN_VARIANCE_HPP
#define STAN_MATH_PRIM_FUN_VARIANCE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/mean.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Returns the sample variance (divide by length - 1) of the
 * coefficients in the specified matrix
 *
 * @tparam EigMat type inheriting from `EigenBase` that does not have an `var`
 *  scalar type.
 *
 * @param m matrix
 * @return sample variance of coefficients
 * @throw <code>std::invalid_argument</code> if the matrix has size zero
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr,
          require_not_vt_var<EigMat>* = nullptr>
inline value_type_t<EigMat> variance(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> value_type_t<EigMat> {
#endif

  using value_t = value_type_t<EigMat>;
  const auto& mat = to_ref(m);
  check_nonzero_size("variance", "m", mat);
  if (mat.size() == 1) {
    return value_t{0.0};
  }
  return (mat.array() - mat.mean()).square().sum() / value_t(mat.size() - 1.0);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance, false>(
          [](const auto&... nico_a) { return variance(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return variance(nico_a...); }(m));
    } else {
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(m)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("variance", ::nico::chunked_functions::elements_of_an_operand(m));
      }
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns the sample variance (divide by length - 1) of the
 * coefficients in the specified standard vector.
 *
 * @tparam StdVec A standard library vector that does not contain a var.
 * @param v specified vector
 * @return sample variance of vector
 * @throw <code>std::invalid_argument</code> if the vector has size zero
 */
template <typename StdVec, require_std_vector_t<StdVec>* = nullptr,
          require_not_vt_var<StdVec>* = nullptr>
inline value_type_t<StdVec> variance(const StdVec& v) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> value_type_t<StdVec> {
#endif

  using eigen_t = Eigen::Matrix<value_type_t<StdVec>, -1, 1>;
  return variance(Eigen::Map<const eigen_t>(v.data(), v.size()));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(v)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance>(v)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_variance, false>(
          [](const auto&... nico_a) { return variance(nico_a...); }, v);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(v)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return variance(nico_a...); }(v));
    } else {
      //// (no stop here, by #3's read: Stan's body of this overload is one call of the Eigen overload above,
      ////  which holds the chunked route and its own stop; a stop here would fire first, a false stop)
      //// if constexpr (not stan::is_constant_all<std::decay_t<decltype(v)>>::value) {
      ////   ::nico::chunked_functions::stop_if_stans_whole_body_would_run("variance", ::nico::chunked_functions::elements_of_an_operand(v));
      //// }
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
