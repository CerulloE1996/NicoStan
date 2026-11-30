#ifndef STAN_MATH_PRIM_FUN_EIGENVECTORS_HPP
#define STAN_MATH_PRIM_FUN_EIGENVECTORS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/err.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <type_traits>
#endif

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename M>
inline void eigenvectors_pre_eval(const M& m) {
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
 * Return the eigenvectors of a (real-valued) matrix
 *
 * @tparam EigMat type of real matrix argument
 * @param[in] m matrix to find the eigenvectors of. Must be square and have a
 * non-zero size.
 * @return a complex-valued matrix with columns representing the eigenvectors of
 * `m`
 */
template <typename EigMat, require_eigen_matrix_dynamic_t<EigMat>* = nullptr,
          require_not_vt_complex<EigMat>* = nullptr>
inline Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, -1>
eigenvectors(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, -1> {
  //// (a matrix of vars: Eigen's EigenSolver iterates on the whole K x K matrix of vars; no chunked route takes it, so
  ////  Stan's own whole body never runs above min(50, chunk_size) elements)
  if constexpr (is_var<value_type_t<EigMat>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eigenvectors", static_cast<long>(m.size()));
  }
#endif
  if (unlikely(m.size() == 0)) {
    return Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, -1>(0, 0);
  }
  check_square("eigenvectors", "m", m);
  using PlainMat = plain_type_t<EigMat>;
  const PlainMat& m_eval = m;

  Eigen::EigenSolver<PlainMat> solver(m_eval);
  return solver.eigenvectors();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigenvectors>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigenvectors, false>(
          [](const auto&... nico_a) { return eigenvectors(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eigenvectors(nico_a...); }(m));
    } else {
      internal::eigenvectors_pre_eval(m);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::eigenvectors_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the eigenvectors of a (complex-valued) matrix
 *
 * @tparam EigCplxMat type of complex matrix argument
 * @param[in] m matrix to find the eigenvectors of. Must be square and have a
 * non-zero size.
 * @return a complex-valued matrix with columns representing the eigenvectors of
 * `m`
 */
template <typename EigCplxMat,
          require_eigen_matrix_dynamic_vt<is_complex, EigCplxMat>* = nullptr>
inline Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, -1>
eigenvectors(const EigCplxMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, -1> {
  //// (cut SB6 (4): a complex matrix of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eigenvectors", static_cast<long>(m.size()));
#endif
  if (unlikely(m.size() == 0)) {
    return Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, -1>(0,
                                                                             0);
  }
  check_square("eigenvectors", "m", m);
  using PlainMat = Eigen::Matrix<scalar_type_t<EigCplxMat>, -1, -1>;
  const PlainMat& m_eval = m;

  Eigen::ComplexEigenSolver<PlainMat> solver(m_eval);
  return solver.eigenvectors();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigenvectors>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigenvectors, false>(
          [](const auto&... nico_a) { return eigenvectors(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eigenvectors(nico_a...); }(m));
    } else {
      internal::eigenvectors_pre_eval(m);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::eigenvectors_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
