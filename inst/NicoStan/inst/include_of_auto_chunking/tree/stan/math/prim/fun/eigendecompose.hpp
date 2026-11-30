#ifndef STAN_MATH_PRIM_FUN_EIGENDECOMPOSE_HPP
#define STAN_MATH_PRIM_FUN_EIGENDECOMPOSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/meta.hpp>
#include <complex>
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
inline void eigendecompose_pre_eval(const M& m) {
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
 * Return the eigendecomposition of a (real-valued) matrix
 *
 * @tparam EigMat type of real matrix argument
 * @param[in] m matrix to find the eigendecomposition of. Must be square and
 * have a non-zero size.
 * @return A tuple V,D where V is a matrix where the columns are the
 * complex-valued eigenvectors of `m` and D is a complex-valued column vector
 * with entries the eigenvectors of `m`
 */
template <typename EigMat, require_eigen_matrix_dynamic_t<EigMat>* = nullptr,
          require_not_vt_complex<EigMat>* = nullptr>
inline std::tuple<Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, -1>,
                  Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, 1>>
eigendecompose(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::tuple<Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, -1>, Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, 1>> {
  //// (no chunked route took a call that takes vars: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements; a call of numbers only has nothing to chunk)
  if constexpr (!std::is_arithmetic<stan::base_type_t<std::decay_t<decltype(m)>>>::value
                && !std::is_same<stan::base_type_t<std::decay_t<decltype(m)>>, std::complex<double>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eigendecompose", ::nico::chunked_functions::elements_of_an_operand(m));
  }
#endif
  if (unlikely(m.size() == 0)) {
    return std::make_tuple(
        Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, -1>(0, 0),
        Eigen::Matrix<complex_return_t<value_type_t<EigMat>>, -1, 1>(0, 1));
  }
  check_square("eigendecompose", "m", m);

  using PlainMat = plain_type_t<EigMat>;
  const PlainMat& m_eval = m;

  Eigen::EigenSolver<PlainMat> solver(m_eval);
  return std::make_tuple(std::move(solver.eigenvectors()),
                         std::move(solver.eigenvalues()));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose, false>(
          [](const auto&... nico_a) { return eigendecompose(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eigendecompose(nico_a...); }(m));
    } else {
      internal::eigendecompose_pre_eval(m);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::eigendecompose_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the eigendecomposition of a (complex-valued) matrix
 *
 * @tparam EigCplxMat type of complex matrix argument
 * @param[in] m matrix to find the eigendecomposition of. Must be square and
 * have a non-zero size.
 * @return A tuple V,D where V is a matrix where the columns are the
 * complex-valued eigenvectors of `m` and D is a complex-valued column vector
 * with entries the eigenvectors of `m`
 */
template <typename EigCplxMat,
          require_eigen_matrix_dynamic_vt<is_complex, EigCplxMat>* = nullptr>
inline std::tuple<
    Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, -1>,
    Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, 1>>
eigendecompose(const EigCplxMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::tuple< Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, -1>, Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, 1>> {
  //// (no chunked route took a call that takes vars: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements; a call of numbers only has nothing to chunk)
  if constexpr (!std::is_arithmetic<stan::base_type_t<std::decay_t<decltype(m)>>>::value
                && !std::is_same<stan::base_type_t<std::decay_t<decltype(m)>>, std::complex<double>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eigendecompose", ::nico::chunked_functions::elements_of_an_operand(m));
  }
#endif
  if (unlikely(m.size() == 0)) {
    return std::make_tuple(
        Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, -1>(0, 0),
        Eigen::Matrix<complex_return_t<value_type_t<EigCplxMat>>, -1, 1>(0, 1));
  }
  check_square("eigendecompose", "m", m);

  using PlainMat = Eigen::Matrix<scalar_type_t<EigCplxMat>, -1, -1>;
  const PlainMat& m_eval = m;

  Eigen::ComplexEigenSolver<PlainMat> solver(m_eval);

  return std::make_tuple(std::move(solver.eigenvectors()),
                         std::move(solver.eigenvalues()));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose, false>(
          [](const auto&... nico_a) { return eigendecompose(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eigendecompose(nico_a...); }(m));
    } else {
      internal::eigendecompose_pre_eval(m);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::eigendecompose_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
