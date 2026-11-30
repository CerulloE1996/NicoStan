#ifndef STAN_MATH_PRIM_FUN_COMPLEX_SCHUR_DECOMPOSE_HPP
#define STAN_MATH_PRIM_FUN_COMPLEX_SCHUR_DECOMPOSE_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/meta.hpp>
#include <complex>
#include <type_traits>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename M>
inline void complex_schur_pre_eval(const M& m) {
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
 * Return the unitary matrix of the complex Schur decomposition of the
 * specified square matrix.
 *
 * The complex Schur decomposition of a square matrix `A` produces a
 * complex unitary matrix `U` and a complex upper-triangular Schur
 * form matrix `T` such that `A = U * T * inv(U)`.  Further, the
 * unitary matrix's inverse is equal to its conjugate transpose,
 * `inv(U) = U*`, where `U*(i, j) = conj(U(j, i))`
 *
 * @tparam M type of matrix
 * @param m real matrix to decompose
 * @return complex unitary matrix of the complex Schur decomposition of the
 * specified matrix
 * @see complex_schur_decompose_t
 */
template <typename M, require_eigen_dense_dynamic_t<M>* = nullptr>
inline Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1>
complex_schur_decompose_u(const M& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1> {
  //// (no chunked route took a call that takes vars: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements; a call of numbers only has nothing to chunk)
  if constexpr (!std::is_arithmetic<stan::base_type_t<std::decay_t<decltype(m)>>>::value
                && !std::is_same<stan::base_type_t<std::decay_t<decltype(m)>>, std::complex<double>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("complex_schur_decompose_u", ::nico::chunked_functions::elements_of_an_operand(m));
  }
#endif
  if (unlikely(m.size() == 0)) {
    return m;
  }
  check_square("complex_schur_decompose_u", "m", m);
  using MatType = Eigen::Matrix<scalar_type_t<M>, -1, -1>;
#ifdef NICOSTAN_AUTO_CHUNKING
  Eigen::ComplexSchur<MatType> cs(
      [&]() -> decltype(auto) {
        if constexpr (std::is_same<std::decay_t<M>, MatType>::value) {
          return (m);
        } else {
          return MatType(m);
        }
      }());
#else
  // copy because ComplexSchur requires Eigen::Matrix type
  Eigen::ComplexSchur<MatType> cs{MatType(m)};
#endif
  return cs.matrixU();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_schur_decompose_u>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_schur_decompose_u, false>(
          [](const auto&... nico_a) { return complex_schur_decompose_u(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return complex_schur_decompose_u(nico_a...); }(m));
    } else {
      internal::complex_schur_pre_eval(m);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::complex_schur_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the Schur form matrix of the complex Schur decomposition of the
 * specified square matrix.
 *
 * @tparam M type of matrix
 * @param m real matrix to decompose
 * @return Schur form matrix of the complex Schur decomposition of the
 * specified matrix
 * @see complex_schur_decompose_u for a definition of the complex
 * Schur decomposition
 */
template <typename M, require_eigen_dense_dynamic_t<M>* = nullptr>
inline Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1>
complex_schur_decompose_t(const M& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1> {
  //// (no chunked route took a call that takes vars: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements; a call of numbers only has nothing to chunk)
  if constexpr (!std::is_arithmetic<stan::base_type_t<std::decay_t<decltype(m)>>>::value
                && !std::is_same<stan::base_type_t<std::decay_t<decltype(m)>>, std::complex<double>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("complex_schur_decompose_t", ::nico::chunked_functions::elements_of_an_operand(m));
  }
#endif
  if (unlikely(m.size() == 0)) {
    return m;
  }
  check_square("complex_schur_decompose_t", "m", m);
  using MatType = Eigen::Matrix<scalar_type_t<M>, -1, -1>;
#ifdef NICOSTAN_AUTO_CHUNKING
  Eigen::ComplexSchur<MatType> cs(
      [&]() -> decltype(auto) {
        if constexpr (std::is_same<std::decay_t<M>, MatType>::value) {
          return (m);
        } else {
          return MatType(m);
        }
      }(),
      false);
#else
  // copy because ComplexSchur requires Eigen::Matrix type
  Eigen::ComplexSchur<MatType> cs{MatType(m), false};
#endif
  return cs.matrixT();
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_schur_decompose_t>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_schur_decompose_t, false>(
          [](const auto&... nico_a) { return complex_schur_decompose_t(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return complex_schur_decompose_t(nico_a...); }(m));
    } else {
      internal::complex_schur_pre_eval(m);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::complex_schur_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return the complex Schur decomposition of the
 * specified square matrix.
 *
 * The complex Schur decomposition of a square matrix `A` produces a
 * complex unitary matrix `U` and a complex upper-triangular Schur
 * form matrix `T` such that `A = U * T * inv(U)`.  Further, the
 * unitary matrix's inverse is equal to its conjugate transpose,
 * `inv(U) = U*`, where `U*(i, j) = conj(U(j, i))`
 *
 * @tparam M type of matrix
 * @param m real matrix to decompose
 * @return a tuple (U,T) where U is the complex unitary matrix of the complex
 * Schur decomposition of `m` and T is the Schur form matrix of
 * the complex Schur decomposition of `m`
 */
template <typename M, require_eigen_dense_dynamic_t<M>* = nullptr>
inline std::tuple<Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1>,
                  Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1>>
complex_schur_decompose(const M& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::tuple<Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1>, Eigen::Matrix<complex_return_t<scalar_type_t<M>>, -1, -1>> {
  //// (no chunked route took a call that takes vars: Stan's own whole body never runs above min(50, chunk_size)
  ////  elements; a call of numbers only has nothing to chunk)
  if constexpr (!std::is_arithmetic<stan::base_type_t<std::decay_t<decltype(m)>>>::value
                && !std::is_same<stan::base_type_t<std::decay_t<decltype(m)>>, std::complex<double>>::value) {
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("complex_schur_decompose", ::nico::chunked_functions::elements_of_an_operand(m));
  }
#endif
  if (unlikely(m.size() == 0)) {
    return std::make_tuple(m, m);
  }
  check_square("complex_schur_decompose", "m", m);
  using MatType = Eigen::Matrix<scalar_type_t<M>, -1, -1>;
#ifdef NICOSTAN_AUTO_CHUNKING
  Eigen::ComplexSchur<MatType> cs(
      [&]() -> decltype(auto) {
        if constexpr (std::is_same<std::decay_t<M>, MatType>::value) {
          return (m);
        } else {
          return MatType(m);
        }
      }());
#else
  // copy because ComplexSchur requires Eigen::Matrix type
  Eigen::ComplexSchur<MatType> cs{MatType(m)};
#endif
  return std::make_tuple(std::move(cs.matrixU()), std::move(cs.matrixT()));
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_schur_decompose>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_complex_schur_decompose, false>(
          [](const auto&... nico_a) { return complex_schur_decompose(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return complex_schur_decompose(nico_a...); }(m));
    } else {
      internal::complex_schur_pre_eval(m);
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    internal::complex_schur_pre_eval(m);
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan
#endif
