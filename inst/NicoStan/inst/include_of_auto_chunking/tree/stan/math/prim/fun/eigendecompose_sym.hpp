#ifndef STAN_MATH_PRIM_FUN_EIGENDECOMPOSE_SYM_HPP
#define STAN_MATH_PRIM_FUN_EIGENDECOMPOSE_SYM_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <stan/math/prim/fun/eigenvalues_sym.hpp>
#include <stan/math/prim/fun/eigenvectors_sym.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Return the eigendecomposition of the specified symmetric matrix.
 *
 * @tparam EigMat type of the matrix
 * @param m Specified matrix.
 * @return A tuple V,D where V is a matrix where the columns are the
 * eigenvectors of m, and D is a column vector of the eigenvalues of m.
 * The eigenvalues are in ascending order of magnitude, with the eigenvectors
 * provided in the same order.
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr,
          require_not_st_var<EigMat>* = nullptr>
std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>,
           Eigen::Matrix<value_type_t<EigMat>, -1, 1>>
eigendecompose_sym(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>, Eigen::Matrix<value_type_t<EigMat>, -1, 1>> {
  //// (cut SB6 (4): a matrix of numbers too, Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eigendecompose_sym", static_cast<long>(m.size()));
#endif

  if (unlikely(m.size() == 0)) {
    return std::make_tuple(Eigen::Matrix<value_type_t<EigMat>, -1, -1>(0, 0),
                           Eigen::Matrix<value_type_t<EigMat>, -1, 1>(0, 1));
  }
  using PlainMat = plain_type_t<EigMat>;
  const PlainMat& m_eval = m;
  check_symmetric("eigendecompose_sym", "m", m_eval);

  Eigen::SelfAdjointEigenSolver<PlainMat> solver(m_eval);
  return std::make_tuple(std::move(solver.eigenvectors()),
                         std::move(solver.eigenvalues()));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose_sym>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigendecompose_sym, false>(
          [](const auto&... nico_a) { return eigendecompose_sym(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eigendecompose_sym(nico_a...); }(m));
    } else {
      if constexpr (std::is_same<value_type_t<EigMat>, stan::math::var_value<double>>::value
                    && std::is_same<
                        std::decay_t<EigMat>,
                        Eigen::Matrix<stan::math::var_value<double>, -1, -1>>::value) {
        if (m.size() > 0 && ::nico::auto_chunking::more_than_one_chunk()) {
          const auto& st = reinterpret_cast<
              const Eigen::DenseStorage<stan::math::var_value<double>, -1, -1, -1, 0>&>(m);
          if (st.nico_in_columns() || st.nico_in_rows()) {
            return std::make_tuple(
                stan::math::eigenvectors_sym(m),
                stan::math::eigenvalues_sym(m));
          }
        }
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
