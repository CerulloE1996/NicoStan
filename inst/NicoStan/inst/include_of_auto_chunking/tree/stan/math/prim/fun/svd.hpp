#ifndef STAN_MATH_PRIM_FUN_SVD_HPP
#define STAN_MATH_PRIM_FUN_SVD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/singular_values.hpp>
#include <stan/math/prim/fun/svd_U.hpp>
#include <stan/math/prim/fun/svd_V.hpp>
#include <type_traits>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/fun/Eigen.hpp>

namespace stan {
namespace math {

/**
 * Given input matrix m, return the singular value decomposition (U,D,V)
 * such that `m = U*diag(D)*V^{T}`
 *
 * @tparam EigMat type of the matrix
 * @param m MxN input matrix
 * @return a tuple (U,D,V) where U is an orthogonal matrix, D a vector of
 * singular values (in decreasing order), and V an orthogonal matrix
 */
template <typename EigMat, require_eigen_matrix_dynamic_t<EigMat>* = nullptr,
          require_not_st_var<EigMat>* = nullptr>
std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>,
           Eigen::Matrix<base_type_t<EigMat>, -1, 1>,
           Eigen::Matrix<value_type_t<EigMat>, -1, -1>>
svd(const EigMat& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::tuple<Eigen::Matrix<value_type_t<EigMat>, -1, -1>, Eigen::Matrix<base_type_t<EigMat>, -1, 1>, Eigen::Matrix<value_type_t<EigMat>, -1, -1>> {
#endif

  if (unlikely(m.size() == 0)) {
    return std::make_tuple(Eigen::Matrix<value_type_t<EigMat>, -1, -1>(0, 0),
                           Eigen::Matrix<base_type_t<EigMat>, -1, 1>(0, 1),
                           Eigen::Matrix<value_type_t<EigMat>, -1, -1>(0, 0));
  }

  Eigen::JacobiSVD<Eigen::Matrix<value_type_t<EigMat>, -1, -1>> svd(
      m, Eigen::ComputeThinU | Eigen::ComputeThinV);
  return std::make_tuple(std::move(svd.matrixU()),
                         std::move(svd.singularValues()),
                         std::move(svd.matrixV()));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_svd>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_svd, false>(
          [](const auto&... nico_a) { return svd(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return svd(nico_a...); }(m));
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
                stan::math::svd_U(m),
                stan::math::singular_values(m),
                stan::math::svd_V(m));
          }
        }
      }
      //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements of vars)
      if constexpr (!stan::is_constant_all<std::decay_t<decltype(m)>>::value) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("svd", ::nico::chunked_functions::elements_of_an_operand(m));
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
