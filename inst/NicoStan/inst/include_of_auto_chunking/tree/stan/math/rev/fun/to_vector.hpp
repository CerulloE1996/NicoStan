#ifndef STAN_MATH_REV_FUN_TO_VECTOR_HPP
#define STAN_MATH_REV_FUN_TO_VECTOR_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>

namespace stan {
namespace math {

/**
 * Reshape a `var_value<Matrix>` to a `var_value<ColumnVector>`.
 * @tparam EigMat Inner type of the `var_value` that must inherit from
 *  `Eigen::EigenBase`.
 * @param x A var whose inner matrix type is to be reshaped to an Column matrix.
 * @return A view of the original `x` with inner value and adjoint matrices
 *  mapped to a column vector.
 */
template <typename EigMat, require_eigen_t<EigMat>* = nullptr>
inline auto to_vector(const var_value<EigMat>& x) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
#endif

  using view_type = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
  return var_value<view_type>(new vari_view<view_type>(
      view_type(x.vi_->val_.data(), x.rows() * x.cols()),
      view_type(x.vi_->adj_.data(), x.rows() * x.cols())));

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector>(x)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_vector, false>(
          [](const auto&... nico_a) { return to_vector(nico_a...); }, x);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_vector(nico_a...); }(x));
    } else {
      //// (cut SB2: no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements
      ////  or more)
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_vector", static_cast<long>(x.size()));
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
