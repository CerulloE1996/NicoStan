#ifndef STAN_MATH_REV_FUN_INITIALIZE_FILL_HPP
#define STAN_MATH_REV_FUN_INITIALIZE_FILL_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/initialize_fill.hpp>
#include <vector>

namespace stan {
namespace math {

/**
 * Fill the specified container with the specified value. This function does
 * not perform a callback to propogate the adjoints upward
 *
 * The specified matrix is filled by element.
 *
 * @tparam VarMat a `var_value` with inner type from `EigenBase`
 * @tparam S A var.
 *
 * @param x Container.
 * @param y Value.
 */
template <typename VarMat, typename S, require_var_matrix_t<VarMat>* = nullptr,
          require_stan_scalar_t<S>* = nullptr>
inline void initialize_fill(VarMat& x, const S& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (more than min(50, chunk_size) elements: Stan's own fill, on each chunk of the calculator's chunks
  ////  (for_each_chunk, chunk_size_of); in place, nothing made)
  if (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x.size()))) {
    const double yv = value_of(y);
    double* const dst = x.vi_->val_.data();
    ::nico::auto_chunking::for_each_chunk(static_cast<long>(x.size()), [&](const long b, const long len) {
      Eigen::Map<Eigen::Array<double, -1, 1>>(dst + b, len).setConstant(yv);
    });
    return;
  }
#endif
  x.vi_->val_.fill(value_of(y));
}

}  // namespace math
}  // namespace stan

#endif
