#ifndef STAN_MATH_REV_FUN_FILL_HPP
#define STAN_MATH_REV_FUN_FILL_HPP

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/prim/fun/fill.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Fill the specified container with the specified value.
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
          require_var_t<S>* = nullptr>
inline void fill(VarMat& x, const S& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/fill.hpp: more than min(50, chunk_size) elements, an evaluation
  ////  running and no chunk running)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
    ::nico::chunked_functions::fill_by_chunks(x, y);
    return;
  }
#endif
  arena_t<plain_type_t<value_type_t<VarMat>>> prev_vals(x.val().eval());
  x.vi_->val_.fill(y.val());
  reverse_pass_callback([x, y, prev_vals]() mutable {
    x.vi_->val_ = prev_vals;
    y.adj() += x.adj().sum();
    x.adj().setZero();
  });
}

/**
 * Fill the specified container with the specified value.
 *
 * The specified matrix is filled by element.
 *
 * @tparam VarMat a `var_value` with inner type from `EigenBase`
 * @tparam S An arithmetic type.
 *
 * @param x Container.
 * @param y Value.
 */
template <typename VarMat, typename S, require_var_matrix_t<VarMat>* = nullptr,
          require_arithmetic_t<S>* = nullptr>
inline void fill(VarMat& x, const S& y) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/fill.hpp: more than min(50, chunk_size) elements, an evaluation
  ////  running and no chunk running)
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()))) {
    ::nico::chunked_functions::fill_by_chunks(x, y);
    return;
  }
#endif
  arena_t<plain_type_t<value_type_t<VarMat>>> prev_vals(x.val().eval());
  x.vi_->val_.fill(y);
  reverse_pass_callback([x, prev_vals]() mutable {
    x.vi_->val_ = prev_vals;
    x.adj().setZero();
  });
}

}  // namespace math
}  // namespace stan

#endif
