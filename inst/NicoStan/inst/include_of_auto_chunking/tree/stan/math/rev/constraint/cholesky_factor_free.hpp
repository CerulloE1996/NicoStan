#ifndef STAN_MATH_REV_CONSTRAINT_CHOLESKY_FACTOR_FREE_HPP
#define STAN_MATH_REV_CONSTRAINT_CHOLESKY_FACTOR_FREE_HPP

//// (NicoStan's own file, as stan/math/rev/constraint/corr_constrain.hpp is: stock Stan Math has cholesky_factor_free
////  in stan/math/prim/constraint/cholesky_factor_free.hpp only (lines 25-49). The overload below takes a plain
////  column-major matrix of vars and runs that body chunk by chunk, NicoStan/auto_chunking_in_var/functions/
////  cholesky_factor_free.hpp, when its M N elements are bigger than min(50, chunk_size) during an evaluation; a call
////  no chunked route took stops with a named error whilst an evaluation runs (never Stan's whole body above
////  min(50, chunk_size)); a smaller one, or one outside an evaluation, is stock's prim body. Included by
////  stan/math/rev/constraint/cholesky_factor_constrain.hpp)
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/constraint/cholesky_factor_free.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/cholesky_factor_free_declared.hpp>
#include <type_traits>

namespace stan {
namespace math {

template <typename S, require_var_t<S>* = nullptr>
inline auto cholesky_factor_free(const Eigen::Matrix<S, -1, -1>& y) {
  using matrix_of_vars = std::decay_t<decltype(y)>;
  if (::nico::chunked_functions::cholesky_factor_free_runs_by_chunks(y)) {
    return ::nico::chunked_functions::cholesky_factor_free_by_chunks(y);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("cholesky_factor_free", static_cast<long>(y.size()));
  return cholesky_factor_free<matrix_of_vars>(y);
}

}  // namespace math
}  // namespace stan
#endif
#endif
