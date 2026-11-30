#ifndef STAN_MATH_REV_CONSTRAINT_CORR_FREE_HPP
#define STAN_MATH_REV_CONSTRAINT_CORR_FREE_HPP

//// (NicoStan's own file, as stan/math/rev/constraint/corr_constrain.hpp is: stock Stan Math has corr_free in
////  stan/math/prim/constraint/corr_free.hpp only (lines 27-31), its body check_bounded then atanh(y). The overload
////  below takes a plain column of vars and runs that body chunk by chunk, NicoStan/auto_chunking_in_var/functions/
////  corr_free.hpp, when the column is bigger than min(50, chunk_size), cut and read by chunks; a call no chunked route
////  took stops with a named error whilst an evaluation runs (never Stan's whole body above min(50, chunk_size)); a
////  smaller one, or one outside an evaluation, is stock's prim body. Included by
////  stan/math/rev/constraint/corr_constrain.hpp)
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/constraint/corr_free.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_free_declared.hpp>
#include <type_traits>

namespace stan {
namespace math {

template <typename S, require_var_t<S>* = nullptr>
inline auto corr_free(const Eigen::Matrix<S, -1, 1>& y) {
  using column_of_vars = std::decay_t<decltype(y)>;
  if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(y.size()))
      && ::nico::chunked_functions::elementwise_constrain_runs_by_chunks(y)) {
    return ::nico::chunked_functions::corr_free_by_chunks(y);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("corr_free", static_cast<long>(y.size()));
  return corr_free<column_of_vars>(y);
}

}  // namespace math
}  // namespace stan
#endif
#endif
