#ifndef STAN_MATH_REV_CONSTRAINT_CORR_CONSTRAIN_HPP
#define STAN_MATH_REV_CONSTRAINT_CORR_CONSTRAIN_HPP

//// (NicoStan's own file: stock Stan Math has corr_constrain in stan/math/prim/constraint/corr_constrain.hpp only, its
////  body tanh and, with lp, lp += sum(log1m(square(tanh_x))). The overloads below take a plain column of vars, and
////  run that body chunk by chunk, NicoStan/auto_chunking_in_var/functions/corr_constrain.hpp, when the column is
////  bigger than min(50, chunk_size), cut and read by chunks; else stock's prim body, which is elementwise tanh,
////  square, log1m and sum, each run by the engine's own routes. Included by the rev files of cholesky_corr_constrain,
////  corr_matrix_constrain and cov_matrix_constrain_lkj, the three that call corr_constrain. The result returned
////  holds no rows of its own when run by chunks: a handle onto the two stores of the evaluation)
#include <stan/math/rev/meta.hpp>
#include <stan/math/prim/constraint/corr_constrain.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/corr_constrain_declared.hpp>
//// (corr_free, the inverse of corr_constrain, its own NicoStan file beside this one, read from here so every
////  translation unit that has corr_constrain has it)
#include <stan/math/rev/constraint/corr_free.hpp>
#include <type_traits>

namespace stan {
namespace math {

template <typename S, require_var_t<S>* = nullptr>
inline auto corr_constrain(const Eigen::Matrix<S, -1, 1>& x) {
  using column_of_vars = std::decay_t<decltype(x)>;
  if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
    return ::nico::chunked_functions::corr_constrain_by_chunks<false>(x, nullptr);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("corr_constrain", static_cast<long>(x.size()));
  return corr_constrain<column_of_vars>(x);
}

template <typename S, require_var_t<S>* = nullptr>
inline auto corr_constrain(const Eigen::Matrix<S, -1, 1>& x, S& lp) {
  using column_of_vars = std::decay_t<decltype(x)>;
  if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
    return ::nico::chunked_functions::corr_constrain_by_chunks<true>(x, &lp);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("corr_constrain", static_cast<long>(x.size()));
  return corr_constrain<column_of_vars, S>(x, lp);
}

template <bool Jacobian, typename S, require_var_t<S>* = nullptr>
inline auto corr_constrain(const Eigen::Matrix<S, -1, 1>& x, S& lp) {
  using column_of_vars = std::decay_t<decltype(x)>;
  if (::nico::chunked_functions::elementwise_constrain_runs_by_chunks(x)) {
    return ::nico::chunked_functions::corr_constrain_by_chunks<Jacobian>(x, &lp);
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("corr_constrain", static_cast<long>(x.size()));
  return corr_constrain<Jacobian, column_of_vars, S>(x, lp);
}

}  // namespace math
}  // namespace stan
#endif
#endif
