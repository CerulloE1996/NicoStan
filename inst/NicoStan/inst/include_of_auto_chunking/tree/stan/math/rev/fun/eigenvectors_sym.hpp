#ifndef STAN_MATH_REV_FUN_EIGENVECTORS_HPP
#define STAN_MATH_REV_FUN_EIGENVECTORS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_fixed_width_part_1.hpp>
#endif

#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/core.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>
#include <stan/math/rev/core/typedefs.hpp>
#include <stan/math/prim/err/check_symmetric.hpp>
#include <stan/math/prim/err/check_nonzero_size.hpp>
#include <stan/math/prim/fun/typedefs.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/prim/fun/eigenvectors_sym.hpp>

namespace stan {
namespace math {

/**
 * Return the eigenvectors of the specified symmetric matrix.
 *
 * @tparam T type of input matrix.
 * @param m Specified matrix.
 * @return Eigenvectors of matrix.
 */
template <typename T, require_rev_matrix_t<T>* = nullptr>
inline auto eigenvectors_sym(const T& m) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (a K x K matrix of vars bigger than min(50, chunk_size): Stan's own maths, the solve in the store and the reverse
  ////  a chunk of columns at a time, functions/eigenvectors_sym_by_columns.hpp; at the top of the body, before the
  ////  every-call steps below, as prim/fun/erf.hpp:58-64)
  if (::nico::chunked_functions::square_matrix_runs_by_chunks(m)) {
    // check_symmetric("eigenvectors_sym", "m", m);
    //// (stock's check runs on the K x K values in the store, before the solve: symmetric_eigen_run_by_columns,
    ////  square_matrix_of_vars_run_by_columns.hpp; here it read the held m whole)
    return return_var_matrix_t<T>(::nico::chunked_functions::eigenvectors_sym_by_chunks(m));
  }
  auto nico_body_of_the_call = [&]() -> return_var_matrix_t<T> {
  //// (no chunked route took the call: Stan's own whole body never runs above min(50, chunk_size) elements)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("eigenvectors_sym", ::nico::chunked_functions::elements_of_an_operand(m));
#endif

  using return_t = return_var_matrix_t<T>;
  if (unlikely(m.size() == 0)) {
    return return_t(Eigen::Matrix<double, -1, -1>(0, 0));
  }
  check_symmetric("eigenvectors_sym", "m", m);

  auto arena_m = to_arena(m);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, -1, -1>> solver(arena_m.val());
  arena_t<return_t> eigenvecs = solver.eigenvectors();
  auto eigenvals = to_arena(solver.eigenvalues());

  reverse_pass_callback([arena_m, eigenvals, eigenvecs]() mutable {
    const auto p = arena_m.val().cols();
    Eigen::Matrix<double, -1, -1> f = (1
                         / (eigenvals.rowwise().replicate(p).transpose()
                            - eigenvals.rowwise().replicate(p))
                               .array());
    f.diagonal().setZero();
    arena_m.adj()
        += eigenvecs.val_op()
           * f.cwiseProduct(eigenvecs.val_op().transpose() * eigenvecs.adj_op())
           * eigenvecs.val_op().transpose();
  });

  return return_t(eigenvecs);

#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(m)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigenvectors_sym>(m)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_eigenvectors_sym, false>(
          [](const auto&... nico_a) { return eigenvectors_sym(nico_a...); }, m);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(m)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return eigenvectors_sym(nico_a...); }(m));
    } else {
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
