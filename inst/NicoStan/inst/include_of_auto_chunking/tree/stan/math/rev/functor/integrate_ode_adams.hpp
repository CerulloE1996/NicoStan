#ifndef STAN_MATH_REV_FUNCTOR_INTEGRATE_ODE_ADAMS_HPP
#define STAN_MATH_REV_FUNCTOR_INTEGRATE_ODE_ADAMS_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#endif

#include <stan/math/rev/meta.hpp>
#include <stan/math/rev/functor/ode_adams.hpp>
#include <stan/math/prim/functor/integrate_ode_std_vector_interface_adapter.hpp>
#include <ostream>
#include <vector>

namespace stan {
namespace math {

/**
 *  @deprecated use <code>ode_adams</code>
 */
template <typename F, typename T_y0, typename T_param, typename T_t0,
          typename T_ts>
std::vector<std::vector<return_type_t<T_y0, T_param, T_t0, T_ts>>>
integrate_ode_adams(const F& f, const std::vector<T_y0>& y0, const T_t0& t0,
                    const std::vector<T_ts>& ts,
                    const std::vector<T_param>& theta,
                    const std::vector<double>& x, const std::vector<int>& x_int,
                    std::ostream* msgs = nullptr,
                    double relative_tolerance = 1e-10,
                    double absolute_tolerance = 1e-10,
                    long int max_num_steps = 1e8) {  // NOLINT(runtime/int)
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (cut OD1: the stop before to_vector(y0), counting as the solver's own stop does)
  ::nico::chunked_functions::stop_if_stans_whole_body_would_run("integrate_ode_adams",
      std::max(static_cast<long>(ts.size()) * static_cast<long>(y0.size()),
               static_cast<long>(y0.size())
                   * (1 + ::nico::chunked_functions::elements_of_an_operand(t0) + static_cast<long>(ts.size())
                      + static_cast<long>(theta.size() + x.size() + x_int.size()))));
#endif
  internal::integrate_ode_std_vector_interface_adapter<F> f_adapted(f);
  auto y = ode_adams_tol_impl("integrate_ode_adams", f_adapted, to_vector(y0),
                              t0, ts, relative_tolerance, absolute_tolerance,
                              max_num_steps, msgs, theta, x, x_int);

  std::vector<std::vector<return_type_t<T_y0, T_param, T_t0, T_ts>>>
      y_converted;
  for (size_t i = 0; i < y.size(); ++i)
    y_converted.push_back(to_array_1d(y[i]));

  return y_converted;
}

}  // namespace math
}  // namespace stan
#endif
