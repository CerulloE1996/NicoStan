#pragma once
//// What a Stan Math function file reads to run itself chunk by chunk (his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): declared here, included by the function's file after Stan's own includes;
//// defined in functions/<name>.hpp, included after the engine (operations.hpp).
#include <stan/math/prim/meta.hpp>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_functions {

//// (an operand a function cut into chunks reads: a number, a var, or a plain column / row / std::vector of them;
////  never an expression, which Stan's own body is left to)
template <typename T>
struct is_a_plain_operand {

      using D = std::decay_t<T>;
      using S = stan::scalar_type_t<D>;
      //// (a scalar: a number or a var; a container: of doubles or of vars, read in place or through its vars)
      static constexpr bool column_of_doubles_or_vars = std::is_same<S, double>::value || stan::is_var<S>::value;
      static constexpr bool value = (stan::is_stan_scalar<D>::value
                                     && (std::is_arithmetic<D>::value || stan::is_var<D>::value))
          || (column_of_doubles_or_vars
              && (std::is_same<D, Eigen::Matrix<S, -1, 1>>::value
                  || std::is_same<D, Eigen::Matrix<S, 1, -1>>::value
                  || std::is_same<D, std::vector<S>>::value))
          //// (a data or transformed-data vector, which stanc gives as an Eigen::Map of doubles, read in place by operand_of
          ////  (its column of numbers, operands_of_a_function_run_by_chunks.hpp:500). Taken out at 11:3x for weibull_lcdf's
          ////  stop at N 7836 ("a new block of Stan's arena asked for 16384 elements", 7836 main parameters), which is the
          ////  bridge's seal freeing Stan's arena blocks, not these files: a sealed gradient past about 2700 main parameters
          ////  stopped (#2's agent 16:4x), fixed in bridgestan.cpp fbecfac4. Back, so every function given a data vector
          ////  takes its chunked route again instead of the engine's whole-tape every_call route (von_mises_lcdf at N 1830:
          ////  35.5 MB a chain and 0.515 s an iteration without it, 0.83 MB and 0.133 s with it, engine bf83f6015c49))
          || std::is_same<D, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
          || std::is_same<D, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value
          || std::is_same<D, Eigen::Map<Eigen::Matrix<double, 1, -1>>>::value
          || std::is_same<D, Eigen::Map<const Eigen::Matrix<double, 1, -1>>>::value;

};
//// (every operand plain, and at least one of vars: the result is a var whose reverse runs chunk by chunk)
template <typename... T>
struct takes_plain_operands {

      static constexpr bool value = (is_a_plain_operand<T>::value && ...) && !stan::is_constant_all<T...>::value;

};
//// (an evaluation runs, no chunk runs, and the rows are more than min(50, chunk_size), the one size test; or, cut NT2,
////  2 or more rows whose measured nested bytes pass the bytes of one chunk)
__attribute__((always_inline)) inline bool runs_by_chunks(const long rows);
//// (a column of vars that is a read of the nuisance block or a buffer of vars: read by the chunks; a vector the
////  engine holds for another operation: left to the engine's route)
template <typename T>
inline bool rows_are_read_by_chunks(const T& x);

template <bool propto, typename T_y, typename T_scale_succ, typename T_scale_fail>
stan::return_type_t<T_y, T_scale_succ, T_scale_fail> beta_lpdf_by_chunks(const T_y& y,
                                                                         const T_scale_succ& alpha,
                                                                         const T_scale_fail& beta);

}  // namespace chunked_functions
}  // namespace nico
