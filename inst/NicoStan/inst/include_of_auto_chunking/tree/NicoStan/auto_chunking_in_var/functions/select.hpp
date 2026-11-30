#pragma once
//// select, chunk by chunk: Stan's own maths of stan/math/prim/fun/select.hpp. select(c, y_true, y_false) of two
//// containers is a copy of the one c picks (copy_by_chunks); of a container and a scalar, a copy of the container or
//// the scalar in every element (broadcast_by_chunks, Stan's apply_scalar_binary returning the scalar); of an Eigen
//// array of conditions, element k is y_true's element k (or the scalar) when c(k) holds, else y_false's
//// (c.select(y_true, y_false), or c.unaryExpr(cond ? y_true : y_false)), run by
//// functions/rearrangement_run_by_chunks.hpp.
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

template <typename C>
struct index_of_an_elementwise_select {

      const C& c;
      operand_of_a_rearrangement a;
      operand_of_a_rearrangement b;
      bool a_is_a_scalar;
      bool b_is_a_scalar;
      __attribute__((always_inline)) inline const operand_of_a_rearrangement& operator()(const long k,
                                                                                          long& j) const {

            if (static_cast<bool>(c.coeff(k))) {
                  j = a_is_a_scalar ? 0 : k;
                  return a;
            }
            j = b_is_a_scalar ? 0 : k;
            return b;

      }

};
template <typename R, typename C, typename A, typename B>
R select_elementwise_by_chunks(const C& c,
                               const A& a,
                               const B& b) {

      bool read = false;
      const index_of_an_elementwise_select<C> index_of{c, operand_of_a_rearrangement_of(a, read),
                                                       operand_of_a_rearrangement_of(b, read),
                                                       stan::is_stan_scalar<std::decay_t<A>>::value,
                                                       stan::is_stan_scalar<std::decay_t<B>>::value};
      return rearrangement_by_chunks<R>(static_cast<long>(c.rows()), static_cast<long>(c.cols()),
                                        index_of.a.has_vars || index_of.b.has_vars, index_of);

}

}  // namespace chunked_functions
}  // namespace nico
