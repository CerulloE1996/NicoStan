#pragma once
//// (what stan/math/rev/fun/mdivide_left.hpp, mdivide_left_spd.hpp and mdivide_left_ldlt.hpp read to run the solve of a
////  K x K matrix and a column of K chunk by chunk; defined in functions/solve_of_a_column_through_a_factor_held_once.hpp
////  (agent 089, 25 Nov). Result: Stan's own return type, a column of vars that holds no rows of its own, only the
////  engine's handle onto the values and adjoints in the store of the evaluation)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>
#include <stan/math/rev/core/var_value_fwd_declare.hpp>

namespace nico {
namespace chunked_functions {

//// (the factor stock's body makes or is given: Householder QR (mdivide_left), LLT (mdivide_left_spd), LDLT given
////  (mdivide_left_ldlt))
enum class factor_of_a_left_solve : int { householder_qr = 0, llt = 1, ldlt = 2 };

template <typename Result, typename TA, typename TB>
Result mdivide_left_by_chunks(const TA& A,
                              const TB& b);
template <typename Result, typename TA, typename TB>
Result mdivide_left_spd_by_chunks(const TA& A,
                                  const TB& b);
template <typename Result, typename TF, typename TB>
Result mdivide_left_ldlt_by_chunks(TF& A,
                                   const TB& b);

}  // namespace chunked_functions
}  // namespace nico
