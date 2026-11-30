#pragma once
//// Declares the chunked route of trace_inv_quad_form_ldlt(A, B) (functions/trace_inv_quad_form_ldlt.hpp, agent 102,
//// 25 Nov), for the wirings in stan/math/prim/fun/trace_inv_quad_form_ldlt.hpp and
//// stan/math/rev/fun/trace_inv_quad_form_ldlt.hpp. A is Stan's LDLT_factor; Result is Stan's own return type.
namespace nico {
namespace chunked_functions {

template <typename TF, typename TB>
inline bool trace_inv_quad_form_ldlt_runs_by_chunks(TF& A,
                                                    const TB& B);
template <typename Result, typename TF, typename TB>
inline Result trace_inv_quad_form_ldlt_by_chunks(TF& A,
                                                 const TB& B);

}  // namespace chunked_functions
}  // namespace nico
