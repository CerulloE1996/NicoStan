#pragma once
//// Declares the chunked route of trace_gen_inv_quad_form_ldlt(D, A, B) (functions/trace_gen_inv_quad_form_ldlt.hpp,
//// agent 102, 25 Nov), for the wirings in stan/math/prim/fun/trace_gen_inv_quad_form_ldlt.hpp and
//// stan/math/rev/fun/trace_gen_inv_quad_form_ldlt.hpp. D is an M x M matrix or a column of M (stock's two overloads);
//// A is Stan's LDLT_factor; Result is Stan's own return type.
namespace nico {
namespace chunked_functions {

template <typename TD, typename TF, typename TB>
inline bool trace_gen_inv_quad_form_ldlt_runs_by_chunks(const TD& D,
                                                        TF& A,
                                                        const TB& B);
template <typename Result, typename TD, typename TF, typename TB>
inline Result trace_gen_inv_quad_form_ldlt_by_chunks(const TD& D,
                                                     TF& A,
                                                     const TB& B);

}  // namespace chunked_functions
}  // namespace nico
