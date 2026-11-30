#pragma once
//// Declares the chunked route of trace_gen_quad_form(D, A, B) (functions/trace_gen_quad_form.hpp, agent 102, 25 Nov),
//// for the wirings in stan/math/prim/fun/trace_gen_quad_form.hpp and stan/math/rev/fun/trace_gen_quad_form.hpp.
//// D_is_transposed: true where stock's body forms B D^T (prim, the matrix-of-vars overload and the var_value branches
//// that write arena_D.transpose()), false where stock's var_value branch forms B D (rev/fun/trace_gen_quad_form.hpp
//// :217, :233, :255), so each call gives stock's own numbers.
namespace nico {
namespace chunked_functions {

template <typename TD, typename TA, typename TB>
inline bool trace_gen_quad_form_runs_by_chunks(const TD& D,
                                               const TA& A,
                                               const TB& B);
template <typename Result, bool D_is_transposed, typename TD, typename TA, typename TB>
inline Result trace_gen_quad_form_by_chunks(const TD& D,
                                            const TA& A,
                                            const TB& B);

}  // namespace chunked_functions
}  // namespace nico
