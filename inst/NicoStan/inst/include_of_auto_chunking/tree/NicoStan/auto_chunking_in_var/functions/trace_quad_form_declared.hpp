#pragma once
//// Declares the chunked route of trace_quad_form(A, B) (functions/trace_quad_form.hpp, agent 102, 25 Nov), for the
//// wirings in stan/math/prim/fun/trace_quad_form.hpp and stan/math/rev/fun/trace_quad_form.hpp. Result is Stan's own
//// return type (double, or stan::math::var), given by the caller.
namespace nico {
namespace chunked_functions {

template <typename TA, typename TB>
inline bool trace_quad_form_runs_by_chunks(const TA& A,
                                           const TB& B);
template <typename Result, typename TA, typename TB>
inline Result trace_quad_form_by_chunks(const TA& A,
                                        const TB& B);

}  // namespace chunked_functions
}  // namespace nico
