#pragma once
//// Declares the chunked route of quad_form(A, B) of a column B (functions/quad_form.hpp), for the wiring in
//// stan/math/rev/fun/quad_form.hpp, which is read after rev/core (stan::math::var is declared there).
namespace nico {
namespace chunked_functions {

template <typename M, typename V>
inline bool quad_form_of_a_column_runs_by_chunks(const M& A,
                                                 const V& B);
template <typename M, typename V>
inline stan::math::var quad_form_of_a_column_by_chunks(const M& A,
                                                       const V& B);
//// (cut QFM1: quad_form with B a matrix, functions/quad_form.hpp)
template <typename M, typename B>
inline bool quad_form_of_a_matrix_runs_by_chunks(const M& A,
                                                 const B& Bm);
template <typename R, typename M, typename B>
inline void quad_form_of_a_matrix_by_chunks(R& result,
                                            const M& A,
                                            const B& Bm,
                                            const bool symmetric);

}  // namespace chunked_functions
}  // namespace nico
