//// -------------------------------------------------------------------------------------------------------------------
//// The dense main metric's pooled Welford cross-products and its covariance, for the burn-in's R code
//// (R_fn_init_and_run_burnin_CHESS.R, the two pooled branches). Enzo's order of 29 Nov 2026, 20:12-20:14 (the two
//// new functions allowed by Enzo, 29 Nov 20:2x): the p x p work of every burn-in iteration without the R temporaries.
////
//// The values are R's own, bit for bit, on this R (its BLAS is libRblas, the reference BLAS, built -g -O2):
////  - R's tcrossprod(x) of a double matrix is dsyrk("U", "N") with alpha = 1, beta = 0, then the upper triangle
////    copied into the lower one. The reference dsyrk makes C(I, J), I <= J, as C = 0, then for L = 1..K, when
////    A(J, L) != 0, C = C + A(J, L) * A(I, L). Below, each element is made by that same sequence, from the pair
////    (min(i, j), max(i, j)), so the lower triangle holds the upper one's value, as R's copy gives.
////  - R's `wf_C2 + tcrossprod(D_b) + tcrossprod(delta) * weight` is, element by element,
////    (wf_C2_ij + T1_ij) + (T2_ij * weight).
////  - The covariance lines are element by element too: w * (C2_ij / (n - 1)) + s0 * I_ij; the off-diagonals times
////    (1 - s) when s != 0, the diagonal kept (fn_shrink_metric_pooled_offdiagonal); then 0.5 * (m_ij + m_ji).
////  - NicoStan's C++ is built with -ffp-contract=fast and FMA: a fused multiply-add rounds once where R rounds twice,
////    so contraction is switched off for the two functions of this file.
//// -------------------------------------------------------------------------------------------------------------------

#include <Rcpp.h>

#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")

//// wf_C2 (p x p, made once before burn-in) gets the K pooled draws' cross-products IN PLACE: no p x p matrix is made.
//// D_b: p x K, the draws minus their mean; delta: p, the shift of the mean; weight_of_the_mean_shift: wf_n * K / n_new.
// [[Rcpp::export]]
void fn_add_the_pooled_draws_to_the_dense_cross_products_in_place(   Rcpp::NumericMatrix wf_C2,
                                                                     const Rcpp::NumericMatrix D_b,
                                                                     const Rcpp::NumericVector delta,
                                                                     const double weight_of_the_mean_shift) {

        const R_xlen_t p = wf_C2.nrow();
        if ((wf_C2.ncol() != p) || (D_b.nrow() != p) || (delta.size() != p)) {
              Rcpp::stop("fn_add_the_pooled_draws_to_the_dense_cross_products_in_place: wf_C2 must be p x p, D_b p x K and delta of length p.");
        }
        const R_xlen_t K = D_b.ncol();
        double* const C = wf_C2.begin();
        const double* const D = D_b.begin();
        const double* const d = delta.begin();
        for (R_xlen_t j = 0; j < p; j++) {
              for (R_xlen_t i = 0; i < p; i++) {
                    //// (dsyrk's I and J of this element: I = the smaller index, J = the larger)
                    const R_xlen_t I = (i < j) ? i : j;
                    const R_xlen_t J = (i < j) ? j : i;
                    double T1 = 0.0;
                    for (R_xlen_t l = 0; l < K; l++) {
                          const double a_J = D[J + l * p];
                          if (a_J != 0.0) T1 = T1 + a_J * D[I + l * p];
                    }
                    double T2 = 0.0;
                    if (d[J] != 0.0) T2 = T2 + d[J] * d[I];
                    C[i + j * p] = (C[i + j * p] + T1) + (T2 * weight_of_the_mean_shift);
              }
        }

}

//// The metric's covariance from wf_C2 in ONE p x p matrix: (w * (C2 / (wf_n - 1)) + s0 * I), its off-diagonals times
//// (1 - offdiagonal_shrinkage) when that is not 0 (the diagonal kept), then made symmetric as 0.5 * (m + t(m)).
//// weight_of_the_identity is R's (1 - w) * 1e-3.
// [[Rcpp::export]]
Rcpp::NumericMatrix fn_dense_pooled_covariance_of_the_metric_in_one_pass(   const Rcpp::NumericMatrix wf_C2,
                                                                            const double wf_n_minus_one,
                                                                            const double w,
                                                                            const double weight_of_the_identity,
                                                                            const double offdiagonal_shrinkage) {

        const R_xlen_t p = wf_C2.nrow();
        if (wf_C2.ncol() != p) {
              Rcpp::stop("fn_dense_pooled_covariance_of_the_metric_in_one_pass: wf_C2 must be p x p.");
        }
        Rcpp::NumericMatrix covariance(Rcpp::no_init(p, p));
        double* const out = covariance.begin();
        const double* const C = wf_C2.begin();
        const bool shrink = (offdiagonal_shrinkage != 0.0);
        const double kept_share_of_the_offdiagonals = 1.0 - offdiagonal_shrinkage;
        for (R_xlen_t j = 0; j < p; j++) {
              for (R_xlen_t i = 0; i < p; i++) {
                    const double identity_ij = (i == j) ? 1.0 : 0.0;
                    double m_ij = w * (C[i + j * p] / wf_n_minus_one) + weight_of_the_identity * identity_ij;
                    double m_ji = w * (C[j + i * p] / wf_n_minus_one) + weight_of_the_identity * identity_ij;
                    if (shrink && (i != j)) {
                          m_ij = kept_share_of_the_offdiagonals * m_ij;
                          m_ji = kept_share_of_the_offdiagonals * m_ji;
                    }
                    out[i + j * p] = 0.5 * (m_ij + m_ji);
              }
        }
        return covariance;

}

#pragma GCC pop_options
