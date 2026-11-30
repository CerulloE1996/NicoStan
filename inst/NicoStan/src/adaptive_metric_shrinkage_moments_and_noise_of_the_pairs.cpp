//// -------------------------------------------------------------------------------------------------------------------
//// The adaptive metric shrinkage's per-pair work (R_fn_metric_adaptive_shrinkage.R), for the burn-in's R code:
//// fn_update_adaptive_metric_shrinkage() (the pooled estimator) and fn_resolve_adaptive_metric_shrinkage(). Enzo's
//// order of 29 Nov 2026, 21:37 ("port the adaptive shrinkage to C++ NOW"): the n_pairs = p (p - 1) / 2 pairs of every
//// burn-in iteration without the R temporaries (an n_pairs x 5 feature matrix, its deltas, 15 column products, the
//// n_pairs x 5 coefficients), in place on the state's matrices.
////
//// The values are R's own, bit for bit, on this R:
////  - R's tcrossprod(x) is the reference BLAS dsyrk("U", "N"), alpha = 1, beta = 0: C(I, J), I <= J, is C = 0, then
////    for L = 1..K, when A(J, L) != 0, C = C + A(J, L) * A(I, L) (as dense_metric_pooled_cross_products_and_covariance.cpp).
////  - The pairs run in the state's pair_indices order (R's which(upper.tri(), arr.ind = TRUE), column-major), and the
////    15 products in feature_pair_indices order (upper.tri(5 x 5, diag = TRUE), column-major).
////  - Each R vector line is element by element, left to right as R parses it.
////  - R's sum() of doubles adds in long double, in index order, and returns the double of it.
////  - pmax(0, x) keeps a NaN x as NaN.
////  - NicoStan's C++ is built with -ffp-contract=fast and FMA, so contraction is switched off here.
//// -------------------------------------------------------------------------------------------------------------------

#include <Rcpp.h>
#include <cmath>

#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")

//// the pooled estimator's observation of one K-chain block, in place (R_fn_metric_adaptive_shrinkage.R :134-136,
//// :145-147, :167-185): feature_draws = main_draws - reference_centre (p x K), feature_block_mean = rowMeans of it
//// (both made in R, as R makes them); the per-pair features (the two block means, the two raw diagonal second
//// moments, the raw cross second moment, each tcrossprod / K), their streamed mean and M2 (the 15 products), the batch
//// sum and, when this observation completes the batch, the batch moments and the zeroing of the batch sum. The counts
//// are R's: n_events and n_batches before this observation.
// [[Rcpp::export]]
void fn_update_the_pooled_adaptive_shrinkage_moments_in_place( const Rcpp::NumericMatrix feature_draws,
                                                               const Rcpp::NumericVector feature_block_mean,
                                                               const Rcpp::IntegerMatrix pair_indices,
                                                               const Rcpp::IntegerMatrix feature_pair_indices,
                                                               Rcpp::NumericMatrix feature_mean,
                                                               Rcpp::NumericMatrix feature_M2,
                                                               Rcpp::NumericMatrix batch_sum,
                                                               Rcpp::NumericMatrix batch_mean,
                                                               Rcpp::NumericMatrix batch_M2,
                                                               const double n_chains,
                                                               const double n_events,
                                                               const double n_batches,
                                                               const bool the_batch_completes,
                                                               const double batch_length) {

      const int p = feature_draws.nrow();
      const int K = feature_draws.ncol();
      const int n_pairs = pair_indices.nrow();
      const int n_products = feature_pair_indices.nrow();
      const double* __restrict F = &feature_draws[0];
      const double n_new = n_events + 1;
      const double ratio = n_events / n_new;
      const double n_new_batch = n_batches + 1;
      const double ratio_batch = n_batches / n_new_batch;
      if ((n_products != 15) || (feature_pair_indices.ncol() != 2) || (pair_indices.ncol() != 2)) {
            Rcpp::stop("fn_update_the_pooled_adaptive_shrinkage_moments_in_place: the pairs are not n x 2 and 15 x 2.");
      }
      int product_first[15];
      int product_second[15];
      for (int q = 0; q < n_products; q++) {
            product_first[q] = feature_pair_indices(q, 0) - 1;
            product_second[q] = feature_pair_indices(q, 1) - 1;
      }
      //// (dsyrk's element C(I, J), I <= J, then divided by K: R's tcrossprod(feature_draws)[I, J] / n_chains)
      const auto raw_second_moment = [&](const int I, const int J) {
            double C = 0.0;
            for (int l = 0; l < K; l++) {
                  const double a_J = F[J + l * p];
                  if (a_J != 0.0) C = C + a_J * F[I + l * p];
            }
            return C / n_chains;
      };
      for (int k = 0; k < n_pairs; k++) {
            const int i = pair_indices(k, 0) - 1;
            const int j = pair_indices(k, 1) - 1;
            double feature[5];
            feature[0] = feature_block_mean[i];
            feature[1] = feature_block_mean[j];
            feature[2] = raw_second_moment(i, i);
            feature[3] = raw_second_moment(j, j);
            feature[4] = raw_second_moment(std::min(i, j), std::max(i, j));
            //// (.fn_metric_shrinkage_update_feature_moments: delta from the mean before its update)
            double delta[5];
            for (int a = 0; a < 5; a++) {
                  delta[a] = feature[a] - feature_mean(k, a);
                  feature_mean(k, a) = feature_mean(k, a) + delta[a] / n_new;
            }
            for (int q = 0; q < n_products; q++) {
                  feature_M2(k, q) = feature_M2(k, q) + delta[product_first[q]] * delta[product_second[q]] * ratio;
            }
            //// (the batch: its sum, and at its last observation its moments from the batch mean of the features)
            for (int a = 0; a < 5; a++) batch_sum(k, a) = batch_sum(k, a) + feature[a];
            if (the_batch_completes) {
                  for (int a = 0; a < 5; a++) {
                        const double batch_feature = batch_sum(k, a) / batch_length;
                        delta[a] = batch_feature - batch_mean(k, a);
                        batch_mean(k, a) = batch_mean(k, a) + delta[a] / n_new_batch;
                  }
                  for (int q = 0; q < n_products; q++) {
                        batch_M2(k, q) = batch_M2(k, q) + delta[product_first[q]] * delta[product_second[q]] * ratio_batch;
                  }
                  for (int a = 0; a < 5; a++) batch_sum(k, a) = 0.0;
            }
      }

}

//// the resolve's pair sums (R_fn_metric_adaptive_shrinkage.R :269-308), for the estimated branch: per pair the
//// correlation of the (scaled) unshrunk covariance, the 5 influence coefficients, the raw and batch influence
//// variances (.fn_metric_shrinkage_influence_variance), the valid test; then, over the valid pairs, in long double as
//// R's sum: the correlation signal, the raw and batch variance sums and the correlation noise. variances (p) and
//// centre (p) are made in R as R makes them; covariance_scale_n is state$n_draws for the pooled estimator (each
//// covariance value is (c * (n - 1)) / n there, as R's whole-matrix line) and 0 for the per-iteration one.
//// Returns: valid_pairs, correlation_signal, the raw variance sum, the batch variance sum, correlation_noise.
// [[Rcpp::export]]
Rcpp::NumericVector fn_noise_and_signal_of_the_adaptive_shrinkage_pairs( const Rcpp::NumericMatrix unshrunk_covariance,
                                                                         const Rcpp::NumericVector variances,
                                                                         const Rcpp::NumericVector centre,
                                                                         const Rcpp::IntegerMatrix pair_indices,
                                                                         const Rcpp::IntegerMatrix feature_pair_indices,
                                                                         const Rcpp::NumericMatrix feature_M2,
                                                                         const Rcpp::NumericMatrix batch_M2,
                                                                         const double n_events,
                                                                         const double n_batches,
                                                                         const double batch_length,
                                                                         const double covariance_scale_n,
                                                                         const double noise_multiplier,
                                                                         const double batch_noise_multiplier) {

      const int n_pairs = pair_indices.nrow();
      const int n_products = feature_pair_indices.nrow();
      if ((n_products != 15) || (feature_pair_indices.ncol() != 2) || (pair_indices.ncol() != 2)) {
            Rcpp::stop("fn_noise_and_signal_of_the_adaptive_shrinkage_pairs: the pairs are not n x 2 and 15 x 2.");
      }
      int product_first[15];
      int product_second[15];
      double product_factor[15];
      for (int q = 0; q < n_products; q++) {
            product_first[q] = feature_pair_indices(q, 0) - 1;
            product_second[q] = feature_pair_indices(q, 1) - 1;
            product_factor[q] = (product_first[q] == product_second[q]) ? 1.0 : 2.0;
      }
      const auto pmax_of_zero = [](const double x) { return std::isnan(x) ? x : ((x > 0.0) ? x : 0.0); };
      long double sum_of_the_squared_correlations = 0.0L;
      long double sum_of_the_raw_variances = 0.0L;
      long double sum_of_the_batch_variances = 0.0L;
      long double sum_of_the_noise = 0.0L;
      double valid_pairs = 0.0;
      for (int k = 0; k < n_pairs; k++) {
            const int i = pair_indices(k, 0) - 1;
            const int j = pair_indices(k, 1) - 1;
            const double variance_first = variances[i];
            const double variance_second = variances[j];
            const double sd_product = std::sqrt(variance_first) * std::sqrt(variance_second);
            const double covariance_ij = (covariance_scale_n != 0.0) ?
                  (unshrunk_covariance(i, j) * (covariance_scale_n - 1)) / covariance_scale_n :
                  unshrunk_covariance(i, j);
            const double correlation = covariance_ij / sd_product;
            const double mean_first = centre[i];
            const double mean_second = centre[j];
            double coefficients[5];
            coefficients[0] = -mean_second / sd_product + correlation * mean_first / variance_first;
            coefficients[1] = -mean_first / sd_product + correlation * mean_second / variance_second;
            coefficients[2] = -0.5 * correlation / variance_first;
            coefficients[3] = -0.5 * correlation / variance_second;
            coefficients[4] = 1 / sd_product;
            bool valid = std::isfinite(variance_first) && (variance_first > 0) &&
                         std::isfinite(variance_second) && (variance_second > 0) &&
                         std::isfinite(correlation);
            for (int a = 0; a < 5; a++) valid = valid && std::isfinite(coefficients[a]);
            double raw_variance = 0.0;
            double batch_variance = 0.0;
            for (int q = 0; q < n_products; q++) {
                  raw_variance = raw_variance + coefficients[product_first[q]] * coefficients[product_second[q]] *
                                                feature_M2(k, q) * product_factor[q];
                  batch_variance = batch_variance + coefficients[product_first[q]] * coefficients[product_second[q]] *
                                                    batch_M2(k, q) * product_factor[q];
            }
            raw_variance = pmax_of_zero(raw_variance / (n_events - 1));
            batch_variance = batch_length * pmax_of_zero(batch_variance / (n_batches - 1));
            valid = valid && std::isfinite(raw_variance) && std::isfinite(batch_variance);
            if (valid) {
                  valid_pairs = valid_pairs + 1;
                  sum_of_the_squared_correlations += (long double) (correlation * correlation);
                  sum_of_the_raw_variances += (long double) raw_variance;
                  sum_of_the_batch_variances += (long double) batch_variance;
                  const double raw_noise_of_the_pair = raw_variance * noise_multiplier;
                  const double batch_noise_of_the_pair = batch_variance * batch_noise_multiplier;
                  sum_of_the_noise += (long double) ((batch_noise_of_the_pair > raw_noise_of_the_pair) ?
                                                      batch_noise_of_the_pair : raw_noise_of_the_pair);
            }
      }
      Rcpp::NumericVector out(5);
      out[0] = valid_pairs;
      out[1] = (double) sum_of_the_squared_correlations;
      out[2] = (double) sum_of_the_raw_variances;
      out[3] = (double) sum_of_the_batch_variances;
      out[4] = (double) sum_of_the_noise;
      return out;

}

#pragma GCC pop_options
