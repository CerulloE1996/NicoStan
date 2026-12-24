#pragma once

//// -------------------------------------------------------------------------------------
//// stan_external_binned_weighted_mean_Phi_across_cutpoints.hpp
////
//// Fused general routine computing weighted means of Phi(C_k - eta_i),
//// Phi(-(C_k - eta_i)), and exp(-0.5 * (C_k - eta_i)^2) over a 1D linear predictor
//// vector eta across multiple cutpoints C_k, using uniform binning of eta with a
//// degree-7 Hermite-Taylor expansion around each bin centre.
////
//// Vectorisation and portability:
////   - Normal CDF and exponential evaluations at bin centres call NicoSIMD
////     nico::math::apply_raw (AVX512, AVX2, compiles to ARM64 NEON through simde
////     [not run on ARM here], and scalar).
////   - Bin assignment, moment accumulation, and per-observation Horner polynomial
////     evaluation execute in chunked scalar loops.
////
//// Provides:
////   - Pre-allocated workspace double-precision forward and general adjoint backward
////     routines for manual-gradient models.
////   - Stan-callable reverse-mode autodiff overload using the same binned forward and
////     backward routines and chunked apply_raw tiled fallback for wide predictor spans.
////
//// Declared in a Stan functions block as:
////   vector nico_binned_weighted_mean_Phi_across_cutpoints(
////         vector cutpoints,
////         vector linear_predictor,
////         vector normalised_weights
////   );
//// -------------------------------------------------------------------------------------

#include <cmath>
#include <cstddef>
#include <limits>
#include <ostream>
#include <type_traits>

#include <Eigen/Dense>
#include <stan/math/prim.hpp>
#include <stan/math/rev.hpp>

#include <NicoSIMD/kernel_dispatch_and_vector_loops_of_the_BayesMVP_manual_gradient_models/fn_dispatch_templated.hpp>

namespace nico::math {

static constexpr int NICO_BINNED_PHI_MAX_BINS = 256;
static constexpr int NICO_BINNED_PHI_TAYLOR_TERMS = 8;
static constexpr int NICO_BINNED_PHI_CHUNK_LEN = 256;
static constexpr double NICO_BINNED_PHI_TARGET_BIN_WIDTH = 0.06;
static constexpr double NICO_BINNED_PHI_INV_SQRT_2PI = 0.39894228040143267794;

static constexpr double NICO_BINNED_PHI_INV_FACTORIAL[8] = {
      1.0,
      1.0,
      0.5,
      1.0 / 6.0,
      1.0 / 24.0,
      1.0 / 120.0,
      1.0 / 720.0,
      1.0 / 5040.0
};

//// -------------------------------------------------------------------------------------
//// Pre-allocated reusable workspace for nico_binned_weighted_mean_Phi_across_cutpoints
//// -------------------------------------------------------------------------------------
struct nico_binned_weighted_mean_Phi_workspace {
      Eigen::Matrix<int, -1, 1> bin_index_of_observation;
      Eigen::Matrix<double, -1, 1> offset_from_bin_centre;
      Eigen::Matrix<double, -1, 1> autodiff_cutpoints_values;
      Eigen::Matrix<double, -1, 1> autodiff_linear_predictor_values;
      Eigen::Matrix<double, -1, 1> autodiff_normalised_weights_values;
      Eigen::Matrix<double, -1, 1> autodiff_weighted_mean_lower_tail;
      Eigen::Matrix<double, -1, 1> autodiff_weighted_mean_upper_tail;
      Eigen::Matrix<double, -1, 1> autodiff_weighted_mean_gaussian_kernel;
      Eigen::Matrix<double, -1, 1> autodiff_adjoint_lower_tail;
      Eigen::Matrix<double, -1, 1> autodiff_adjoint_zero_buffer;
      Eigen::Matrix<double, -1, 1> autodiff_grad_cutpoints;
      Eigen::Matrix<double, -1, 1> autodiff_grad_linear_predictor;
      Eigen::Matrix<double, -1, 1> autodiff_grad_normalised_weights;
      int n_bins;
      double bin_centres[NICO_BINNED_PHI_MAX_BINS];
      double bin_moments[NICO_BINNED_PHI_MAX_BINS * NICO_BINNED_PHI_TAYLOR_TERMS];
      double polynomial_coeffs_for_linear_predictor[NICO_BINNED_PHI_MAX_BINS * NICO_BINNED_PHI_TAYLOR_TERMS];
      double polynomial_coeffs_for_weights[NICO_BINNED_PHI_MAX_BINS * NICO_BINNED_PHI_TAYLOR_TERMS];

      void ensure_observation_capacity(
            const int n_observations
      ) {
            if (bin_index_of_observation.rows() < n_observations) {
                  bin_index_of_observation.resize(n_observations);
            }
            if (offset_from_bin_centre.rows() < n_observations) {
                  offset_from_bin_centre.resize(n_observations);
            }
      }

      void ensure_autodiff_capacity(
            const int n_cutpoints,
            const int n_observations
      ) {
            ensure_observation_capacity(n_observations);
            if (autodiff_cutpoints_values.rows() < n_cutpoints) {
                  autodiff_cutpoints_values.resize(n_cutpoints);
                  autodiff_weighted_mean_lower_tail.resize(n_cutpoints);
                  autodiff_weighted_mean_upper_tail.resize(n_cutpoints);
                  autodiff_weighted_mean_gaussian_kernel.resize(n_cutpoints);
                  autodiff_adjoint_lower_tail.resize(n_cutpoints);
                  autodiff_adjoint_zero_buffer.resize(n_cutpoints);
                  autodiff_grad_cutpoints.resize(n_cutpoints);
            }
            if (autodiff_linear_predictor_values.rows() < n_observations) {
                  autodiff_linear_predictor_values.resize(n_observations);
                  autodiff_normalised_weights_values.resize(n_observations);
                  autodiff_grad_linear_predictor.resize(n_observations);
                  autodiff_grad_normalised_weights.resize(n_observations);
            }
      }
};

//// -------------------------------------------------------------------------------------
//// Forward evaluation using uniform bins and degree-7 Hermite-Taylor expansion:
////   weighted_mean_lower_tail_out[k]     = sum_i w_i * Phi(C_k - eta_i)
////   weighted_mean_upper_tail_out[k]     = sum_i w_i * Phi(-(C_k - eta_i))
////   weighted_mean_gaussian_kernel_out[k]= sum_i w_i * exp(-0.5 * (C_k - eta_i)^2)
//// Returns true when the span of linear_predictor_vector fits within
//// NICO_BINNED_PHI_MAX_BINS, and false when the caller should run chunked direct tiles.
//// -------------------------------------------------------------------------------------
template <nico::math::Vec vec>
inline bool nico_binned_weighted_mean_Phi_across_cutpoints_forward_T(
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> linear_predictor_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      nico::math::nico_binned_weighted_mean_Phi_workspace &workspace,
      double *weighted_mean_lower_tail_out,
      double *weighted_mean_upper_tail_out,
      double *weighted_mean_gaussian_kernel_out
) {
      const int n_cutpoints = static_cast<int>(cutpoints_vector.rows());
      const int n_observations = static_cast<int>(linear_predictor_vector.rows());
      if ((n_observations <= 0) || (n_cutpoints <= 0)) {
            return false;
      }

      const double *linear_predictor_ptr = linear_predictor_vector.data();
      const double *normalised_weights_ptr = normalised_weights_vector.data();

      double linear_predictor_min = linear_predictor_ptr[0];
      double linear_predictor_max = linear_predictor_ptr[0];
      for (int chunk_start = 0; chunk_start < n_observations; chunk_start += NICO_BINNED_PHI_CHUNK_LEN) {
            const int chunk_end = ((chunk_start + NICO_BINNED_PHI_CHUNK_LEN) <= n_observations)
                                  ? (chunk_start + NICO_BINNED_PHI_CHUNK_LEN)
                                  : n_observations;
            for (int observation_index = chunk_start; observation_index < chunk_end; observation_index++) {
                  const double linear_predictor_value = linear_predictor_ptr[observation_index];
                  if (linear_predictor_value < linear_predictor_min) {
                        linear_predictor_min = linear_predictor_value;
                  }
                  if (linear_predictor_value > linear_predictor_max) {
                        linear_predictor_max = linear_predictor_value;
                  }
            }
      }

      if ((!std::isfinite(linear_predictor_min)) || (!std::isfinite(linear_predictor_max))) {
            return false;
      }

      const double linear_predictor_span = linear_predictor_max - linear_predictor_min;
      int n_bins = 1;
      if (linear_predictor_span > 0.0) {
            const double requested_bins = std::ceil(linear_predictor_span / NICO_BINNED_PHI_TARGET_BIN_WIDTH);
            if ((!std::isfinite(requested_bins))
                || (requested_bins > static_cast<double>(NICO_BINNED_PHI_MAX_BINS))) {
                  return false;
            }
            n_bins = static_cast<int>(requested_bins);
            if (n_bins < 1) {
                  n_bins = 1;
            }
      }

      workspace.ensure_observation_capacity(n_observations);
      workspace.n_bins = n_bins;

      const double bin_width = (linear_predictor_span > 0.0)
                               ? (linear_predictor_span / static_cast<double>(n_bins))
                               : 0.0;
      const double inv_bin_width = (linear_predictor_span > 0.0)
                                   ? (static_cast<double>(n_bins) / linear_predictor_span)
                                   : 0.0;
      for (int bin_index = 0; bin_index < n_bins; bin_index++) {
            workspace.bin_centres[bin_index] =
                  linear_predictor_min + (static_cast<double>(bin_index) + 0.5) * bin_width;
      }

      const int total_moment_entries = n_bins * NICO_BINNED_PHI_TAYLOR_TERMS;
      for (int entry_index = 0; entry_index < total_moment_entries; entry_index++) {
            workspace.bin_moments[entry_index] = 0.0;
      }

      int *bin_index_ptr = workspace.bin_index_of_observation.data();
      double *offset_ptr = workspace.offset_from_bin_centre.data();
      for (int chunk_start = 0; chunk_start < n_observations; chunk_start += NICO_BINNED_PHI_CHUNK_LEN) {
            const int chunk_end = ((chunk_start + NICO_BINNED_PHI_CHUNK_LEN) <= n_observations)
                                  ? (chunk_start + NICO_BINNED_PHI_CHUNK_LEN)
                                  : n_observations;
            for (int observation_index = chunk_start; observation_index < chunk_end; observation_index++) {
                  const double linear_predictor_value = linear_predictor_ptr[observation_index];
                  int bin_index = static_cast<int>((linear_predictor_value - linear_predictor_min) * inv_bin_width);
                  if (bin_index < 0) {
                        bin_index = 0;
                  }
                  if (bin_index >= n_bins) {
                        bin_index = n_bins - 1;
                  }
                  const double offset_value = linear_predictor_value - workspace.bin_centres[bin_index];
                  bin_index_ptr[observation_index] = bin_index;
                  offset_ptr[observation_index] = offset_value;

                  double *bin_moments_at_bin = workspace.bin_moments + bin_index * NICO_BINNED_PHI_TAYLOR_TERMS;
                  double weighted_offset_power = normalised_weights_ptr[observation_index];
                  bin_moments_at_bin[0] += weighted_offset_power;
                  weighted_offset_power *= offset_value;
                  bin_moments_at_bin[1] += weighted_offset_power;
                  weighted_offset_power *= offset_value;
                  bin_moments_at_bin[2] += weighted_offset_power;
                  weighted_offset_power *= offset_value;
                  bin_moments_at_bin[3] += weighted_offset_power;
                  weighted_offset_power *= offset_value;
                  bin_moments_at_bin[4] += weighted_offset_power;
                  weighted_offset_power *= offset_value;
                  bin_moments_at_bin[5] += weighted_offset_power;
                  weighted_offset_power *= offset_value;
                  bin_moments_at_bin[6] += weighted_offset_power;
                  weighted_offset_power *= offset_value;
                  bin_moments_at_bin[7] += weighted_offset_power;
            }
      }

      double bin_centre_margin[NICO_BINNED_PHI_MAX_BINS];
      double bin_centre_lower_tail[NICO_BINNED_PHI_MAX_BINS];
      double bin_centre_gaussian_kernel[NICO_BINNED_PHI_MAX_BINS];

      for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
            const double cutpoint_value = cutpoints_vector(threshold_index);
            for (int bin_index = 0; bin_index < n_bins; bin_index++) {
                  const double margin_value = cutpoint_value - workspace.bin_centres[bin_index];
                  bin_centre_margin[bin_index] = margin_value;
                  bin_centre_lower_tail[bin_index] = -std::abs(margin_value);
                  bin_centre_gaussian_kernel[bin_index] = -0.5 * margin_value * margin_value;
            }

            nico::math::apply_raw<vec, nico::math::Fn::Phi, true>(
                  bin_centre_lower_tail,
                  n_bins
            );
            nico::math::apply_raw<vec, nico::math::Fn::exp, true>(
                  bin_centre_gaussian_kernel,
                  n_bins
            );

            double lower_tail_sum = 0.0;
            double upper_tail_sum = 0.0;
            double gaussian_kernel_sum = 0.0;
            for (int bin_index = 0; bin_index < n_bins; bin_index++) {
                  const double *bin_moments_at_bin =
                        workspace.bin_moments + bin_index * NICO_BINNED_PHI_TAYLOR_TERMS;
                  if (bin_moments_at_bin[0] == 0.0) {
                        continue;
                  }
                  const double margin_value = bin_centre_margin[bin_index];
                  const double lower_tail_abs_value = bin_centre_lower_tail[bin_index];
                  const double gaussian_kernel_value = bin_centre_gaussian_kernel[bin_index];
                  const double normal_density_value = NICO_BINNED_PHI_INV_SQRT_2PI * gaussian_kernel_value;
                  const double lower_tail_at_centre = (margin_value <= 0.0)
                                                      ? lower_tail_abs_value
                                                      : (1.0 - lower_tail_abs_value);
                  const double upper_tail_at_centre = (margin_value <= 0.0)
                                                      ? (1.0 - lower_tail_abs_value)
                                                      : lower_tail_abs_value;

                  const double hermite_0 = 1.0;
                  const double hermite_1 = margin_value;
                  const double hermite_2 = margin_value * hermite_1 - 1.0;
                  const double hermite_3 = margin_value * hermite_2 - 2.0 * hermite_1;
                  const double hermite_4 = margin_value * hermite_3 - 3.0 * hermite_2;
                  const double hermite_5 = margin_value * hermite_4 - 4.0 * hermite_3;
                  const double hermite_6 = margin_value * hermite_5 - 5.0 * hermite_4;
                  const double hermite_7 = margin_value * hermite_6 - 6.0 * hermite_5;

                  const double taylor_cdf_correction = normal_density_value * (
                        hermite_0 * bin_moments_at_bin[1]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[2] * hermite_1) * bin_moments_at_bin[2]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[3] * hermite_2) * bin_moments_at_bin[3]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[4] * hermite_3) * bin_moments_at_bin[4]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[5] * hermite_4) * bin_moments_at_bin[5]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[6] * hermite_5) * bin_moments_at_bin[6]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[7] * hermite_6) * bin_moments_at_bin[7]
                  );

                  lower_tail_sum += lower_tail_at_centre * bin_moments_at_bin[0] - taylor_cdf_correction;
                  upper_tail_sum += upper_tail_at_centre * bin_moments_at_bin[0] + taylor_cdf_correction;
                  gaussian_kernel_sum += gaussian_kernel_value * (
                        hermite_0 * bin_moments_at_bin[0]
                        + hermite_1 * bin_moments_at_bin[1]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[2] * hermite_2) * bin_moments_at_bin[2]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[3] * hermite_3) * bin_moments_at_bin[3]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[4] * hermite_4) * bin_moments_at_bin[4]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[5] * hermite_5) * bin_moments_at_bin[5]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[6] * hermite_6) * bin_moments_at_bin[6]
                        + (NICO_BINNED_PHI_INV_FACTORIAL[7] * hermite_7) * bin_moments_at_bin[7]
                  );
            }

            weighted_mean_lower_tail_out[threshold_index] = lower_tail_sum;
            weighted_mean_upper_tail_out[threshold_index] = upper_tail_sum;
            weighted_mean_gaussian_kernel_out[threshold_index] = gaussian_kernel_sum;
      }

      return true;
}

//// -------------------------------------------------------------------------------------
//// General reverse-mode adjoint propagation for nico_binned_weighted_mean_Phi_across_cutpoints:
//// given adjoints of the three forward outputs
////   (adjoint_lower_tail[k], adjoint_upper_tail[k], adjoint_gaussian_kernel[k]),
//// accumulates exact derivatives into:
////   grad_cutpoints_out[k]          += dL / d C_k
////   grad_linear_predictor_out[i]   += dL / d eta_i
////   grad_normalised_weights_out[i] += dL / d w_i
//// using the bin geometry already stored in workspace by the forward routine.
//// -------------------------------------------------------------------------------------
template <nico::math::Vec vec>
inline void nico_binned_weighted_mean_Phi_across_cutpoints_backward_T(
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      const double *adjoint_weighted_mean_lower_tail,
      const double *adjoint_weighted_mean_upper_tail,
      const double *adjoint_weighted_mean_gaussian_kernel,
      nico::math::nico_binned_weighted_mean_Phi_workspace &workspace,
      double *grad_cutpoints_out,
      Eigen::Ref<Eigen::Matrix<double, -1, 1>> grad_linear_predictor_out,
      Eigen::Ref<Eigen::Matrix<double, -1, 1>> grad_normalised_weights_out
) {
      const int n_cutpoints = static_cast<int>(cutpoints_vector.rows());
      const int n_observations = static_cast<int>(normalised_weights_vector.rows());
      const int n_bins = workspace.n_bins;

      const int total_poly_entries = n_bins * NICO_BINNED_PHI_TAYLOR_TERMS;
      for (int entry_index = 0; entry_index < total_poly_entries; entry_index++) {
            workspace.polynomial_coeffs_for_linear_predictor[entry_index] = 0.0;
            workspace.polynomial_coeffs_for_weights[entry_index] = 0.0;
      }

      double bin_centre_margin[NICO_BINNED_PHI_MAX_BINS];
      double bin_centre_lower_tail[NICO_BINNED_PHI_MAX_BINS];
      double bin_centre_gaussian_kernel[NICO_BINNED_PHI_MAX_BINS];
      bool any_nonzero_adjoint = false;

      for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
            const double adj_lower = adjoint_weighted_mean_lower_tail[threshold_index];
            const double adj_upper = adjoint_weighted_mean_upper_tail[threshold_index];
            const double adj_gaussian = adjoint_weighted_mean_gaussian_kernel[threshold_index];
            if ((adj_lower == 0.0) && (adj_upper == 0.0) && (adj_gaussian == 0.0)) {
                  continue;
            }
            any_nonzero_adjoint = true;

            const double net_cdf_adjoint = adj_lower - adj_upper;
            const double cdf_density_scale = net_cdf_adjoint * NICO_BINNED_PHI_INV_SQRT_2PI;
            const double cutpoint_value = cutpoints_vector(threshold_index);

            for (int bin_index = 0; bin_index < n_bins; bin_index++) {
                  const double margin_value = cutpoint_value - workspace.bin_centres[bin_index];
                  bin_centre_margin[bin_index] = margin_value;
                  bin_centre_lower_tail[bin_index] = -std::abs(margin_value);
                  bin_centre_gaussian_kernel[bin_index] = -0.5 * margin_value * margin_value;
            }

            nico::math::apply_raw<vec, nico::math::Fn::Phi, true>(
                  bin_centre_lower_tail,
                  n_bins
            );
            nico::math::apply_raw<vec, nico::math::Fn::exp, true>(
                  bin_centre_gaussian_kernel,
                  n_bins
            );

            double grad_cutpoint_k = 0.0;
            for (int bin_index = 0; bin_index < n_bins; bin_index++) {
                  const double *bin_moments_at_bin =
                        workspace.bin_moments + bin_index * NICO_BINNED_PHI_TAYLOR_TERMS;
                  if (bin_moments_at_bin[0] == 0.0) {
                        continue;
                  }
                  const double margin_value = bin_centre_margin[bin_index];
                  const double lower_tail_abs_value = bin_centre_lower_tail[bin_index];
                  const double gaussian_kernel_value = bin_centre_gaussian_kernel[bin_index];
                  const double lower_tail_at_centre = (margin_value <= 0.0)
                                                      ? lower_tail_abs_value
                                                      : (1.0 - lower_tail_abs_value);
                  const double upper_tail_at_centre = (margin_value <= 0.0)
                                                      ? (1.0 - lower_tail_abs_value)
                                                      : lower_tail_abs_value;

                  double hermite_polynomial_values[9];
                  hermite_polynomial_values[0] = 1.0;
                  hermite_polynomial_values[1] = margin_value;
                  hermite_polynomial_values[2] = margin_value * hermite_polynomial_values[1] - 1.0;
                  hermite_polynomial_values[3] = margin_value * hermite_polynomial_values[2] - 2.0 * hermite_polynomial_values[1];
                  hermite_polynomial_values[4] = margin_value * hermite_polynomial_values[3] - 3.0 * hermite_polynomial_values[2];
                  hermite_polynomial_values[5] = margin_value * hermite_polynomial_values[4] - 4.0 * hermite_polynomial_values[3];
                  hermite_polynomial_values[6] = margin_value * hermite_polynomial_values[5] - 5.0 * hermite_polynomial_values[4];
                  hermite_polynomial_values[7] = margin_value * hermite_polynomial_values[6] - 6.0 * hermite_polynomial_values[5];
                  hermite_polynomial_values[8] = margin_value * hermite_polynomial_values[7] - 7.0 * hermite_polynomial_values[6];

                  double *poly_eta_at_bin =
                        workspace.polynomial_coeffs_for_linear_predictor + bin_index * NICO_BINNED_PHI_TAYLOR_TERMS;
                  double *poly_weight_at_bin =
                        workspace.polynomial_coeffs_for_weights + bin_index * NICO_BINNED_PHI_TAYLOR_TERMS;

                  for (int taylor_order_index = 0; taylor_order_index < NICO_BINNED_PHI_TAYLOR_TERMS; taylor_order_index++) {
                        const double coeff_margin = gaussian_kernel_value
                                                    * (cdf_density_scale * hermite_polynomial_values[taylor_order_index]
                                                       - adj_gaussian * hermite_polynomial_values[taylor_order_index + 1])
                                                    * NICO_BINNED_PHI_INV_FACTORIAL[taylor_order_index];
                        poly_eta_at_bin[taylor_order_index] -= coeff_margin;
                        grad_cutpoint_k += coeff_margin * bin_moments_at_bin[taylor_order_index];
                  }

                  poly_weight_at_bin[0] += adj_lower * lower_tail_at_centre
                                           + adj_upper * upper_tail_at_centre
                                           + adj_gaussian * gaussian_kernel_value;

                  const double neg_cdf_density_gaussian = -cdf_density_scale * gaussian_kernel_value;
                  const double adj_gaussian_kernel = adj_gaussian * gaussian_kernel_value;
                  for (int taylor_order_index = 1; taylor_order_index < NICO_BINNED_PHI_TAYLOR_TERMS; taylor_order_index++) {
                        poly_weight_at_bin[taylor_order_index] +=
                              (neg_cdf_density_gaussian * hermite_polynomial_values[taylor_order_index - 1]
                               + adj_gaussian_kernel * hermite_polynomial_values[taylor_order_index])
                              * NICO_BINNED_PHI_INV_FACTORIAL[taylor_order_index];
                  }
            }

            grad_cutpoints_out[threshold_index] += grad_cutpoint_k;
      }

      if (!any_nonzero_adjoint) {
            return;
      }

      const int *bin_index_ptr = workspace.bin_index_of_observation.data();
      const double *offset_ptr = workspace.offset_from_bin_centre.data();
      const double *normalised_weights_ptr = normalised_weights_vector.data();
      double *grad_linear_predictor_ptr = grad_linear_predictor_out.data();
      double *grad_normalised_weights_ptr = grad_normalised_weights_out.data();

      for (int chunk_start = 0; chunk_start < n_observations; chunk_start += NICO_BINNED_PHI_CHUNK_LEN) {
            const int chunk_end = ((chunk_start + NICO_BINNED_PHI_CHUNK_LEN) <= n_observations)
                                  ? (chunk_start + NICO_BINNED_PHI_CHUNK_LEN)
                                  : n_observations;
            for (int observation_index = chunk_start; observation_index < chunk_end; observation_index++) {
                  const int bin_index = bin_index_ptr[observation_index];
                  const double offset_value = offset_ptr[observation_index];
                  const double weight_value = normalised_weights_ptr[observation_index];
                  const double *poly_eta_at_bin =
                        workspace.polynomial_coeffs_for_linear_predictor + bin_index * NICO_BINNED_PHI_TAYLOR_TERMS;
                  const double *poly_weight_at_bin =
                        workspace.polynomial_coeffs_for_weights + bin_index * NICO_BINNED_PHI_TAYLOR_TERMS;

                  const double eta_poly_value =
                        ((((((poly_eta_at_bin[7] * offset_value + poly_eta_at_bin[6]) * offset_value
                             + poly_eta_at_bin[5]) * offset_value + poly_eta_at_bin[4]) * offset_value
                           + poly_eta_at_bin[3]) * offset_value + poly_eta_at_bin[2]) * offset_value
                         + poly_eta_at_bin[1]) * offset_value + poly_eta_at_bin[0];

                  const double weight_poly_value =
                        ((((((poly_weight_at_bin[7] * offset_value + poly_weight_at_bin[6]) * offset_value
                             + poly_weight_at_bin[5]) * offset_value + poly_weight_at_bin[4]) * offset_value
                           + poly_weight_at_bin[3]) * offset_value + poly_weight_at_bin[2]) * offset_value
                         + poly_weight_at_bin[1]) * offset_value + poly_weight_at_bin[0];

                  grad_linear_predictor_ptr[observation_index] += weight_value * eta_poly_value;
                  grad_normalised_weights_ptr[observation_index] += weight_poly_value;
            }
      }
}

//// -------------------------------------------------------------------------------------
//// Chunked direct apply_raw fallback for wide predictor spans exceeding max bins
//// -------------------------------------------------------------------------------------
template <nico::math::Vec vec>
inline void nico_binned_weighted_mean_Phi_direct_tiled_forward_T(
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> linear_predictor_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      double *weighted_mean_lower_tail_out
) {
      const int n_cutpoints = static_cast<int>(cutpoints_vector.rows());
      const int n_observations = static_cast<int>(linear_predictor_vector.rows());
      for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
            weighted_mean_lower_tail_out[threshold_index] = 0.0;
      }

      double margin_tile[NICO_BINNED_PHI_CHUNK_LEN];
      double lower_tail_tile[NICO_BINNED_PHI_CHUNK_LEN];
      const double *linear_predictor_ptr = linear_predictor_vector.data();
      const double *normalised_weights_ptr = normalised_weights_vector.data();

      for (int chunk_start = 0; chunk_start < n_observations; chunk_start += NICO_BINNED_PHI_CHUNK_LEN) {
            const int current_chunk_len = ((chunk_start + NICO_BINNED_PHI_CHUNK_LEN) <= n_observations)
                                          ? NICO_BINNED_PHI_CHUNK_LEN
                                          : (n_observations - chunk_start);
            for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
                  const double cutpoint_value = cutpoints_vector(threshold_index);
                  for (int local_index = 0; local_index < current_chunk_len; local_index++) {
                        const double margin_value = cutpoint_value - linear_predictor_ptr[chunk_start + local_index];
                        margin_tile[local_index] = margin_value;
                        lower_tail_tile[local_index] = -std::abs(margin_value);
                  }
                  nico::math::apply_raw<vec, nico::math::Fn::Phi, true>(
                        lower_tail_tile,
                        current_chunk_len
                  );
                  double chunk_sum = 0.0;
                  for (int local_index = 0; local_index < current_chunk_len; local_index++) {
                        const double cdf_value = (margin_tile[local_index] <= 0.0)
                                                 ? lower_tail_tile[local_index]
                                                 : (1.0 - lower_tail_tile[local_index]);
                        chunk_sum += normalised_weights_ptr[chunk_start + local_index] * cdf_value;
                  }
                  weighted_mean_lower_tail_out[threshold_index] += chunk_sum;
            }
      }
}

template <nico::math::Vec vec>
inline void nico_binned_weighted_mean_Phi_direct_tiled_backward_T(
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> linear_predictor_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      const double *adjoint_weighted_mean_lower_tail,
      double *grad_cutpoints_out,
      Eigen::Ref<Eigen::Matrix<double, -1, 1>> grad_linear_predictor_out,
      Eigen::Ref<Eigen::Matrix<double, -1, 1>> grad_normalised_weights_out
) {
      const int n_cutpoints = static_cast<int>(cutpoints_vector.rows());
      const int n_observations = static_cast<int>(linear_predictor_vector.rows());
      double margin_tile[NICO_BINNED_PHI_CHUNK_LEN];
      double lower_tail_tile[NICO_BINNED_PHI_CHUNK_LEN];
      double gaussian_kernel_tile[NICO_BINNED_PHI_CHUNK_LEN];
      const double *linear_predictor_ptr = linear_predictor_vector.data();
      const double *normalised_weights_ptr = normalised_weights_vector.data();
      double *grad_linear_predictor_ptr = grad_linear_predictor_out.data();
      double *grad_normalised_weights_ptr = grad_normalised_weights_out.data();

      for (int chunk_start = 0; chunk_start < n_observations; chunk_start += NICO_BINNED_PHI_CHUNK_LEN) {
            const int current_chunk_len = ((chunk_start + NICO_BINNED_PHI_CHUNK_LEN) <= n_observations)
                                          ? NICO_BINNED_PHI_CHUNK_LEN
                                          : (n_observations - chunk_start);
            for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
                  const double adj_lower = adjoint_weighted_mean_lower_tail[threshold_index];
                  if (adj_lower == 0.0) {
                        continue;
                  }
                  const double cutpoint_value = cutpoints_vector(threshold_index);
                  for (int local_index = 0; local_index < current_chunk_len; local_index++) {
                        const double margin_value = cutpoint_value - linear_predictor_ptr[chunk_start + local_index];
                        margin_tile[local_index] = margin_value;
                        lower_tail_tile[local_index] = -std::abs(margin_value);
                        gaussian_kernel_tile[local_index] = -0.5 * margin_value * margin_value;
                  }
                  nico::math::apply_raw<vec, nico::math::Fn::Phi, true>(
                        lower_tail_tile,
                        current_chunk_len
                  );
                  nico::math::apply_raw<vec, nico::math::Fn::exp, true>(
                        gaussian_kernel_tile,
                        current_chunk_len
                  );
                  double grad_cutpoint_chunk = 0.0;
                  for (int local_index = 0; local_index < current_chunk_len; local_index++) {
                        const int observation_index = chunk_start + local_index;
                        const double cdf_value = (margin_tile[local_index] <= 0.0)
                                                 ? lower_tail_tile[local_index]
                                                 : (1.0 - lower_tail_tile[local_index]);
                        const double density_term = adj_lower
                                                    * normalised_weights_ptr[observation_index]
                                                    * NICO_BINNED_PHI_INV_SQRT_2PI
                                                    * gaussian_kernel_tile[local_index];
                        grad_cutpoint_chunk += density_term;
                        grad_linear_predictor_ptr[observation_index] -= density_term;
                        grad_normalised_weights_ptr[observation_index] += adj_lower * cdf_value;
                  }
                  grad_cutpoints_out[threshold_index] += grad_cutpoint_chunk;
            }
      }
}

//// -------------------------------------------------------------------------------------
//// Dispatch helpers for compiled vector width
//// -------------------------------------------------------------------------------------
template <nico::math::Vec vec>
inline bool nico_binned_weighted_mean_Phi_eval_forward_T(
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> linear_predictor_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      nico::math::nico_binned_weighted_mean_Phi_workspace &workspace,
      double *weighted_mean_lower_tail_out
) {
      const bool used_binned_path =
            nico::math::nico_binned_weighted_mean_Phi_across_cutpoints_forward_T<vec>(
                  cutpoints_vector,
                  linear_predictor_vector,
                  normalised_weights_vector,
                  workspace,
                  weighted_mean_lower_tail_out,
                  workspace.autodiff_weighted_mean_upper_tail.data(),
                  workspace.autodiff_weighted_mean_gaussian_kernel.data()
            );
      if (!used_binned_path) {
            nico::math::nico_binned_weighted_mean_Phi_direct_tiled_forward_T<vec>(
                  cutpoints_vector,
                  linear_predictor_vector,
                  normalised_weights_vector,
                  weighted_mean_lower_tail_out
            );
      }
      return used_binned_path;
}

template <nico::math::Vec vec>
inline void nico_binned_weighted_mean_Phi_eval_backward_T(
      const bool used_binned_path,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> linear_predictor_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      const double *adjoint_weighted_mean_lower_tail,
      nico::math::nico_binned_weighted_mean_Phi_workspace &workspace
) {
      const int n_observations = static_cast<int>(normalised_weights_vector.rows());
      if (used_binned_path) {
            nico::math::nico_binned_weighted_mean_Phi_across_cutpoints_backward_T<vec>(
                  cutpoints_vector,
                  normalised_weights_vector,
                  adjoint_weighted_mean_lower_tail,
                  workspace.autodiff_adjoint_zero_buffer.data(),
                  workspace.autodiff_adjoint_zero_buffer.data(),
                  workspace,
                  workspace.autodiff_grad_cutpoints.data(),
                  workspace.autodiff_grad_linear_predictor.head(n_observations),
                  workspace.autodiff_grad_normalised_weights.head(n_observations)
            );
      } else {
            nico::math::nico_binned_weighted_mean_Phi_direct_tiled_backward_T<vec>(
                  cutpoints_vector,
                  linear_predictor_vector,
                  normalised_weights_vector,
                  adjoint_weighted_mean_lower_tail,
                  workspace.autodiff_grad_cutpoints.data(),
                  workspace.autodiff_grad_linear_predictor.head(n_observations),
                  workspace.autodiff_grad_normalised_weights.head(n_observations)
            );
      }
}

inline bool nico_binned_weighted_mean_Phi_dispatch_forward(
      const nico::math::Vec compiled_vec,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> linear_predictor_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      nico::math::nico_binned_weighted_mean_Phi_workspace &workspace,
      double *weighted_mean_lower_tail_out
) {
      if (compiled_vec == nico::math::Vec::AVX512) {
            return nico::math::nico_binned_weighted_mean_Phi_eval_forward_T<nico::math::Vec::AVX512>(
                  cutpoints_vector,
                  linear_predictor_vector,
                  normalised_weights_vector,
                  workspace,
                  weighted_mean_lower_tail_out
            );
      }
      if (compiled_vec == nico::math::Vec::AVX2) {
            return nico::math::nico_binned_weighted_mean_Phi_eval_forward_T<nico::math::Vec::AVX2>(
                  cutpoints_vector,
                  linear_predictor_vector,
                  normalised_weights_vector,
                  workspace,
                  weighted_mean_lower_tail_out
            );
      }
      return nico::math::nico_binned_weighted_mean_Phi_eval_forward_T<nico::math::Vec::Scalar>(
            cutpoints_vector,
            linear_predictor_vector,
            normalised_weights_vector,
            workspace,
            weighted_mean_lower_tail_out
      );
}

inline void nico_binned_weighted_mean_Phi_dispatch_backward(
      const nico::math::Vec compiled_vec,
      const bool used_binned_path,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> cutpoints_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> linear_predictor_vector,
      const Eigen::Ref<const Eigen::Matrix<double, -1, 1>> normalised_weights_vector,
      const double *adjoint_weighted_mean_lower_tail,
      nico::math::nico_binned_weighted_mean_Phi_workspace &workspace
) {
      if (compiled_vec == nico::math::Vec::AVX512) {
            nico::math::nico_binned_weighted_mean_Phi_eval_backward_T<nico::math::Vec::AVX512>(
                  used_binned_path,
                  cutpoints_vector,
                  linear_predictor_vector,
                  normalised_weights_vector,
                  adjoint_weighted_mean_lower_tail,
                  workspace
            );
            return;
      }
      if (compiled_vec == nico::math::Vec::AVX2) {
            nico::math::nico_binned_weighted_mean_Phi_eval_backward_T<nico::math::Vec::AVX2>(
                  used_binned_path,
                  cutpoints_vector,
                  linear_predictor_vector,
                  normalised_weights_vector,
                  adjoint_weighted_mean_lower_tail,
                  workspace
            );
            return;
      }
      nico::math::nico_binned_weighted_mean_Phi_eval_backward_T<nico::math::Vec::Scalar>(
            used_binned_path,
            cutpoints_vector,
            linear_predictor_vector,
            normalised_weights_vector,
            adjoint_weighted_mean_lower_tail,
            workspace
      );
}

//// -------------------------------------------------------------------------------------
//// Stan-callable data-only overload (double -> double)
//// -------------------------------------------------------------------------------------
inline Eigen::Matrix<double, -1, 1> nico_binned_weighted_mean_Phi_across_cutpoints(
      const Eigen::Matrix<double, -1, 1> &cutpoints_vector,
      const Eigen::Matrix<double, -1, 1> &linear_predictor_vector,
      const Eigen::Matrix<double, -1, 1> &normalised_weights_vector,
      std::ostream *pstream__
) {
      (void)pstream__;
      const int n_cutpoints = static_cast<int>(cutpoints_vector.rows());
      const int n_observations = static_cast<int>(linear_predictor_vector.rows());
      static thread_local nico::math::nico_binned_weighted_mean_Phi_workspace autodiff_workspace;
      autodiff_workspace.ensure_autodiff_capacity(
            n_cutpoints,
            n_observations
      );
      Eigen::Matrix<double, -1, 1> result_vector(n_cutpoints);
      const nico::math::Vec compiled_vec = nico::math::best_compiled_vec();
      nico::math::nico_binned_weighted_mean_Phi_dispatch_forward(
            compiled_vec,
            cutpoints_vector,
            linear_predictor_vector,
            normalised_weights_vector,
            autodiff_workspace,
            result_vector.data()
      );
      return result_vector;
}

//// -------------------------------------------------------------------------------------
//// Stan-callable reverse-mode autodiff overload (stan::math::var):
//// runs the binned forward routine in forward mode, saves forward bin geometry in the
//// Stan arena, and chains exact adjoints back via the same general binned backward
//// routine without re-binning, with chunked apply_raw fallback for wide predictor spans.
//// -------------------------------------------------------------------------------------
inline Eigen::Matrix<stan::math::var, -1, 1> nico_binned_weighted_mean_Phi_across_cutpoints(
      const Eigen::Matrix<stan::math::var, -1, 1> &cutpoints_var,
      const Eigen::Matrix<stan::math::var, -1, 1> &linear_predictor_var,
      const Eigen::Matrix<stan::math::var, -1, 1> &normalised_weights_var,
      std::ostream *pstream__
) {
      (void)pstream__;
      const int n_cutpoints = static_cast<int>(cutpoints_var.rows());
      const int n_observations = static_cast<int>(linear_predictor_var.rows());

      static thread_local nico::math::nico_binned_weighted_mean_Phi_workspace autodiff_workspace;
      autodiff_workspace.ensure_autodiff_capacity(
            n_cutpoints,
            n_observations
      );

      Eigen::Ref<Eigen::Matrix<double, -1, 1>> cutpoints_val_ref =
            autodiff_workspace.autodiff_cutpoints_values.head(n_cutpoints);
      Eigen::Ref<Eigen::Matrix<double, -1, 1>> linear_predictor_val_ref =
            autodiff_workspace.autodiff_linear_predictor_values.head(n_observations);
      Eigen::Ref<Eigen::Matrix<double, -1, 1>> normalised_weights_val_ref =
            autodiff_workspace.autodiff_normalised_weights_values.head(n_observations);

      for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
            cutpoints_val_ref(threshold_index) = cutpoints_var(threshold_index).val();
      }
      for (int observation_index = 0; observation_index < n_observations; observation_index++) {
            linear_predictor_val_ref(observation_index) = linear_predictor_var(observation_index).val();
            normalised_weights_val_ref(observation_index) = normalised_weights_var(observation_index).val();
      }

      const nico::math::Vec compiled_vec = nico::math::best_compiled_vec();
      const bool used_binned_path = nico::math::nico_binned_weighted_mean_Phi_dispatch_forward(
            compiled_vec,
            cutpoints_val_ref,
            linear_predictor_val_ref,
            normalised_weights_val_ref,
            autodiff_workspace,
            autodiff_workspace.autodiff_weighted_mean_lower_tail.data()
      );

      const int saved_n_bins = used_binned_path ? autodiff_workspace.n_bins : 0;
      const int saved_n_moments = saved_n_bins * NICO_BINNED_PHI_TAYLOR_TERMS;
      const int saved_n_obs_bins = used_binned_path ? n_observations : 0;

      stan::arena_t<Eigen::Matrix<stan::math::var, -1, 1>> cutpoints_arena =
            stan::math::to_arena(cutpoints_var);
      stan::arena_t<Eigen::Matrix<stan::math::var, -1, 1>> linear_predictor_arena =
            stan::math::to_arena(linear_predictor_var);
      stan::arena_t<Eigen::Matrix<stan::math::var, -1, 1>> normalised_weights_arena =
            stan::math::to_arena(normalised_weights_var);
      stan::arena_t<Eigen::Matrix<double, -1, 1>> cutpoints_val_arena =
            stan::math::to_arena(cutpoints_val_ref);
      stan::arena_t<Eigen::Matrix<double, -1, 1>> linear_predictor_val_arena =
            stan::math::to_arena(linear_predictor_val_ref);
      stan::arena_t<Eigen::Matrix<double, -1, 1>> normalised_weights_val_arena =
            stan::math::to_arena(normalised_weights_val_ref);

      Eigen::Map<const Eigen::Matrix<double, -1, 1>> bin_centres_view(
            autodiff_workspace.bin_centres,
            saved_n_bins
      );
      Eigen::Map<const Eigen::Matrix<double, -1, 1>> bin_moments_view(
            autodiff_workspace.bin_moments,
            saved_n_moments
      );
      stan::arena_t<Eigen::Matrix<double, -1, 1>> bin_centres_arena =
            stan::math::to_arena(bin_centres_view);
      stan::arena_t<Eigen::Matrix<double, -1, 1>> bin_moments_arena =
            stan::math::to_arena(bin_moments_view);
      stan::arena_t<Eigen::Matrix<int, -1, 1>> bin_index_arena =
            stan::math::to_arena(autodiff_workspace.bin_index_of_observation.head(saved_n_obs_bins));
      stan::arena_t<Eigen::Matrix<double, -1, 1>> offset_arena =
            stan::math::to_arena(autodiff_workspace.offset_from_bin_centre.head(saved_n_obs_bins));

      stan::math::var_value<Eigen::Matrix<double, -1, 1>> result_varmat =
            stan::math::make_callback_var(
                  autodiff_workspace.autodiff_weighted_mean_lower_tail.head(n_cutpoints).eval(),
                  [cutpoints_arena,
                   linear_predictor_arena,
                   normalised_weights_arena,
                   cutpoints_val_arena,
                   linear_predictor_val_arena,
                   normalised_weights_val_arena,
                   bin_centres_arena,
                   bin_moments_arena,
                   bin_index_arena,
                   offset_arena,
                   saved_n_bins,
                   saved_n_moments,
                   used_binned_path,
                   n_cutpoints,
                   n_observations,
                   compiled_vec](
                        auto &result_node
                  ) mutable {
                        static thread_local nico::math::nico_binned_weighted_mean_Phi_workspace reverse_workspace;
                        reverse_workspace.ensure_autodiff_capacity(
                              n_cutpoints,
                              n_observations
                        );
                        reverse_workspace.autodiff_adjoint_zero_buffer.head(n_cutpoints).setZero();
                        reverse_workspace.autodiff_grad_cutpoints.head(n_cutpoints).setZero();
                        reverse_workspace.autodiff_grad_linear_predictor.head(n_observations).setZero();
                        reverse_workspace.autodiff_grad_normalised_weights.head(n_observations).setZero();

                        if (used_binned_path) {
                              reverse_workspace.n_bins = saved_n_bins;
                              for (int bin_index = 0; bin_index < saved_n_bins; bin_index++) {
                                    reverse_workspace.bin_centres[bin_index] = bin_centres_arena(bin_index);
                              }
                              for (int moment_index = 0; moment_index < saved_n_moments; moment_index++) {
                                    reverse_workspace.bin_moments[moment_index] = bin_moments_arena(moment_index);
                              }
                              for (int observation_index = 0; observation_index < n_observations; observation_index++) {
                                    reverse_workspace.bin_index_of_observation(observation_index) =
                                          bin_index_arena(observation_index);
                                    reverse_workspace.offset_from_bin_centre(observation_index) =
                                          offset_arena(observation_index);
                              }
                        }

                        Eigen::Map<const Eigen::Matrix<double, -1, 1>> cutpoints_map(
                              cutpoints_val_arena.data(),
                              n_cutpoints
                        );
                        Eigen::Map<const Eigen::Matrix<double, -1, 1>> linear_predictor_map(
                              linear_predictor_val_arena.data(),
                              n_observations
                        );
                        Eigen::Map<const Eigen::Matrix<double, -1, 1>> normalised_weights_map(
                              normalised_weights_val_arena.data(),
                              n_observations
                        );

                        nico::math::nico_binned_weighted_mean_Phi_dispatch_backward(
                              compiled_vec,
                              used_binned_path,
                              cutpoints_map,
                              linear_predictor_map,
                              normalised_weights_map,
                              result_node.adj_.data(),
                              reverse_workspace
                        );

                        for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
                              cutpoints_arena(threshold_index).adj() +=
                                    reverse_workspace.autodiff_grad_cutpoints(threshold_index);
                        }
                        for (int observation_index = 0; observation_index < n_observations; observation_index++) {
                              linear_predictor_arena(observation_index).adj() +=
                                    reverse_workspace.autodiff_grad_linear_predictor(observation_index);
                              normalised_weights_arena(observation_index).adj() +=
                                    reverse_workspace.autodiff_grad_normalised_weights(observation_index);
                        }
                  }
            );

      Eigen::Matrix<stan::math::var, -1, 1> result_var(n_cutpoints);
      for (int threshold_index = 0; threshold_index < n_cutpoints; threshold_index++) {
            result_var(threshold_index) = result_varmat.coeff(threshold_index);
      }
      return result_var;
}

}  //// namespace nico::math

using nico::math::nico_binned_weighted_mean_Phi_across_cutpoints;
