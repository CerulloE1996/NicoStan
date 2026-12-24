#pragma once
//
// -| --------- BayesMVP GHK per-subject log likelihood vector of a finite mixture of multivariate --------------
// -| --------- (ordered) probit models, computed in tiles of subjects (Stan external function) -----------------
//
//     nico_LC_MVP_MVOP_GHK_log_lik_vec_using_tiles(
//           u_raw_of_each_test_and_subject, first_subject, nuisance_transformation, intercept, coefficients,
//           coefficient_set_of_class_and_test, covariates, n_covariates, cutpoints,
//           cutpoint_set_of_class_and_test, position_of_first_cutpoint_of_test, L_Omega, log_class_probability,
//           category, upper_category, test_is_binary, n_categories_of_test, test_at_GHK_position, Phi_type,
//           overflow_threshold, underflow_threshold)
//
//// and the observed-results-only overload:
//
//     nico_LC_MVP_MVOP_GHK_log_lik_vec_using_tiles(
//           u_raw_of_each_observed_result, first_subject, nuisance_transformation, intercept, coefficients,
//           coefficient_set_of_class_and_test, covariates, n_covariates, cutpoints,
//           cutpoint_set_of_class_and_test, position_of_first_cutpoint_of_test, L_of_each_class_and_pattern,
//           pattern_of_subject, log_class_probability, category, upper_category, test_is_binary,
//           n_categories_of_test, test_at_GHK_position, Phi_type, overflow_threshold, underflow_threshold)
//
//// Identical to nico_LC_MVP_MVOP_GHK_log_lik_using_tiles
// (stan_external_finite_mixture_of_multivariate_ordered_probit_GHK_log_likelihood_in_tiles_of_subjects.hpp),
// value-only (for double inputs: param_constrain / save_log_lik = 1 / generated quantities), returning the
// length-M vector of each subject's log-likelihood contribution (including that subject's nuisance log-Jacobian,
// so sum(out) equals nico_LC_MVP_MVOP_GHK_log_lik_using_tiles(...) identically).
//
// -----------------------------------------------------------------------------------------------------------

#include "stan_external_finite_mixture_of_multivariate_ordered_probit_GHK_log_likelihood_in_tiles_of_subjects.hpp"
#include "nico_L2_cache_bytes_per_thread.hpp"

#include <stan/math/rev.hpp>
#include <stan/math/prim.hpp>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nico::math {

inline void stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(const std::string& message) {

    throw std::domain_error(std::string("nico_LC_MVP_MVOP_GHK_log_lik_vec_using_tiles: ") + message);

}

//// ---- Overload 1 tile helper: dense T x M matrix u_raw, L_Omega[C] (value-only, writes n entries into out_tile)
template <typename T_u_raw_ref, typename T_log_class_probability_ref>
inline void GHK_mixture_log_likelihood_vec_of_one_tile_of_subjects(
        const int n,
        const int first_column,
        const int first_data_row,
        const T_u_raw_ref& u_raw_ref,
        const int nuisance_transformation,
        const Eigen::Matrix<double, -1, -1>& intercept_values,
        const std::vector<Eigen::Matrix<double, -1, -1>>& coefficient_values,
        const std::vector<std::vector<int>>& coefficient_set_of_class_and_test,
        const std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>& covariates,
        const std::vector<std::vector<int>>& n_covariates,
        const bool there_are_covariates,
        const std::vector<Eigen::Matrix<double, -1, 1>>& cutpoint_values,
        const std::vector<std::vector<int>>& cutpoint_set_of_class_and_test,
        const std::vector<int>& position_of_first_cutpoint_of_test,
        const std::vector<Eigen::Matrix<double, -1, -1>>& L_values,
        const T_log_class_probability_ref& log_class_probability_ref,
        const std::vector<std::vector<int>>& category,
        const std::vector<std::vector<int>>& upper_category,
        const std::vector<int>& test_is_binary,
        const std::vector<int>& n_categories_of_test,
        const std::vector<int>& test_at_GHK_position,
        const int Phi_type,
        const double overflow_threshold,
        const double underflow_threshold,
        double* out_tile) {

    const double infinity = std::numeric_limits<double>::infinity();
    const int C = static_cast<int>(L_values.size());
    const int T = static_cast<int>(intercept_values.cols());
    const int n_coefficient_sets = static_cast<int>(coefficient_values.size());
    const int n_covariate_sets = static_cast<int>(covariates.size());

    buffers_of_mixture_of_multivariate_ordered_probit_GHK_in_tiles_of_subjects_t& buffers =
          buffers_of_mixture_of_multivariate_ordered_probit_GHK_in_tiles_of_subjects();
    const std::size_t nT = static_cast<std::size_t>(n) * T;
    const std::size_t nC = static_cast<std::size_t>(n) * C;
    double* u_raw_values = buffer_of_at_least(buffers.values_of_each_subject_and_position, 9 * nT);
    double* u_values = u_raw_values + nT;
    double* one_minus_u_values = u_values + nT;
    double* log_u_values = one_minus_u_values + nT;
    double* log_1m_u_values = log_u_values + nT;
    double* log_derivative_of_u = log_1m_u_values + nT;
    double* derivative_of_log_Jacobian = log_derivative_of_u + nT;
    double* Z_of_missing_results = derivative_of_log_Jacobian + nT;
    double* values_of_each_class_subject_and_position = buffer_of_at_least(
          buffers.values_of_each_class_subject_and_position, 8 * C * nT);
    double* log_mass_sum_of_each_class = buffer_of_at_least(buffers.values_of_each_subject_and_class, 2 * nC);
    double* weight_of_each_class = log_mass_sum_of_each_class + nC;
    double* eta = buffer_of_at_least(buffers.values_of_each_subject,
                                     static_cast<std::size_t>(36 + T) * static_cast<std::size_t>(n));
    double* a = eta + n;
    double* b = a + n;
    double* log_mass = b + n;
    double* gathered = log_mass + n;
    double* work = gathered + 8 * n;
    double* exponent = work + 12 * n;
    double* log_density = exponent + 5 * n;
    double* derivative_wrt_a = log_density + 3 * n;
    double* derivative_wrt_b = derivative_wrt_a + n;
    double* derivative_wrt_eta = derivative_wrt_b + n;
    double* increment = derivative_wrt_eta + n;
    const std::size_t n_linear_predictors = there_are_covariates
                                             ? static_cast<std::size_t>(n_coefficient_sets) * T * n : 0;
    double* linear_predictor_of_each_set = buffer_of_at_least(buffers.values_of_each_set_test_and_subject,
                                                              2 * n_linear_predictors + 1);
    int* code_of_lower_bound = buffer_of_at_least(buffers.codes_of_each_subject_and_test, 2 * nT);
    int* code_of_upper_bound = code_of_lower_bound + nT;
    int* rows_of_each_branch = buffer_of_at_least(buffers.rows_of_each_branch, 4 * static_cast<std::size_t>(n));

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < T; j++) {
            u_raw_values[static_cast<std::size_t>(j) * n + i] =
                  stan::math::value_of(u_raw_ref.coeff(j, first_column + i));
        }
    }
    if (nuisance_transformation == 1) {
        for (std::size_t k = 0; k < nT; k++) {
            u_values[k] = u_raw_values[k];
            one_minus_u_values[k] = -u_raw_values[k];
            log_u_values[k] = u_raw_values[k];
            log_1m_u_values[k] = -u_raw_values[k];
            log_derivative_of_u[k] = -0.5 * u_raw_values[k] * u_raw_values[k] + NEG_HALF_LOG_2PI;
        }
        nico_inplace_Phi(u_values, static_cast<int>(nT));
        nico_inplace_Phi(one_minus_u_values, static_cast<int>(nT));
        nico_inplace_log_Phi_in_double_precision(log_u_values, static_cast<int>(nT));
        nico_inplace_log_Phi_in_double_precision(log_1m_u_values, static_cast<int>(nT));
    } else {
        for (std::size_t k = 0; k < nT; k++) {
            u_values[k] = 2.0 * u_raw_values[k];
            one_minus_u_values[k] = -2.0 * u_raw_values[k];
            log_u_values[k] = 2.0 * u_raw_values[k];
            log_1m_u_values[k] = -2.0 * u_raw_values[k];
        }
        nico_inplace_inv_logit(u_values, static_cast<int>(nT));
        nico_inplace_inv_logit(one_minus_u_values, static_cast<int>(nT));
        nico_inplace_log_inv_logit_in_double_precision(log_u_values, static_cast<int>(nT));
        nico_inplace_log_inv_logit_in_double_precision(log_1m_u_values, static_cast<int>(nT));
        for (std::size_t k = 0; k < nT; k++) {
            log_derivative_of_u[k] = LN2 + log_u_values[k] + log_1m_u_values[k];
        }
    }

    for (int i = 0; i < n; i++) {
        const int row = first_data_row + i;
        if (static_cast<int>(category[row].size()) != T || static_cast<int>(upper_category[row].size()) != T) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "every row of category and upper_category must have T values");
        }
    }
    for (int t = 0; t < T; t++) {
        const int K = n_categories_of_test[t];
        const int first = position_of_first_cutpoint_of_test[t] - 1;
        for (int i = 0; i < n; i++) {
            const int k = category[first_data_row + i][t];
            int lower_code = CODE_OF_AN_INFINITE_BOUND;
            int upper_code = CODE_OF_AN_INFINITE_BOUND;
            if (k >= 0) {
                if (test_is_binary[t] == 1) {
                    if (k > 1) {
                        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                              "a binary result must be 0 or 1");
                    }
                    lower_code = (k == 1) ? CODE_OF_THE_CUTPOINT_ZERO_OF_A_BINARY_TEST
                                          : CODE_OF_AN_INFINITE_BOUND;
                    upper_code = (k == 1) ? CODE_OF_AN_INFINITE_BOUND
                                          : CODE_OF_THE_CUTPOINT_ZERO_OF_A_BINARY_TEST;
                } else {
                    const int k_upper = upper_category[first_data_row + i][t];
                    if (k < 1 || k_upper < k || k_upper > K) {
                        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                              "an ordinal category is out of range");
                    }
                    lower_code = (k == 1) ? CODE_OF_AN_INFINITE_BOUND : first + k - 2;
                    upper_code = (k_upper == K) ? CODE_OF_AN_INFINITE_BOUND : first + k_upper - 1;
                }
            }
            code_of_lower_bound[static_cast<std::size_t>(t) * n + i] = lower_code;
            code_of_upper_bound[static_cast<std::size_t>(t) * n + i] = upper_code;
        }
    }

    for (int j = 0; j < T; j++) {
        const int t = test_at_GHK_position[j] - 1;
        const std::size_t offset = static_cast<std::size_t>(j) * n;
        int n_missing = 0;
        for (int i = 0; i < n; i++) {
            if (category[first_data_row + i][t] >= 0) continue;
            if (nuisance_transformation == 1 && Phi_type == 1) {
                Z_of_missing_results[offset + i] = u_raw_values[offset + i];
            } else {
                rows_of_each_branch[n_missing] = i;
                gathered[n_missing] = log_u_values[offset + i];
                gathered[n + n_missing] = log_1m_u_values[offset + i];
                ++n_missing;
            }
        }
        if (n_missing == 0) continue;
        inverse_of_F_from_the_log_scale(gathered, gathered + n, n_missing, Phi_type, gathered + 2 * n);
        for (int r = 0; r < n_missing; r++) {
            Z_of_missing_results[offset + rows_of_each_branch[r]] = gathered[2 * n + r];
        }
    }

    if (there_are_covariates) {
        for (int s = 0; s < n_coefficient_sets; s++) {
            const int s_X = (n_covariate_sets == 1) ? 0 : s;
            for (int t = 0; t < T; t++) {
                Eigen::Map<Eigen::Matrix<double, -1, 1>> linear_predictor(linear_predictor_of_each_set
                                                             + (static_cast<std::size_t>(s) * T + t) * n, n);
                const int P = n_covariates[s_X][t];
                if (P > 0) {
                    linear_predictor.noalias() = covariates[s_X][t].block(first_data_row, 0, n, P)
                                                 * coefficient_values[s].col(t).head(P);
                } else {
                    linear_predictor.setZero();
                }
            }
        }
    }

    for (int c = 0; c < C; c++) {
        double* Z_of_class = values_of_each_class_subject_and_position + 8 * c * nT;
        double* log_mass_sum = log_mass_sum_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) {
            log_mass_sum[i] = stan::math::value_of(log_class_probability_ref.coeff(first_column + i, c));
            increment[i] = 0.0;
        }
        Eigen::Map<Eigen::Matrix<double, -1, -1>> Z_matrix(Z_of_class, n, T);

        for (int j = 0; j < T; j++) {
            const int t = test_at_GHK_position[j] - 1;
            const double s = 1.0 / L_values[c](j, j);
            const std::size_t offset = static_cast<std::size_t>(j) * n;
            const double* cutpoints_of_test = (test_is_binary[t] == 1) ? nullptr
                                              : cutpoint_values[cutpoint_set_of_class_and_test[c][t] - 1].data();
            const double* linear_predictor = there_are_covariates
                  ? linear_predictor_of_each_set
                    + (static_cast<std::size_t>(coefficient_set_of_class_and_test[c][t] - 1) * T + t) * n
                  : nullptr;
            const int* lower_codes = code_of_lower_bound + static_cast<std::size_t>(t) * n;
            const int* upper_codes = code_of_upper_bound + static_cast<std::size_t>(t) * n;
            const double* u = u_values + offset;
            const double* one_minus_u = one_minus_u_values + offset;
            const double* log_u = log_u_values + offset;
            const double* log_1m_u = log_1m_u_values + offset;
            double* Z_of_position = Z_of_class + offset;

            const double intercept_of_class_and_test = intercept_values(c, t);
            for (int i = 0; i < n; i++) {
                eta[i] = intercept_of_class_and_test + increment[i]
                         + (there_are_covariates ? linear_predictor[i] : 0.0);
            }
            for (int i = 0; i < n; i++) {
                const int lower_code = lower_codes[i];
                const int upper_code = upper_codes[i];
                const double lower_cutpoint = (lower_code >= 0) ? cutpoints_of_test[lower_code] : 0.0;
                const double upper_cutpoint = (upper_code >= 0) ? cutpoints_of_test[upper_code] : 0.0;
                a[i] = (lower_code == CODE_OF_AN_INFINITE_BOUND) ? -infinity : (lower_cutpoint - eta[i]) * s;
                b[i] = (upper_code == CODE_OF_AN_INFINITE_BOUND) ? infinity : (upper_cutpoint - eta[i]) * s;
            }

            int n_rows_of_branch[4] = { 0, 0, 0, 0 };
            int* rows_of_branch[4] = { rows_of_each_branch, rows_of_each_branch + n, rows_of_each_branch + 2 * n,
                                       rows_of_each_branch + 3 * n };
            for (int i = 0; i < n; i++) {
                if (category[first_data_row + i][t] < 0) {
                    Z_of_position[i] = Z_of_missing_results[offset + i];
                    log_mass[i] = 0.0;
                    continue;
                }
                int branch = ROWS_DIRECTLY;
                const bool both_bounds_are_finite = (a[i] != -infinity) && (b[i] != infinity);
                if (both_bounds_are_finite && (b[i] - a[i]) * (1.0 + std::fabs(0.5 * (a[i] + b[i])))
                                              < LARGEST_WIDTH_OF_A_NARROW_INTERVAL) {
                    branch = ROWS_OF_A_NARROW_INTERVAL;
                } else if (b[i] < underflow_threshold) {
                    branch = ROWS_IN_THE_LOWER_TAIL;
                } else if (a[i] > overflow_threshold) {
                    branch = ROWS_IN_THE_UPPER_TAIL;
                }
                rows_of_branch[branch][n_rows_of_branch[branch]] = i;
                n_rows_of_branch[branch] += 1;
            }
            for (int branch = 0; branch < 4; branch++) {
                const int n_rows = n_rows_of_branch[branch];
                if (n_rows == 0) continue;
                const int* rows = rows_of_branch[branch];
                double* gathered_a = gathered;
                double* gathered_b = gathered + n_rows;
                double* gathered_u = gathered + 2 * n_rows;
                double* gathered_one_minus_u = gathered + 3 * n_rows;
                double* gathered_log_u = gathered + 4 * n_rows;
                double* gathered_log_1m_u = gathered + 5 * n_rows;
                double* gathered_Z = gathered + 6 * n_rows;
                double* gathered_log_mass = gathered + 7 * n_rows;
                for (int r = 0; r < n_rows; r++) {
                    const int i = rows[r];
                    gathered_a[r] = a[i];
                    gathered_b[r] = b[i];
                    gathered_u[r] = u[i];
                    gathered_one_minus_u[r] = one_minus_u[i];
                    gathered_log_u[r] = log_u[i];
                    gathered_log_1m_u[r] = log_1m_u[i];
                }
                if (branch == ROWS_DIRECTLY) {
                    if (Phi_type == 1) {
                        GHK_rows_directly_with_Phi(n_rows, gathered_a, gathered_b, gathered_u,
                                                   gathered_one_minus_u, gathered_Z, gathered_log_mass, work);
                    } else {
                        GHK_rows_directly_with_Phi_approx(n_rows, gathered_a, gathered_b, gathered_log_u,
                                                          gathered_log_1m_u, gathered_Z, gathered_log_mass, work);
                    }
                } else if (branch == ROWS_IN_THE_LOWER_TAIL) {
                    GHK_rows_in_the_lower_tail(n_rows, Phi_type, gathered_a, gathered_b, gathered_log_u,
                                               gathered_log_1m_u, gathered_Z, gathered_log_mass, work);
                } else if (branch == ROWS_IN_THE_UPPER_TAIL) {
                    GHK_rows_in_the_upper_tail(n_rows, Phi_type, gathered_a, gathered_b, gathered_log_u,
                                               gathered_log_1m_u, gathered_Z, gathered_log_mass, work);
                } else {
                    GHK_rows_of_a_narrow_interval(n_rows, Phi_type, gathered_a, gathered_b, gathered_u,
                                                  gathered_one_minus_u, gathered_Z, gathered_log_mass, work);
                }
                for (int r = 0; r < n_rows; r++) {
                    Z_of_position[rows[r]] = gathered_Z[r];
                    log_mass[rows[r]] = gathered_log_mass[r];
                }
            }
            for (int i = 0; i < n; i++) log_mass_sum[i] += log_mass[i];

            if (j + 1 < T) {
                Eigen::Map<Eigen::Matrix<double, -1, 1>> increment_vector(increment, n);
                increment_vector.noalias() = Z_matrix.leftCols(j + 1) * L_values[c].row(j + 1).head(j + 1).transpose();
            }
        }
    }

    //// ---- per-subject mixture over the classes plus that subject's nuisance log-Jacobian
    double* largest_term = derivative_wrt_a;
    double* sum_of_exponentials = derivative_wrt_b;
    for (int i = 0; i < n; i++) largest_term[i] = log_mass_sum_of_each_class[i];
    for (int c = 1; c < C; c++) {
        const double* log_mass_sum = log_mass_sum_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) largest_term[i] = std::max(largest_term[i], log_mass_sum[i]);
    }
    for (int c = 0; c < C; c++) {
        const double* log_mass_sum = log_mass_sum_of_each_class + static_cast<std::size_t>(c) * n;
        double* weight = weight_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) weight[i] = log_mass_sum[i] - largest_term[i];
    }
    nico_inplace_exp(weight_of_each_class, static_cast<int>(nC));
    for (int i = 0; i < n; i++) sum_of_exponentials[i] = 0.0;
    for (int c = 0; c < C; c++) {
        const double* weight = weight_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) sum_of_exponentials[i] += weight[i];
    }
    nico_inplace_log(sum_of_exponentials, n);
    for (int i = 0; i < n; i++) {
        double log_Jacobian_of_subject = 0.0;
        for (int j = 0; j < T; j++) {
            log_Jacobian_of_subject += log_derivative_of_u[static_cast<std::size_t>(j) * n + i];
        }
        out_tile[i] = largest_term[i] + sum_of_exponentials[i] + log_Jacobian_of_subject;
    }

}

template <typename T_u_raw, typename T_intercept, typename T_coefficients, typename T_cutpoints,
          typename T_L_Omega, typename T_log_class_probability>
inline Eigen::Matrix<stan::return_type_t<T_u_raw, T_intercept, T_coefficients, T_cutpoints, T_L_Omega,
                                         T_log_class_probability>, -1, 1>
nico_LC_MVP_MVOP_GHK_log_lik_vec_using_tiles(
        const T_u_raw& u_raw_of_each_test_and_subject,
        const int first_subject,
        const int nuisance_transformation,
        const T_intercept& intercept,
        const T_coefficients& coefficients,
        const std::vector<std::vector<int>>& coefficient_set_of_class_and_test,
        const std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>& covariates,
        const std::vector<std::vector<int>>& n_covariates,
        const T_cutpoints& cutpoints,
        const std::vector<std::vector<int>>& cutpoint_set_of_class_and_test,
        const std::vector<int>& position_of_first_cutpoint_of_test,
        const T_L_Omega& L_Omega,
        const T_log_class_probability& log_class_probability,
        const std::vector<std::vector<int>>& category,
        const std::vector<std::vector<int>>& upper_category,
        const std::vector<int>& test_is_binary,
        const std::vector<int>& n_categories_of_test,
        const std::vector<int>& test_at_GHK_position,
        const int Phi_type,
        const double overflow_threshold,
        const double underflow_threshold,
        std::ostream* /*pstream__*/) {

    using ReturnScalar = stan::return_type_t<T_u_raw, T_intercept, T_coefficients, T_cutpoints, T_L_Omega,
                                             T_log_class_probability>;
    constexpr bool gradient_is_needed = !stan::is_constant_all<T_u_raw, T_intercept, T_coefficients, T_cutpoints,
                                                               T_L_Omega, T_log_class_probability>::value;
    if constexpr (gradient_is_needed) {
        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
              "value-only function (for double inputs such as param_constrain / save_log_lik = 1 / generated "
              "quantities); use nico_LC_MVP_MVOP_GHK_log_lik_using_tiles for gradients");
        return Eigen::Matrix<ReturnScalar, -1, 1>();
    } else {
        const auto& u_raw_ref = stan::math::to_ref(u_raw_of_each_test_and_subject);
        const auto& intercept_ref = stan::math::to_ref(intercept);
        const auto& log_class_probability_ref = stan::math::to_ref(log_class_probability);

        const int M = static_cast<int>(u_raw_ref.cols());
        const int C = static_cast<int>(L_Omega.size());
        const int T = (C > 0) ? static_cast<int>(L_Omega[0].rows()) : 0;
        const int first_data_row = first_subject - 1;
        const int n_coefficient_sets = static_cast<int>(coefficients.size());
        const int n_cutpoint_sets = static_cast<int>(cutpoints.size());
        const int n_covariate_sets = static_cast<int>(covariates.size());
        if (C < 1) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles("L_Omega must have one class");
        }
        if (Phi_type != 1 && Phi_type != 2) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles("Phi_type must be 1 or 2");
        }
        if (nuisance_transformation != 1 && nuisance_transformation != 2) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "nuisance_transformation must be 1 (Phi) or 2 (tanh)");
        }
        if (static_cast<int>(u_raw_ref.rows()) != T) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "u_raw_of_each_test_and_subject must be T x M");
        }
        if (intercept_ref.rows() != C || intercept_ref.cols() != T) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles("intercept must be C x T");
        }
        if (log_class_probability_ref.rows() != M || log_class_probability_ref.cols() != C) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "log_class_probability must be M x C");
        }
        if (first_subject < 1 || static_cast<int>(category.size()) < first_data_row + M
            || static_cast<int>(upper_category.size()) < first_data_row + M) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "category and upper_category must have the rows first_subject, ..., first_subject + M - 1");
        }
        if (static_cast<int>(test_is_binary.size()) != T || static_cast<int>(n_categories_of_test.size()) != T
            || static_cast<int>(test_at_GHK_position.size()) != T
            || static_cast<int>(position_of_first_cutpoint_of_test.size()) != T) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "the arrays of the tests must have T elements");
        }
        if (static_cast<int>(coefficient_set_of_class_and_test.size()) != C
            || static_cast<int>(cutpoint_set_of_class_and_test.size()) != C) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "the sets of each class and test must be C x T");
        }
        for (int c = 0; c < C; c++) {
            if (L_Omega[c].rows() != T || L_Omega[c].cols() != T) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "every L_Omega must be T x T");
            }
            if (static_cast<int>(coefficient_set_of_class_and_test[c].size()) != T
                || static_cast<int>(cutpoint_set_of_class_and_test[c].size()) != T) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "the sets of each class and test must be C x T");
            }
        }
        int largest_number_of_covariates = 0;
        if (n_covariate_sets > 0) {
            if (n_covariate_sets != 1 && n_covariate_sets != n_coefficient_sets) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "covariates must have 1 or S_B sets");
            }
            if (static_cast<int>(n_covariates.size()) != n_covariate_sets) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "n_covariates must have the sets of covariates");
            }
            for (int s = 0; s < n_covariate_sets; s++) {
                if (static_cast<int>(covariates[s].size()) != T || static_cast<int>(n_covariates[s].size()) != T) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "every set of covariates must have T matrices");
                }
                for (int t = 0; t < T; t++) {
                    const int P = n_covariates[s][t];
                    if (P < 0 || P > covariates[s][t].cols()
                        || (P > 0 && covariates[s][t].rows() < first_data_row + M)) {
                        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                              "covariates must have the rows first_subject, ..., first_subject + M - 1 and at least "
                              "n_covariates columns");
                    }
                    largest_number_of_covariates = std::max(largest_number_of_covariates, P);
                }
            }
        }
        const bool there_are_covariates = (largest_number_of_covariates > 0);
        if (there_are_covariates) {
            for (int s = 0; s < n_coefficient_sets; s++) {
                if (coefficients[s].cols() != T || coefficients[s].rows() < largest_number_of_covariates) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "every coefficient set must be P_max x T");
                }
            }
        }
        for (int c = 0; c < C; c++) {
            for (int t = 0; t < T; t++) {
                if (there_are_covariates && (coefficient_set_of_class_and_test[c][t] < 1
                                             || coefficient_set_of_class_and_test[c][t] > n_coefficient_sets)) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "a coefficient set is out of range");
                }
                if (test_is_binary[t] != 1 && (cutpoint_set_of_class_and_test[c][t] < 1
                                               || cutpoint_set_of_class_and_test[c][t] > n_cutpoint_sets)) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "a cutpoint set is out of range");
                }
            }
        }
        std::vector<int> position_of_test_in_GHK_order(T, -1);
        for (int j = 0; j < T; j++) {
            const int t = test_at_GHK_position[j] - 1;
            if (t < 0 || t >= T || position_of_test_in_GHK_order[t] != -1) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "test_at_GHK_position must be a permutation of 1:T");
            }
            position_of_test_in_GHK_order[t] = j;
        }
        for (int t = 0; t < T; t++) {
            if (test_is_binary[t] == 1) continue;
            const int first = position_of_first_cutpoint_of_test[t] - 1;
            for (int s = 0; s < n_cutpoint_sets; s++) {
                if (first < 0 || first + n_categories_of_test[t] - 1 > cutpoints[s].size()) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "the cutpoints of an ordinal test are out of range");
                }
            }
        }

        const Eigen::Matrix<double, -1, -1> intercept_values = stan::math::value_of(intercept_ref);
        std::vector<Eigen::Matrix<double, -1, -1>> L_values(C);
        for (int c = 0; c < C; c++) L_values[c] = stan::math::value_of(L_Omega[c]);
        std::vector<Eigen::Matrix<double, -1, 1>> cutpoint_values(n_cutpoint_sets);
        for (int s = 0; s < n_cutpoint_sets; s++) cutpoint_values[s] = stan::math::value_of(cutpoints[s]);
        std::vector<Eigen::Matrix<double, -1, -1>> coefficient_values(there_are_covariates ? n_coefficient_sets : 0);
        for (int s = 0; s < static_cast<int>(coefficient_values.size()); s++) {
            coefficient_values[s] = stan::math::value_of(coefficients[s]);
        }

        //// ---- dynamic L2-cache-sized tile length in subjects (value-only touched working bytes per subject)
        const std::size_t cov_doubles = GHK_active_covariate_doubles_per_subject(there_are_covariates, n_covariates);
        const std::size_t doubles_per_subject =
              static_cast<std::size_t>(6 * T + C * T + 2 * C + 31)
              + (there_are_covariates ? static_cast<std::size_t>(n_coefficient_sets * T) : 0)
              + static_cast<std::size_t>(T + C + 1)
              + cov_doubles;
        const std::size_t ints_per_subject = static_cast<std::size_t>(2 * T + 4);
        const std::size_t bytes_per_subject = doubles_per_subject * sizeof(double) + ints_per_subject * sizeof(int);
        const int subjects_per_tile = std::max(1, nico_GHK_tile_size_from_L2_cache(M, bytes_per_subject));

        Eigen::Matrix<double, -1, 1> out(M);
        for (int first_column = 0; first_column < M; first_column += subjects_per_tile) {
            const int n = std::min(subjects_per_tile, M - first_column);
            GHK_mixture_log_likelihood_vec_of_one_tile_of_subjects(
                  n, first_column, first_data_row + first_column, u_raw_ref, nuisance_transformation,
                  intercept_values, coefficient_values, coefficient_set_of_class_and_test, covariates, n_covariates,
                  there_are_covariates, cutpoint_values, cutpoint_set_of_class_and_test,
                  position_of_first_cutpoint_of_test, L_values, log_class_probability_ref, category, upper_category,
                  test_is_binary, n_categories_of_test, test_at_GHK_position, Phi_type, overflow_threshold,
                  underflow_threshold, out.data() + first_column);
        }
        return out;
    }

}

//// ---- Overload 2 tile helper: observed-results-only (vector or T x M matrix u_raw), L_of_each_class_and_pattern
template <typename T_u_raw_ref, typename T_log_class_probability_ref>
inline void GHK_mixture_log_likelihood_vec_of_the_observed_results_of_one_tile_of_subjects(
        const int n,
        const int first_column,
        const int first_data_row,
        const int first_cell,
        const int n_cells,
        const bool u_raw_has_one_value_per_observed_result,
        const T_u_raw_ref& u_raw_ref,
        const int nuisance_transformation,
        const Eigen::Matrix<double, -1, -1>& intercept_values,
        const std::vector<Eigen::Matrix<double, -1, -1>>& coefficient_values,
        const std::vector<std::vector<int>>& coefficient_set_of_class_and_test,
        const std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>& covariates,
        const std::vector<std::vector<int>>& n_covariates,
        const bool there_are_covariates,
        const std::vector<Eigen::Matrix<double, -1, 1>>& cutpoint_values,
        const std::vector<std::vector<int>>& cutpoint_set_of_class_and_test,
        const std::vector<int>& position_of_first_cutpoint_of_test,
        const std::vector<Eigen::Matrix<double, -1, -1>>& L_values,
        const int n_patterns,
        const std::vector<int>& pattern_of_subject,
        const T_log_class_probability_ref& log_class_probability_ref,
        const std::vector<std::vector<int>>& category,
        const std::vector<std::vector<int>>& upper_category,
        const std::vector<int>& test_is_binary,
        const std::vector<int>& n_categories_of_test,
        const std::vector<int>& test_at_GHK_position,
        const int Phi_type,
        const double overflow_threshold,
        const double underflow_threshold,
        double* out_tile) {

    const double infinity = std::numeric_limits<double>::infinity();
    const int C = static_cast<int>(intercept_values.rows());
    const int T = static_cast<int>(intercept_values.cols());
    const int n_coefficient_sets = static_cast<int>(coefficient_values.size());
    const int n_covariate_sets = static_cast<int>(covariates.size());

    buffers_of_the_observed_results_of_mixture_of_multivariate_ordered_probit_GHK_in_tiles_t& buffers =
          buffers_of_the_observed_results_of_mixture_of_multivariate_ordered_probit_GHK_in_tiles();
    const std::size_t nT = static_cast<std::size_t>(n) * T;
    const std::size_t nC = static_cast<std::size_t>(n) * C;
    const std::size_t n_cells_of_tile = static_cast<std::size_t>(n_cells);
    double* u_values = buffer_of_at_least(buffers.values_of_each_cell, 7 * n_cells_of_tile + 1);
    double* one_minus_u_values = u_values + n_cells_of_tile;
    double* log_u_values = one_minus_u_values + n_cells_of_tile;
    double* log_1m_u_values = log_u_values + n_cells_of_tile;
    double* log_derivative_of_u = log_1m_u_values + n_cells_of_tile;
    double* values_of_each_class_subject_and_position = buffer_of_at_least(
          buffers.values_of_each_class_subject_and_position, 8 * C * nT);
    double* log_mass_sum_of_each_class = buffer_of_at_least(buffers.values_of_each_subject_and_class, 2 * nC);
    double* weight_of_each_class = log_mass_sum_of_each_class + nC;
    double* eta = buffer_of_at_least(buffers.values_of_each_subject,
                                     static_cast<std::size_t>(42 + T) * static_cast<std::size_t>(n));
    double* a = eta + n;
    double* b = a + n;
    double* log_mass = b + n;
    double* gathered = log_mass + n;
    double* work = gathered + 8 * n;
    double* exponent = work + 12 * n;
    double* log_density = exponent + 5 * n;
    double* derivative_wrt_a = log_density + 3 * n;
    double* derivative_wrt_b = derivative_wrt_a + n;
    double* derivative_wrt_eta = derivative_wrt_b + n;
    double* increment = derivative_wrt_eta + n;
    double* s_of_subject = increment + n;
    double* u_of_position = s_of_subject + n;
    double* one_minus_u_of_position = u_of_position + n;
    double* log_u_of_position = one_minus_u_of_position + n;
    double* log_1m_u_of_position = log_u_of_position + n;
    const std::size_t n_linear_predictors = there_are_covariates
                                             ? static_cast<std::size_t>(n_coefficient_sets) * T * n : 0;
    double* linear_predictor_of_each_set = buffer_of_at_least(buffers.values_of_each_set_test_and_subject,
                                                              2 * n_linear_predictors + 1);
    int* code_of_lower_bound = buffer_of_at_least(buffers.codes_of_each_subject_and_test, 4 * nT);
    int* code_of_upper_bound = code_of_lower_bound + nT;
    int* cell_of_position = code_of_upper_bound + nT;
    int* value_of_cell = cell_of_position + nT;
    int* rows_of_each_branch = buffer_of_at_least(buffers.rows_of_each_branch, 4 * static_cast<std::size_t>(n));
    if (buffers.L_of_each_subject.size() < static_cast<std::size_t>(n)) {
        buffers.L_of_each_subject.resize(n);
    }
    const double** L_of_subject = buffers.L_of_each_subject.data();

    for (int i = 0; i < n; i++) {
        const int p = pattern_of_subject[first_data_row + i] - 1;
        if (p < 0 || p >= n_patterns) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "a pattern of a subject is out of range");
        }
    }
    {
        int k = 0;
        for (int i = 0; i < n; i++) {
            const std::vector<int>& category_of_row = category[first_data_row + i];
            for (int j = 0; j < T; j++) {
                const int t = test_at_GHK_position[j] - 1;
                if (category_of_row[t] >= 0) {
                    value_of_cell[k] = u_raw_has_one_value_per_observed_result ? first_cell + k
                                                                               : (first_column + i) * T + j;
                    cell_of_position[static_cast<std::size_t>(j) * n + i] = k++;
                } else {
                    cell_of_position[static_cast<std::size_t>(j) * n + i] = -1;
                }
            }
        }
        if (k != n_cells) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "the observed results of a tile do not match its cells");
        }
    }

    if (nuisance_transformation == 1) {
        for (std::size_t k = 0; k < n_cells_of_tile; k++) {
            const int c = value_of_cell[k];
            const double u_raw = u_raw_has_one_value_per_observed_result
                                       ? stan::math::value_of(u_raw_ref.coeff(c, 0))
                                       : stan::math::value_of(u_raw_ref.coeff(c % T, c / T));
            u_values[k] = u_raw;
            one_minus_u_values[k] = -u_raw;
            log_u_values[k] = u_raw;
            log_1m_u_values[k] = -u_raw;
            log_derivative_of_u[k] = -0.5 * u_raw * u_raw + NEG_HALF_LOG_2PI;
        }
        nico_inplace_Phi(u_values, n_cells);
        nico_inplace_Phi(one_minus_u_values, n_cells);
        nico_inplace_log_Phi_in_double_precision(log_u_values, n_cells);
        nico_inplace_log_Phi_in_double_precision(log_1m_u_values, n_cells);
    } else {
        for (std::size_t k = 0; k < n_cells_of_tile; k++) {
            const int c = value_of_cell[k];
            const double u_raw = u_raw_has_one_value_per_observed_result
                                       ? stan::math::value_of(u_raw_ref.coeff(c, 0))
                                       : stan::math::value_of(u_raw_ref.coeff(c % T, c / T));
            u_values[k] = 2.0 * u_raw;
            one_minus_u_values[k] = -2.0 * u_raw;
            log_u_values[k] = 2.0 * u_raw;
            log_1m_u_values[k] = -2.0 * u_raw;
        }
        nico_inplace_inv_logit(u_values, n_cells);
        nico_inplace_inv_logit(one_minus_u_values, n_cells);
        nico_inplace_log_inv_logit_in_double_precision(log_u_values, n_cells);
        nico_inplace_log_inv_logit_in_double_precision(log_1m_u_values, n_cells);
        for (std::size_t k = 0; k < n_cells_of_tile; k++) {
            log_derivative_of_u[k] = LN2 + log_u_values[k] + log_1m_u_values[k];
        }
    }

    for (int i = 0; i < n; i++) {
        const int row = first_data_row + i;
        if (static_cast<int>(category[row].size()) != T || static_cast<int>(upper_category[row].size()) != T) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "every row of category and upper_category must have T values");
        }
    }
    for (int t = 0; t < T; t++) {
        const int K = n_categories_of_test[t];
        const int first = position_of_first_cutpoint_of_test[t] - 1;
        for (int i = 0; i < n; i++) {
            const int k = category[first_data_row + i][t];
            int lower_code = CODE_OF_AN_INFINITE_BOUND;
            int upper_code = CODE_OF_AN_INFINITE_BOUND;
            if (k >= 0) {
                if (test_is_binary[t] == 1) {
                    if (k > 1) {
                        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                              "a binary result must be 0 or 1");
                    }
                    lower_code = (k == 1) ? CODE_OF_THE_CUTPOINT_ZERO_OF_A_BINARY_TEST
                                          : CODE_OF_AN_INFINITE_BOUND;
                    upper_code = (k == 1) ? CODE_OF_AN_INFINITE_BOUND
                                          : CODE_OF_THE_CUTPOINT_ZERO_OF_A_BINARY_TEST;
                } else {
                    const int k_upper = upper_category[first_data_row + i][t];
                    if (k < 1 || k_upper < k || k_upper > K) {
                        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                              "an ordinal category is out of range");
                    }
                    lower_code = (k == 1) ? CODE_OF_AN_INFINITE_BOUND : first + k - 2;
                    upper_code = (k_upper == K) ? CODE_OF_AN_INFINITE_BOUND : first + k_upper - 1;
                }
            }
            code_of_lower_bound[static_cast<std::size_t>(t) * n + i] = lower_code;
            code_of_upper_bound[static_cast<std::size_t>(t) * n + i] = upper_code;
        }
    }

    if (there_are_covariates) {
        for (int s = 0; s < n_coefficient_sets; s++) {
            const int s_X = (n_covariate_sets == 1) ? 0 : s;
            for (int t = 0; t < T; t++) {
                Eigen::Map<Eigen::Matrix<double, -1, 1>> linear_predictor(linear_predictor_of_each_set
                                                             + (static_cast<std::size_t>(s) * T + t) * n, n);
                const int P = n_covariates[s_X][t];
                if (P > 0) {
                    linear_predictor.noalias() = covariates[s_X][t].block(first_data_row, 0, n, P)
                                                 * coefficient_values[s].col(t).head(P);
                } else {
                    linear_predictor.setZero();
                }
            }
        }
    }

    for (int c = 0; c < C; c++) {
        double* Z_of_class = values_of_each_class_subject_and_position + 8 * c * nT;
        double* log_mass_sum = log_mass_sum_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) {
            log_mass_sum[i] = stan::math::value_of(log_class_probability_ref.coeff(first_column + i, c));
            increment[i] = 0.0;
            L_of_subject[i] = L_values[static_cast<std::size_t>(c) * n_patterns
                                       + (pattern_of_subject[first_data_row + i] - 1)].data();
        }

        for (int j = 0; j < T; j++) {
            const int t = test_at_GHK_position[j] - 1;
            const std::size_t offset = static_cast<std::size_t>(j) * n;
            const int* cells = cell_of_position + offset;
            const double* cutpoints_of_test = (test_is_binary[t] == 1) ? nullptr
                                              : cutpoint_values[cutpoint_set_of_class_and_test[c][t] - 1].data();
            const double* linear_predictor = there_are_covariates
                  ? linear_predictor_of_each_set
                    + (static_cast<std::size_t>(coefficient_set_of_class_and_test[c][t] - 1) * T + t) * n
                  : nullptr;
            const int* lower_codes = code_of_lower_bound + static_cast<std::size_t>(t) * n;
            const int* upper_codes = code_of_upper_bound + static_cast<std::size_t>(t) * n;
            double* Z_of_position = Z_of_class + offset;

            for (int i = 0; i < n; i++) {
                const int k = cells[i];
                const bool observed = (k >= 0);
                u_of_position[i] = observed ? u_values[k] : 0.0;
                one_minus_u_of_position[i] = observed ? one_minus_u_values[k] : 0.0;
                log_u_of_position[i] = observed ? log_u_values[k] : 0.0;
                log_1m_u_of_position[i] = observed ? log_1m_u_values[k] : 0.0;
                s_of_subject[i] = observed ? 1.0 / L_of_subject[i][static_cast<std::size_t>(j) * T + j] : 0.0;
            }
            const double intercept_of_class_and_test = intercept_values(c, t);
            for (int i = 0; i < n; i++) {
                eta[i] = intercept_of_class_and_test + increment[i]
                         + (there_are_covariates ? linear_predictor[i] : 0.0);
            }
            for (int i = 0; i < n; i++) {
                const int lower_code = lower_codes[i];
                const int upper_code = upper_codes[i];
                const double lower_cutpoint = (lower_code >= 0) ? cutpoints_of_test[lower_code] : 0.0;
                const double upper_cutpoint = (upper_code >= 0) ? cutpoints_of_test[upper_code] : 0.0;
                a[i] = (lower_code == CODE_OF_AN_INFINITE_BOUND) ? -infinity
                                                                 : (lower_cutpoint - eta[i]) * s_of_subject[i];
                b[i] = (upper_code == CODE_OF_AN_INFINITE_BOUND) ? infinity
                                                                 : (upper_cutpoint - eta[i]) * s_of_subject[i];
            }

            int n_rows_of_branch[4] = { 0, 0, 0, 0 };
            int* rows_of_branch[4] = { rows_of_each_branch, rows_of_each_branch + n, rows_of_each_branch + 2 * n,
                                       rows_of_each_branch + 3 * n };
            for (int i = 0; i < n; i++) {
                if (cells[i] < 0) {
                    Z_of_position[i] = 0.0;
                    log_mass[i] = 0.0;
                    continue;
                }
                int branch = ROWS_DIRECTLY;
                const bool both_bounds_are_finite = (a[i] != -infinity) && (b[i] != infinity);
                if (both_bounds_are_finite && (b[i] - a[i]) * (1.0 + std::fabs(0.5 * (a[i] + b[i])))
                                              < LARGEST_WIDTH_OF_A_NARROW_INTERVAL) {
                    branch = ROWS_OF_A_NARROW_INTERVAL;
                } else if (b[i] < underflow_threshold) {
                    branch = ROWS_IN_THE_LOWER_TAIL;
                } else if (a[i] > overflow_threshold) {
                    branch = ROWS_IN_THE_UPPER_TAIL;
                }
                rows_of_branch[branch][n_rows_of_branch[branch]] = i;
                n_rows_of_branch[branch] += 1;
            }
            for (int branch = 0; branch < 4; branch++) {
                const int n_rows = n_rows_of_branch[branch];
                if (n_rows == 0) continue;
                const int* rows = rows_of_branch[branch];
                double* gathered_a = gathered;
                double* gathered_b = gathered + n_rows;
                double* gathered_u = gathered + 2 * n_rows;
                double* gathered_one_minus_u = gathered + 3 * n_rows;
                double* gathered_log_u = gathered + 4 * n_rows;
                double* gathered_log_1m_u = gathered + 5 * n_rows;
                double* gathered_Z = gathered + 6 * n_rows;
                double* gathered_log_mass = gathered + 7 * n_rows;
                for (int r = 0; r < n_rows; r++) {
                    const int i = rows[r];
                    gathered_a[r] = a[i];
                    gathered_b[r] = b[i];
                    gathered_u[r] = u_of_position[i];
                    gathered_one_minus_u[r] = one_minus_u_of_position[i];
                    gathered_log_u[r] = log_u_of_position[i];
                    gathered_log_1m_u[r] = log_1m_u_of_position[i];
                }
                if (branch == ROWS_DIRECTLY) {
                    if (Phi_type == 1) {
                        GHK_rows_directly_with_Phi(n_rows, gathered_a, gathered_b, gathered_u,
                                                   gathered_one_minus_u, gathered_Z, gathered_log_mass, work);
                    } else {
                        GHK_rows_directly_with_Phi_approx(n_rows, gathered_a, gathered_b, gathered_log_u,
                                                          gathered_log_1m_u, gathered_Z, gathered_log_mass, work);
                    }
                } else if (branch == ROWS_IN_THE_LOWER_TAIL) {
                    GHK_rows_in_the_lower_tail(n_rows, Phi_type, gathered_a, gathered_b, gathered_log_u,
                                               gathered_log_1m_u, gathered_Z, gathered_log_mass, work);
                } else if (branch == ROWS_IN_THE_UPPER_TAIL) {
                    GHK_rows_in_the_upper_tail(n_rows, Phi_type, gathered_a, gathered_b, gathered_log_u,
                                               gathered_log_1m_u, gathered_Z, gathered_log_mass, work);
                } else {
                    GHK_rows_of_a_narrow_interval(n_rows, Phi_type, gathered_a, gathered_b, gathered_u,
                                                  gathered_one_minus_u, gathered_Z, gathered_log_mass, work);
                }
                for (int r = 0; r < n_rows; r++) {
                    Z_of_position[rows[r]] = gathered_Z[r];
                    log_mass[rows[r]] = gathered_log_mass[r];
                }
            }
            for (int i = 0; i < n; i++) log_mass_sum[i] += log_mass[i];

            if (j + 1 < T) {
                for (int i = 0; i < n; i++) increment[i] = 0.0;
                for (int k = 0; k <= j; k++) {
                    const double* Z_of_k = Z_of_class + static_cast<std::size_t>(k) * n;
                    const std::size_t entry = static_cast<std::size_t>(k) * T + (j + 1);
                    for (int i = 0; i < n; i++) increment[i] += L_of_subject[i][entry] * Z_of_k[i];
                }
            }
        }
    }

    //// ---- per-subject mixture over the classes plus that subject's observed-results nuisance log-Jacobian
    double* largest_term = derivative_wrt_a;
    double* sum_of_exponentials = derivative_wrt_b;
    for (int i = 0; i < n; i++) largest_term[i] = log_mass_sum_of_each_class[i];
    for (int c = 1; c < C; c++) {
        const double* log_mass_sum = log_mass_sum_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) largest_term[i] = std::max(largest_term[i], log_mass_sum[i]);
    }
    for (int c = 0; c < C; c++) {
        const double* log_mass_sum = log_mass_sum_of_each_class + static_cast<std::size_t>(c) * n;
        double* weight = weight_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) weight[i] = log_mass_sum[i] - largest_term[i];
    }
    nico_inplace_exp(weight_of_each_class, static_cast<int>(nC));
    for (int i = 0; i < n; i++) sum_of_exponentials[i] = 0.0;
    for (int c = 0; c < C; c++) {
        const double* weight = weight_of_each_class + static_cast<std::size_t>(c) * n;
        for (int i = 0; i < n; i++) sum_of_exponentials[i] += weight[i];
    }
    nico_inplace_log(sum_of_exponentials, n);
    for (int i = 0; i < n; i++) {
        double log_Jacobian_of_subject = 0.0;
        for (int j = 0; j < T; j++) {
            const int k = cell_of_position[static_cast<std::size_t>(j) * n + i];
            if (k >= 0) log_Jacobian_of_subject += log_derivative_of_u[k];
        }
        out_tile[i] = largest_term[i] + sum_of_exponentials[i] + log_Jacobian_of_subject;
    }

}

template <typename T_u_raw, typename T_intercept, typename T_coefficients, typename T_cutpoints,
          typename T_L, typename T_log_class_probability>
inline Eigen::Matrix<stan::return_type_t<T_u_raw, T_intercept, T_coefficients, T_cutpoints, T_L,
                                         T_log_class_probability>, -1, 1>
nico_LC_MVP_MVOP_GHK_log_lik_vec_using_tiles(
        const T_u_raw& u_raw_of_each_observed_result,
        const int first_subject,
        const int nuisance_transformation,
        const T_intercept& intercept,
        const T_coefficients& coefficients,
        const std::vector<std::vector<int>>& coefficient_set_of_class_and_test,
        const std::vector<std::vector<Eigen::Matrix<double, -1, -1>>>& covariates,
        const std::vector<std::vector<int>>& n_covariates,
        const T_cutpoints& cutpoints,
        const std::vector<std::vector<int>>& cutpoint_set_of_class_and_test,
        const std::vector<int>& position_of_first_cutpoint_of_test,
        const T_L& L_of_each_class_and_pattern,
        const std::vector<int>& pattern_of_subject,
        const T_log_class_probability& log_class_probability,
        const std::vector<std::vector<int>>& category,
        const std::vector<std::vector<int>>& upper_category,
        const std::vector<int>& test_is_binary,
        const std::vector<int>& n_categories_of_test,
        const std::vector<int>& test_at_GHK_position,
        const int Phi_type,
        const double overflow_threshold,
        const double underflow_threshold,
        std::ostream* /*pstream__*/) {

    using ReturnScalar = stan::return_type_t<T_u_raw, T_intercept, T_coefficients, T_cutpoints, T_L,
                                             T_log_class_probability>;
    constexpr bool gradient_is_needed = !stan::is_constant_all<T_u_raw, T_intercept, T_coefficients, T_cutpoints,
                                                               T_L, T_log_class_probability>::value;
    if constexpr (gradient_is_needed) {
        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
              "value-only function (for double inputs such as param_constrain / save_log_lik = 1 / generated "
              "quantities); use nico_LC_MVP_MVOP_GHK_log_lik_using_tiles for gradients");
        return Eigen::Matrix<ReturnScalar, -1, 1>();
    } else {
        const auto& u_raw_ref = stan::math::to_ref(u_raw_of_each_observed_result);
        const auto& intercept_ref = stan::math::to_ref(intercept);
        const auto& log_class_probability_ref = stan::math::to_ref(log_class_probability);

        const int M = static_cast<int>(log_class_probability_ref.rows());
        const int C = static_cast<int>(intercept_ref.rows());
        const int T = static_cast<int>(intercept_ref.cols());
        const int first_data_row = first_subject - 1;
        const int n_coefficient_sets = static_cast<int>(coefficients.size());
        const int n_cutpoint_sets = static_cast<int>(cutpoints.size());
        const int n_covariate_sets = static_cast<int>(covariates.size());
        const int n_L = static_cast<int>(L_of_each_class_and_pattern.size());
        if (C < 1) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles("intercept must have one class");
        }
        if (n_L < C || n_L % C != 0) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "L_of_each_class_and_pattern must have C x n_patterns matrices");
        }
        const int n_patterns = n_L / C;
        if (Phi_type != 1 && Phi_type != 2) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles("Phi_type must be 1 or 2");
        }
        if (nuisance_transformation != 1 && nuisance_transformation != 2) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "nuisance_transformation must be 1 (Phi) or 2 (tanh)");
        }
        if (log_class_probability_ref.cols() != C) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "log_class_probability must be M x C");
        }
        if (first_subject < 1 || static_cast<int>(category.size()) < first_data_row + M
            || static_cast<int>(upper_category.size()) < first_data_row + M
            || static_cast<int>(pattern_of_subject.size()) < first_data_row + M) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "category, upper_category and pattern_of_subject must have the rows first_subject, ..., "
                  "first_subject + M - 1");
        }
        if (static_cast<int>(test_is_binary.size()) != T || static_cast<int>(n_categories_of_test.size()) != T
            || static_cast<int>(test_at_GHK_position.size()) != T
            || static_cast<int>(position_of_first_cutpoint_of_test.size()) != T) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "the arrays of the tests must have T elements");
        }
        if (static_cast<int>(coefficient_set_of_class_and_test.size()) != C
            || static_cast<int>(cutpoint_set_of_class_and_test.size()) != C) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "the sets of each class and test must be C x T");
        }
        for (int l = 0; l < n_L; l++) {
            if (L_of_each_class_and_pattern[l].rows() != T || L_of_each_class_and_pattern[l].cols() != T) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "every matrix of L_of_each_class_and_pattern must be T x T");
            }
        }
        for (int c = 0; c < C; c++) {
            if (static_cast<int>(coefficient_set_of_class_and_test[c].size()) != T
                || static_cast<int>(cutpoint_set_of_class_and_test[c].size()) != T) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "the sets of each class and test must be C x T");
            }
        }
        int largest_number_of_covariates = 0;
        if (n_covariate_sets > 0) {
            if (n_covariate_sets != 1 && n_covariate_sets != n_coefficient_sets) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "covariates must have 1 or S_B sets");
            }
            if (static_cast<int>(n_covariates.size()) != n_covariate_sets) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "n_covariates must have the sets of covariates");
            }
            for (int s = 0; s < n_covariate_sets; s++) {
                if (static_cast<int>(covariates[s].size()) != T || static_cast<int>(n_covariates[s].size()) != T) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "every set of covariates must have T matrices");
                }
                for (int t = 0; t < T; t++) {
                    const int P = n_covariates[s][t];
                    if (P < 0 || P > covariates[s][t].cols()
                        || (P > 0 && covariates[s][t].rows() < first_data_row + M)) {
                        stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                              "covariates must have the rows first_subject, ..., first_subject + M - 1 and at least "
                              "n_covariates columns");
                    }
                    largest_number_of_covariates = std::max(largest_number_of_covariates, P);
                }
            }
        }
        const bool there_are_covariates = (largest_number_of_covariates > 0);
        if (there_are_covariates) {
            for (int s = 0; s < n_coefficient_sets; s++) {
                if (coefficients[s].cols() != T || coefficients[s].rows() < largest_number_of_covariates) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "every coefficient set must be P_max x T");
                }
            }
        }
        for (int c = 0; c < C; c++) {
            for (int t = 0; t < T; t++) {
                if (there_are_covariates && (coefficient_set_of_class_and_test[c][t] < 1
                                             || coefficient_set_of_class_and_test[c][t] > n_coefficient_sets)) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "a coefficient set is out of range");
                }
                if (test_is_binary[t] != 1 && (cutpoint_set_of_class_and_test[c][t] < 1
                                               || cutpoint_set_of_class_and_test[c][t] > n_cutpoint_sets)) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "a cutpoint set is out of range");
                }
            }
        }
        std::vector<int> position_of_test_in_GHK_order(T, -1);
        for (int j = 0; j < T; j++) {
            const int t = test_at_GHK_position[j] - 1;
            if (t < 0 || t >= T || position_of_test_in_GHK_order[t] != -1) {
                stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                      "test_at_GHK_position must be a permutation of 1:T");
            }
            position_of_test_in_GHK_order[t] = j;
        }
        for (int t = 0; t < T; t++) {
            if (test_is_binary[t] == 1) continue;
            const int first = position_of_first_cutpoint_of_test[t] - 1;
            for (int s = 0; s < n_cutpoint_sets; s++) {
                if (first < 0 || first + n_categories_of_test[t] - 1 > cutpoints[s].size()) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "the cutpoints of an ordinal test are out of range");
                }
            }
        }
        //// ---- dynamic L2-cache-sized tile length in subjects (value-only touched working bytes per subject)
        const std::size_t cov_doubles = GHK_active_covariate_doubles_per_subject(there_are_covariates, n_covariates);
        const std::size_t doubles_per_subject =
              static_cast<std::size_t>(5 * T + C * T + 2 * C + 37)
              + (there_are_covariates ? static_cast<std::size_t>(n_coefficient_sets * T) : 0)
              + static_cast<std::size_t>(T + C + 1)
              + cov_doubles;
        const std::size_t ints_per_subject = static_cast<std::size_t>(4 * T + 4);
        const std::size_t bytes_per_subject = doubles_per_subject * sizeof(double)
                                              + ints_per_subject * sizeof(int)
                                              + sizeof(const double*);
        const int subjects_per_tile = std::max(1, nico_GHK_tile_size_from_L2_cache(M, bytes_per_subject));

        const int n_tiles = (M + subjects_per_tile - 1) / subjects_per_tile;
        std::vector<int> cells_of_tile(n_tiles, 0);
        int n_cells_of_slice = 0;
        for (int tile = 0; tile < n_tiles; tile++) {
            const int first_column = tile * subjects_per_tile;
            const int n = std::min(subjects_per_tile, M - first_column);
            int n_cells = 0;
            for (int i = 0; i < n; i++) {
                const std::vector<int>& category_of_row = category[first_data_row + first_column + i];
                if (static_cast<int>(category_of_row.size()) != T) {
                    stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                          "every row of category and upper_category must have T values");
                }
                for (int t = 0; t < T; t++) n_cells += (category_of_row[t] >= 0) ? 1 : 0;
            }
            cells_of_tile[tile] = n_cells;
            n_cells_of_slice += n_cells;
        }
        constexpr bool u_raw_has_one_value_per_observed_result = stan::is_col_vector<T_u_raw>::value;
        if (u_raw_has_one_value_per_observed_result && static_cast<int>(u_raw_ref.size()) != n_cells_of_slice) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "u_raw_of_each_observed_result must have one value per observed result of the slice");
        }
        if (!u_raw_has_one_value_per_observed_result
            && (static_cast<int>(u_raw_ref.rows()) != T || static_cast<int>(u_raw_ref.cols()) != M)) {
            stop_with_a_message_about_the_arguments_of_the_vec_function_in_tiles(
                  "u_raw_of_each_observed_result must be a vector of the observed results or a T x M matrix");
        }

        const Eigen::Matrix<double, -1, -1> intercept_values = stan::math::value_of(intercept_ref);
        std::vector<Eigen::Matrix<double, -1, -1>> L_values(n_L);
        for (int l = 0; l < n_L; l++) L_values[l] = stan::math::value_of(L_of_each_class_and_pattern[l]);
        std::vector<Eigen::Matrix<double, -1, 1>> cutpoint_values(n_cutpoint_sets);
        for (int s = 0; s < n_cutpoint_sets; s++) cutpoint_values[s] = stan::math::value_of(cutpoints[s]);
        std::vector<Eigen::Matrix<double, -1, -1>> coefficient_values(there_are_covariates ? n_coefficient_sets : 0);
        for (int s = 0; s < static_cast<int>(coefficient_values.size()); s++) {
            coefficient_values[s] = stan::math::value_of(coefficients[s]);
        }

        Eigen::Matrix<double, -1, 1> out(M);
        int first_cell = 0;
        for (int tile = 0; tile < n_tiles; tile++) {
            const int first_column = tile * subjects_per_tile;
            const int n = std::min(subjects_per_tile, M - first_column);
            GHK_mixture_log_likelihood_vec_of_the_observed_results_of_one_tile_of_subjects(
                  n, first_column, first_data_row + first_column, first_cell, cells_of_tile[tile],
                  u_raw_has_one_value_per_observed_result, u_raw_ref, nuisance_transformation, intercept_values,
                  coefficient_values, coefficient_set_of_class_and_test, covariates, n_covariates,
                  there_are_covariates, cutpoint_values, cutpoint_set_of_class_and_test,
                  position_of_first_cutpoint_of_test, L_values, n_patterns, pattern_of_subject,
                  log_class_probability_ref, category, upper_category, test_is_binary, n_categories_of_test,
                  test_at_GHK_position, Phi_type, overflow_threshold, underflow_threshold,
                  out.data() + first_column);
            first_cell += cells_of_tile[tile];
        }
        return out;
    }

}

}  // namespace nico::math

using nico::math::nico_LC_MVP_MVOP_GHK_log_lik_vec_using_tiles;
