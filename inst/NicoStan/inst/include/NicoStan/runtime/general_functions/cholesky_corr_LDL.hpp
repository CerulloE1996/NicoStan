#pragma once

//// ---- nico_cholesky_corr_LDL(): Sean Pinkney's LDL construction of the Cholesky factor of a correlation matrix
////      (Pinkney, 2024, arXiv:2405.07286) with bounds on each correlation and known (fixed) correlations, and
////      its log-Jacobian: the C++ of BayesMVP's Pinkney_LDL_bounds_opt() / Pinkney_LDL_bounds_opt_dbl()
////      (BayesMVP src/general_functions/var_fns.hpp), in NicoStan itself, so that no BayesMVP is needed.
////
////      One template for double and stan::math::var: the reverse mode is Stan's own autodiff through it
////      (BayesMVP's var version is autodiff too). The raw values are a vector of K (K - 1) / 2: the correlations
////      below the diagonal, row by row ((2, 1), (3, 1), (3, 2), ...). As in BayesMVP:
////        - a free correlation (i, j): its share x of the correlation in (low, up), the intersection of its
////          bounds lb_corr - b1, ub_corr - b1 with the positive-definiteness bound sqrt(remainder * D(j)), is
////          low + (up - low) (1 + tanh(raw)) / 2, with the log-Jacobian of that map and -log(D(j)) / 2;
////        - a known correlation: set to its value; its raw value is not read by the construction and gets a
////          standard normal density (the joint factorises, so no quantity of the model changes).
////      The log-Jacobian of the tanh map is written as
////            log(up - low) - log(2) + 2 (log(2) - raw - log1p_exp(-2 raw)),
////      the form of the Paper 3 Stan files (and the one left in a comment in BayesMVP): log1m(square(tanh(raw)))
////      of BayesMVP loses its digits for |raw| over about 10 and is -inf from about 19.
////
////      Returns a (K + 1) x K matrix, as BayesMVP's functions do: element (1, 1) the log-Jacobian (row 1
////      otherwise zero), rows 2 to K + 1 the Cholesky factor L.

#include <stan/math/rev.hpp>

#include <ostream>
#include <type_traits>

namespace nico::math {

template <typename T_raw, typename T_lb, typename T_ub, typename T_known_indicator, typename T_known_values,
          stan::require_eigen_col_vector_t<T_raw>* = nullptr,
          stan::require_all_eigen_t<T_lb, T_ub, T_known_indicator, T_known_values>* = nullptr,
          stan::require_all_arithmetic_t<stan::value_type_t<T_lb>, stan::value_type_t<T_ub>,
                                         stan::value_type_t<T_known_indicator>,
                                         stan::value_type_t<T_known_values>>* = nullptr>
inline Eigen::Matrix<stan::value_type_t<T_raw>, -1, -1>
nico_cholesky_corr_LDL(const T_raw& L_raw,
                       const T_lb& lb_corr,
                       const T_ub& ub_corr,
                       const T_known_indicator& known_values_indicator,
                       const T_known_values& known_values,
                       std::ostream* pstream__) {

    using T = stan::value_type_t<T_raw>;
    static constexpr const char* function = "nico_cholesky_corr_LDL";
    const auto& raw = stan::math::to_ref(L_raw);
    const auto& lb = stan::math::to_ref(lb_corr);
    const auto& ub = stan::math::to_ref(ub_corr);
    const auto& indicator = stan::math::to_ref(known_values_indicator);
    const auto& known = stan::math::to_ref(known_values);
    const int K = lb.rows();
    stan::math::check_square(function, "lb_corr", lb);
    stan::math::check_matching_dims(function, "lb_corr", lb, "ub_corr", ub);
    stan::math::check_matching_dims(function, "lb_corr", lb, "known_values_indicator", indicator);
    stan::math::check_matching_dims(function, "lb_corr", lb, "known_values", known);
    stan::math::check_size_match(function, "length of the raw values", raw.size(), "K (K - 1) / 2",
                                 K * (K - 1) / 2);

    const double log_two = stan::math::LOG_TWO;
    T log_jacobian = 0.0;
    //// L with a unit diagonal and D, the LDL pivots: the Cholesky factor is L diag(sqrt(D))
    Eigen::Matrix<T, -1, -1> L = Eigen::Matrix<T, -1, -1>::Identity(K, K);
    Eigen::Matrix<T, -1, 1> D(K);
    if (K > 0) D(0) = 1.0;
    int counter = 0;
    for (int i = 1; i < K; i++) {

        //// the running Schur complement of row i (the first column is j = 0, where b1 = 0 and D(0) = 1, so its
        //// bound is 1: BayesMVP's first-column step)
        T remainder = 1.0;
        for (int j = 0; j < i; j++) {

            T b1 = 0.0;
            for (int k = 0; k < j; k++) b1 += L(j, k) * (D(k) * L(i, k));
            //// x = R(i, j) - b1 = L(i, j) D(j); |x| < sqrt(remainder D(j)) keeps the remainder positive
            const T bound = stan::math::sqrt(remainder * D(j));
            T x;
            if (indicator(i, j) == 1) {
                x = known(i, j) - b1;
                log_jacobian += stan::math::std_normal_lpdf(raw(counter));
            } else {
                const T low = stan::math::fmax(-bound, lb(i, j) - b1);
                const T up = stan::math::fmin(bound, ub(i, j) - b1);
                stan::math::check_greater(function, "upper bound of the correlation", up, low);
                const T& y = raw(counter);
                const T width = up - low;
                x = low + width * 0.5 * (1.0 + stan::math::tanh(y));
                log_jacobian += stan::math::log(width) - log_two
                                + 2.0 * (log_two - y - stan::math::log1p_exp(-2.0 * y));
                //// raw -> x -> Cholesky entry x / sqrt(D(j))
                log_jacobian += -0.5 * stan::math::log(D(j));
            }
            counter += 1;
            L(i, j) = x / D(j);
            //// (D(j) L(i, j)^2 = x^2 / D(j), BayesMVP's l_ij_old step, written as in the Stan files)
            remainder -= stan::math::square(x) / D(j);
            stan::math::check_positive(function, "LDL remainder", remainder);
            stan::math::check_finite(function, "LDL remainder", remainder);

        }
        D(i) = remainder;

    }

    Eigen::Matrix<T, -1, -1> out = Eigen::Matrix<T, -1, -1>::Zero(K + 1, K);
    if (K > 0) out(0, 0) = log_jacobian;
    for (int j = 0; j < K; j++) {
        const T sqrt_D_j = stan::math::sqrt(D(j));
        out(1 + j, j) = sqrt_D_j;
        for (int i = j + 1; i < K; i++) out(1 + i, j) = L(i, j) * sqrt_D_j;
    }
    return out;

}

}  // namespace nico::math

using nico::math::nico_cholesky_corr_LDL;






















