// Check of the fused nuisance step of
// leapfrog_integrator_dense_M_diffusion_HMC_dual_Id_M_us_zero_theta_us_InPlace (EHMC_dual_sampler_fns.hpp):
// L steps of the separate Eigen passes it replaced (copied verbatim) against L steps of the one-pass loop, on
// the same start and the same gradient, compared element by element. The gradient stands in for the model's:
// g(theta) = -theta + 0.3 sin(theta) (any smooth function of theta; the step only reads it).
#define NICOSTAN_WITH_BUILTINS 1
#include <NicoStan/runtime/native_api.cpp.in>
#include <cmath>
#include <cstdio>
#include <random>

static void gradient(const Eigen::Matrix<double, -1, 1>& theta, Eigen::Matrix<double, -1, 1>& g) {
    g = -theta + 0.3 * theta.array().sin().matrix();
}

int main() {
    for (int n : {1, 3, 4, 7, 8, 9, 31, 257, 5000, 25000}) {
        for (int L : {1, 2, 10}) {
            std::mt19937 generator(123 + n + L);
            std::normal_distribution<double> normal(0.0, 1.0);
            Eigen::Matrix<double, -1, 1> theta_start(n), velocity_start(n);
            for (int i = 0; i < n; ++i) {
                theta_start[i] = normal(generator);
                velocity_start[i] = normal(generator);
            }
            const double eps = 0.37;
            const double cos_eps = std::cos(eps), sin_eps = std::sin(eps), half_eps = 0.5 * eps;
            //// ---- the separate passes (as in the source before the fusion)
            Eigen::Matrix<double, -1, 1> theta_a = theta_start, velocity_a = velocity_start, g_a(n);
            Eigen::Matrix<double, -1, 1> seg_theta(n), seg_velocity(n);
            gradient(theta_a, g_a);
            for (int l = 0; l < L; ++l) {
                velocity_a.array() += 0.5 * eps * (g_a.array() + theta_a.array());
                seg_theta = theta_a;
                seg_velocity = velocity_a;
                theta_a.array() = cos_eps * seg_theta.array() + sin_eps * seg_velocity.array();
                velocity_a.array() = cos_eps * seg_velocity.array() - sin_eps * seg_theta.array();
                gradient(theta_a, g_a);
                velocity_a.array() += 0.5 * eps * (g_a.array() + theta_a.array());
            }
            //// ---- the one-pass loop (as in the source after the fusion)
            Eigen::Matrix<double, -1, 1> theta_b = theta_start, velocity_b = velocity_start, g_b(n);
            gradient(theta_b, g_b);
            double* __restrict v = velocity_b.data();
            double* __restrict t = theta_b.data();
            const double* __restrict g = g_b.data();
            for (int l = 0; l < L; ++l) {
                if (l == 0) {
                    for (int i = 0; i < n; ++i) {
                        const double kick = half_eps * (g[i] + t[i]);
                        const double velocity = v[i] + kick;
                        const double th = t[i];
                        t[i] = cos_eps * th + sin_eps * velocity;
                        v[i] = cos_eps * velocity - sin_eps * th;
                    }
                } else {
                    for (int i = 0; i < n; ++i) {
                        const double kick = half_eps * (g[i] + t[i]);
                        const double velocity = (v[i] + kick) + kick;
                        const double th = t[i];
                        t[i] = cos_eps * th + sin_eps * velocity;
                        v[i] = cos_eps * velocity - sin_eps * th;
                    }
                }
                gradient(theta_b, g_b);
            }
            for (int i = 0; i < n; ++i) v[i] += half_eps * (g[i] + t[i]);
            const double largest_difference = std::max((theta_a - theta_b).cwiseAbs().maxCoeff(),
                                                       (velocity_a - velocity_b).cwiseAbs().maxCoeff());
            std::printf("n = %6d, L = %2d: largest difference %.3e%s\n", n, L, largest_difference,
                        largest_difference == 0.0 ? " (identical)" : "");
            if (largest_difference > 1e-12) return 1;
            //// Compare the production general-metric step with independent Gaussian rotation and residual kicks.
            {
            std::mt19937 generator(321 + n + L);
            std::normal_distribution<double> normal(0.0, 1.0);
            Eigen::Matrix<double, -1, 1> theta_start(n), velocity_start(n), M(n), theta_hat(n);
            for (int i = 0; i < n; ++i) {
                theta_start[i] = normal(generator);
                velocity_start[i] = normal(generator);
                M[i] = std::exp(0.5 * normal(generator));
                theta_hat[i] = 0.3 * normal(generator);
            }
            // The pre-closing kinetic energy crosses the divergence threshold in this tilted case;
            // the fully closed step does not.
            if (n == 25000 && L == 1) {
                M.setOnes();
                theta_hat.setZero();
                theta_start.setZero();
                velocity_start.setConstant(-1.0);
            }
            const Eigen::Matrix<double, -1, 1> M_inv = M.cwiseInverse();
            Model_fn_args_struct args(0, n, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0);
            Stan_model_struct model{};
            HMCResult state(0, n, 0);
            marginal_log_lik_workspace_of_one_thread fixture(0, 0, 0, 0, 0, 0, 0, 0, 0);
            auto &lp_grad = state.lp_and_grad_outs();
            auto &q_scratch = state.us_theta_vec_current_segment();
            auto &v_scratch = state.us_velocity_vec_current_segment();
            auto &main_q = state.main_theta_vec();
            auto &main_v = state.main_velocity_vec();
            const auto &main_inv = state.main_velocity_0_vec();
            const auto &data = args.Model_args_mats_int.front();
            for (const double tilt : {0.0, 0.3}) {
                const auto evaluate = [&](auto out, const auto&, bool, bool, bool, const auto&, const auto& q,
                                          const auto&, const auto&, const auto&, const auto&, auto&, const auto&) {
                    const auto d = q.array() - theta_hat.array();
                    out(0) = (-0.5 * M.array() * d.square() + tilt * d).sum();
                    out.tail(n).array() = -M.array() * d + tilt;
                };
                auto &q = state.us_theta_vec();
                auto &v = state.us_velocity_vec();
                auto &d_ref = state.us_theta_vec_0();
                auto &v_ref = state.us_velocity_0_vec();
                q = theta_start;
                v = velocity_start;
                d_ref = q - theta_hat;
                v_ref = v;
                for (int step = 0; step < L; ++step) {
                    v_ref.array() += half_eps * tilt * M_inv.array();
                    q_scratch = d_ref;
                    d_ref = cos_eps * q_scratch + sin_eps * v_ref;
                    v_ref = cos_eps * v_ref - sin_eps * q_scratch;
                    v_ref.array() += half_eps * tilt * M_inv.array();
                }
                lp_grad(0) = (-0.5 * M.array() * (q - theta_hat).array().square()
                              + tilt * (q - theta_hat).array()).sum();
                lp_grad.tail(n).array() = -M.array() * (q - theta_hat).array() + tilt;
                leapfrog_integrator_diag_M_diffusion_HMC_dual_InPlace(
                    main_v, v, main_q, q, lp_grad, q_scratch, v_scratch, main_q, theta_start,
                    main_inv, M_inv, M, theta_hat, data, L, eps, "Gaussian", false, false, false, "all",
                    args, model, fixture.LC_MVP_ws_structs, 1, evaluate);
                const double error = std::max((q - theta_hat - d_ref).cwiseAbs().maxCoeff(),
                                              (v - v_ref).cwiseAbs().maxCoeff());
                std::printf("production general metric: n=%d L=%d tilt=%g error=%.3e\n", n, L, tilt, error);
                if (!q.allFinite() || !v.allFinite() || !std::isfinite(lp_grad(0)) || !(error <= 1e-12)) return 1;
                q = theta_start;
                v = velocity_start;
                evaluate(lp_grad.segment(0, n + 1), "Gaussian", false, false, false, main_q, q,
                         data, "us_only", args, model, fixture.LC_MVP_ws_structs, 1);
                leapfrog_integrator_diag_M_diffusion_HMC_nuisance_InPlace(
                    v, q, lp_grad, q_scratch, v_scratch, main_q, M_inv, theta_hat, data, L, eps,
                    "Gaussian", false, false, false, "us_only", args, model, fixture.LC_MVP_ws_structs, 1, evaluate);
                const double nuisance_error = std::max((q - theta_hat - d_ref).cwiseAbs().maxCoeff(),
                                                       (v - v_ref).cwiseAbs().maxCoeff());
                std::printf("partitioned general metric: n=%d L=%d tilt=%g error=%.3e\n", n, L, tilt, nuisance_error);
                if (!q.allFinite() || !v.allFinite() || !std::isfinite(lp_grad(0)) || !(nuisance_error <= 1e-12))
                    return 1;
            }
            }
        }
    }
    std::printf("fused diffusion step check passed\n");
    return 0;
}
