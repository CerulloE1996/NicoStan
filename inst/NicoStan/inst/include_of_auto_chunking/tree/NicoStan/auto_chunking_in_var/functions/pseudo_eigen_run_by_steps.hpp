#pragma once
//// pseudo_eigenvalues and pseudo_eigenvectors of a K x K matrix of vars run by steps (W-EIG for Autochunking #2, 26 Nov),
//// the pattern of the qr routes of one node (functions/householder_qr_in_the_store.hpp 437-450, agent 092, design
//// approved by #2 25 Nov 22:2x), on his BayesMVP pattern (MVOP_lp_grad_MD_AD_fns.hpp 527-562: one workspace taken once,
//// every piece of work in it).
////
//// Stan's own body (stan/math/prim/fun/pseudo_eigenvalues.hpp, pseudo_eigenvectors.hpp) is
//// `Eigen::EigenSolver<Eigen::Matrix<T, -1, -1>> solver(m);` then pseudoEigenvalueMatrix() or pseudoEigenvectors(). Stan
//// has no reverse of its own for them (no stan/math/rev/fun/pseudo_eigen*.hpp): stock's gradient is Stan's autodiff of
//// Eigen's own steps on vars (EigenSolver.h 381-617, RealSchur.h 250-555, HessenbergDecomposition.h 294-325).
////
//// The forward is those same Eigen steps on numbers, over views (Eigen::Map) of the store of the evaluation
//// (numbers_of_the_evaluation, taken once for the call): scale, Hessenberg reduction (each column's input kept),
//// U = its Q (HouseholderSequence::evalTo, functions/householder_qr_in_the_store.hpp householder_sequence_into),
//// the real Schur loop (deflation, splitOffTwoRows, computeShift, initFrancisQRStep, performFrancisQRStep), T *= scale,
//// the eigenvalues, and for the vectors the back substitution and the back transformation. No var is made for any
//// element on the main tape: one node.
////
//// Its reverse is Stan's own autodiff of those same Eigen steps, from the last step to the first, each step a few
//// nested_rev_autodiff passes under inside_the_engine (as the qr node, householder_qr_in_the_store.hpp 656-690): the
//// step's inputs made vars in the store, Eigen's own code of the step run on them through stans_own_body, the outputs'
//// adjoints seeded, grad(), the inputs' adjoints taken into the store, the nested tape freed before the next pass.
//// Each Householder or Givens step is cut into passes of the calculator's chunk of rows or columns
//// (rows_of_a_chunk_by_the_calculator), each pass making the step's reflector again from its few input vars (as the qr
//// node remakes its block's reflectors in every pass). The input of each Francis step and splitOffTwoRows is a copy of
//// T kept in the store when the step ran (a Francis step is not invertible from its output); inside a step, each
//// reflector's input rows and columns are kept as the step is run again on numbers in the reverse. U and the
//// Hessenberg matrix are rebuilt backwards from their outputs (every reflector and rotation its own inverse, as the qr
//// node rebuilds A and Q). Where a step is a dot product or a division of a whole column, its reverse is Stan's own
//// reverse of that operation (rev/fun/dot_product.hpp, rev/core/operator_division.hpp, rev/fun/abs.hpp) on numbers.
////
//// Every matrix of K x K numbers or vars sits in the store of the evaluation; Eigen's 2- and 3-element vectors of the
//// Francis and Householder steps are views of a 16-number and a 16-var piece of the store, taken once.
#include <NicoStan/auto_chunking_in_var/functions/square_matrix_of_vars_run_by_columns.hpp>
#include <NicoStan/auto_chunking_in_var/functions/householder_qr_in_the_store.hpp>
#include <stan/math/rev/core/nested_rev_autodiff.hpp>
#include <stan/math/rev/core/grad.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <new>
#include <stdexcept>
#include <type_traits>

namespace nico {
namespace chunked_functions {
namespace pseudo_eigen_steps {

using var = stan::math::var;
using map_n = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
using map_cn = Eigen::Map<Eigen::Matrix<double, -1, 1>>;
using map_v = Eigen::Map<Eigen::Matrix<var, -1, -1>>;
using map_cv = Eigen::Map<Eigen::Matrix<var, -1, 1>>;
using map_3n = Eigen::Map<Eigen::Matrix<double, 3, 1>>;
using map_2n = Eigen::Map<Eigen::Matrix<double, 2, 1>>;
using map_1n = Eigen::Map<Eigen::Matrix<double, 1, 1>>;
using map_22n = Eigen::Map<Eigen::Matrix<double, 2, 2>>;
template <int N>
using map_of_N_vars = Eigen::Map<Eigen::Matrix<var, N, 1>>;

//// (RealSchur.h:236, m_maxIterationsPerRow)
constexpr long iterations_per_row = 40;

//// (Eigen's numext::maxi of a scalar without a SIMD form: std::max, (x < y) ? y : x)
template <typename S>
inline S maxi(const S& x,
              const S& y) {

      return (x < y) ? y : x;

}

//// (Stan's own complex division, prim/core/complex_base.hpp 205-213, the one stock's std::complex<var> runs, on numbers)
inline void complex_divide_as_stan(const double ar,
                                   const double ai,
                                   const double br,
                                   const double bi,
                                   double& cr,
                                   double& ci) {

      const double sum_sq_im = (br * br) + (bi * bi);
      const double re_temp = (ar * br + ai * bi) / sum_sq_im;
      const double im_temp = (ai * br - ar * bi) / sum_sq_im;
      cr = re_temp;
      ci = im_temp;

}

//// (one reflector of a Francis step as it ran: its input vector, Eigen's essential part, tau and beta, and its input rows
////  N x (K - k) before the left application and its input columns (rlast + 1) x N before the right application, rows k
////  to k + N - 1 of these being the left application's output; laid in the step's scratch of the store)
struct record_of_a_reflector {

      long N = 0;
      long k = 0;
      long rlast = 0;
      long first = 0;
      long applied = 0;
      double v[3] = {0.0, 0.0, 0.0};
      double ess[2] = {0.0, 0.0};
      double tau = 0.0;
      double beta = 0.0;
      double* R_before = nullptr;
      double* C_before = nullptr;

};
static_assert(std::is_trivially_copyable<record_of_a_reflector>::value, "a record is numbers only");

//// (everything of one call, in the store of the evaluation; held by value in the one node)
struct pseudo_eigen_run_by_steps {

      long K = 0;
      long chunk = 1;
      bool with_vectors = false;
      bool trivial = false;
      bool no_back_substitution = false;
      square_matrix_operand m;
      //// (forward: m's values, the scale and where it was read, the Hessenberg factor (packed) and its columns' inputs,
      ////  h, T unscaled and scaled, U, the steps of the Schur loop and their kept inputs, the eigenvalues, Y, the result)
      double* A = nullptr;
      double scale = 0.0;
      long argmax = 0;
      double* P = nullptr;
      double* X = nullptr;
      double* h = nullptr;
      double* T_un = nullptr;
      double* Ts = nullptr;
      double* U = nullptr;
      long n_events = 0;
      long max_events = 0;
      double* ev = nullptr;
      double** cp = nullptr;
      double* er = nullptr;
      double* ei = nullptr;
      double norm = 0.0;
      double norm_adj_ = 0.0;
      double* Y = nullptr;
      double* result = nullptr;
      double* result_adj = nullptr;
      //// (reverse: numbers)
      double* Tadj = nullptr;
      double* Uadj = nullptr;
      double* Uw = nullptr;
      double* Tw = nullptr;
      double* Tsadj = nullptr;
      double* Yadj = nullptr;
      double* Pw = nullptr;
      double* Padj = nullptr;
      double* h_adj = nullptr;
      double* er_adj = nullptr;
      double* ei_adj = nullptr;
      double* Qn = nullptr;
      double* Qa = nullptr;
      double* y1 = nullptr;
      double* y2 = nullptr;
      double* ya1 = nullptr;
      double* ya2 = nullptr;
      double* scaled = nullptr;
      double* xb = nullptr;
      double* xadj = nullptr;
      double* wsn = nullptr;
      double* small = nullptr;
      long* l_before = nullptr;
      record_of_a_reflector* records = nullptr;
      double* step_scratch = nullptr;
      //// (reverse: the vars of one nested pass, in the store, made again at every pass)
      var* blk_in = nullptr;
      var* blk_w = nullptr;
      var* xin = nullptr;
      var* xw = nullptr;
      var* wsv = nullptr;
      var* vsmall = nullptr;

};

//// ---- Eigen's own steps on numbers (the forward, and the reverse's runs of one step again) ----------------------------

//// (RealSchur::findSmallSubdiagEntry, RealSchur.h 343-358)
inline long find_small_subdiag(const map_n& T,
                               const long iu,
                               const double considerAsZero) {

      const double eps = std::numeric_limits<double>::epsilon();
      long res = iu;
      while (res > 0) {
            double s = std::abs(T.coeff(res - 1, res - 1)) + std::abs(T.coeff(res, res));
            s = maxi<double>(s * eps, considerAsZero);
            if (std::abs(T.coeff(res, res - 1)) <= s) break;
            res--;
      }
      return res;

}
//// (RealSchur::splitOffTwoRows, RealSchur.h 361-394)
inline void split_off_two_rows(map_n& T,
                               map_n* U,
                               const long iu,
                               const double exshift) {

      const long size = T.cols();
      const double p = 0.5 * (T.coeff(iu - 1, iu - 1) - T.coeff(iu, iu));
      const double q = p * p + T.coeff(iu, iu - 1) * T.coeff(iu - 1, iu);
      T.coeffRef(iu, iu) += exshift;
      T.coeffRef(iu - 1, iu - 1) += exshift;
      if (q >= 0.0) {
            const double z = std::sqrt(std::abs(q));
            Eigen::JacobiRotation<double> rot;
            if (p >= 0.0) {
                  rot.makeGivens(p + z, T.coeff(iu, iu - 1));
            } else {
                  rot.makeGivens(p - z, T.coeff(iu, iu - 1));
            }
            T.rightCols(size - iu + 1).applyOnTheLeft(iu - 1, iu, rot.adjoint());
            T.topRows(iu + 1).applyOnTheRight(iu - 1, iu, rot);
            T.coeffRef(iu, iu - 1) = 0.0;
            if (U != nullptr) U->applyOnTheRight(iu - 1, iu, rot);
      }
      if (iu > 1) T.coeffRef(iu - 1, iu - 2) = 0.0;

}
//// (RealSchur::computeShift, RealSchur.h 397-437; returns 10 or 30 when an exceptional shift was made, else 0)
inline int compute_shift(map_n& T,
                         const long iu,
                         const long iter,
                         double& exshift,
                         double* shiftInfo) {

      int code = 0;
      shiftInfo[0] = T.coeff(iu, iu);
      shiftInfo[1] = T.coeff(iu - 1, iu - 1);
      shiftInfo[2] = T.coeff(iu, iu - 1) * T.coeff(iu - 1, iu);
      if (iter == 10) {
            exshift += shiftInfo[0];
            for (long i = 0; i <= iu; ++i) T.coeffRef(i, i) -= shiftInfo[0];
            const double s = std::abs(T.coeff(iu, iu - 1)) + std::abs(T.coeff(iu - 1, iu - 2));
            shiftInfo[0] = 0.75 * s;
            shiftInfo[1] = 0.75 * s;
            shiftInfo[2] = -0.4375 * s * s;
            code = 10;
      }
      if (iter == 30) {
            double s = (shiftInfo[1] - shiftInfo[0]) / 2.0;
            s = s * s + shiftInfo[2];
            if (s > 0.0) {
                  s = std::sqrt(s);
                  if (shiftInfo[1] < shiftInfo[0]) s = -s;
                  s = s + (shiftInfo[1] - shiftInfo[0]) / 2.0;
                  s = shiftInfo[0] - shiftInfo[2] / s;
                  exshift += s;
                  for (long i = 0; i <= iu; ++i) T.coeffRef(i, i) -= s;
                  shiftInfo[0] = 0.964;
                  shiftInfo[1] = 0.964;
                  shiftInfo[2] = 0.964;
                  code = 30;
            }
      }
      return code;

}
//// (RealSchur::initFrancisQRStep, RealSchur.h 440-464)
inline long init_francis(const map_n& T,
                         const long il,
                         const long iu,
                         const double* shiftInfo,
                         double* v) {

      const double eps = std::numeric_limits<double>::epsilon();
      long im;
      for (im = iu - 2; im >= il; --im) {
            const double Tmm = T.coeff(im, im);
            const double r = shiftInfo[0] - Tmm;
            const double s = shiftInfo[1] - Tmm;
            v[0] = (r * s - shiftInfo[2]) / T.coeff(im + 1, im) + T.coeff(im, im + 1);
            v[1] = T.coeff(im + 1, im + 1) - Tmm - r - s;
            v[2] = T.coeff(im + 2, im + 1);
            if (im == il) {
                  break;
            }
            const double lhs = T.coeff(im, im - 1) * (std::abs(v[1]) + std::abs(v[2]));
            const double rhs = v[0] * (std::abs(T.coeff(im - 1, im - 1)) + std::abs(Tmm) + std::abs(T.coeff(im + 1, im + 1)));
            if (std::abs(lhs) < eps * rhs) break;
      }
      return im;

}
//// (RealSchur::performFrancisQRStep, RealSchur.h 467-526; with records, each reflector's inputs are kept in the
////  scratch; small: 8 numbers of the store for Eigen's vectors v and ess)
inline long francis_qr_step_in_numbers(map_n& T,
                                       map_n* U,
                                       const long il,
                                       const long im,
                                       const long iu,
                                       const double* firstHouseholderVector,
                                       double* workspace,
                                       double* small,
                                       record_of_a_reflector* records,
                                       double* scratch) {

      const long size = T.cols();
      long n_records = 0;
      double* place = scratch;
      for (long k = im; k <= iu - 2; ++k) {
            const bool firstIteration = (k == im);
            map_3n v(small);
            if (firstIteration) {
                  v << firstHouseholderVector[0], firstHouseholderVector[1], firstHouseholderVector[2];
            } else {
                  v = T.template block<3, 1>(k, k - 1);
            }
            double tau, beta;
            map_2n ess(small + 3);
            v.makeHouseholder(ess, tau, beta);
            record_of_a_reflector* r = nullptr;
            if (records != nullptr) {
                  r = new (records + n_records) record_of_a_reflector();
                  n_records++;
                  r->N = 3;
                  r->k = k;
                  r->rlast = std::min(iu, k + 3);
                  r->first = firstIteration ? 1 : 0;
                  for (int j = 0; j < 3; j++) r->v[j] = v.coeff(j);
                  r->ess[0] = ess.coeff(0);
                  r->ess[1] = ess.coeff(1);
                  r->tau = tau;
                  r->beta = beta;
                  r->applied = (beta != 0.0) ? 1 : 0;
            }
            if (beta != 0.0) {
                  if (firstIteration && k > il) {
                        T.coeffRef(k, k - 1) = -T.coeff(k, k - 1);
                  } else if (!firstIteration) {
                        T.coeffRef(k, k - 1) = beta;
                  }
                  const long rows = std::min(iu, k + 3) + 1;
                  if (r != nullptr) {
                        r->R_before = place;
                        map_n(place, 3, size - k) = T.block(k, k, 3, size - k);
                        place += 3 * (size - k);
                  }
                  T.block(k, k, 3, size - k).applyHouseholderOnTheLeft(ess, tau, workspace);
                  if (r != nullptr) {
                        r->C_before = place;
                        map_n(place, rows, 3) = T.block(0, k, rows, 3);
                        place += 3 * rows;
                  }
                  T.block(0, k, rows, 3).applyHouseholderOnTheRight(ess, tau, workspace);
                  if (U != nullptr) U->block(0, k, size, 3).applyHouseholderOnTheRight(ess, tau, workspace);
            }
      }
      {
            map_2n v(small + 5);
            v = T.template block<2, 1>(iu - 1, iu - 2);
            double tau, beta;
            map_1n ess(small + 7);
            v.makeHouseholder(ess, tau, beta);
            record_of_a_reflector* r = nullptr;
            if (records != nullptr) {
                  r = new (records + n_records) record_of_a_reflector();
                  n_records++;
                  r->N = 2;
                  r->k = iu - 1;
                  r->rlast = iu;
                  r->first = 0;
                  r->v[0] = v.coeff(0);
                  r->v[1] = v.coeff(1);
                  r->ess[0] = ess.coeff(0);
                  r->tau = tau;
                  r->beta = beta;
                  r->applied = (beta != 0.0) ? 1 : 0;
            }
            if (beta != 0.0) {
                  T.coeffRef(iu - 1, iu - 2) = beta;
                  if (r != nullptr) {
                        r->R_before = place;
                        map_n(place, 2, size - iu + 1) = T.block(iu - 1, iu - 1, 2, size - iu + 1);
                        place += 2 * (size - iu + 1);
                  }
                  T.block(iu - 1, iu - 1, 2, size - iu + 1).applyHouseholderOnTheLeft(ess, tau, workspace);
                  if (r != nullptr) {
                        r->C_before = place;
                        map_n(place, iu + 1, 2) = T.block(0, iu - 1, iu + 1, 2);
                        place += 2 * (iu + 1);
                  }
                  T.block(0, iu - 1, iu + 1, 2).applyHouseholderOnTheRight(ess, tau, workspace);
                  if (U != nullptr) U->block(0, iu - 1, size, 2).applyHouseholderOnTheRight(ess, tau, workspace);
            }
      }
      for (long i = im + 2; i <= iu; ++i) {
            T.coeffRef(i, i - 2) = 0.0;
            if (i > im + 2) T.coeffRef(i, i - 3) = 0.0;
      }
      return n_records;

}
//// (the scratch one Francis step's records need: K - 1 reflectors at most, each at most 3 (K - k) + 3 (k + 4) numbers)
inline long scratch_of_a_francis_step(const long K) {

      return K * (6 * K + 24) + 8;

}
//// (the real Schur loop, RealSchur::computeFromHessenberg, RealSchur.h 283-338, on T (and U) in the store; each step
////  written in the list of steps, the input T of each splitOffTwoRows and Francis step kept in the store)
inline bool real_schur_in_numbers(pseudo_eigen_run_by_steps& s,
                                  map_n& T,
                                  map_n* U) {

      namespace ac = ::nico::auto_chunking;
      const long K = s.K;
      const double eps = std::numeric_limits<double>::epsilon();
      const long maxIters = iterations_per_row * K;
      long iu = K - 1;
      long iter = 0;
      long totalIter = 0;
      double exshift = 0.0;
      double norm = 0.0;
      for (long j = 0; j < K; ++j) norm += T.col(j).segment(0, std::min(K, j + 2)).cwiseAbs().sum();
      const double considerAsZero = maxi<double>(norm * (eps * eps), (std::numeric_limits<double>::min)());
      if (norm != 0.0) {
            while (iu >= 0) {
                  const long il = find_small_subdiag(T, iu, considerAsZero);
                  if (s.n_events >= s.max_events) return false;
                  double* const e = s.ev + 5 * s.n_events;
                  e[1] = static_cast<double>(iu);
                  e[2] = static_cast<double>(il);
                  e[3] = static_cast<double>(iter);
                  e[4] = exshift;
                  s.cp[s.n_events] = nullptr;
                  if (il == iu) {
                        e[0] = 1.0;
                        s.n_events++;
                        T.coeffRef(iu, iu) = T.coeff(iu, iu) + exshift;
                        if (iu > 0) T.coeffRef(iu, iu - 1) = 0.0;
                        iu--;
                        iter = 0;
                  } else if (il == iu - 1) {
                        e[0] = 2.0;
                        double* const kept = ac::numbers_of_the_evaluation(K * K);
                        map_n(kept, K, K) = T;
                        s.cp[s.n_events] = kept;
                        s.n_events++;
                        split_off_two_rows(T, U, iu, exshift);
                        iu -= 2;
                        iter = 0;
                  } else {
                        e[0] = 3.0;
                        double* const kept = ac::numbers_of_the_evaluation(K * K);
                        map_n(kept, K, K) = T;
                        s.cp[s.n_events] = kept;
                        s.n_events++;
                        double shiftInfo[3];
                        (void)compute_shift(T, iu, iter, exshift, shiftInfo);
                        iter = iter + 1;
                        totalIter = totalIter + 1;
                        if (totalIter > maxIters) break;
                        double firstHouseholderVector[3] = {0.0, 0.0, 0.0};
                        const long im = init_francis(T, il, iu, shiftInfo, firstHouseholderVector);
                        (void)francis_qr_step_in_numbers(T, U, il, im, iu, firstHouseholderVector, s.wsn, s.small, nullptr,
                                                         nullptr);
                  }
            }
      }
      return totalIter <= maxIters;

}
//// (EigenSolver::doComputeEigenvectors, EigenSolver.h 466-519: the vector of a real eigenvalue n, on numbers; y is
////  column n of m_matT, Ts the Schur form as it was before the back substitution (the columns before n are not yet
////  written when n runs); l_before and scaled say, for each i, the l the step read and the overflow scale it made)
inline void real_vector_in_numbers(const map_n& Ts,
                                   const double* er,
                                   const double* ei,
                                   const double norm,
                                   const long n,
                                   double* y,
                                   long* l_before,
                                   double* scaled) {

      const long size = Ts.cols();
      const double eps = std::numeric_limits<double>::epsilon();
      const double p = er[n];
      double lastr = 0.0;
      double lastw = 0.0;
      long l = n;
      y[n] = 1.0;
      for (long i = n - 1; i >= 0; i--) {
            l_before[i] = l;
            scaled[i] = 0.0;
            const double w = Ts.coeff(i, i) - p;
            const double r = Ts.row(i).segment(l, n - l + 1).dot(map_cn(y + l, n - l + 1).transpose());
            if (ei[i] < 0.0) {
                  lastw = w;
                  lastr = r;
            } else {
                  l = i;
                  if (ei[i] == 0.0) {
                        if (w != 0.0) {
                              y[i] = -r / w;
                        } else {
                              y[i] = -r / (eps * norm);
                        }
                  } else {
                        const double x = Ts.coeff(i, i + 1);
                        const double yy = Ts.coeff(i + 1, i);
                        const double denom = (er[i] - p) * (er[i] - p) + ei[i] * ei[i];
                        const double t = (x * lastr - lastw * r) / denom;
                        y[i] = t;
                        if (std::abs(x) > std::abs(lastw)) {
                              y[i + 1] = (-r - w * t) / x;
                        } else {
                              y[i + 1] = (-lastr - yy * t) / lastw;
                        }
                  }
                  const double t = std::abs(y[i]);
                  if ((eps * t) * t > 1.0) {
                        for (long j = i; j < size; j++) y[j] /= t;
                        scaled[i] = t;
                  }
            }
      }

}
//// (EigenSolver::doComputeEigenvectors, EigenSolver.h 520-606: the vectors of the complex pair n - 1, n, on numbers; y1
////  and y2 are columns n - 1 and n of m_matT)
inline void complex_vector_in_numbers(const map_n& Ts,
                                      const double* er,
                                      const double* ei,
                                      const double norm,
                                      const long n,
                                      double* y1,
                                      double* y2,
                                      long* l_before,
                                      double* scaled) {

      const long size = Ts.cols();
      const double eps = std::numeric_limits<double>::epsilon();
      const double p = er[n];
      const double q = ei[n];
      double lastra = 0.0;
      double lastsa = 0.0;
      double lastw = 0.0;
      long l = n - 1;
      if (std::abs(Ts.coeff(n, n - 1)) > std::abs(Ts.coeff(n - 1, n))) {
            y1[n - 1] = q / Ts.coeff(n, n - 1);
            y2[n - 1] = -(Ts.coeff(n, n) - p) / Ts.coeff(n, n - 1);
      } else {
            complex_divide_as_stan(0.0, -Ts.coeff(n - 1, n), Ts.coeff(n - 1, n - 1) - p, q, y1[n - 1], y2[n - 1]);
      }
      y1[n] = 0.0;
      y2[n] = 1.0;
      for (long i = n - 2; i >= 0; i--) {
            l_before[i] = l;
            scaled[i] = 0.0;
            const double ra = Ts.row(i).segment(l, n - l + 1).dot(map_cn(y1 + l, n - l + 1).transpose());
            const double sa = Ts.row(i).segment(l, n - l + 1).dot(map_cn(y2 + l, n - l + 1).transpose());
            const double w = Ts.coeff(i, i) - p;
            if (ei[i] < 0.0) {
                  lastw = w;
                  lastra = ra;
                  lastsa = sa;
            } else {
                  l = i;
                  if (ei[i] == 0.0) {
                        complex_divide_as_stan(-ra, -sa, w, q, y1[i], y2[i]);
                  } else {
                        const double x = Ts.coeff(i, i + 1);
                        const double yy = Ts.coeff(i + 1, i);
                        double vr = (er[i] - p) * (er[i] - p) + ei[i] * ei[i] - q * q;
                        const double vi = (er[i] - p) * 2.0 * q;
                        if ((vr == 0.0) && (vi == 0.0)) {
                              vr = eps * norm * (std::abs(w) + std::abs(q) + std::abs(x) + std::abs(yy) + std::abs(lastw));
                        }
                        complex_divide_as_stan(x * lastra - lastw * ra + q * sa, x * lastsa - lastw * sa - q * ra, vr, vi,
                                               y1[i], y2[i]);
                        if (std::abs(x) > (std::abs(lastw) + std::abs(q))) {
                              y1[i + 1] = (-ra - w * y1[i] + q * y2[i]) / x;
                              y2[i + 1] = (-sa - w * y2[i] - q * y1[i]) / x;
                        } else {
                              complex_divide_as_stan(-lastra - yy * y1[i], -lastsa - yy * y2[i], lastw, q, y1[i + 1], y2[i + 1]);
                        }
                  }
                  const double t = maxi<double>(std::abs(y1[i]), std::abs(y2[i]));
                  if ((eps * t) * t > 1.0) {
                        for (long j = i; j < size; j++) {
                              y1[j] /= t;
                              y2[j] /= t;
                        }
                        scaled[i] = t;
                  }
            }
      }

}

//// ---- the forward ------------------------------------------------------------------------------------------------

template <typename EigMat>
inline pseudo_eigen_run_by_steps pseudo_eigen_forward(const EigMat& m,
                                                     const bool with_vectors) {

      namespace ac = ::nico::auto_chunking;
      using std::abs;
      pseudo_eigen_run_by_steps s;
      const long K = static_cast<long>(m.rows());
      s.K = K;
      s.with_vectors = with_vectors;
      //// (cut CC2: the calculator's elements of one chunk over K elements a line, as lkj_cov_lpdf.hpp :70-72;
      ////  min(K, a chunk's elements) put every line in one chunk)
      s.chunk = std::max(1L, std::min(K, rows_of_a_chunk_by_the_calculator(K * K, bytes_of_a_row_of<EigMat>()) / std::max(1L, K)));
      s.A = values_of_a_square_matrix_in_the_store(m, s.m, s.chunk);
      const long KK = K * K;
      s.result = ac::numbers_of_the_evaluation(KK);
      s.result_adj = zeros_in_the_store(KK, s.chunk * K);
      map_n result(s.result, K, K);
      //// (RealSchur::compute, RealSchur.h 250-281: scale = matrix.cwiseAbs().maxCoeff(), column by column, the first
      ////  largest kept, as Eigen's redux with std::max keeps it)
      s.scale = abs(s.A[0]);
      s.argmax = 0;
      for (long k = 1; k < KK; k++) {
            if (s.scale < abs(s.A[k])) {
                  s.scale = abs(s.A[k]);
                  s.argmax = k;
            }
      }
      s.wsn = ac::numbers_of_the_evaluation(K + 8);
      s.small = ac::numbers_of_the_evaluation(16);
      if (s.scale < (std::numeric_limits<double>::min)()) {
            //// (m_matT zero and m_matU the identity, constants: the eigenvalues zero, the vectors the identity
            ////  (doComputeEigenvectors returns at norm == 0), no derivative)
            s.trivial = true;
            if (with_vectors) {
                  result.setIdentity();
            } else {
                  result.setZero();
            }
            return s;
      }
      //// (Step 1: the Hessenberg reduction of matrix / scale, HessenbergDecomposition::_compute; x, each column's input
      ////  below its diagonal, kept for the reverse)
      s.P = ac::numbers_of_the_evaluation(KK);
      s.X = ac::numbers_of_the_evaluation(KK);
      s.h = ac::numbers_of_the_evaluation(K);
      map_n P(s.P, K, K);
      map_n X(s.X, K, K);
      for (long k = 0; k < KK; k++) s.P[k] = s.A[k] / s.scale;
      for (long i = 0; i < K - 1; ++i) {
            const long remainingSize = K - i - 1;
            double beta;
            double hh;
            X.col(i).tail(remainingSize) = P.col(i).tail(remainingSize);
            P.col(i).tail(remainingSize).makeHouseholderInPlace(hh, beta);
            P.col(i).coeffRef(i + 1) = beta;
            s.h[i] = hh;
            P.bottomRightCorner(remainingSize, remainingSize)
                .applyHouseholderOnTheLeft(P.col(i).tail(remainingSize - 1), hh, s.wsn);
            P.rightCols(remainingSize).applyHouseholderOnTheRight(P.col(i).tail(remainingSize - 1), hh, s.wsn);
      }
      //// (Step 2: U = matrixQ(), HouseholderSequence(m_matrix, h).setLength(K - 1).setShift(1).evalTo: the sequence of
      ////  shift 0 on the (K - 1) x (K - 1) block below the first row, Eigen's blocks of 48 above 48 reflectors)
      if (with_vectors) s.U = ac::numbers_of_the_evaluation(KK);
      map_n U(s.U, with_vectors ? K : 0, with_vectors ? K : 0);
      if (with_vectors) {
            const long M = K - 1;
            double* const vectors = ac::numbers_of_the_evaluation(M * M);
            double* const Q = ac::numbers_of_the_evaluation(M * M);
            map_n vectors_map(vectors, M, M);
            vectors_map = P.block(1, 0, M, M);
            map_n Q_map(Q, M, M);
            const map_cn h_view(s.h, M);
            const householder_workspace_in_the_store<double> w = householder_workspace_of<double>(M, s.chunk);
            householder_sequence_into(vectors_map, h_view, static_cast<Eigen::Index>(M), Q_map, w);
            U.setZero();
            U.coeffRef(0, 0) = 1.0;
            U.block(1, 1, M, M) = Q_map;
      }
      //// (m_matT = m_hess.matrixH(): the packed matrix, zero below its subdiagonal)
      s.T_un = ac::numbers_of_the_evaluation(KK);
      map_n T(s.T_un, K, K);
      T = P;
      if (K > 2) T.bottomLeftCorner(K - 2, K - 2).template triangularView<Eigen::Lower>().setZero();
      s.max_events = K + iterations_per_row * K + 2;
      s.ev = ac::numbers_of_the_evaluation(5 * s.max_events);
      s.cp = reinterpret_cast<double**>(ac::numbers_of_the_evaluation(s.max_events));
      static_assert(sizeof(double*) == sizeof(double), "a pointer fits in one number");
      if (!real_schur_in_numbers(s, T, with_vectors ? &U : nullptr)) {
            throw std::domain_error(with_vectors ? "pseudo_eigenvectors: Eigen's real Schur loop did not converge"
                                                 : "pseudo_eigenvalues: Eigen's real Schur loop did not converge");
      }
      //// (m_matT *= scale; EigenSolver's m_matT = matrixT())
      s.Ts = ac::numbers_of_the_evaluation(KK);
      map_n Ts(s.Ts, K, K);
      for (long k = 0; k < KK; k++) s.Ts[k] = s.T_un[k] * s.scale;
      //// (the eigenvalues, EigenSolver.h 397-441)
      s.er = ac::numbers_of_the_evaluation(K);
      s.ei = ac::numbers_of_the_evaluation(K);
      {
            long i = 0;
            while (i < K) {
                  if (i == K - 1 || Ts.coeff(i + 1, i) == 0.0) {
                        s.er[i] = Ts.coeff(i, i);
                        s.ei[i] = 0.0;
                        if (!std::isfinite(s.er[i])) throw std::domain_error("pseudo_eigen: an eigenvalue is not finite");
                        ++i;
                  } else {
                        const double p = 0.5 * (Ts.coeff(i, i) - Ts.coeff(i + 1, i + 1));
                        double z;
                        {
                              double t0 = Ts.coeff(i + 1, i);
                              double t1 = Ts.coeff(i, i + 1);
                              const double maxval = maxi<double>(abs(p), maxi<double>(abs(t0), abs(t1)));
                              t0 /= maxval;
                              t1 /= maxval;
                              const double p0 = p / maxval;
                              z = maxval * std::sqrt(abs(p0 * p0 + t0 * t1));
                        }
                        s.er[i] = Ts.coeff(i + 1, i + 1) + p;
                        s.ei[i] = z;
                        s.er[i + 1] = Ts.coeff(i + 1, i + 1) + p;
                        s.ei[i + 1] = -z;
                        if (!(std::isfinite(s.er[i]) && std::isfinite(s.ei[i]))) {
                              throw std::domain_error("pseudo_eigen: an eigenvalue is not finite");
                        }
                        i += 2;
                  }
            }
      }
      s.l_before = reinterpret_cast<long*>(ac::numbers_of_the_evaluation(K));
      static_assert(sizeof(long) == sizeof(double), "a long fits in one number");
      s.scaled = ac::numbers_of_the_evaluation(K);
      if (!with_vectors) {
            //// (pseudoEigenvalueMatrix, EigenSolver.h 322-341)
            const double precision = 2.0 * std::numeric_limits<double>::epsilon();
            result.setZero();
            for (long i = 0; i < K; ++i) {
                  if (abs(s.ei[i]) <= abs(s.er[i]) * precision) {
                        result.coeffRef(i, i) = s.er[i];
                  } else {
                        result.coeffRef(i, i) = s.er[i];
                        result.coeffRef(i, i + 1) = s.ei[i];
                        result.coeffRef(i + 1, i) = -s.ei[i];
                        result.coeffRef(i + 1, i + 1) = s.er[i];
                        ++i;
                  }
            }
      } else {
            //// (doComputeEigenvectors, EigenSolver.h 446-617: norm, the back substitution, then the back transformation
            ////  m_eivec.col(j) = m_eivec.leftCols(j + 1) * m_matT.col(j).segment(0, j + 1), j from K - 1 down)
            s.norm = 0.0;
            for (long j = 0; j < K; ++j) {
                  const long j0 = std::max(j - 1, 0L);
                  s.norm += Ts.row(j).segment(j0, K - j0).cwiseAbs().sum();
            }
            s.Y = ac::numbers_of_the_evaluation(KK);
            map_n Y(s.Y, K, K);
            Y = Ts;
            if (s.norm == 0.0) {
                  s.no_back_substitution = true;
                  result = U;
            } else {
                  for (long n = K - 1; n >= 0; n--) {
                        if (s.ei[n] == 0.0) {
                              real_vector_in_numbers(Ts, s.er, s.ei, s.norm, n, &Y.coeffRef(0, n), s.l_before, s.scaled);
                        } else if (s.ei[n] < 0.0 && n > 0) {
                              complex_vector_in_numbers(Ts, s.er, s.ei, s.norm, n, &Y.coeffRef(0, n - 1), &Y.coeffRef(0, n),
                                                        s.l_before, s.scaled);
                              n--;
                        } else {
                              throw std::domain_error("pseudo_eigenvectors: an eigenvalue is not finite");
                        }
                  }
                  result = U;
                  map_cn tmp(s.wsn, K);
                  for (long j = K - 1; j >= 0; j--) {
                        tmp.noalias() = result.leftCols(j + 1) * Y.col(j).segment(0, j + 1);
                        result.col(j) = tmp;
                  }
            }
      }
      //// (the reverse's numbers and vars, taken once for the call)
      s.Tadj = ac::numbers_of_the_evaluation(KK);
      s.Tsadj = ac::numbers_of_the_evaluation(KK);
      s.Tw = ac::numbers_of_the_evaluation(KK);
      s.Pw = ac::numbers_of_the_evaluation(KK);
      s.Padj = ac::numbers_of_the_evaluation(KK);
      s.h_adj = ac::numbers_of_the_evaluation(K);
      s.er_adj = ac::numbers_of_the_evaluation(K);
      s.ei_adj = ac::numbers_of_the_evaluation(K);
      s.xb = ac::numbers_of_the_evaluation(K);
      s.xadj = ac::numbers_of_the_evaluation(K);
      s.records = reinterpret_cast<record_of_a_reflector*>(
          ac::numbers_of_the_evaluation(K * static_cast<long>((sizeof(record_of_a_reflector) + 7) / 8) + 1));
      s.step_scratch = ac::numbers_of_the_evaluation(scratch_of_a_francis_step(K));
      if (with_vectors) {
            s.Uadj = ac::numbers_of_the_evaluation(KK);
            s.Uw = ac::numbers_of_the_evaluation(KK);
            s.Yadj = ac::numbers_of_the_evaluation(KK);
            s.Qn = ac::numbers_of_the_evaluation(KK);
            s.Qa = ac::numbers_of_the_evaluation(KK);
            s.y1 = ac::numbers_of_the_evaluation(K);
            s.y2 = ac::numbers_of_the_evaluation(K);
            s.ya1 = ac::numbers_of_the_evaluation(K);
            s.ya2 = ac::numbers_of_the_evaluation(K);
      }
      s.blk_in = elements_in_the_store<var>(K * s.chunk + 8);
      s.blk_w = elements_in_the_store<var>(K * s.chunk + 8);
      s.xin = elements_in_the_store<var>(K + 8);
      s.xw = elements_in_the_store<var>(K + 8);
      s.wsv = elements_in_the_store<var>(K + 8);
      s.vsmall = elements_in_the_store<var>(16);
      return s;

}

//// ---- the reverse, step by step ------------------------------------------------------------------------------------

//// (the passes of one reflector of a Francis step, from its last application to its first: U's rows, then T's columns
////  k..k+N-1 (rows 0..rlast), then T's rows k..k+N-1, each a chunk at a time; each pass makes the reflector again from
////  its N input vars with Eigen's own makeHouseholder)
template <int N>
inline void reverse_of_a_reflector(pseudo_eigen_run_by_steps& s,
                                   const record_of_a_reflector& r,
                                   const long il,
                                   double* fhv_adj) {

      const long K = s.K;
      const long k = r.k;
      const long width = K - k;
      const long rows = r.rlast + 1;
      const long chunk = s.chunk;
      map_n Tadj(s.Tadj, K, K);
      const map_n Rb(r.R_before, N, width);
      const map_n Cb(r.C_before, rows, N);
      double vadj[3] = {0.0, 0.0, 0.0};
      double mid[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      //// (cut PE1: pure-A1 Stan rev callbacks on doubles for Householder right/left apply and makeHouseholder,
      ////  zero nested_rev_autodiff. Original nested_rev_autodiff passes preserved below)
      if constexpr (true) {
            const double tau = r.tau;
            const double e0 = r.ess[0];
            const double e1 = (N == 3) ? r.ess[1] : 0.0;
            double d_tau = 0.0;
            double d_e0 = 0.0;
            double d_e1 = 0.0;
            if (s.with_vectors && tau != 0.0) {
                  map_n Uadj(s.Uadj, K, K);
                  const map_n Uw(s.Uw, K, K);
                  for (long i = 0; i < K; i++) {
                        const double u0 = Uw.coeff(i, k);
                        const double u1 = Uw.coeff(i, k + 1);
                        const double u2 = (N == 3) ? Uw.coeff(i, k + 2) : 0.0;
                        const double y0 = Uadj.coeff(i, k);
                        const double y1 = Uadj.coeff(i, k + 1);
                        const double y2 = (N == 3) ? Uadj.coeff(i, k + 2) : 0.0;
                        const double tmp = u0 + u1 * e0 + ((N == 3) ? u2 * e1 : 0.0);
                        const double g = y0 + y1 * e0 + ((N == 3) ? y2 * e1 : 0.0);
                        d_tau -= tmp * g;
                        d_e0 -= tau * (u1 * g + y1 * tmp);
                        if constexpr (N == 3) d_e1 -= tau * (u2 * g + y2 * tmp);
                        const double tg = tau * g;
                        Uadj.coeffRef(i, k) = y0 - tg;
                        Uadj.coeffRef(i, k + 1) = y1 - tg * e0;
                        if constexpr (N == 3) Uadj.coeffRef(i, k + 2) = y2 - tg * e1;
                  }
            }
            for (long i = 0; i < rows; i++) {
                  const double y0 = Tadj.coeff(i, k);
                  const double y1 = Tadj.coeff(i, k + 1);
                  const double y2 = (N == 3) ? Tadj.coeff(i, k + 2) : 0.0;
                  double out0 = y0;
                  double out1 = y1;
                  double out2 = y2;
                  if (tau != 0.0) {
                        const double c0 = Cb.coeff(i, 0);
                        const double c1 = Cb.coeff(i, 1);
                        const double c2 = (N == 3) ? Cb.coeff(i, 2) : 0.0;
                        const double tmp = c0 + c1 * e0 + ((N == 3) ? c2 * e1 : 0.0);
                        const double g = y0 + y1 * e0 + ((N == 3) ? y2 * e1 : 0.0);
                        d_tau -= tmp * g;
                        d_e0 -= tau * (c1 * g + y1 * tmp);
                        if constexpr (N == 3) d_e1 -= tau * (c2 * g + y2 * tmp);
                        const double tg = tau * g;
                        out0 = y0 - tg;
                        out1 = y1 - tg * e0;
                        if constexpr (N == 3) out2 = y2 - tg * e1;
                  }
                  if (i >= k && i < k + N) {
                        mid[(i - k) + N * 0] = out0;
                        mid[(i - k) + N * 1] = out1;
                        if constexpr (N == 3) mid[(i - k) + N * 2] = out2;
                  } else {
                        Tadj.coeffRef(i, k) = out0;
                        Tadj.coeffRef(i, k + 1) = out1;
                        if constexpr (N == 3) Tadj.coeffRef(i, k + 2) = out2;
                  }
            }
            for (long col = 0; col < width; col++) {
                  const double y0 = (col < N) ? mid[0 + N * col] : Tadj.coeff(k, k + col);
                  const double y1 = (col < N) ? mid[1 + N * col] : Tadj.coeff(k + 1, k + col);
                  const double y2 = (N == 3) ? ((col < N) ? mid[2 + N * col] : Tadj.coeff(k + 2, k + col)) : 0.0;
                  double out0 = y0;
                  double out1 = y1;
                  double out2 = y2;
                  if (tau != 0.0) {
                        const double r0 = Rb.coeff(0, col);
                        const double r1 = Rb.coeff(1, col);
                        const double r2 = (N == 3) ? Rb.coeff(2, col) : 0.0;
                        const double tmp = r0 + e0 * r1 + ((N == 3) ? e1 * r2 : 0.0);
                        const double g = y0 + e0 * y1 + ((N == 3) ? e1 * y2 : 0.0);
                        d_tau -= tmp * g;
                        d_e0 -= tau * (r1 * g + y1 * tmp);
                        if constexpr (N == 3) d_e1 -= tau * (r2 * g + y2 * tmp);
                        const double tg = tau * g;
                        out0 = y0 - tg;
                        out1 = y1 - e0 * tg;
                        if constexpr (N == 3) out2 = y2 - e1 * tg;
                  }
                  Tadj.coeffRef(k, k + col) = out0;
                  Tadj.coeffRef(k + 1, k + col) = out1;
                  if constexpr (N == 3) Tadj.coeffRef(k + 2, k + col) = out2;
            }
            const double d_beta = (r.first == 0) ? Tadj.coeff(k, k - 1) : 0.0;
            const double tail_sq = r.v[1] * r.v[1] + ((N == 3) ? r.v[2] * r.v[2] : 0.0);
            const double tol = (std::numeric_limits<double>::min)();
            if (tail_sq <= tol) {
                  vadj[0] = d_beta;
                  vadj[1] = 0.0;
                  if constexpr (N == 3) vadj[2] = 0.0;
            } else {
                  const double c0 = r.v[0];
                  const double beta = r.beta;
                  const double inv_denom = 1.0 / (c0 - beta);
                  double d_denom = -(d_e0 * e0) * inv_denom;
                  if constexpr (N == 3) d_denom -= (d_e1 * e1) * inv_denom;
                  const double d_c0_total = (-d_tau / beta) + d_denom;
                  const double d_beta_total = d_beta + d_tau * c0 / (beta * beta) - d_denom;
                  const double d_beta_over_beta = d_beta_total / beta;
                  vadj[0] = d_c0_total + d_beta_over_beta * c0;
                  vadj[1] = d_e0 * inv_denom + d_beta_over_beta * r.v[1];
                  if constexpr (N == 3) vadj[2] = d_e1 * inv_denom + d_beta_over_beta * r.v[2];
            }
            if (r.first == 0) {
                  Tadj.coeffRef(k, k - 1) = vadj[0];
                  Tadj.coeffRef(k + 1, k - 1) += vadj[1];
                  if (N == 3) Tadj.coeffRef(k + 2, k - 1) += vadj[2];
            } else {
                  for (int j = 0; j < N; j++) fhv_adj[j] = vadj[j];
                  if (k > il) Tadj.coeffRef(k, k - 1) = -Tadj.coeff(k, k - 1);
            }
            return;
      }
      //// (Eigen's own makeHouseholder of v, its vectors views of the store's 16 vars)
      auto reflector_of = [&](const var* vin, var& tau, var& beta) {
            map_of_N_vars<N> vv(s.vsmall);
            for (int j = 0; j < N; j++) vv.coeffRef(j) = vin[j];
            map_of_N_vars<N - 1> ess(s.vsmall + 4);
            vv.makeHouseholder(ess, tau, beta);
      };
      //// (U's rows: U.block(0, k, K, N).applyHouseholderOnTheRight)
      if (s.with_vectors) {
            map_n Uadj(s.Uadj, K, K);
            const map_n Uw(s.Uw, K, K);
            for (long r0 = 0; r0 < K; r0 += chunk) {
                  const long nr = std::min(chunk, K - r0);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  var vin[3];
                  for (int j = 0; j < N; j++) vin[j] = var(r.v[j]);
                  for (long c = 0; c < N; c++) {
                        for (long i = 0; i < nr; i++) {
                              new (s.blk_in + i + nr * c) var(Uw.coeff(r0 + i, k + c));
                              s.blk_w[i + nr * c] = s.blk_in[i + nr * c];
                        }
                  }
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        var tau;
                        var beta;
                        reflector_of(vin, tau, beta);
                        const map_of_N_vars<N - 1> ess(s.vsmall + 4);
                        map_v Uv(s.blk_w, nr, N);
                        Uv.applyHouseholderOnTheRight(ess, tau, s.wsv);
                        return var(0.0);
                  });
                  for (long c = 0; c < N; c++) {
                        for (long i = 0; i < nr; i++) s.blk_w[i + nr * c].vi_->adj_ += Uadj.coeff(r0 + i, k + c);
                  }
                  stan::math::grad();
                  for (long c = 0; c < N; c++) {
                        for (long i = 0; i < nr; i++) Uadj.coeffRef(r0 + i, k + c) = s.blk_in[i + nr * c].adj();
                  }
                  for (int j = 0; j < N; j++) vadj[j] += vin[j].adj();
            }
      }
      //// (T's columns: T.block(0, k, rlast + 1, N).applyHouseholderOnTheRight; rows k..k+N-1 are the left application's
      ////  output, their adjoints kept in mid for the rows' passes)
      for (long r0 = 0; r0 < rows; r0 += chunk) {
            const long nr = std::min(chunk, rows - r0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            var vin[3];
            for (int j = 0; j < N; j++) vin[j] = var(r.v[j]);
            for (long c = 0; c < N; c++) {
                  for (long i = 0; i < nr; i++) {
                        new (s.blk_in + i + nr * c) var(Cb.coeff(r0 + i, c));
                        s.blk_w[i + nr * c] = s.blk_in[i + nr * c];
                  }
            }
            (void)::nico::chunked_var::stans_own_body([&]() -> var {
                  var tau;
                  var beta;
                  reflector_of(vin, tau, beta);
                  const map_of_N_vars<N - 1> ess(s.vsmall + 4);
                  map_v Cv(s.blk_w, nr, N);
                  Cv.applyHouseholderOnTheRight(ess, tau, s.wsv);
                  return var(0.0);
            });
            for (long c = 0; c < N; c++) {
                  for (long i = 0; i < nr; i++) s.blk_w[i + nr * c].vi_->adj_ += Tadj.coeff(r0 + i, k + c);
            }
            stan::math::grad();
            for (long c = 0; c < N; c++) {
                  for (long i = 0; i < nr; i++) {
                        const long row = r0 + i;
                        if (row >= k && row < k + N) {
                              mid[(row - k) + N * c] = s.blk_in[i + nr * c].adj();
                        } else {
                              Tadj.coeffRef(row, k + c) = s.blk_in[i + nr * c].adj();
                        }
                  }
            }
            for (int j = 0; j < N; j++) vadj[j] += vin[j].adj();
      }
      //// (T's rows: T.block(k, k, N, K - k).applyHouseholderOnTheLeft, and T(k, k - 1) = beta when not the first)
      for (long c0 = 0; c0 < width; c0 += chunk) {
            const long nc = std::min(chunk, width - c0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            var vin[3];
            for (int j = 0; j < N; j++) vin[j] = var(r.v[j]);
            for (long c = 0; c < nc; c++) {
                  for (long i = 0; i < N; i++) {
                        new (s.blk_in + i + N * c) var(Rb.coeff(i, c0 + c));
                        s.blk_w[i + N * c] = s.blk_in[i + N * c];
                  }
            }
            var beta_out;
            (void)::nico::chunked_var::stans_own_body([&]() -> var {
                  var tau;
                  var beta;
                  reflector_of(vin, tau, beta);
                  const map_of_N_vars<N - 1> ess(s.vsmall + 4);
                  map_v Rv(s.blk_w, N, nc);
                  Rv.applyHouseholderOnTheLeft(ess, tau, s.wsv);
                  beta_out = beta;
                  return var(0.0);
            });
            for (long c = 0; c < nc; c++) {
                  const long col = c0 + c;
                  for (long i = 0; i < N; i++) {
                        s.blk_w[i + N * c].vi_->adj_ += (col < N) ? mid[i + N * col] : Tadj.coeff(k + i, k + col);
                  }
            }
            if (c0 == 0 && r.first == 0) beta_out.vi_->adj_ += Tadj.coeff(k, k - 1);
            stan::math::grad();
            for (long c = 0; c < nc; c++) {
                  for (long i = 0; i < N; i++) Tadj.coeffRef(k + i, k + c0 + c) = s.blk_in[i + N * c].adj();
            }
            for (int j = 0; j < N; j++) vadj[j] += vin[j].adj();
      }
      //// (the reflector's input: T.block<N, 1>(k, k - 1) when not the first, (k, k - 1) then overwritten by beta; the
      ////  first Householder vector when the first, T(k, k - 1) negated when k > il)
      if (r.first == 0) {
            Tadj.coeffRef(k, k - 1) = vadj[0];
            Tadj.coeffRef(k + 1, k - 1) += vadj[1];
            if (N == 3) Tadj.coeffRef(k + 2, k - 1) += vadj[2];
      } else {
            for (int j = 0; j < N; j++) fhv_adj[j] = vadj[j];
            if (k > il) Tadj.coeffRef(k, k - 1) = -Tadj.coeff(k, k - 1);
      }

}
//// (the pass of computeShift and initFrancisQRStep at the im the step took: the diagonal entries it reads made vars,
////  the shift of the others (only an exceptional shift moves them) given its adjoint as their sum)
inline void reverse_of_the_shift(pseudo_eigen_run_by_steps& s,
                                 const double* kept,
                                 const long iu,
                                 const long im,
                                 const int code,
                                 const double exshift_before,
                                 double& exshift_adj,
                                 const double* fhv_adj) {

      const long K = s.K;
      map_n Tadj(s.Tadj, K, K);
      const map_n cp(const_cast<double*>(kept), K, K);
      long idx[4] = {0, 0, 0, 0};
      int nd = 0;
      auto add_index = [&](const long i) {
            for (int q = 0; q < nd; q++) {
                  if (idx[q] == i) return;
            }
            idx[nd++] = i;
      };
      add_index(iu);
      add_index(iu - 1);
      add_index(im);
      add_index(im + 1);
      double rest = 0.0;
      if (code != 0) {
            for (long i = 0; i <= iu; i++) {
                  bool read = false;
                  for (int q = 0; q < nd; q++) read = read || (idx[q] == i);
                  if (!read) rest += Tadj.coeff(i, i);
            }
      }
      ::nico::auto_chunking::inside_the_engine in_a_chunk;
      const stan::math::nested_rev_autodiff nested;
      var din[4];
      var dw[4];
      for (int q = 0; q < nd; q++) {
            din[q] = var(cp.coeff(idx[q], idx[q]));
            dw[q] = din[q];
      }
      var e_in(exshift_before);
      var a(cp.coeff(iu, iu - 1));
      var b(cp.coeff(iu - 1, iu));
      var c(iu >= 2 ? cp.coeff(iu - 1, iu - 2) : 0.0);
      var e1(cp.coeff(im + 1, im));
      var e2(cp.coeff(im, im + 1));
      var e3(cp.coeff(im + 2, im + 1));
      var ex;
      var sh;
      var v0;
      var v1;
      var v2;
      auto d = [&](const long i) -> var& {
            int q = 0;
            while (idx[q] != i) q++;
            return dw[q];
      };
      (void)::nico::chunked_var::stans_own_body([&]() -> var {
            using stan::math::abs;
            using stan::math::sqrt;
            var s0 = d(iu);
            var s1 = d(iu - 1);
            var s2 = a * b;
            ex = e_in;
            if (code == 10) {
                  ex = ex + s0;
                  sh = s0;
                  for (int q = 0; q < nd; q++) dw[q] = dw[q] - sh;
                  const var t = abs(a) + abs(c);
                  s0 = 0.75 * t;
                  s1 = 0.75 * t;
                  s2 = -0.4375 * t * t;
            }
            if (code == 30) {
                  var t = (s1 - s0) / 2.0;
                  t = t * t + s2;
                  t = sqrt(t);
                  if (s1 < s0) t = -t;
                  t = t + (s1 - s0) / 2.0;
                  t = s0 - s2 / t;
                  ex = ex + t;
                  sh = t;
                  for (int q = 0; q < nd; q++) dw[q] = dw[q] - sh;
                  s0 = var(0.964);
                  s1 = var(0.964);
                  s2 = var(0.964);
            }
            const var Tmm = d(im);
            const var r = s0 - Tmm;
            const var ss = s1 - Tmm;
            v0 = (r * ss - s2) / e1 + e2;
            v1 = d(im + 1) - Tmm - r - ss;
            v2 = e3;
            return var(0.0);
      });
      for (int q = 0; q < nd; q++) dw[q].vi_->adj_ += Tadj.coeff(idx[q], idx[q]);
      ex.vi_->adj_ += exshift_adj;
      if (code != 0) sh.vi_->adj_ += -rest;
      v0.vi_->adj_ += fhv_adj[0];
      v1.vi_->adj_ += fhv_adj[1];
      v2.vi_->adj_ += fhv_adj[2];
      stan::math::grad();
      for (int q = 0; q < nd; q++) Tadj.coeffRef(idx[q], idx[q]) = din[q].adj();
      exshift_adj = e_in.adj();
      Tadj.coeffRef(iu, iu - 1) += a.adj();
      Tadj.coeffRef(iu - 1, iu) += b.adj();
      if (iu >= 2) Tadj.coeffRef(iu - 1, iu - 2) += c.adj();
      Tadj.coeffRef(im + 1, im) += e1.adj();
      Tadj.coeffRef(im, im + 1) += e2.adj();
      Tadj.coeffRef(im + 2, im + 1) += e3.adj();

}
//// (one Francis step: run again on numbers from its kept input, its reflectors' inputs kept; then the clean-up's zeros,
////  the reflectors from the last to the first (U rebuilt before each), then the shift)
inline void reverse_of_a_francis_step(pseudo_eigen_run_by_steps& s,
                                      const double* kept,
                                      const long iu,
                                      const long il,
                                      const long iter,
                                      const double exshift_before,
                                      double& exshift_adj) {

      const long K = s.K;
      map_n Tadj(s.Tadj, K, K);
      map_n Tw(s.Tw, K, K);
      Tw = map_n(const_cast<double*>(kept), K, K);
      double ex = exshift_before;
      double shiftInfo[3];
      const int code = compute_shift(Tw, iu, iter, ex, shiftInfo);
      double fhv[3] = {0.0, 0.0, 0.0};
      const long im = init_francis(Tw, il, iu, shiftInfo, fhv);
      const long n_records = francis_qr_step_in_numbers(Tw, nullptr, il, im, iu, fhv, s.wsn, s.small, s.records,
                                                        s.step_scratch);
      for (long i = im + 2; i <= iu; ++i) {
            Tadj.coeffRef(i, i - 2) = 0.0;
            if (i > im + 2) Tadj.coeffRef(i, i - 3) = 0.0;
      }
      double fhv_adj[3] = {0.0, 0.0, 0.0};
      for (long q = n_records - 1; q >= 0; q--) {
            const record_of_a_reflector& r = s.records[q];
            if (r.applied == 0) continue;
            if (r.N == 3) {
                  if (s.with_vectors) {
                        map_n Uw(s.Uw, K, K);
                        map_2n ess(s.small + 8);
                        ess << r.ess[0], r.ess[1];
                        Uw.block(0, r.k, K, 3).applyHouseholderOnTheRight(ess, r.tau, s.wsn);
                  }
                  reverse_of_a_reflector<3>(s, r, il, fhv_adj);
            } else {
                  if (s.with_vectors) {
                        map_n Uw(s.Uw, K, K);
                        map_1n ess(s.small + 8);
                        ess << r.ess[0];
                        Uw.block(0, r.k, K, 2).applyHouseholderOnTheRight(ess, r.tau, s.wsn);
                  }
                  reverse_of_a_reflector<2>(s, r, il, fhv_adj);
            }
      }
      reverse_of_the_shift(s, kept, iu, im, code, exshift_before, exshift_adj, fhv_adj);

}
//// (one splitOffTwoRows: U rebuilt, then U's rows, T's columns iu-1, iu (rows 0..iu), T's rows iu-1, iu (columns
////  iu-1..K-1), each a chunk at a time; each pass makes the Givens rotation again from its four input vars)
inline void reverse_of_a_split(pseudo_eigen_run_by_steps& s,
                               const double* kept,
                               const long iu,
                               const double exshift_before,
                               double& exshift_adj) {

      const long K = s.K;
      const long chunk = s.chunk;
      map_n Tadj(s.Tadj, K, K);
      const map_n cp(const_cast<double*>(kept), K, K);
      if (iu > 1) Tadj.coeffRef(iu - 1, iu - 2) = 0.0;
      const double p = 0.5 * (cp.coeff(iu - 1, iu - 1) - cp.coeff(iu, iu));
      const double q = p * p + cp.coeff(iu, iu - 1) * cp.coeff(iu - 1, iu);
      if (!(q >= 0.0)) {
            exshift_adj += Tadj.coeff(iu, iu) + Tadj.coeff(iu - 1, iu - 1);
            return;
      }
      const bool p_nonnegative = (p >= 0.0);
      const double z = std::sqrt(std::abs(q));
      Eigen::JacobiRotation<double> rot;
      if (p_nonnegative) {
            rot.makeGivens(p + z, cp.coeff(iu, iu - 1));
      } else {
            rot.makeGivens(p - z, cp.coeff(iu, iu - 1));
      }
      //// (the 2 x 2 after the exshift adds and the left rotation: rows iu-1, iu of the columns' input)
      map_22n inter(s.small + 10);
      inter = cp.block(iu - 1, iu - 1, 2, 2);
      inter.coeffRef(1, 1) += exshift_before;
      inter.coeffRef(0, 0) += exshift_before;
      inter.applyOnTheLeft(0, 1, rot.adjoint());
      const long k = iu - 1;
      const long width = K - k;
      const long rows = iu + 1;
      double padj[4] = {0.0, 0.0, 0.0, 0.0};
      double eadj = 0.0;
      double mid[4] = {0.0, 0.0, 0.0, 0.0};
      const double a00 = cp.coeff(iu - 1, iu - 1);
      const double a11 = cp.coeff(iu, iu);
      const double a10 = cp.coeff(iu, iu - 1);
      const double a01 = cp.coeff(iu - 1, iu);
      //// (cut PE1: pure-A1 Stan rev callbacks on doubles for Givens right/left apply and makeGivens, zero
      ////  nested_rev_autodiff. Original nested_rev_autodiff passes preserved below)
      if constexpr (true) {
            const double rc = rot.c();
            const double rs = rot.s();
            double d_c = 0.0;
            double d_s = 0.0;
            if (s.with_vectors) {
                  map_n Uw(s.Uw, K, K);
                  map_n Uadj(s.Uadj, K, K);
                  Uw.applyOnTheRight(iu - 1, iu, rot.adjoint());
                  for (long i = 0; i < K; i++) {
                        const double u0 = Uw.coeff(i, k);
                        const double u1 = Uw.coeff(i, k + 1);
                        const double y0 = Uadj.coeff(i, k);
                        const double y1 = Uadj.coeff(i, k + 1);
                        Uadj.coeffRef(i, k) = rc * y0 + rs * y1;
                        Uadj.coeffRef(i, k + 1) = -rs * y0 + rc * y1;
                        d_c += u0 * y0 + u1 * y1;
                        d_s += -u1 * y0 + u0 * y1;
                  }
            }
            for (long i = 0; i < rows; i++) {
                  const double c0 = (i >= k) ? inter.coeff(i - k, 0) : cp.coeff(i, k);
                  const double c1 = (i >= k) ? inter.coeff(i - k, 1) : cp.coeff(i, k + 1);
                  const double y0 = (i == iu) ? 0.0 : Tadj.coeff(i, k);
                  const double y1 = Tadj.coeff(i, k + 1);
                  const double out0 = rc * y0 + rs * y1;
                  const double out1 = -rs * y0 + rc * y1;
                  d_c += c0 * y0 + c1 * y1;
                  d_s += -c1 * y0 + c0 * y1;
                  if (i >= k) {
                        mid[(i - k) + 2 * 0] = out0;
                        mid[(i - k) + 2 * 1] = out1;
                  } else {
                        Tadj.coeffRef(i, k) = out0;
                        Tadj.coeffRef(i, k + 1) = out1;
                  }
            }
            for (long col = 0; col < width; col++) {
                  const double r0 = cp.coeff(k, k + col) + ((col == 0) ? exshift_before : 0.0);
                  const double r1 = cp.coeff(k + 1, k + col) + ((col == 1) ? exshift_before : 0.0);
                  const double y0 = (col < 2) ? mid[0 + 2 * col] : Tadj.coeff(k, k + col);
                  const double y1 = (col < 2) ? mid[1 + 2 * col] : Tadj.coeff(k + 1, k + col);
                  const double out0 = rc * y0 + rs * y1;
                  const double out1 = -rs * y0 + rc * y1;
                  d_c += r0 * y0 + r1 * y1;
                  d_s += -r1 * y0 + r0 * y1;
                  Tadj.coeffRef(k, k + col) = out0;
                  Tadj.coeffRef(k + 1, k + col) = out1;
                  if (col == 0) eadj += out0;
                  if (col == 1) eadj += out1;
            }
            const double gp = p_nonnegative ? (p + z) : (p - z);
            const double gq = a10;
            double d_gp = 0.0;
            double d_gq = 0.0;
            if (gq != 0.0 && gp != 0.0) {
                  if (std::abs(gp) > std::abs(gq)) {
                        const double t = gq / gp;
                        double u = std::sqrt(1.0 + t * t);
                        if (gp < 0.0) u = -u;
                        const double c_val = 1.0 / u;
                        double d_t = -d_s * c_val;
                        const double d_c_tot = d_c - d_s * t;
                        const double d_u = -d_c_tot / (u * u);
                        d_t += d_u * t / u;
                        d_gq = d_t / gp;
                        d_gp = -d_t * gq / (gp * gp);
                  } else {
                        const double t = gp / gq;
                        double u = std::sqrt(1.0 + t * t);
                        if (gq < 0.0) u = -u;
                        const double s_val = -1.0 / u;
                        double d_t = -d_c * s_val;
                        const double d_s_tot = d_s - d_c * t;
                        const double d_u = d_s_tot / (u * u);
                        d_t += d_u * t / u;
                        d_gp = d_t / gq;
                        d_gq = -d_t * gp / (gq * gq);
                  }
            }
            const double d_z = p_nonnegative ? d_gp : -d_gp;
            const double d_q = (z != 0.0) ? (d_z / (2.0 * z)) : 0.0;
            const double d_p = d_gp + 2.0 * p * d_q;
            padj[0] = 0.5 * d_p;
            padj[1] = -0.5 * d_p;
            padj[2] = d_gq + d_q * a01;
            padj[3] = d_q * a10;
            Tadj.coeffRef(iu - 1, iu - 1) += padj[0];
            Tadj.coeffRef(iu, iu) += padj[1];
            Tadj.coeffRef(iu, iu - 1) += padj[2];
            Tadj.coeffRef(iu - 1, iu) += padj[3];
            exshift_adj += eadj;
            return;
      }
      //// (the rotation, Eigen's own makeGivens of RealSchur.h 375-381, from the four input vars)
      auto rotation_of = [&](const var& b00, const var& b11, const var& b10, const var& b01) {
            using stan::math::abs;
            using stan::math::sqrt;
            const var pv = 0.5 * (b00 - b11);
            const var qv = pv * pv + b10 * b01;
            const var zv = sqrt(abs(qv));
            Eigen::JacobiRotation<var> rv;
            if (p_nonnegative) {
                  rv.makeGivens(pv + zv, b10);
            } else {
                  rv.makeGivens(pv - zv, b10);
            }
            return rv;
      };
      if (s.with_vectors) {
            map_n Uw(s.Uw, K, K);
            map_n Uadj(s.Uadj, K, K);
            Uw.applyOnTheRight(iu - 1, iu, rot.adjoint());
            for (long r0 = 0; r0 < K; r0 += chunk) {
                  const long nr = std::min(chunk, K - r0);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  var b00(a00);
                  var b11(a11);
                  var b10(a10);
                  var b01(a01);
                  for (long c = 0; c < 2; c++) {
                        for (long i = 0; i < nr; i++) {
                              new (s.blk_in + i + nr * c) var(Uw.coeff(r0 + i, k + c));
                              s.blk_w[i + nr * c] = s.blk_in[i + nr * c];
                        }
                  }
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        const Eigen::JacobiRotation<var> rv = rotation_of(b00, b11, b10, b01);
                        map_v Uv(s.blk_w, nr, 2);
                        Uv.applyOnTheRight(0, 1, rv);
                        return var(0.0);
                  });
                  for (long c = 0; c < 2; c++) {
                        for (long i = 0; i < nr; i++) s.blk_w[i + nr * c].vi_->adj_ += Uadj.coeff(r0 + i, k + c);
                  }
                  stan::math::grad();
                  for (long c = 0; c < 2; c++) {
                        for (long i = 0; i < nr; i++) Uadj.coeffRef(r0 + i, k + c) = s.blk_in[i + nr * c].adj();
                  }
                  padj[0] += b00.adj();
                  padj[1] += b11.adj();
                  padj[2] += b10.adj();
                  padj[3] += b01.adj();
            }
      }
      //// (T's columns: m_matT.topRows(iu + 1).applyOnTheRight(iu - 1, iu, rot), then m_matT(iu, iu - 1) = 0)
      for (long r0 = 0; r0 < rows; r0 += chunk) {
            const long nr = std::min(chunk, rows - r0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            var b00(a00);
            var b11(a11);
            var b10(a10);
            var b01(a01);
            for (long c = 0; c < 2; c++) {
                  for (long i = 0; i < nr; i++) {
                        const long row = r0 + i;
                        new (s.blk_in + i + nr * c) var((row >= k) ? inter.coeff(row - k, c) : cp.coeff(row, k + c));
                        s.blk_w[i + nr * c] = s.blk_in[i + nr * c];
                  }
            }
            (void)::nico::chunked_var::stans_own_body([&]() -> var {
                  const Eigen::JacobiRotation<var> rv = rotation_of(b00, b11, b10, b01);
                  map_v Cv(s.blk_w, nr, 2);
                  Cv.applyOnTheRight(0, 1, rv);
                  return var(0.0);
            });
            for (long c = 0; c < 2; c++) {
                  for (long i = 0; i < nr; i++) {
                        const long row = r0 + i;
                        if (row == iu && c == 0) continue;
                        s.blk_w[i + nr * c].vi_->adj_ += Tadj.coeff(row, k + c);
                  }
            }
            stan::math::grad();
            for (long c = 0; c < 2; c++) {
                  for (long i = 0; i < nr; i++) {
                        const long row = r0 + i;
                        if (row >= k) {
                              mid[(row - k) + 2 * c] = s.blk_in[i + nr * c].adj();
                        } else {
                              Tadj.coeffRef(row, k + c) = s.blk_in[i + nr * c].adj();
                        }
                  }
            }
            padj[0] += b00.adj();
            padj[1] += b11.adj();
            padj[2] += b10.adj();
            padj[3] += b01.adj();
      }
      //// (T's rows: m_matT(iu, iu) += exshift; m_matT(iu - 1, iu - 1) += exshift; then
      ////  m_matT.rightCols(size - iu + 1).applyOnTheLeft(iu - 1, iu, rot.adjoint()))
      for (long c0 = 0; c0 < width; c0 += chunk) {
            const long nc = std::min(chunk, width - c0);
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            var b00(a00);
            var b11(a11);
            var b10(a10);
            var b01(a01);
            var e(exshift_before);
            for (long c = 0; c < nc; c++) {
                  for (long i = 0; i < 2; i++) {
                        new (s.blk_in + i + 2 * c) var(cp.coeff(k + i, k + c0 + c));
                        s.blk_w[i + 2 * c] = s.blk_in[i + 2 * c];
                  }
            }
            (void)::nico::chunked_var::stans_own_body([&]() -> var {
                  const Eigen::JacobiRotation<var> rv = rotation_of(b00, b11, b10, b01);
                  map_v Rv(s.blk_w, 2, nc);
                  if (c0 <= 1 && 1 < c0 + nc) Rv.coeffRef(1, 1 - c0) += e;
                  if (c0 == 0) Rv.coeffRef(0, 0) += e;
                  Rv.applyOnTheLeft(0, 1, rv.adjoint());
                  return var(0.0);
            });
            for (long c = 0; c < nc; c++) {
                  const long col = c0 + c;
                  for (long i = 0; i < 2; i++) {
                        s.blk_w[i + 2 * c].vi_->adj_ += (col < 2) ? mid[i + 2 * col] : Tadj.coeff(k + i, k + col);
                  }
            }
            stan::math::grad();
            for (long c = 0; c < nc; c++) {
                  for (long i = 0; i < 2; i++) Tadj.coeffRef(k + i, k + c0 + c) = s.blk_in[i + 2 * c].adj();
            }
            padj[0] += b00.adj();
            padj[1] += b11.adj();
            padj[2] += b10.adj();
            padj[3] += b01.adj();
            eadj += e.adj();
      }
      Tadj.coeffRef(iu - 1, iu - 1) += padj[0];
      Tadj.coeffRef(iu, iu) += padj[1];
      Tadj.coeffRef(iu, iu - 1) += padj[2];
      Tadj.coeffRef(iu - 1, iu) += padj[3];
      exshift_adj += eadj;

}
//// (the real Schur loop from its last step to its first; Tadj then holds the adjoints of m_hess.matrixH(), Uw holds
////  m_hess.matrixQ() and Uadj its adjoints)
inline void reverse_of_the_real_schur(pseudo_eigen_run_by_steps& s) {

      const long K = s.K;
      map_n Tadj(s.Tadj, K, K);
      double exshift_adj = 0.0;
      for (long e = s.n_events - 1; e >= 0; e--) {
            const double* const ev = s.ev + 5 * e;
            const int type = static_cast<int>(ev[0]);
            const long iu = static_cast<long>(ev[1]);
            const long il = static_cast<long>(ev[2]);
            const long iter = static_cast<long>(ev[3]);
            const double exshift_before = ev[4];
            if (type == 1) {
                  //// (m_matT(iu, iu) = m_matT(iu, iu) + exshift; m_matT(iu, iu - 1) = 0)
                  exshift_adj += Tadj.coeff(iu, iu);
                  if (iu > 0) Tadj.coeffRef(iu, iu - 1) = 0.0;
            } else if (type == 2) {
                  reverse_of_a_split(s, s.cp[e], iu, exshift_before, exshift_adj);
            } else {
                  reverse_of_a_francis_step(s, s.cp[e], iu, il, iter, exshift_before, exshift_adj);
            }
      }

}
//// (U = matrixQ(): its (K - 1) x (K - 1) block, Q = H_0 H_1 ... H_(K-2), undone from H_0 (the last applied) to
////  H_(K-2), each H_k applied again to Q's bottom right corner (its own inverse), its pass a chunk of columns at a time:
////  Eigen's own applyHouseholderOnTheLeft of evalTo, HouseholderSequence.h 326-334)
inline void reverse_of_the_hessenberg_Q(pseudo_eigen_run_by_steps& s) {

      const long K = s.K;
      const long M = K - 1;
      const long chunk = s.chunk;
      map_n Q(s.Qn, M, M);
      map_n Qa(s.Qa, M, M);
      const map_n Uw(s.Uw, K, K);
      const map_n Uadj(s.Uadj, K, K);
      map_n P(s.P, K, K);
      map_n Padj(s.Padj, K, K);
      Q = Uw.block(1, 1, M, M);
      Qa = Uadj.block(1, 1, M, M);
      //// (cut PE1: pure-A1 double BLAS2 Householder reverse in reverse_of_the_hessenberg_Q reusing s.wsn and s.wsv,
      ////  zero nested_rev_autodiff. Original nested_rev_autodiff loop preserved below)
      if constexpr (true) {
            for (long k = 0; k < M; k++) {
                  const long cs = M - k;
                  double* const ess_numbers = (cs > 1) ? &P.coeffRef(k + 2, k) : s.wsn;
                  const map_cn essn(ess_numbers, cs - 1);
                  const double hk = s.h[k];
                  Q.bottomRightCorner(cs, cs).applyHouseholderOnTheLeft(essn, hk, s.wsn);
                  if (cs == 1) {
                        s.h_adj[k] -= Q.coeff(k, k) * Qa.coeff(k, k);
                        Qa.coeffRef(k, k) *= (1.0 - hk);
                  } else if (hk != 0.0) {
                        const auto B = Q.bottomRightCorner(cs, cs);
                        auto Ba = Qa.bottomRightCorner(cs, cs);
                        Eigen::Map<Eigen::Matrix<double, 1, -1>> tmp_v(s.wsn, cs);
                        Eigen::Map<Eigen::Matrix<double, 1, -1>> g_v(reinterpret_cast<double*>(s.wsv), cs);
                        tmp_v.noalias() = essn.transpose() * B.bottomRows(cs - 1);
                        tmp_v += B.row(0);
                        g_v.noalias() = essn.transpose() * Ba.bottomRows(cs - 1);
                        g_v += Ba.row(0);
                        s.h_adj[k] -= tmp_v.dot(g_v);
                        Padj.block(k + 2, k, cs - 1, 1).noalias() -= hk * (B.bottomRows(cs - 1) * g_v.transpose());
                        Padj.block(k + 2, k, cs - 1, 1).noalias() -= hk * (Ba.bottomRows(cs - 1) * tmp_v.transpose());
                        Ba.row(0) -= hk * g_v;
                        Ba.bottomRows(cs - 1).noalias() -= hk * essn * g_v;
                  }
            }
            return;
      }
      for (long k = 0; k < M; k++) {
            const long cs = M - k;
            double* const ess_numbers = (cs > 1) ? &P.coeffRef(k + 2, k) : s.wsn;
            const map_cn essn(ess_numbers, cs - 1);
            Q.bottomRightCorner(cs, cs).applyHouseholderOnTheLeft(essn, s.h[k], s.wsn);
            for (long c0 = 0; c0 < cs; c0 += chunk) {
                  const long nc = std::min(chunk, cs - c0);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long j = 0; j < cs - 1; j++) new (s.xin + j) var(essn.coeff(j));
                  var hv(s.h[k]);
                  for (long c = 0; c < nc; c++) {
                        for (long i = 0; i < cs; i++) {
                              new (s.blk_in + i + cs * c) var(Q.coeff(k + i, k + c0 + c));
                              s.blk_w[i + cs * c] = s.blk_in[i + cs * c];
                        }
                  }
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        const map_cv ev(s.xin, cs - 1);
                        map_v B(s.blk_w, cs, nc);
                        B.applyHouseholderOnTheLeft(ev, hv, s.wsv);
                        return var(0.0);
                  });
                  for (long c = 0; c < nc; c++) {
                        for (long i = 0; i < cs; i++) s.blk_w[i + cs * c].vi_->adj_ += Qa.coeff(k + i, k + c0 + c);
                  }
                  stan::math::grad();
                  for (long c = 0; c < nc; c++) {
                        for (long i = 0; i < cs; i++) Qa.coeffRef(k + i, k + c0 + c) = s.blk_in[i + cs * c].adj();
                  }
                  for (long j = 0; j < cs - 1; j++) Padj.coeffRef(k + 2 + j, k) += s.xin[j].adj();
                  s.h_adj[k] += hv.adj();
            }
      }

}
//// (the Hessenberg reduction, HessenbergDecomposition::_compute, from its last column to its first: for column i, the
////  right application undone in numbers then its passes a chunk of rows at a time, the left application undone then
////  its passes a chunk of columns at a time; each pass makes the reflector again from the column's kept input with
////  Eigen's own makeHouseholderInPlace; its outputs (beta, the essential part, h) seeded in the first pass)
inline void reverse_of_the_hessenberg(pseudo_eigen_run_by_steps& s) {

      const long K = s.K;
      const long chunk = s.chunk;
      map_n P(s.Pw, K, K);
      map_n Padj(s.Padj, K, K);
      const map_n X(s.X, K, K);
      P = map_n(s.P, K, K);
      //// (cut PE1: pure-A1 double BLAS2 Householder and makeHouseholder reverse in reverse_of_the_hessenberg reusing
      ////  s.wsn, s.wsv, s.xin, zero nested_rev_autodiff. Original nested_rev_autodiff loop preserved below)
      if constexpr (true) {
            const double tol = (std::numeric_limits<double>::min)();
            double* const d_ess_buf = reinterpret_cast<double*>(s.xin);
            for (long i = K - 2; i >= 0; i--) {
                  const long rs = K - i - 1;
                  const double hh = s.h[i];
                  for (long j = 0; j < rs; j++) {
                        s.xb[j] = X.coeff(i + 1 + j, i);
                        s.xadj[j] = 0.0;
                  }
                  double* const ess_numbers = (rs > 1) ? &P.coeffRef(i + 2, i) : s.wsn;
                  const map_cn essn(ess_numbers, rs - 1);
                  double d_hh = s.h_adj[i];
                  const double d_beta = Padj.coeff(i + 1, i);
                  for (long j = 0; j < rs - 1; j++) d_ess_buf[j] = Padj.coeff(i + 2 + j, i);
                  Eigen::Map<Eigen::Matrix<double, -1, 1>> d_ess_v(d_ess_buf, rs - 1);
                  P.rightCols(rs).applyHouseholderOnTheRight(essn, hh, s.wsn);
                  if (rs == 1) {
                        d_hh -= P.col(i + 1).dot(Padj.col(i + 1));
                        Padj.col(i + 1) *= (1.0 - hh);
                  } else if (hh != 0.0) {
                        const auto B = P.rightCols(rs);
                        auto Ba = Padj.rightCols(rs);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> tmp_c(s.wsn, K);
                        Eigen::Map<Eigen::Matrix<double, -1, 1>> g_c(reinterpret_cast<double*>(s.wsv), K);
                        tmp_c.noalias() = B.rightCols(rs - 1) * essn;
                        tmp_c += B.col(0);
                        g_c.noalias() = Ba.rightCols(rs - 1) * essn;
                        g_c += Ba.col(0);
                        d_hh -= tmp_c.dot(g_c);
                        d_ess_v.noalias() -= hh * (B.rightCols(rs - 1).transpose() * g_c);
                        d_ess_v.noalias() -= hh * (Ba.rightCols(rs - 1).transpose() * tmp_c);
                        Ba.col(0) -= hh * g_c;
                        Ba.rightCols(rs - 1).noalias() -= hh * g_c * essn.transpose();
                  }
                  P.bottomRightCorner(rs, rs).applyHouseholderOnTheLeft(essn, hh, s.wsn);
                  if (rs == 1) {
                        d_hh -= P.coeff(i + 1, i + 1) * Padj.coeff(i + 1, i + 1);
                        Padj.coeffRef(i + 1, i + 1) *= (1.0 - hh);
                  } else if (hh != 0.0) {
                        const auto BL = P.bottomRightCorner(rs, rs);
                        auto BLa = Padj.bottomRightCorner(rs, rs);
                        Eigen::Map<Eigen::Matrix<double, 1, -1>> tmp_r(s.wsn, rs);
                        Eigen::Map<Eigen::Matrix<double, 1, -1>> g_r(reinterpret_cast<double*>(s.wsv), rs);
                        tmp_r.noalias() = essn.transpose() * BL.bottomRows(rs - 1);
                        tmp_r += BL.row(0);
                        g_r.noalias() = essn.transpose() * BLa.bottomRows(rs - 1);
                        g_r += BLa.row(0);
                        d_hh -= tmp_r.dot(g_r);
                        d_ess_v.noalias() -= hh * (BL.bottomRows(rs - 1) * g_r.transpose());
                        d_ess_v.noalias() -= hh * (BLa.bottomRows(rs - 1) * tmp_r.transpose());
                        BLa.row(0) -= hh * g_r;
                        BLa.bottomRows(rs - 1).noalias() -= hh * essn * g_r;
                  }
                  double tail_sq = 0.0;
                  for (long j = 1; j < rs; j++) tail_sq += s.xb[j] * s.xb[j];
                  if (rs == 1 || tail_sq <= tol) {
                        s.xadj[0] = d_beta;
                  } else {
                        const double c0 = s.xb[0];
                        const double beta = P.coeff(i + 1, i);
                        const double inv_denom = 1.0 / (c0 - beta);
                        double d_denom = 0.0;
                        for (long j = 0; j < rs - 1; j++) d_denom -= d_ess_buf[j] * essn.coeff(j) * inv_denom;
                        const double d_c0_total = (-d_hh / beta) + d_denom;
                        const double d_beta_total = d_beta + d_hh * c0 / (beta * beta) - d_denom;
                        const double d_beta_over_beta = d_beta_total / beta;
                        s.xadj[0] = d_c0_total + d_beta_over_beta * c0;
                        for (long j = 0; j < rs - 1; j++) {
                              s.xadj[j + 1] = d_ess_buf[j] * inv_denom + d_beta_over_beta * s.xb[j + 1];
                        }
                  }
                  for (long j = 0; j < rs; j++) {
                        P.coeffRef(i + 1 + j, i) = s.xb[j];
                        Padj.coeffRef(i + 1 + j, i) = s.xadj[j];
                  }
            }
            return;
      }
      for (long i = K - 2; i >= 0; --i) {
            const long rs = K - i - 1;
            const double hh = s.h[i];
            for (long j = 0; j < rs; j++) {
                  s.xb[j] = X.coeff(i + 1 + j, i);
                  s.xadj[j] = 0.0;
            }
            double* const ess_numbers = (rs > 1) ? &P.coeffRef(i + 2, i) : s.wsn;
            const map_cn essn(ess_numbers, rs - 1);
            //// (A = A H': undone, then its passes)
            P.rightCols(rs).applyHouseholderOnTheRight(essn, hh, s.wsn);
            for (long r0 = 0; r0 < K; r0 += chunk) {
                  const long nr = std::min(chunk, K - r0);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long j = 0; j < rs; j++) {
                        new (s.xin + j) var(s.xb[j]);
                        s.xw[j] = s.xin[j];
                  }
                  for (long c = 0; c < rs; c++) {
                        for (long r = 0; r < nr; r++) {
                              new (s.blk_in + r + nr * c) var(P.coeff(r0 + r, i + 1 + c));
                              s.blk_w[r + nr * c] = s.blk_in[r + nr * c];
                        }
                  }
                  var hv;
                  var bv;
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        map_cv x(s.xw, rs);
                        x.makeHouseholderInPlace(hv, bv);
                        map_v B(s.blk_w, nr, rs);
                        B.applyHouseholderOnTheRight(x.tail(rs - 1), hv, s.wsv);
                        return var(0.0);
                  });
                  for (long c = 0; c < rs; c++) {
                        for (long r = 0; r < nr; r++) s.blk_w[r + nr * c].vi_->adj_ += Padj.coeff(r0 + r, i + 1 + c);
                  }
                  if (r0 == 0) {
                        bv.vi_->adj_ += Padj.coeff(i + 1, i);
                        for (long j = 1; j < rs; j++) s.xw[j].vi_->adj_ += Padj.coeff(i + 1 + j, i);
                        hv.vi_->adj_ += s.h_adj[i];
                  }
                  stan::math::grad();
                  for (long c = 0; c < rs; c++) {
                        for (long r = 0; r < nr; r++) Padj.coeffRef(r0 + r, i + 1 + c) = s.blk_in[r + nr * c].adj();
                  }
                  for (long j = 0; j < rs; j++) s.xadj[j] += s.xin[j].adj();
            }
            //// (A = H A: undone, then its passes)
            P.bottomRightCorner(rs, rs).applyHouseholderOnTheLeft(essn, hh, s.wsn);
            for (long c0 = 0; c0 < rs; c0 += chunk) {
                  const long nc = std::min(chunk, rs - c0);
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  for (long j = 0; j < rs; j++) {
                        new (s.xin + j) var(s.xb[j]);
                        s.xw[j] = s.xin[j];
                  }
                  for (long c = 0; c < nc; c++) {
                        for (long r = 0; r < rs; r++) {
                              new (s.blk_in + r + rs * c) var(P.coeff(i + 1 + r, i + 1 + c0 + c));
                              s.blk_w[r + rs * c] = s.blk_in[r + rs * c];
                        }
                  }
                  var hv;
                  var bv;
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        map_cv x(s.xw, rs);
                        x.makeHouseholderInPlace(hv, bv);
                        map_v B(s.blk_w, rs, nc);
                        B.applyHouseholderOnTheLeft(x.tail(rs - 1), hv, s.wsv);
                        return var(0.0);
                  });
                  for (long c = 0; c < nc; c++) {
                        for (long r = 0; r < rs; r++) {
                              s.blk_w[r + rs * c].vi_->adj_ += Padj.coeff(i + 1 + r, i + 1 + c0 + c);
                        }
                  }
                  stan::math::grad();
                  for (long c = 0; c < nc; c++) {
                        for (long r = 0; r < rs; r++) Padj.coeffRef(i + 1 + r, i + 1 + c0 + c) = s.blk_in[r + rs * c].adj();
                  }
                  for (long j = 0; j < rs; j++) s.xadj[j] += s.xin[j].adj();
            }
            //// (the column's input and its adjoints, below its diagonal)
            for (long j = 0; j < rs; j++) {
                  P.coeffRef(i + 1 + j, i) = s.xb[j];
                  Padj.coeffRef(i + 1 + j, i) = s.xadj[j];
            }
      }

}
//// (the eigenvalues' adjoints into the Schur form's, EigenSolver.h 397-441: a real one is m_matT(i, i) itself, a pair
////  one pass of its four entries)
inline void reverse_of_the_eigenvalues(pseudo_eigen_run_by_steps& s) {

      const long K = s.K;
      const map_n Ts(s.Ts, K, K);
      map_n Tsadj(s.Tsadj, K, K);
      long i = 0;
      while (i < K) {
            if (i == K - 1 || Ts.coeff(i + 1, i) == 0.0) {
                  Tsadj.coeffRef(i, i) += s.er_adj[i];
                  ++i;
            } else {
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  var a(Ts.coeff(i, i));
                  var b(Ts.coeff(i, i + 1));
                  var c(Ts.coeff(i + 1, i));
                  var d(Ts.coeff(i + 1, i + 1));
                  var re0;
                  var re1;
                  var im0;
                  var im1;
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        using stan::math::abs;
                        using stan::math::sqrt;
                        const var p = 0.5 * (a - d);
                        var z;
                        {
                              var t0 = c;
                              var t1 = b;
                              const var maxval = maxi<var>(abs(p), maxi<var>(abs(t0), abs(t1)));
                              t0 /= maxval;
                              t1 /= maxval;
                              const var p0 = p / maxval;
                              z = maxval * sqrt(abs(p0 * p0 + t0 * t1));
                        }
                        re0 = d + p;
                        im0 = z;
                        re1 = d + p;
                        im1 = -z;
                        return var(0.0);
                  });
                  re0.vi_->adj_ += s.er_adj[i];
                  re1.vi_->adj_ += s.er_adj[i + 1];
                  im0.vi_->adj_ += s.ei_adj[i];
                  im1.vi_->adj_ += s.ei_adj[i + 1];
                  stan::math::grad();
                  Tsadj.coeffRef(i, i) += a.adj();
                  Tsadj.coeffRef(i, i + 1) += b.adj();
                  Tsadj.coeffRef(i + 1, i) += c.adj();
                  Tsadj.coeffRef(i + 1, i + 1) += d.adj();
                  i += 2;
            }
      }

}
//// (Stan's own reverse of `m_matT.col(n).tail(size - i) /= t` with t = abs(y(i)) (or maxi of two): rows i..n of the
////  columns, their values given back as they were before the division; operator_division.hpp and abs.hpp on numbers)
inline void reverse_of_the_overflow_scale(const long i,
                                          const long n,
                                          const double t,
                                          double* yc1,
                                          double* ya1,
                                          double* yc2,
                                          double* ya2) {

      double tadj = 0.0;
      for (long j = i; j <= n; j++) {
            const double pre1 = yc1[j] * t;
            tadj -= ya1[j] * pre1 / (t * t);
            ya1[j] = ya1[j] / t;
            yc1[j] = pre1;
            if (yc2 != nullptr) {
                  const double pre2 = yc2[j] * t;
                  tadj -= ya2[j] * pre2 / (t * t);
                  ya2[j] = ya2[j] / t;
                  yc2[j] = pre2;
            }
      }
      auto sign_of = [](const double x) { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); };
      if (yc2 == nullptr || !(std::abs(yc1[i]) < std::abs(yc2[i]))) {
            ya1[i] += sign_of(yc1[i]) * tadj;
      } else {
            ya2[i] += sign_of(yc2[i]) * tadj;
      }

}
//// (the back substitution of a real eigenvalue n, from its first row to its last: each step i (or pair i, i+1) the
////  overflow scale undone, one pass of its few scalars, then Stan's own reverse of its dot products on numbers)
inline void reverse_of_a_real_vector(pseudo_eigen_run_by_steps& s,
                                     const long n) {

      const long K = s.K;
      const double eps = std::numeric_limits<double>::epsilon();
      const map_n Ts(s.Ts, K, K);
      map_n Tsadj(s.Tsadj, K, K);
      const map_n Yadj(s.Yadj, K, K);
      double* const yc = s.y1;
      double* const ya = s.ya1;
      for (long j = 0; j < K; j++) {
            yc[j] = Ts.coeff(j, n);
            ya[j] = (j <= n) ? Yadj.coeff(j, n) : 0.0;
      }
      real_vector_in_numbers(Ts, s.er, s.ei, s.norm, n, yc, s.l_before, s.scaled);
      for (long i = 0; i < n;) {
            const bool pair = (s.ei[i] != 0.0);
            const long top = pair ? i + 1 : i;
            const long l = s.l_before[top];
            const long len = n - l + 1;
            if (s.scaled[i] > 0.0) reverse_of_the_overflow_scale(i, n, s.scaled[i], yc, ya, nullptr, nullptr);
            const double r = Ts.row(i).segment(l, len).dot(map_cn(yc + l, len).transpose());
            const double r1 = pair ? Ts.row(i + 1).segment(l, len).dot(map_cn(yc + l, len).transpose()) : 0.0;
            double r_adj = 0.0;
            double r1_adj = 0.0;
            //// (cut PE1: pure-A1 double reverse of back-substitution step in reverse_of_a_real_vector, zero
            ////  nested_rev_autodiff. Original nested_rev_autodiff block preserved below)
            if constexpr (true) {
                  const double pv = s.er[n];
                  const double tii = Ts.coeff(i, i);
                  const double w = tii - pv;
                  if (!pair) {
                        const double d_out0 = ya[i];
                        if (w != 0.0) {
                              r_adj = -d_out0 / w;
                              const double d_w = d_out0 * r / (w * w);
                              Tsadj.coeffRef(i, i) += d_w;
                              s.er_adj[n] -= d_w;
                        } else {
                              const double denom = eps * s.norm;
                              r_adj = -d_out0 / denom;
                              s.norm_adj_ += d_out0 * r * eps / (denom * denom);
                        }
                  } else {
                        const double t11 = Ts.coeff(i + 1, i + 1);
                        const double x = Ts.coeff(i, i + 1);
                        const double yy = Ts.coeff(i + 1, i);
                        const double lastw = t11 - pv;
                        const double d_ep = s.er[i] - pv;
                        const double ei = s.ei[i];
                        const double denom = d_ep * d_ep + ei * ei;
                        const double t = (x * r1 - lastw * r) / denom;
                        const double d_out1 = ya[i + 1];
                        double d_t = ya[i];
                        double d_w = 0.0;
                        double d_lastw = 0.0;
                        double d_x = 0.0;
                        double d_yy = 0.0;
                        if (std::abs(x) > std::abs(lastw)) {
                              const double out1 = (-r - w * t) / x;
                              d_t -= d_out1 * w / x;
                              r_adj = -d_out1 / x;
                              d_w = -d_out1 * t / x;
                              d_x = -d_out1 * out1 / x;
                        } else {
                              const double out1 = (-r1 - yy * t) / lastw;
                              d_t -= d_out1 * yy / lastw;
                              r1_adj = -d_out1 / lastw;
                              d_yy = -d_out1 * t / lastw;
                              d_lastw = -d_out1 * out1 / lastw;
                        }
                        d_x += d_t * r1 / denom;
                        r1_adj += d_t * x / denom;
                        d_lastw -= d_t * r / denom;
                        r_adj -= d_t * lastw / denom;
                        const double d_denom = -d_t * t / denom;
                        Tsadj.coeffRef(i, i) += d_w;
                        Tsadj.coeffRef(i + 1, i + 1) += d_lastw;
                        Tsadj.coeffRef(i, i + 1) += d_x;
                        Tsadj.coeffRef(i + 1, i) += d_yy;
                        s.er_adj[i] += 2.0 * d_ep * d_denom;
                        s.ei_adj[i] += 2.0 * ei * d_denom;
                        s.er_adj[n] += -d_w - d_lastw - 2.0 * d_ep * d_denom;
                  }
            }
            if constexpr (false)
            {
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  var rv(r);
                  var r1v(r1);
                  var tii(Ts.coeff(i, i));
                  var pv(s.er[n]);
                  var nv(s.norm);
                  var t11(pair ? Ts.coeff(i + 1, i + 1) : 0.0);
                  var x(pair ? Ts.coeff(i, i + 1) : 0.0);
                  var yy(pair ? Ts.coeff(i + 1, i) : 0.0);
                  var er(s.er[i]);
                  var ei(s.ei[i]);
                  var out0;
                  var out1;
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        using stan::math::abs;
                        if (!pair) {
                              const var w = tii - pv;
                              if (w != 0.0) {
                                    out0 = -rv / w;
                              } else {
                                    out0 = -rv / (eps * nv);
                              }
                        } else {
                              const var lastw = t11 - pv;
                              const var lastr = r1v;
                              const var w = tii - pv;
                              const var denom = (er - pv) * (er - pv) + ei * ei;
                              const var t = (x * lastr - lastw * rv) / denom;
                              out0 = t;
                              if (abs(x) > abs(lastw)) {
                                    out1 = (-rv - w * t) / x;
                              } else {
                                    out1 = (-lastr - yy * t) / lastw;
                              }
                        }
                        return var(0.0);
                  });
                  out0.vi_->adj_ += ya[i];
                  if (pair) out1.vi_->adj_ += ya[i + 1];
                  stan::math::grad();
                  r_adj = rv.adj();
                  r1_adj = r1v.adj();
                  Tsadj.coeffRef(i, i) += tii.adj();
                  s.er_adj[n] += pv.adj();
                  s.norm_adj_ += nv.adj();
                  if (pair) {
                        Tsadj.coeffRef(i + 1, i + 1) += t11.adj();
                        Tsadj.coeffRef(i, i + 1) += x.adj();
                        Tsadj.coeffRef(i + 1, i) += yy.adj();
                        s.er_adj[i] += er.adj();
                        s.ei_adj[i] += ei.adj();
                  }
            }
            //// (Stan's own reverse of the dot products, rev/fun/dot_product.hpp)
            for (long j = l; j <= n; j++) {
                  Tsadj.coeffRef(i, j) += r_adj * yc[j];
                  if (pair) Tsadj.coeffRef(i + 1, j) += r1_adj * yc[j];
            }
            for (long j = l; j <= n; j++) {
                  ya[j] += r_adj * Ts.coeff(i, j);
                  if (pair) ya[j] += r1_adj * Ts.coeff(i + 1, j);
            }
            ya[i] = 0.0;
            if (pair) ya[i + 1] = 0.0;
            i = top + 1;
      }

}
//// (the back substitution of the complex pair n - 1, n: as the real one, with its two columns, then the pass of its
////  first two entries)
inline void reverse_of_a_complex_vector(pseudo_eigen_run_by_steps& s,
                                        const long n) {

      using cvar = std::complex<var>;
      const long K = s.K;
      const double eps = std::numeric_limits<double>::epsilon();
      const map_n Ts(s.Ts, K, K);
      map_n Tsadj(s.Tsadj, K, K);
      const map_n Yadj(s.Yadj, K, K);
      double* const yc1 = s.y1;
      double* const yc2 = s.y2;
      double* const ya1 = s.ya1;
      double* const ya2 = s.ya2;
      for (long j = 0; j < K; j++) {
            yc1[j] = Ts.coeff(j, n - 1);
            yc2[j] = Ts.coeff(j, n);
            ya1[j] = (j <= n) ? Yadj.coeff(j, n - 1) : 0.0;
            ya2[j] = (j <= n) ? Yadj.coeff(j, n) : 0.0;
      }
      complex_vector_in_numbers(Ts, s.er, s.ei, s.norm, n, yc1, yc2, s.l_before, s.scaled);
      for (long i = 0; i < n - 1;) {
            const bool pair = (s.ei[i] != 0.0);
            const long top = pair ? i + 1 : i;
            const long l = s.l_before[top];
            const long len = n - l + 1;
            if (s.scaled[i] > 0.0) reverse_of_the_overflow_scale(i, n, s.scaled[i], yc1, ya1, yc2, ya2);
            const map_cn y1v(yc1 + l, len);
            const map_cn y2v(yc2 + l, len);
            const double ra = Ts.row(i).segment(l, len).dot(y1v.transpose());
            const double sa = Ts.row(i).segment(l, len).dot(y2v.transpose());
            const double ra1 = pair ? Ts.row(i + 1).segment(l, len).dot(y1v.transpose()) : 0.0;
            const double sa1 = pair ? Ts.row(i + 1).segment(l, len).dot(y2v.transpose()) : 0.0;
            double ra_adj = 0.0;
            double sa_adj = 0.0;
            double ra1_adj = 0.0;
            double sa1_adj = 0.0;
            //// (cut PE1: pure-A1 double complex-division reverse in reverse_of_a_complex_vector, zero
            ////  nested_rev_autodiff. Original nested_rev_autodiff block preserved below)
            if constexpr (true) {
                  const double pv = s.er[n];
                  const double qv = s.ei[n];
                  const double tii = Ts.coeff(i, i);
                  const double w = tii - pv;
                  if (!pair) {
                        const double ar = -ra;
                        const double ai = -sa;
                        const double br = w;
                        const double bi = qv;
                        const double s_den = br * br + bi * bi;
                        const double cr = (ar * br + ai * bi) / s_den;
                        const double ci = (ai * br - ar * bi) / s_den;
                        const double d_cr = ya1[i];
                        const double d_ci = ya2[i];
                        const double d_ar = (d_cr * br - d_ci * bi) / s_den;
                        const double d_ai = (d_cr * bi + d_ci * br) / s_den;
                        const double d_s = -(d_cr * cr + d_ci * ci) / s_den;
                        const double d_br = (d_cr * ar + d_ci * ai) / s_den + 2.0 * br * d_s;
                        const double d_bi = (d_cr * ai - d_ci * ar) / s_den + 2.0 * bi * d_s;
                        ra_adj = -d_ar;
                        sa_adj = -d_ai;
                        Tsadj.coeffRef(i, i) += d_br;
                        s.er_adj[n] -= d_br;
                        s.ei_adj[n] += d_bi;
                  } else {
                        const double t11 = Ts.coeff(i + 1, i + 1);
                        const double x = Ts.coeff(i, i + 1);
                        const double yy = Ts.coeff(i + 1, i);
                        const double lastw = t11 - pv;
                        const double d_ep = s.er[i] - pv;
                        const double ei = s.ei[i];
                        double vr = d_ep * d_ep + ei * ei - qv * qv;
                        const double vi = d_ep * 2.0 * qv;
                        const bool vr_zero = (vr == 0.0) && (vi == 0.0);
                        if (vr_zero) {
                              vr = eps * s.norm * (std::abs(w) + std::abs(qv) + std::abs(x) + std::abs(yy) + std::abs(lastw));
                        }
                        const double num_r = x * ra1 - lastw * ra + qv * sa;
                        const double num_i = x * sa1 - lastw * sa - qv * ra;
                        const double s_v = vr * vr + vi * vi;
                        const double o1 = (num_r * vr + num_i * vi) / s_v;
                        const double o2 = (num_i * vr - num_r * vi) / s_v;
                        double d_o1 = ya1[i];
                        double d_o2 = ya2[i];
                        const double d_o3 = ya1[i + 1];
                        const double d_o4 = ya2[i + 1];
                        double d_w = 0.0;
                        double d_lastw = 0.0;
                        double d_x = 0.0;
                        double d_yy = 0.0;
                        double d_qv = 0.0;
                        if (std::abs(x) > (std::abs(lastw) + std::abs(qv))) {
                              const double o3 = (-ra - w * o1 + qv * o2) / x;
                              const double o4 = (-sa - w * o2 - qv * o1) / x;
                              ra_adj -= d_o3 / x;
                              sa_adj -= d_o4 / x;
                              d_w -= (d_o3 * o1 + d_o4 * o2) / x;
                              d_qv += (d_o3 * o2 - d_o4 * o1) / x;
                              d_o1 += (-d_o3 * w - d_o4 * qv) / x;
                              d_o2 += (d_o3 * qv - d_o4 * w) / x;
                              d_x -= (d_o3 * o3 + d_o4 * o4) / x;
                        } else {
                              const double c2_ar = -ra1 - yy * o1;
                              const double c2_ai = -sa1 - yy * o2;
                              const double s_lw = lastw * lastw + qv * qv;
                              const double o3 = (c2_ar * lastw + c2_ai * qv) / s_lw;
                              const double o4 = (c2_ai * lastw - c2_ar * qv) / s_lw;
                              const double d_c2r = (d_o3 * lastw - d_o4 * qv) / s_lw;
                              const double d_c2i = (d_o3 * qv + d_o4 * lastw) / s_lw;
                              const double d_slw = -(d_o3 * o3 + d_o4 * o4) / s_lw;
                              d_lastw += (d_o3 * c2_ar + d_o4 * c2_ai) / s_lw + 2.0 * lastw * d_slw;
                              d_qv += (d_o3 * c2_ai - d_o4 * c2_ar) / s_lw + 2.0 * qv * d_slw;
                              ra1_adj -= d_c2r;
                              sa1_adj -= d_c2i;
                              d_yy -= d_c2r * o1 + d_c2i * o2;
                              d_o1 -= d_c2r * yy;
                              d_o2 -= d_c2i * yy;
                        }
                        const double d_nr = (d_o1 * vr - d_o2 * vi) / s_v;
                        const double d_ni = (d_o1 * vi + d_o2 * vr) / s_v;
                        const double d_sv = -(d_o1 * o1 + d_o2 * o2) / s_v;
                        const double d_vr = (d_o1 * num_r + d_o2 * num_i) / s_v + 2.0 * vr * d_sv;
                        const double d_vi = (d_o1 * num_i - d_o2 * num_r) / s_v + 2.0 * vi * d_sv;
                        d_x += d_nr * ra1 + d_ni * sa1;
                        ra1_adj += d_nr * x;
                        sa1_adj += d_ni * x;
                        d_lastw -= d_nr * ra + d_ni * sa;
                        ra_adj += -d_nr * lastw - d_ni * qv;
                        sa_adj += d_nr * qv - d_ni * lastw;
                        d_qv += d_nr * sa - d_ni * ra;
                        double d_dep = 2.0 * qv * d_vi;
                        d_qv += 2.0 * d_ep * d_vi;
                        double d_ei = 0.0;
                        if (vr_zero) {
                              const double sum_abs = std::abs(w) + std::abs(qv) + std::abs(x) + std::abs(yy) + std::abs(lastw);
                              s.norm_adj_ += d_vr * eps * sum_abs;
                              const double k_abs = d_vr * eps * s.norm;
                              d_w += k_abs * (w > 0.0 ? 1.0 : (w < 0.0 ? -1.0 : 0.0));
                              d_qv += k_abs * (qv > 0.0 ? 1.0 : (qv < 0.0 ? -1.0 : 0.0));
                              d_x += k_abs * (x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0));
                              d_yy += k_abs * (yy > 0.0 ? 1.0 : (yy < 0.0 ? -1.0 : 0.0));
                              d_lastw += k_abs * (lastw > 0.0 ? 1.0 : (lastw < 0.0 ? -1.0 : 0.0));
                        } else {
                              d_dep += 2.0 * d_ep * d_vr;
                              d_ei = 2.0 * ei * d_vr;
                              d_qv -= 2.0 * qv * d_vr;
                        }
                        Tsadj.coeffRef(i, i) += d_w;
                        Tsadj.coeffRef(i + 1, i + 1) += d_lastw;
                        Tsadj.coeffRef(i, i + 1) += d_x;
                        Tsadj.coeffRef(i + 1, i) += d_yy;
                        s.er_adj[i] += d_dep;
                        s.ei_adj[i] += d_ei;
                        s.er_adj[n] += -d_w - d_lastw - d_dep;
                        s.ei_adj[n] += d_qv;
                  }
            }
            if constexpr (false)
            {
                  ::nico::auto_chunking::inside_the_engine in_a_chunk;
                  const stan::math::nested_rev_autodiff nested;
                  var rav(ra);
                  var sav(sa);
                  var ra1v(ra1);
                  var sa1v(sa1);
                  var tii(Ts.coeff(i, i));
                  var pv(s.er[n]);
                  var qv(s.ei[n]);
                  var nv(s.norm);
                  var t11(pair ? Ts.coeff(i + 1, i + 1) : 0.0);
                  var x(pair ? Ts.coeff(i, i + 1) : 0.0);
                  var yy(pair ? Ts.coeff(i + 1, i) : 0.0);
                  var er(s.er[i]);
                  var ei(s.ei[i]);
                  var o1;
                  var o2;
                  var o3;
                  var o4;
                  (void)::nico::chunked_var::stans_own_body([&]() -> var {
                        using stan::math::abs;
                        const var w = tii - pv;
                        if (!pair) {
                              const cvar cc = cvar(-rav, -sav) / cvar(w, qv);
                              o1 = cc.real();
                              o2 = cc.imag();
                        } else {
                              const var lastw = t11 - pv;
                              const var lastra = ra1v;
                              const var lastsa = sa1v;
                              var vr = (er - pv) * (er - pv) + ei * ei - qv * qv;
                              const var vi = (er - pv) * 2.0 * qv;
                              if ((vr == 0.0) && (vi == 0.0)) {
                                    vr = eps * nv * (abs(w) + abs(qv) + abs(x) + abs(yy) + abs(lastw));
                              }
                              const cvar cc = cvar(x * lastra - lastw * rav + qv * sav, x * lastsa - lastw * sav - qv * rav)
                                              / cvar(vr, vi);
                              o1 = cc.real();
                              o2 = cc.imag();
                              if (abs(x) > (abs(lastw) + abs(qv))) {
                                    o3 = (-rav - w * o1 + qv * o2) / x;
                                    o4 = (-sav - w * o2 - qv * o1) / x;
                              } else {
                                    const cvar c2 = cvar(-lastra - yy * o1, -lastsa - yy * o2) / cvar(lastw, qv);
                                    o3 = c2.real();
                                    o4 = c2.imag();
                              }
                        }
                        return var(0.0);
                  });
                  o1.vi_->adj_ += ya1[i];
                  o2.vi_->adj_ += ya2[i];
                  if (pair) {
                        o3.vi_->adj_ += ya1[i + 1];
                        o4.vi_->adj_ += ya2[i + 1];
                  }
                  stan::math::grad();
                  ra_adj = rav.adj();
                  sa_adj = sav.adj();
                  ra1_adj = ra1v.adj();
                  sa1_adj = sa1v.adj();
                  Tsadj.coeffRef(i, i) += tii.adj();
                  s.er_adj[n] += pv.adj();
                  s.ei_adj[n] += qv.adj();
                  s.norm_adj_ += nv.adj();
                  if (pair) {
                        Tsadj.coeffRef(i + 1, i + 1) += t11.adj();
                        Tsadj.coeffRef(i, i + 1) += x.adj();
                        Tsadj.coeffRef(i + 1, i) += yy.adj();
                        s.er_adj[i] += er.adj();
                        s.ei_adj[i] += ei.adj();
                  }
            }
            //// (Stan's own reverse of the dot products, rev/fun/dot_product.hpp)
            for (long j = l; j <= n; j++) {
                  Tsadj.coeffRef(i, j) += ra_adj * yc1[j] + sa_adj * yc2[j];
                  if (pair) Tsadj.coeffRef(i + 1, j) += ra1_adj * yc1[j] + sa1_adj * yc2[j];
            }
            for (long j = l; j <= n; j++) {
                  ya1[j] += ra_adj * Ts.coeff(i, j);
                  ya2[j] += sa_adj * Ts.coeff(i, j);
                  if (pair) {
                        ya1[j] += ra1_adj * Ts.coeff(i + 1, j);
                        ya2[j] += sa1_adj * Ts.coeff(i + 1, j);
                  }
            }
            ya1[i] = 0.0;
            ya2[i] = 0.0;
            if (pair) {
                  ya1[i + 1] = 0.0;
                  ya2[i + 1] = 0.0;
            }
            i = top + 1;
      }
      //// (the pair's first entries, EigenSolver.h 526-539; m_matT(n, n - 1) = 0 and m_matT(n, n) = 1 are constants)
      {
            ::nico::auto_chunking::inside_the_engine in_a_chunk;
            const stan::math::nested_rev_autodiff nested;
            var a(Ts.coeff(n, n - 1));
            var b(Ts.coeff(n - 1, n));
            var d(Ts.coeff(n, n));
            var c(Ts.coeff(n - 1, n - 1));
            var pv(s.er[n]);
            var qv(s.ei[n]);
            var o1;
            var o2;
            (void)::nico::chunked_var::stans_own_body([&]() -> var {
                  using stan::math::abs;
                  if (abs(a) > abs(b)) {
                        o1 = qv / a;
                        o2 = -(d - pv) / a;
                  } else {
                        const cvar cc = cvar(var(0.0), -b) / cvar(c - pv, qv);
                        o1 = cc.real();
                        o2 = cc.imag();
                  }
                  return var(0.0);
            });
            o1.vi_->adj_ += ya1[n - 1];
            o2.vi_->adj_ += ya2[n - 1];
            stan::math::grad();
            Tsadj.coeffRef(n, n - 1) += a.adj();
            Tsadj.coeffRef(n - 1, n) += b.adj();
            Tsadj.coeffRef(n, n) += d.adj();
            Tsadj.coeffRef(n - 1, n - 1) += c.adj();
            s.er_adj[n] += pv.adj();
            s.ei_adj[n] += qv.adj();
      }

}

//// ---- the one node ------------------------------------------------------------------------------------------------

//// The one node of pseudo_eigenvalues or pseudo_eigenvectors: its reverse, from the result to m, step by step as said
//// above; the result's adjoints are those every reader added in its store
class node_of_a_pseudo_eigen_run_by_steps final : public stan::math::vari {

public:
      pseudo_eigen_run_by_steps s_;

      explicit node_of_a_pseudo_eigen_run_by_steps(const pseudo_eigen_run_by_steps& s)
          : stan::math::vari(0.0), s_(s) {}

      void chain() final {

            pseudo_eigen_run_by_steps& s = s_;
            if (s.trivial) return;
            const long K = s.K;
            const long KK = K * K;
            const map_n R(s.result_adj, K, K);
            map_n Tsadj(s.Tsadj, K, K);
            const map_n Ts(s.Ts, K, K);
            for (long k = 0; k < KK; k++) s.Tsadj[k] = 0.0;
            for (long i = 0; i < K; i++) {
                  s.er_adj[i] = 0.0;
                  s.ei_adj[i] = 0.0;
                  s.h_adj[i] = 0.0;
            }
            s.norm_adj_ = 0.0;
            if (!s.with_vectors) {
                  //// (pseudoEigenvalueMatrix, EigenSolver.h 322-341: D(i, i) = re, or the 2 x 2 [re, im; -im, re])
                  const double precision = 2.0 * std::numeric_limits<double>::epsilon();
                  for (long i = 0; i < K; ++i) {
                        if (std::abs(s.ei[i]) <= std::abs(s.er[i]) * precision) {
                              s.er_adj[i] += R.coeff(i, i);
                        } else {
                              s.er_adj[i] += R.coeff(i, i) + R.coeff(i + 1, i + 1);
                              s.ei_adj[i] += R.coeff(i, i + 1) - R.coeff(i + 1, i);
                              ++i;
                        }
                  }
            } else {
                  map_n Uadj(s.Uadj, K, K);
                  map_n Uw(s.Uw, K, K);
                  const map_n U(s.U, K, K);
                  for (long k = 0; k < KK; k++) {
                        s.Uw[k] = s.U[k];
                        s.Uadj[k] = 0.0;
                  }
                  if (s.no_back_substitution) {
                        for (long k = 0; k < KK; k++) s.Uadj[k] = s.result_adj[k];
                  } else {
                        //// (the back transformation, V(:, j) = U(:, 0..j) Y(0..j, j): Stan's own reverse of a product,
                        ////  rev/fun/multiply.hpp, a column at a time)
                        map_n Yadj(s.Yadj, K, K);
                        const map_n Y(s.Y, K, K);
                        for (long k = 0; k < KK; k++) s.Yadj[k] = 0.0;
                        for (long j = 0; j < K; j++) {
                              for (long c = 0; c <= j; c++) {
                                    double acc = 0.0;
                                    for (long r = 0; r < K; r++) acc += U.coeff(r, c) * R.coeff(r, j);
                                    Yadj.coeffRef(c, j) = acc;
                                    const double y = Y.coeff(c, j);
                                    for (long r = 0; r < K; r++) Uadj.coeffRef(r, c) += R.coeff(r, j) * y;
                              }
                        }
                        //// (the back substitution, vector by vector from the first to the last: the forward ran from the
                        ////  last to the first)
                        for (long n = 0; n < K; n++) {
                              if (s.ei[n] == 0.0) {
                                    reverse_of_a_real_vector(s, n);
                              } else if (s.ei[n] < 0.0 && n > 0) {
                                    reverse_of_a_complex_vector(s, n);
                              }
                        }
                        //// (norm = sum of abs(m_matT(j, max(j - 1, 0)..K - 1)): Stan's own reverse of abs and sum)
                        if (s.norm_adj_ != 0.0) {
                              for (long j = 0; j < K; ++j) {
                                    for (long c = std::max(j - 1, 0L); c < K; c++) {
                                          const double t = Ts.coeff(j, c);
                                          Tsadj.coeffRef(j, c) += ((t > 0.0) ? 1.0 : ((t < 0.0) ? -1.0 : 0.0)) * s.norm_adj_;
                                    }
                              }
                        }
                  }
            }
            reverse_of_the_eigenvalues(s);
            //// (m_matT *= scale: Stan's own reverse of a product of two vars)
            double scale_adj = 0.0;
            for (long k = 0; k < KK; k++) {
                  s.Tadj[k] = s.scale * s.Tsadj[k];
                  scale_adj += s.Tsadj[k] * s.T_un[k];
            }
            reverse_of_the_real_schur(s);
            //// (m_hess.matrixH(): the packed matrix on and above its subdiagonal, constants zero below it)
            map_n Padj(s.Padj, K, K);
            const map_n Tadj(s.Tadj, K, K);
            for (long j = 0; j < K; j++) {
                  for (long i = 0; i < K; i++) Padj.coeffRef(i, j) = (i <= j + 1) ? Tadj.coeff(i, j) : 0.0;
            }
            if (s.with_vectors) reverse_of_the_hessenberg_Q(s);
            reverse_of_the_hessenberg(s);
            //// (m_hess.compute(matrix / scale), then scale = abs(m(argmax)): Stan's own reverse of a division and of
            ////  abs; m's adjoints into the operand a chunk of columns at a time; Tsadj is free again and holds them)
            const double scale = s.scale;
            for (long k = 0; k < KK; k++) {
                  s.Tsadj[k] = s.Padj[k] / scale;
                  scale_adj -= s.Padj[k] * s.A[k] / (scale * scale);
            }
            const double at_argmax = s.A[s.argmax];
            s.Tsadj[s.argmax] += ((at_argmax > 0.0) ? 1.0 : ((at_argmax < 0.0) ? -1.0 : 0.0)) * scale_adj;
            const long elements_of_a_chunk = std::max(1L, s.chunk * K);
            for (long c0 = 0; c0 < KK; c0 += elements_of_a_chunk) {
                  const long c1 = std::min(KK, c0 + elements_of_a_chunk);
                  for (long k = c0; k < c1; k++) s.m.add_to_the_adjoint(k, s.Tsadj[k]);
            }

      }

};

}  // namespace pseudo_eigen_steps
}  // namespace chunked_functions
}  // namespace nico
