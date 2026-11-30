#pragma once
//// fft and inv_fft of a column of complex vars, chunk by chunk (the one design, his BayesMVP pattern,
//// MVOP_lp_grad_MD_AD_fns.hpp 527-562): Stan's own body of stan/math/prim/fun/fft.hpp:40-41 and :71-72 (Eigen's own
//// FFT, fwd and inv) run on pieces of the calculator's chunk length, in the four-step form of one DFT of length
//// R = R1 * R2: R2 FFTs of length R1 (rows n1 * R2 + n2), each value times exp(-+2 pi i n2 k1 / R), then R1 FFTs of
//// length R2, giving element k1 + R1 * k2. Eigen's inv scales each piece by 1 / R1 and 1 / R2, so 1 / R in all, as
//// prim inv_fft. The reverse is stock's of stan/math/rev/fun/fft.hpp:59-64 and :131-137 (adj x += R * inv_fft(adj y);
//// adj y += fft(adj x) / R) by the same four steps. Every number sits in the store of the evaluation made once
//// (numbers_of_the_evaluation): the input's and result's nodes, the R middle values and the two pieces; nothing
//// bigger than min(50, chunk_size) is made, except the result's own nodes (stock makes the same 2 R).
//// (The earlier wiring of 24 Nov, R_library_for_the_CLC_MVOP_real_APMS_fits_24_Nov/.../rev/fun/fft.hpp:57-70, read
////  first: a fixed chunk of 32 over stock's whole fft, nothing to reuse.)
//// A length with no factor pair within the chunk length (a prime above it) stops with a clear error.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <cmath>
#include <complex>
#include <type_traits>

namespace nico {
namespace chunked_functions {

//// (one DFT of length R = R1 * R2 in four steps; in(i) gives element i, out(k, v) takes element k; inverse: Eigen's
////  inv on each piece and the twiddles' sign +, else fwd and -)
template <bool inverse, typename In, typename Out>
inline void four_steps_of_an_fft_by_chunks(const long R,
                                           const long R1,
                                           const long R2,
                                           std::complex<double>* const middle,
                                           std::complex<double>* const piece_in,
                                           std::complex<double>* const piece_out,
                                           const In& in,
                                           const Out& out) {

      Eigen::FFT<double> fft;
      //// (one piece of length len: Stan's own body, prim/fun/fft.hpp:38-41 and :69-72, with its guard: a length of 1
      ////  is returned as it is, Eigen's kissfft is never called on it)
      auto fft_of_a_piece = [&](const long len) {
            if (len <= 1) {
                  piece_out[0] = piece_in[0];
            } else if (inverse) {
                  fft.inv(piece_out, piece_in, len);
            } else {
                  fft.fwd(piece_out, piece_in, len);
            }
      };
      const double angle_of_one = (inverse ? 2.0 : -2.0) * stan::math::pi() / static_cast<double>(R);
      for (long n2 = 0; n2 < R2; n2++) {
            for (long n1 = 0; n1 < R1; n1++) piece_in[n1] = in(n1 * R2 + n2);
            fft_of_a_piece(R1);
            for (long k1 = 0; k1 < R1; k1++) {
                  const double angle = angle_of_one * static_cast<double>(n2 * k1);
                  middle[n2 * R1 + k1] = piece_out[k1] * std::complex<double>(std::cos(angle), std::sin(angle));
            }
      }
      for (long k1 = 0; k1 < R1; k1++) {
            for (long n2 = 0; n2 < R2; n2++) piece_in[n2] = middle[n2 * R1 + k1];
            fft_of_a_piece(R2);
            for (long k2 = 0; k2 < R2; k2++) out(k1 + R1 * k2, piece_out[k2]);
      }

}

template <bool inverse, typename V>
stan::plain_type_t<V> fft_by_chunks(const V& x) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::vari;
      const long R = static_cast<long>(x.size());
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<V>());
      //// (R1: the largest factor of R within the chunk length whose partner R2 = R / R1 is within it too)
      long R1 = 0;
      for (long d = std::min(rows_of_a_chunk, R); d >= 1; d--) {
            if (R % d == 0 && R / d <= rows_of_a_chunk) {
                  R1 = d;
                  break;
            }
      }
      if (R1 == 0) {
            stop_if_stans_whole_body_would_run(inverse ? "inv_fft (no factor pair of its length within the chunk length)"
                                                       : "fft (no factor pair of its length within the chunk length)",
                                               R);
      }
      const long R2 = R / R1;
      const long P = std::max(R1, R2);
      vari** const nodes_of_x = reinterpret_cast<vari**>(ac::numbers_of_the_evaluation(2 * R));
      vari** const nodes_of_the_result = reinterpret_cast<vari**>(ac::numbers_of_the_evaluation(2 * R));
      std::complex<double>* const middle = reinterpret_cast<std::complex<double>*>(ac::numbers_of_the_evaluation(2 * R));
      std::complex<double>* const piece_in = reinterpret_cast<std::complex<double>*>(ac::numbers_of_the_evaluation(2 * P));
      std::complex<double>* const piece_out = reinterpret_cast<std::complex<double>*>(ac::numbers_of_the_evaluation(2 * P));
      for (long i = 0; i < R; i++) {
            nodes_of_x[2 * i] = x.coeff(i).real().vi_;
            nodes_of_x[2 * i + 1] = x.coeff(i).imag().vi_;
      }
      four_steps_of_an_fft_by_chunks<inverse>(
          R, R1, R2, middle, piece_in, piece_out,
          [nodes_of_x](const long i) {
                return std::complex<double>(nodes_of_x[2 * i]->val_, nodes_of_x[2 * i + 1]->val_);
          },
          [nodes_of_the_result](const long k, const std::complex<double>& v) {
                nodes_of_the_result[2 * k] = new vari(v.real(), false);
                nodes_of_the_result[2 * k + 1] = new vari(v.imag(), false);
          });
      stan::math::reverse_pass_callback([R, R1, R2, nodes_of_x, nodes_of_the_result, middle, piece_in, piece_out]() {
            //// (stock: fft's reverse is R * inv_fft(adj), inv_fft's is fft(adj) / R)
            const double factor = inverse ? 1.0 / static_cast<double>(R) : static_cast<double>(R);
            four_steps_of_an_fft_by_chunks<!inverse>(
                R, R1, R2, middle, piece_in, piece_out,
                [nodes_of_the_result](const long i) {
                      return std::complex<double>(nodes_of_the_result[2 * i]->adj_,
                                                  nodes_of_the_result[2 * i + 1]->adj_);
                },
                [nodes_of_x, factor](const long k, const std::complex<double>& v) {
                      nodes_of_x[2 * k]->adj_ += v.real() * factor;
                      nodes_of_x[2 * k + 1]->adj_ += v.imag() * factor;
                });
      });
      stan::plain_type_t<V> result(R);
      for (long k = 0; k < R; k++) {
            result.coeffRef(k) = std::complex<stan::math::var>(stan::math::var(nodes_of_the_result[2 * k]),
                                                               stan::math::var(nodes_of_the_result[2 * k + 1]));
      }
      return result;

}

//// (R1 for a length L: the largest factor of L within the chunk length whose partner L / R1 is within it too; 0 if
////  none)
inline long factor_of_a_length_within_the_chunk(const long L,
                                                 const long rows_of_a_chunk) {

      for (long d = std::min(rows_of_a_chunk, L); d >= 1; d--) {
            if (L % d == 0 && L / d <= rows_of_a_chunk) return d;
      }
      return 0;

}

//// fft2 and inv_fft2 of a matrix of complex vars, chunk by chunk: stock's prim/fun/fft.hpp fft2 (the DFT of each row,
//// then of each column of the result) with each row's and column's DFT the four steps above, the matrix's values in
//// column-major order in the store of the evaluation; the reverse is stock's rev/fun/fft.hpp:188-193 and :247-252
//// (adj x += size * inv_fft2(adj y); adj y += fft2(adj x) / size) by the same passes
template <bool inverse, typename M>
stan::plain_type_t<M> fft2_by_chunks(const M& x) {

      namespace ac = ::nico::auto_chunking;
      using stan::math::vari;
      const long rows = static_cast<long>(x.rows());
      const long cols = static_cast<long>(x.cols());
      const long R = rows * cols;
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<M>());
      const long R1_of_a_row = cols > 1 ? factor_of_a_length_within_the_chunk(cols, rows_of_a_chunk) : 1;
      const long R1_of_a_column = rows > 1 ? factor_of_a_length_within_the_chunk(rows, rows_of_a_chunk) : 1;
      if (R1_of_a_row == 0 || R1_of_a_column == 0) {
            stop_if_stans_whole_body_would_run(inverse ? "inv_fft2 (no factor pair of a side within the chunk length)"
                                                       : "fft2 (no factor pair of a side within the chunk length)",
                                               R);
      }
      const long P = std::max(std::max(R1_of_a_row, cols / R1_of_a_row),
                              std::max(R1_of_a_column, rows / R1_of_a_column));
      vari** const nodes_of_x = reinterpret_cast<vari**>(ac::numbers_of_the_evaluation(2 * R));
      vari** const nodes_of_the_result = reinterpret_cast<vari**>(ac::numbers_of_the_evaluation(2 * R));
      std::complex<double>* const after_the_rows
          = reinterpret_cast<std::complex<double>*>(ac::numbers_of_the_evaluation(2 * R));
      std::complex<double>* const middle
          = reinterpret_cast<std::complex<double>*>(ac::numbers_of_the_evaluation(2 * std::max(rows, cols)));
      std::complex<double>* const piece_in = reinterpret_cast<std::complex<double>*>(ac::numbers_of_the_evaluation(2 * P));
      std::complex<double>* const piece_out = reinterpret_cast<std::complex<double>*>(ac::numbers_of_the_evaluation(2 * P));
      for (long c = 0; c < cols; c++) {
            for (long r = 0; r < rows; r++) {
                  nodes_of_x[2 * (r + rows * c)] = x.coeff(r, c).real().vi_;
                  nodes_of_x[2 * (r + rows * c) + 1] = x.coeff(r, c).imag().vi_;
            }
      }
      //// (the two passes of one 2D DFT, direction d, from in(e) to out(e, v), e = r + rows * c)
      auto two_passes = [rows, cols, R1_of_a_row, R1_of_a_column, after_the_rows, middle, piece_in, piece_out](
                            auto direction, const auto& in, const auto& out) {
            constexpr bool d = decltype(direction)::value;
            for (long r = 0; r < rows; r++) {
                  four_steps_of_an_fft_by_chunks<d>(
                      cols, R1_of_a_row, cols / R1_of_a_row, middle, piece_in, piece_out,
                      [&](const long j) { return in(r + rows * j); },
                      [&](const long k, const std::complex<double>& v) { after_the_rows[r + rows * k] = v; });
            }
            for (long c = 0; c < cols; c++) {
                  four_steps_of_an_fft_by_chunks<d>(
                      rows, R1_of_a_column, rows / R1_of_a_column, middle, piece_in, piece_out,
                      [&](const long i) { return after_the_rows[i + rows * c]; },
                      [&](const long k, const std::complex<double>& v) { out(k + rows * c, v); });
            }
      };
      two_passes(
          std::integral_constant<bool, inverse>{},
          [nodes_of_x](const long e) {
                return std::complex<double>(nodes_of_x[2 * e]->val_, nodes_of_x[2 * e + 1]->val_);
          },
          [nodes_of_the_result](const long e, const std::complex<double>& v) {
                nodes_of_the_result[2 * e] = new vari(v.real(), false);
                nodes_of_the_result[2 * e + 1] = new vari(v.imag(), false);
          });
      stan::math::reverse_pass_callback([R, two_passes, nodes_of_x, nodes_of_the_result]() {
            const double factor = inverse ? 1.0 / static_cast<double>(R) : static_cast<double>(R);
            two_passes(
                std::integral_constant<bool, !inverse>{},
                [nodes_of_the_result](const long e) {
                      return std::complex<double>(nodes_of_the_result[2 * e]->adj_, nodes_of_the_result[2 * e + 1]->adj_);
                },
                [nodes_of_x, factor](const long e, const std::complex<double>& v) {
                      nodes_of_x[2 * e]->adj_ += v.real() * factor;
                      nodes_of_x[2 * e + 1]->adj_ += v.imag() * factor;
                });
      });
      stan::plain_type_t<M> result(rows, cols);
      for (long c = 0; c < cols; c++) {
            for (long r = 0; r < rows; r++) {
                  result.coeffRef(r, c) = std::complex<stan::math::var>(
                      stan::math::var(nodes_of_the_result[2 * (r + rows * c)]),
                      stan::math::var(nodes_of_the_result[2 * (r + rows * c) + 1]));
            }
      }
      return result;

}

}  // namespace chunked_functions
}  // namespace nico
