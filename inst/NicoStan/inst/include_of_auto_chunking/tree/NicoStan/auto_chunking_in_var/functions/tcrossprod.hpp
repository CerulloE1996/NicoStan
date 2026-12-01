#pragma once
//// tcrossprod(M) = M M^T, chunk by chunk over the K columns of the K x K result (agent 087, 25 Nov; moved here from
//// functions/multiply.hpp by #2's ruling 4, one file per function). Stan's own maths: of numbers,
//// stan/math/prim/fun/tcrossprod.hpp (the upper triangle of M M^T, selfadjointView<Upper>().rankUpdate(M), then the
//// lower triangle the same numbers as the upper); of vars, stan/math/rev/fun/tcrossprod.hpp (value M.val M.val^T,
//// reverse M.adj += (res.adj + res.adj^T) M.val, stock's own reverse, here summed over the column chunks c of res.adj:
//// res.adj(:, c) M.val(c, :) + res.adj(c, :)^T M.val(c, :)), the chunk length from the one calculator (for_each_chunk,
//// chunk_size_of). Every K x K and K x J block (the result's values and adjoints, a plain matrix of vars' values, the
//// places of its adjoints and their sums) sits in the store of the evaluation made once; a result of numbers in the
//// storage made once (eigen_of_draws_in_storage_made_once). Eigen's own products keep their own cache-sized blocking
//// buffers, as functions/square_matrix_of_vars_run_by_columns.hpp says. Nothing about a model.
#include <NicoStan/auto_chunking_in_var/functions/tcrossprod_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/multiply.hpp>
#include <NicoStan/auto_chunking_in_var/functions/rearrangement_run_by_chunks.hpp>
#include <NicoStan/auto_chunking_in_var/functions/draws_of_an_rng_in_storage_made_once.hpp>
#include <type_traits>

namespace nico {
namespace chunked_functions {

template <typename T>
constexpr bool tcrossprod_takes() {

      using D = std::decay_t<T>;
      if constexpr (stan::is_var_matrix<D>::value) {
            return std::is_same<D, stan::math::var_value<Eigen::Matrix<double, -1, -1>>>::value;
      } else if constexpr (stan::is_eigen<D>::value) {
            using S = stan::value_type_t<D>;
            if constexpr (std::is_same<S, double>::value) {
                  return (static_cast<unsigned int>(D::Flags) & Eigen::DirectAccessBit) != 0;
            } else {
                  //// (cut CR1: also the Transpose of a matrix of vars, stock crossprod's tcrossprod(M.transpose()), read
                  ////  through its nested matrix by tcrossprod_of_vars_by_chunks)
                  //// (cut CR2: and the Transpose of a Map of one, a matrix parameter as stanc gives it)
                  return std::is_same<D, Eigen::Matrix<stan::math::var, -1, -1>>::value
                         || std::is_same<D, Eigen::Transpose<const Eigen::Matrix<stan::math::var, -1, -1>>>::value
                         || std::is_same<D, Eigen::Transpose<const Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>>>>::value;
            }
      } else {
            return false;
      }

}
//// (the upper triangle of columns [s, s + len) of M M^T, rows 0 to s + len - 1: Stan's own rankUpdate of the upper
////  triangle, a column chunk at a time; then the lower triangle, the upper one's numbers, a column chunk at a time)
template <typename X>
inline void upper_then_lower_of_tcrossprod_by_chunks(const X& x,
                                                    Eigen::Map<Eigen::Matrix<double, -1, -1>>& result) {

      namespace ac = ::nico::auto_chunking;
      const long K = static_cast<long>(x.rows());
      ac::for_each_chunk(K, [&](const long s, const long len) {
            result.block(0, s, s + len, len).noalias() = x.topRows(s + len) * x.middleRows(s, len).transpose();
      });
      ac::for_each_chunk(K, [&](const long s, const long len) {
            for (long j = s; j < s + len; j++) {
                  for (long i = j + 1; i < K; i++) result(i, j) = result(j, i);
            }
      });

}
template <typename M, typename T>
Eigen::Map<M> tcrossprod_of_numbers_by_chunks(const T& x) {

      const long K = static_cast<long>(x.rows());
      Eigen::Map<M> result = eigen_of_draws_in_storage_made_once<M>(K, K);
      if (K == 0) return result;
      Eigen::Map<Eigen::Matrix<double, -1, -1>> whole(result.data(), K, K);
      upper_then_lower_of_tcrossprod_by_chunks(x, whole);
      return result;

}
template <typename T>
auto tcrossprod_of_vars_by_chunks(const T& x) {

      namespace ac = ::nico::auto_chunking;
      using D = std::decay_t<T>;
      using map_t = Eigen::Map<Eigen::Matrix<double, -1, -1>>;
      const long K = static_cast<long>(x.rows());
      const long J = static_cast<long>(x.cols());
      double* x_adjoints = nullptr;
      double* x_values = nullptr;
      double** places = nullptr;
      //// (cut RA2: over a read of the nuisance block, no places; element k's sum goes to block_adds[k stride])
      double* block_adds = nullptr;
      long stride = 1;
      //// (cut CR1, cdb946f3's 07:0x: a Transpose of a matrix of vars M (J x K) is read through M itself, x(i, j) = M(j, i):
      ////  element k = i + j K of x is element j + i J of M; every other operand, element k itself)
      //// (cut CR2: also the Transpose of a Map of a plain matrix of vars, its nested Map read the same way)
      constexpr bool x_is_a_transpose
          = std::is_same<D, Eigen::Transpose<const Eigen::Matrix<stan::math::var, -1, -1>>>::value
            || std::is_same<D, Eigen::Transpose<const Eigen::Map<Eigen::Matrix<stan::math::var, -1, -1>>>>::value;
      const auto place_in_the_read = [K, J](const long k) -> long {
            if constexpr (x_is_a_transpose) {
                  return (k / K) + (k % K) * J;
            } else {
                  (void)K;
                  (void)J;
                  return k;
            }
      };
      if constexpr (stan::is_var_matrix<D>::value) {
            x_values = values_of_an_operand_of_a_product(x, x_adjoints);
      } else {
            //// (a plain matrix of vars: its values and the places of its adjoints into the store in the forward, as
            ////  Stan's own body keeps them in its arena copy; the reverse sums into x_adjoints, then adds each sum
            ////  into its place)
            bool read = false;
            const auto& x_read = [&]() -> const auto& {
                  if constexpr (x_is_a_transpose) {
                        return x.nestedExpression();
                  } else {
                        return x;
                  }
            }();
            const operand_of_a_rearrangement o = operand_of_a_rearrangement_of(x_read, read);
            x_values = ac::numbers_of_the_evaluation(K * J);
            x_adjoints = ac::numbers_of_the_evaluation(K * J);
            if (!o.is_a_scalar && o.vars == nullptr && o.adjoints != nullptr && o.has_vars) {
                  ac::for_each_chunk(K * J, [&](const long s, const long len) {
                        //// (cut TCP1: the place once a chunk, then stepped with k, never two divisions an element)
                        long place = place_in_the_read(s);
                        long i_of_k = s % K;
                        for (long k = s; k < s + len; k++) {
                              x_values[k] = o.value(place);
                              if constexpr (x_is_a_transpose) {
                                    if (++i_of_k == K) {
                                          i_of_k = 0;
                                          place = place - (K - 1) * J + 1;
                                    } else {
                                          place += J;
                                    }
                              } else {
                                    ++place;
                              }
                        }
                  });
                  block_adds = o.adjoints;
                  stride = o.stride;
            } else {
                  places = reinterpret_cast<double**>(ac::numbers_of_the_evaluation(K * J));
                  ac::for_each_chunk(K * J, [&](const long s, const long len) {
                        //// (cut TCP1: the place once a chunk, then stepped with k, never two divisions an element)
                        long place = place_in_the_read(s);
                        long i_of_k = s % K;
                        for (long k = s; k < s + len; k++) {
                              x_values[k] = o.value(place);
                              places[k] = o.place_of_the_adjoint(place);
                              if constexpr (x_is_a_transpose) {
                                    if (++i_of_k == K) {
                                          i_of_k = 0;
                                          place = place - (K - 1) * J + 1;
                                    } else {
                                          place += J;
                                    }
                              } else {
                                    ++place;
                              }
                        }
                  });
            }
      }
      double* result_values = nullptr;
      double* result_adjoints = nullptr;
      stan::math::var_value<Eigen::Matrix<double, -1, -1>> result_of_a_var_value;
      if constexpr (stan::is_var_matrix<D>::value) {
            result_of_a_var_value = var_matrix_in_the_store_of_the_evaluation<Eigen::Matrix<double, -1, -1>>(
                K, K, result_values, result_adjoints);
      } else {
            result_values = ac::numbers_of_the_evaluation(K * K);
            result_adjoints = ac::numbers_of_the_evaluation(K * K);
            ac::for_each_chunk(K * K, [&](const long s, const long len) {
                  for (long k = s; k < s + len; k++) result_adjoints[k] = 0.0;
            });
      }
      const map_t va(x_values, K, J);
      map_t vr(result_values, K, K);
      //// (cut TC2: stock's res = val * val^T, one Eigen GEMM over the Maps; the upper-then-copy before, kept)
      // upper_then_lower_of_tcrossprod_by_chunks(va, vr);
      vr.noalias() = va * va.transpose();
      //// (stock's reverse forms S = res.adj + res.adj^T in place in result_adjoints, then ONE GEMM S * val directly
      ////  into x_adjoints, avoiding K x K and K x J temporary stores)
      stan::math::reverse_pass_callback([x_values, x_adjoints, places, block_adds, stride, result_adjoints, K, J,
                                         place_in_the_read]() mutable {
            const map_t va_r(x_values, K, J);
            map_t S(result_adjoints, K, K);
            for (long j = 0; j < K; j++) {
                  S.coeffRef(j, j) += S.coeff(j, j);
                  for (long i = j + 1; i < K; i++) {
                        const double s = S.coeff(i, j) + S.coeff(j, i);
                        S.coeffRef(i, j) = s;
                        S.coeffRef(j, i) = s;
                  }
            }
            map_t x_adj(x_adjoints, K, J);
            if (places != nullptr || block_adds != nullptr) {
                  x_adj.noalias() = S * va_r;
            } else {
                  x_adj.noalias() += S * va_r;
            }
            if (places != nullptr) {
                  ac::for_each_chunk(K * J, [&](const long s, const long len) {
                        for (long k = s; k < s + len; k++) {
                              if (places[k] != nullptr) *places[k] += x_adjoints[k];
                        }
                  });
            } else if (block_adds != nullptr) {
                  //// (cut RA2: a block read's sums into block_adds[k stride], k up, as its places would take them)
                  ac::for_each_chunk(K * J, [&](const long s, const long len) {
                        //// (cut CR1, cdb946f3's remap: a Transpose's element k adds at M's element place_in_the_read(k))
                        //// (cut TCP1: the place once a chunk, then stepped with k, never two divisions an element)
                        long place = place_in_the_read(s);
                        long i_of_k = s % K;
                        for (long k = s; k < s + len; k++) {
                              block_adds[place * stride] += x_adjoints[k];
                              if constexpr (x_is_a_transpose) {
                                    if (++i_of_k == K) {
                                          i_of_k = 0;
                                          place = place - (K - 1) * J + 1;
                                    } else {
                                          place += J;
                                    }
                              } else {
                                    ++place;
                              }
                        }
                  });
            }
      });
      if constexpr (stan::is_var_matrix<D>::value) {
            return result_of_a_var_value;
      } else {
            return result_held_over_the_two_stores<Eigen::Matrix<stan::math::var, -1, -1>>(result_values,
                                                                                            result_adjoints, K, K);
      }

}

}  // namespace chunked_functions
}  // namespace nico
