#ifndef STAN_MATH_PRIM_FUN_DIVIDE_COLUMNS_HPP
#define STAN_MATH_PRIM_FUN_DIVIDE_COLUMNS_HPP

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/divide_columns_declared.hpp>
#include <stan/math/prim/fun/elt_divide.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <array>
#include <cstddef>
#include <type_traits>
#endif
#include <vector>

namespace stan {
namespace math {

/**
 * Takes Stan data type vector[n] x[D] and divides column
 * vector in x element-wise by the values in vec
 *
 * @tparam T_x Type of dividend
 * @tparam T_v Scalar type of divisor
 * @param x    std::vector of matrices
 * @param vec  std::vector of divisors
 * @throw std::invalid argument if D != length of vector
 */
template <typename T_x, typename T_v>
inline typename std::vector<
    Eigen::Matrix<return_type_t<T_x, T_v, double>, -1, 1>>
divide_columns(const std::vector<Eigen::Matrix<T_x, -1, 1>> &x,
               const std::vector<T_v> &vec) {
  const size_t N = x.size();
  const size_t D = x[0].size();
  check_size_match("divide_columns", "x dimension", D, "vector", vec.size());
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (the chunked route, functions/divide_columns.hpp: vars in the result, min(49, chunk_size) elements or more in
  ////  all (N x D), every operand read by chunks; it fills stock's own out below)
  bool nico_divide_columns_runs_by_chunks = false;
  if constexpr (std::is_same<return_type_t<T_x, T_v, double>, stan::math::var_value<double>>::value) {
    nico_divide_columns_runs_by_chunks
        = ::nico::chunked_functions::runs_by_chunks(static_cast<long>(N * D))
          && ::nico::chunked_functions::rows_are_read_by_chunks(vec);
    for (size_t n = 0; nico_divide_columns_runs_by_chunks && n < N; n++) {
      nico_divide_columns_runs_by_chunks = ::nico::chunked_functions::rows_are_read_by_chunks(x[n]);
    }
  }
  if (!nico_divide_columns_runs_by_chunks) {
    using v_t = return_type_t<T_x, T_v, double>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      bool any_held = false;
      if constexpr (std::is_same<T_v, v_t>::value) {
        if (::nico::auto_chunking::is_a_held_op_array(vec)
            || ::nico::auto_chunking::is_a_nuisance_array(vec)) {
          any_held = true;
        }
      }
      if constexpr (std::is_same<T_x, v_t>::value) {
        for (size_t n = 0; !any_held && n < N; n++) {
          if (reinterpret_cast<const col_st_t&>(x[n]).nico_holds_an_operation()) {
            any_held = true;
          }
        }
      }
      if (::nico::auto_chunking::more_than_one_chunk()
          && D > 0
          && (any_held
              || (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(D)) && ::nico::auto_chunking::buffer_can_wait(static_cast<Eigen::Index>(D))
                  && ::nico::auto_chunking::rows_are_cut(static_cast<long>(D))))) {
        auto v_eig = to_vector(vec);
        std::vector<vec_t> out(N);
        for (size_t n = 0; n < N; n++) {
          check_size_match("divide_columns", "x dimension", x[n].size(), "vector", D);
          out[n] = elt_divide(x[n], v_eig);
        }
        return out;
      }
      //// (cut DC1: the size test is on N x D, the vars this route makes, not on D alone)
      if (D > 0 && D <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(N * D)) && !any_held)
      if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
        std::array<v_t, 48> inv_v;
        for (size_t d = 0; d < D; d++) {
          inv_v[d] = v_t(1.0) / vec[d];
        }
        std::vector<vec_t> out(N);
        for (size_t n = 0; n < N; n++) {
          check_size_match("divide_columns", "x dimension", x[n].size(), "vector", D);
          out[n] = ::nico::chunked_var::stans_own_body([&]() -> vec_t {
            vec_t v_out(static_cast<Eigen::Index>(D));
            for (size_t d = 0; d < D; d++) {
              v_out.coeffRef(static_cast<Eigen::Index>(d))
                  = x[n].coeff(static_cast<Eigen::Index>(d)) * inv_v[d];
            }
            return v_out;
          });
        }
        return out;
      }
    }
  }
#endif
  Eigen::Map<const Eigen::Array<T_v, -1, 1>> v_vec(&vec[0],
                                                               vec.size());

  std::vector<Eigen::Matrix<return_type_t<T_x, T_v, double>, -1, 1>>
      out(N);
#ifdef NICOSTAN_AUTO_CHUNKING
  if constexpr (std::is_same<return_type_t<T_x, T_v, double>, stan::math::var_value<double>>::value) {
    if (nico_divide_columns_runs_by_chunks) {
      ::nico::chunked_functions::divide_columns_by_chunks(x, vec, out);
      return out;
    }
    //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("divide_columns", static_cast<long>(N * D));
  }
#endif
  for (size_t n = 0; n < N; ++n) {
    out[n].resize(D);
    check_size_match("divide_columns", "x dimension", x[n].size(), "vector",
                     v_vec.size());
    out[n] = x[n].array() / v_vec.array();
  }
  return out;
}

}  // namespace math
}  // namespace stan

#endif
