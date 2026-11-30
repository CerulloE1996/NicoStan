#ifndef STAN_MATH_PRIM_FUN_COV_DOT_PROD_HPP
#define STAN_MATH_PRIM_FUN_COV_DOT_PROD_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_dot_prod_cov_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/dot_product.hpp>
#include <stan/math/prim/fun/dot_self.hpp>
#include <stan/math/prim/fun/square.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/max.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cstring>
#endif
#include <vector>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename T_v, typename V = stan::math::var_value<double>>
inline bool nico_gpdp_any_vec_held(const std::vector<T_v>& x) {
  using v_t = V;
  const std::size_t n = x.size();
  if constexpr (std::is_same<std::decay_t<T_v>, Eigen::Matrix<v_t, -1, 1>>::value) {
    for (std::size_t i = 0; i < n; i++) {
      if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(x[i]).nico_holds_an_operation()) {
        return true;
      }
    }
  } else if constexpr (std::is_same<std::decay_t<T_v>, Eigen::Matrix<v_t, 1, -1>>::value) {
    for (std::size_t i = 0; i < n; i++) {
      if (reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(x[i]).nico_holds_an_operation()) {
        return true;
      }
    }
  }
  return false;
}

template <typename T_x, typename V = stan::math::var_value<double>>
inline Eigen::Matrix<V, -1, 1>
nico_gpdp_build_scalar_vec(const std::vector<T_x>& x, const Eigen::Index n) {
  using v_t = V;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
  if constexpr (std::is_same<T_x, v_t>::value) {
    if (::nico::auto_chunking::is_a_held_op_array(x)
        || ::nico::auto_chunking::is_a_nuisance_array(x)) {
      return to_vector(x);
    }
  }
  vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n));
  if (!reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
    return vec_t();
  }
  vec_t acc = seed;
  for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n; i0 += nico_piece) {
    const Eigen::Index blk = (n - i0 < nico_piece) ? (n - i0) : nico_piece;
    Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
    for (Eigen::Index q = 0; q < blk; q++) {
      chunk_v.coeffRef(q) = v_t(x[static_cast<std::size_t>(i0 + q)]);
    }
    acc = append_row(acc, chunk_v);
  }
  return tail(acc, static_cast<int>(n));
}

template <typename T_v, typename V = stan::math::var_value<double>>
inline Eigen::Matrix<V, -1, 1>
nico_gpdp_build_coord_vec(const std::vector<T_v>& x, const Eigen::Index n,
                        const Eigen::Index d,
                        const Eigen::Matrix<V, -1, 1>& seed) {
  using v_t = V;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  vec_t acc = seed;
  for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n; i0 += nico_piece) {
    const Eigen::Index blk = (n - i0 < nico_piece) ? (n - i0) : nico_piece;
    Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
    for (Eigen::Index q = 0; q < blk; q++) {
      chunk_v.coeffRef(q) = v_t(x[static_cast<std::size_t>(i0 + q)].coeff(d));
    }
    acc = append_row(acc, chunk_v);
  }
  return tail(acc, static_cast<int>(n));
}

template <typename T_x, typename V = stan::math::var_value<double>>
inline V
nico_gpdp_scalar_at(const std::vector<T_x>& x,
                  const Eigen::Matrix<V, -1, 1>& x_held,
                  const bool x_is_held, const Eigen::Index j) {
  using v_t = V;
  if constexpr (std::is_same<T_x, v_t>::value) {
    if (x_is_held) {
      return ::nico::auto_chunking::element_of_a_held_vector(x_held, j);
    }
  }
  return v_t(x[static_cast<std::size_t>(j)]);
}

template <typename ColFn, typename V = stan::math::var_value<double>>
inline Eigen::Matrix<V, -1, -1>
nico_gpdp_pack_columns(const Eigen::Index n1, const Eigen::Index n2,
                     ColFn&& make_col, bool& ok_out) {
  using v_t = V;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using mat_t = Eigen::Matrix<v_t, -1, -1>;
  using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
  using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
  ok_out = false;
  mat_t out;
  auto& out_st = reinterpret_cast<mat_st_t&>(out);
  bool out_init = false;
  for (Eigen::Index j = 0; j < n2; j++) {
    vec_t cj = make_col(j);
    if (!reinterpret_cast<const col_st_t&>(cj).nico_holds_an_operation()) {
      return mat_t();
    }
    if (!out_init) {
      out_st.nico_wait(n1, n2);
      out_init = true;
    }
    const std::uintptr_t h = reinterpret_cast<const col_st_t&>(cj).nico_operation();
    ::nico::auto_chunking::operation_is_shared(h);
    ::nico::auto_chunking::a_vector_holds_the_operation(h);
    out_st.nico_hold_the_column(j, h);
  }
  if (out_init) {
    ok_out = true;
    return out;
  }
  return mat_t();
}

template <typename RowFn, typename V = stan::math::var_value<double>>
inline Eigen::Matrix<V, -1, -1>
nico_gpdp_pack_rows(const Eigen::Index n1, const Eigen::Index n2,
                  RowFn&& make_row, bool& ok_out) {
  using v_t = V;
  using vec_t = Eigen::Matrix<v_t, -1, 1>;
  using mat_t = Eigen::Matrix<v_t, -1, -1>;
  using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
  using mat_st_t = Eigen::DenseStorage<v_t, -1, -1, -1, 0>;
  ok_out = false;
  mat_t out;
  auto& out_st = reinterpret_cast<mat_st_t&>(out);
  bool out_init = false;
  for (Eigen::Index i = 0; i < n1; i++) {
    vec_t ri = make_row(i);
    if (!reinterpret_cast<const col_st_t&>(ri).nico_holds_an_operation()) {
      return mat_t();
    }
    if (!out_init) {
      out_st.nico_wait_in_rows(n1, n2);
      out_init = true;
    }
    const std::uintptr_t h = reinterpret_cast<const col_st_t&>(ri).nico_operation();
    ::nico::auto_chunking::operation_is_shared(h);
    ::nico::auto_chunking::a_vector_holds_the_operation(h);
    out_st.nico_hold_the_row(i, h);
  }
  if (out_init) {
    ok_out = true;
    return out;
  }
  return mat_t();
}

}  // namespace internal
#endif

/**
 * Returns a dot product covariance matrix. A member of Stan's Gaussian Process
 * Library.
 *
 * \f$k(x,x') = \sigma^2 + x \cdot x'\f$
 *
 * A dot product covariance matrix is the same covariance matrix
 * as in bayesian regression with \f$N(0,1)\f$ priors on regression coefficients
 * and a \f$N(0,\sigma^2)\f$ prior on the constant function. See Rasmussen and
 * Williams et al 2006, Chapter 4.
 *
 * @tparam T_x type of std::vector of elements
 * @tparam T_sigma type of sigma
 *
 * @param x std::vector of elements that can be used in dot product.
 *    This function assumes each element of x is the same size.
 * @param sigma constant function that can be used in stan::math::square
 * @return dot product covariance matrix that is positive semi-definite
 * @throw std::domain_error if sigma < 0, nan, inf or
 *   x is nan or infinite
 */
template <typename T_x, typename T_sigma>
Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>
gp_dot_prod_cov(const std::vector<Eigen::Matrix<T_x, -1, 1>> &x,
                const T_sigma &sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 087, 25 Nov: chunk by chunk in functions/gp_dot_prod_cov.hpp: x.size() x x.size() elements at least
  ////  min(49, chunk_size); the points data, read in place; sigma a var)
  if constexpr (::nico::chunked_functions::a_gp_covariance_takes<Eigen::Matrix<T_x, -1, 1>, T_sigma>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()) * static_cast<long>(x.size()))) {
      return ::nico::chunked_functions::gp_dot_prod_cov_by_chunks<Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>>(
          x, sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1> {
    //// (cut SB6 (4): the stop is the lambda's first statement, SB6 (2)'s form; it counts the result's x.size() squared)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_dot_prod_cov",
                                                                  static_cast<long>(x.size()) * static_cast<long>(x.size()));
#endif
  check_not_nan("gp_dot_prod_cov", "sigma", sigma);
  check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
  check_finite("gp_dot_prod_cov", "sigma", sigma);

  size_t x_size = x.size();
  for (size_t i = 0; i < x_size; ++i) {
    check_not_nan("gp_dot_prod_cov", "x", x[i]);
    check_finite("gp_dot_prod_cov", "x", x[i]);
  }

  Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>
      cov(x_size, x_size);
  if (x_size == 0) {
    return cov;
  }

  T_sigma sigma_sq = square(sigma);
  size_t block_size = 10;

  for (size_t jb = 0; jb < x_size; jb += block_size) {
    for (size_t ib = jb; ib < x_size; ib += block_size) {
      size_t j_end = std::min(x_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        cov.coeffRef(j, j) = sigma_sq + dot_self(x[j]);
        size_t i_end = std::min(x_size, ib + block_size);
        for (size_t i = std::max(ib, j + 1); i < i_end; ++i) {
          cov.coeffRef(j, i) = cov.coeffRef(i, j)
              = sigma_sq + dot_product(x[i], x[j]);
        }
      }
    }
  }
  cov.coeffRef(x_size - 1, x_size - 1) = sigma_sq + dot_self(x[x_size - 1]);
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x, T_sigma>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n = static_cast<Eigen::Index>(x.size());
      const bool any_held = (n > 0) && internal::nico_gpdp_any_vec_held(x);
      if (n > 0 && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        check_not_nan("gp_dot_prod_cov", "sigma", sigma);
        check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
        check_finite("gp_dot_prod_cov", "sigma", sigma);
        for (Eigen::Index i = 0; i < n; i++) {
          if (any_held) {
            const auto mn = min(x[static_cast<std::size_t>(i)]);
            const auto mx = max(x[static_cast<std::size_t>(i)]);
            check_not_nan("gp_dot_prod_cov", "x", mn);
            check_finite("gp_dot_prod_cov", "x", mn);
            check_finite("gp_dot_prod_cov", "x", mx);
          } else {
            check_not_nan("gp_dot_prod_cov", "x", x[static_cast<std::size_t>(i)]);
            check_finite("gp_dot_prod_cov", "x", x[static_cast<std::size_t>(i)]);
          }
        }
        const T_sigma sigma_sq = square(sigma);
        const Eigen::Index D = x[0].size();
        vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n));
        if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
          if (D > 0 && D <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(D)) && !any_held && ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48)
          if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
            std::array<vec_t, 48> coords;
            bool coords_ok = true;
            for (Eigen::Index d = 0; d < D; d++) {
              coords[static_cast<std::size_t>(d)] = internal::nico_gpdp_build_coord_vec(x, n, d, seed);
              if (!reinterpret_cast<const col_st_t&>(coords[static_cast<std::size_t>(d)]).nico_holds_an_operation()) {
                coords_ok = false; break;
              }
            }
            if (coords_ok) {
              return internal::nico_gpdp_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
                vec_t dp = add(sigma_sq, multiply(coords[0], v_t(x[static_cast<std::size_t>(j)].coeff(0))));
                for (Eigen::Index d = 1; d < D; d++) {
                  dp = add(dp, multiply(coords[static_cast<std::size_t>(d)], v_t(x[static_cast<std::size_t>(j)].coeff(d))));
                }
                return dp;
              }, nico_ok);
            }
          }
          return internal::nico_gpdp_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
            vec_t acc = seed;
            for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n; i0 += nico_piece) {
              const Eigen::Index blk = (n - i0 < nico_piece) ? (n - i0) : nico_piece;
              Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
              for (Eigen::Index q = 0; q < blk; q++) {
                const Eigen::Index i = i0 + q;
                chunk_v.coeffRef(q) = (i == j)
                    ? v_t(sigma_sq + dot_self(x[static_cast<std::size_t>(j)]))
                    : v_t(sigma_sq + dot_product(x[static_cast<std::size_t>(i)], x[static_cast<std::size_t>(j)]));
              }
              acc = append_row(acc, chunk_v);
            }
            return tail(acc, static_cast<int>(n));
          }, nico_ok);
        }
      } else if (n > 0 && n <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n * n)) && x[0].size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x[0].size())) || any_held)
                 && ::nico::auto_chunking::buffer_can_wait(x[0].size())
                 && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x[0].size()))) {
        check_not_nan("gp_dot_prod_cov", "sigma", sigma);
        check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
        check_finite("gp_dot_prod_cov", "sigma", sigma);
        for (Eigen::Index i = 0; i < n; i++) {
          const auto mn = min(x[static_cast<std::size_t>(i)]);
          const auto mx = max(x[static_cast<std::size_t>(i)]);
          check_not_nan("gp_dot_prod_cov", "x", mn);
          check_finite("gp_dot_prod_cov", "x", mn);
          check_finite("gp_dot_prod_cov", "x", mx);
        }
        Eigen::Matrix<v_t, -1, -1> cov = ::nico::chunked_var::stans_own_body([&]() { return Eigen::Matrix<v_t, -1, -1>(n, n); });
        const T_sigma sigma_sq = square(sigma);
        for (Eigen::Index j = 0; j < n; j++) {
          cov.coeffRef(j, j) = sigma_sq + dot_self(x[static_cast<std::size_t>(j)]);
          for (Eigen::Index i = j + 1; i < n; i++) {
            const v_t val = sigma_sq + dot_product(x[static_cast<std::size_t>(i)], x[static_cast<std::size_t>(j)]);
            cov.coeffRef(j, i) = val;
            cov.coeffRef(i, j) = val;
          }
        }
        nico_ok = true;
        return cov;
      }
    }
    return Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov>(x, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov, false>(
          [](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }, x, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }(x, sigma));
    } else {
      bool nico_ok = false;
      auto nico_res = nico_try_chunked(nico_ok);
      if (nico_ok) return nico_res;
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    bool nico_ok = false;
    auto nico_res = nico_try_chunked(nico_ok);
    if (nico_ok) return nico_res;
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a dot product covariance matrix. A member of Stan's Gaussian
 * Process Library.
 *
 * \f$k(x,x') = \sigma^2 + x \cdot x'\f$
 *
 * A dot product covariance matrix is the same covariance matrix
 * as in bayesian regression with \f$N(0,1)\f$ priors on regression coefficients
 * and a \f$N(0,\sigma^2)\f$ prior on the constant function. See Rasmussen and
 * Williams et al 2006, Chapter 4.
 *
 * @tparam T_x type of std::vector of double
 * @tparam T_sigma type of sigma
 *
 * @param x std::vector of elements that can be used in transpose
 *   and multiply
 *    This function assumes each element of x is the same size.
 * @param sigma constant function that can be used in stan::math::square
 * @return dot product covariance matrix that is positive semi-definite
 * @throw std::domain_error if sigma < 0, nan, inf or
 *   x is nan or infinite
 */
template <typename T_x, typename T_sigma>
Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>
gp_dot_prod_cov(const std::vector<T_x> &x, const T_sigma &sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 087, 25 Nov: chunk by chunk in functions/gp_dot_prod_cov.hpp, as above)
  if constexpr (::nico::chunked_functions::a_gp_covariance_takes<T_x, T_sigma>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()) * static_cast<long>(x.size()))) {
      return ::nico::chunked_functions::gp_dot_prod_cov_by_chunks<Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>>(
          x, sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1> {
    //// (cut SB6 (4): the stop is the lambda's first statement, SB6 (2)'s form; it counts the result's x.size() squared)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_dot_prod_cov",
                                                                  static_cast<long>(x.size()) * static_cast<long>(x.size()));
#endif
  check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
  check_finite("gp_dot_prod_cov", "sigma", sigma);

  size_t x_size = x.size();
  check_finite("gp_dot_prod_cov", "x", x);

  Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>
      cov(x_size, x_size);
  if (x_size == 0) {
    return cov;
  }

  T_sigma sigma_sq = square(sigma);
  size_t block_size = 10;

  for (size_t jb = 0; jb < x_size; jb += block_size) {
    for (size_t ib = jb; ib < x_size; ib += block_size) {
      size_t j_end = std::min(x_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        cov.coeffRef(j, j) = sigma_sq + x[j] * x[j];
        size_t i_end = std::min(x_size, ib + block_size);
        for (size_t i = std::max(ib, j + 1); i < i_end; ++i) {
          cov.coeffRef(j, i) = cov.coeffRef(i, j) = sigma_sq + x[i] * x[j];
        }
      }
    }
  }
  cov(x_size - 1, x_size - 1) = sigma_sq + x[x_size - 1] * x[x_size - 1];
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x, T_sigma>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value && is_stan_scalar<T_x>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n = static_cast<Eigen::Index>(x.size());
      if (n > 0 && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
        check_finite("gp_dot_prod_cov", "sigma", sigma);
        const T_sigma sigma_sq = square(sigma);
        if constexpr (std::is_same<T_x, double>::value) {
          double* const x_v_arena = ::nico::auto_chunking::numbers_on_the_arena(n);
          std::memcpy(x_v_arena, x.data(), static_cast<std::size_t>(n) * sizeof(double));
          Eigen::Map<const Eigen::Matrix<double, -1, 1>> x_v(x_v_arena, n);
          check_finite("gp_dot_prod_cov", "x", min(x_v));
          check_finite("gp_dot_prod_cov", "x", max(x_v));
          return internal::nico_gpdp_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
            return add(sigma_sq, multiply(x_v, v_t(x[static_cast<std::size_t>(j)])));
          }, nico_ok);
        } else {
          bool x_held = false;
          if constexpr (std::is_same<T_x, v_t>::value) {
            x_held = ::nico::auto_chunking::is_a_held_op_array(x)
                     || ::nico::auto_chunking::is_a_nuisance_array(x);
          }
          vec_t x_v = internal::nico_gpdp_build_scalar_vec(x, n);
          if (reinterpret_cast<const col_st_t&>(x_v).nico_holds_an_operation()) {
            check_finite("gp_dot_prod_cov", "x", min(x_v));
            check_finite("gp_dot_prod_cov", "x", max(x_v));
            return internal::nico_gpdp_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
              const v_t xj = internal::nico_gpdp_scalar_at(x, x_v, x_held, j);
              return add(sigma_sq, multiply(x_v, xj));
            }, nico_ok);
          }
        }
      }
    }
    return Eigen::Matrix<return_type_t<T_x, T_sigma>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov>(x, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov, false>(
          [](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }, x, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }(x, sigma));
    } else {
      bool nico_ok = false;
      auto nico_res = nico_try_chunked(nico_ok);
      if (nico_ok) return nico_res;
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    bool nico_ok = false;
    auto nico_res = nico_try_chunked(nico_ok);
    if (nico_ok) return nico_res;
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a dot product covariance matrix of differing
 * x's. A member of Stan's Gaussian Process Library.
 *
 * \f$k(x,x') = \sigma^2 + x \cdot x'\f$
 *
 * A dot product covariance matrix is the same covariance matrix
 * as in bayesian regression with \f$N(0,1)\f$ priors on regression coefficients
 * and a \f$N(0,\sigma^2)\f$ prior on the constant function. See Rasmussen and
 * Williams et al 2006, Chapter 4.
 *
 * @tparam T_x1 type of first std::vector of elements
 * @tparam T_x2 type of second std::vector of elements
 * @tparam T_sigma type of sigma
 *
 * @param x1 std::vector of elements that can be used in dot_product
 * @param x2 std::vector of elements that can be used in dot_product
 * @param sigma constant function that can be used in stan::math::square
 * @return dot product covariance matrix that is not always symmetric
 * @throw std::domain_error if sigma < 0, nan or inf
 *   or if x1 or x2 are nan or inf
 */
template <typename T_x1, typename T_x2, typename T_sigma>
Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1,
              -1>
gp_dot_prod_cov(const std::vector<Eigen::Matrix<T_x1, -1, 1>> &x1,
                const std::vector<Eigen::Matrix<T_x2, -1, 1>> &x2,
                const T_sigma &sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 087, 25 Nov: the cross form, x1.size() x x2.size() elements, chunk by chunk in
  ////  functions/gp_dot_prod_cov.hpp)
  if constexpr (::nico::chunked_functions::a_gp_cross_covariance_takes<Eigen::Matrix<T_x1, -1, 1>,
                                                                       Eigen::Matrix<T_x2, -1, 1>, T_sigma>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x1.size()) * static_cast<long>(x2.size()))) {
      return ::nico::chunked_functions::gp_dot_prod_cov_by_chunks<
          Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1>>(x1, x2, sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1> {
    //// (cut SB6 (4): the stop is the lambda's first statement, SB6 (2)'s form; it counts the result's x1 by x2)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_dot_prod_cov",
                                                                  static_cast<long>(x1.size()) * static_cast<long>(x2.size()));
#endif
  check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
  check_finite("gp_dot_prod_cov", "sigma", sigma);

  size_t x1_size = x1.size();
  size_t x2_size = x2.size();
  for (size_t i = 0; i < x1_size; ++i) {
    check_finite("gp_dot_prod_cov", "x1", x1[i]);
  }
  for (size_t i = 0; i < x2_size; ++i) {
    check_finite("gp_dot_prod_cov", "x2", x2[i]);
  }
  Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1,
                -1>
      cov(x1_size, x2_size);

  if (x1_size == 0 || x2_size == 0) {
    return cov;
  }

  T_sigma sigma_sq = square(sigma);
  size_t block_size = 10;

  for (size_t ib = 0; ib < x1_size; ib += block_size) {
    for (size_t jb = 0; jb < x2_size; jb += block_size) {
      size_t j_end = std::min(x2_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        size_t i_end = std::min(x1_size, ib + block_size);
        for (size_t i = ib; i < i_end; ++i) {
          cov(i, j) = sigma_sq + dot_product(x1[i], x2[j]);
        }
      }
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x1, T_x2, T_sigma>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n1 = static_cast<Eigen::Index>(x1.size());
      const Eigen::Index n2 = static_cast<Eigen::Index>(x2.size());
      const bool any_held = (n1 > 0 && internal::nico_gpdp_any_vec_held(x1))
                            || (n2 > 0 && internal::nico_gpdp_any_vec_held(x2));
      const bool can_cut1 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n1)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n1)));
      const bool can_cut2 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n2)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n2)));
      const bool cut1 = can_cut1 && (!can_cut2 || n1 >= n2);
      const bool cut2 = can_cut2 && !cut1;
      if (cut1 || cut2) {
        check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
        check_finite("gp_dot_prod_cov", "sigma", sigma);
        for (Eigen::Index i = 0; i < n1; i++) {
          if (any_held) { check_finite("gp_dot_prod_cov", "x1", min(x1[static_cast<std::size_t>(i)])); check_finite("gp_dot_prod_cov", "x1", max(x1[static_cast<std::size_t>(i)])); }
          else check_finite("gp_dot_prod_cov", "x1", x1[static_cast<std::size_t>(i)]);
        }
        for (Eigen::Index j = 0; j < n2; j++) {
          if (any_held) { check_finite("gp_dot_prod_cov", "x2", min(x2[static_cast<std::size_t>(j)])); check_finite("gp_dot_prod_cov", "x2", max(x2[static_cast<std::size_t>(j)])); }
          else check_finite("gp_dot_prod_cov", "x2", x2[static_cast<std::size_t>(j)]);
        }
        const T_sigma sigma_sq = square(sigma);
        const Eigen::Index D = x1[0].size();
        const Eigen::Index n_cut = cut1 ? n1 : n2;
        vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n_cut));
        if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
          if (D > 0 && D <= 48 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(D)) && !any_held && ::nico::auto_chunking::chunk_size_of_the_model() - 1 >= 48)
          if (::nico::auto_chunking::chunking_is_on() && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(48L)) {
            std::array<vec_t, 48> coords;  //// (x1 with x2)
            bool coords_ok = true;
            for (Eigen::Index d = 0; d < D; d++) {
              coords[static_cast<std::size_t>(d)] = cut1
                  ? internal::nico_gpdp_build_coord_vec(x1, n1, d, seed)
                  : internal::nico_gpdp_build_coord_vec(x2, n2, d, seed);
              if (!reinterpret_cast<const col_st_t&>(coords[static_cast<std::size_t>(d)]).nico_holds_an_operation()) {
                coords_ok = false; break;
              }
            }
            if (coords_ok) {
              if (cut1) {
                return internal::nico_gpdp_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                  vec_t dp = add(sigma_sq, multiply(coords[0], v_t(x2[static_cast<std::size_t>(j)].coeff(0))));
                  for (Eigen::Index d = 1; d < D; d++) {
                    dp = add(dp, multiply(coords[static_cast<std::size_t>(d)], v_t(x2[static_cast<std::size_t>(j)].coeff(d))));
                  }
                  return dp;
                }, nico_ok);
              } else {
                return internal::nico_gpdp_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                  vec_t dp = add(sigma_sq, multiply(coords[0], v_t(x1[static_cast<std::size_t>(i)].coeff(0))));
                  for (Eigen::Index d = 1; d < D; d++) {
                    dp = add(dp, multiply(coords[static_cast<std::size_t>(d)], v_t(x1[static_cast<std::size_t>(i)].coeff(d))));
                  }
                  return dp;
                }, nico_ok);
              }
            }
          }
          if (cut1) {
            return internal::nico_gpdp_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
              vec_t acc = seed;
              for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n1; i0 += nico_piece) {
                const Eigen::Index blk = (n1 - i0 < nico_piece) ? (n1 - i0) : nico_piece;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  chunk_v.coeffRef(q) = sigma_sq + dot_product(x1[static_cast<std::size_t>(i0 + q)], x2[static_cast<std::size_t>(j)]);
                }
                acc = append_row(acc, chunk_v);
              }
              return tail(acc, static_cast<int>(n1));
            }, nico_ok);
          } else {
            return internal::nico_gpdp_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
              vec_t acc = seed;
              for (Eigen::Index j0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); j0 < n2; j0 += nico_piece) {
                const Eigen::Index blk = (n2 - j0 < nico_piece) ? (n2 - j0) : nico_piece;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  chunk_v.coeffRef(q) = sigma_sq + dot_product(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j0 + q)]);
                }
                acc = append_row(acc, chunk_v);
              }
              return tail(acc, static_cast<int>(n2));
            }, nico_ok);
          }
        }
      } else if (n1 > 0 && n2 > 0 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n1 * n2)) && x1[0].size() > 0 && (::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x1[0].size())) || any_held)
                 && ::nico::auto_chunking::buffer_can_wait(x1[0].size())
                 && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x1[0].size()))) {
        check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
        check_finite("gp_dot_prod_cov", "sigma", sigma);
        for (Eigen::Index i = 0; i < n1; i++) {
          check_finite("gp_dot_prod_cov", "x1", min(x1[static_cast<std::size_t>(i)]));
          check_finite("gp_dot_prod_cov", "x1", max(x1[static_cast<std::size_t>(i)]));
        }
        for (Eigen::Index j = 0; j < n2; j++) {
          check_finite("gp_dot_prod_cov", "x2", min(x2[static_cast<std::size_t>(j)]));
          check_finite("gp_dot_prod_cov", "x2", max(x2[static_cast<std::size_t>(j)]));
        }
        Eigen::Matrix<v_t, -1, -1> cov = ::nico::chunked_var::stans_own_body([&]() { return Eigen::Matrix<v_t, -1, -1>(n1, n2); });
        const T_sigma sigma_sq = square(sigma);
        for (Eigen::Index j = 0; j < n2; j++) {
          for (Eigen::Index i = 0; i < n1; i++) {
            cov.coeffRef(i, j) = sigma_sq + dot_product(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]);
          }
        }
        nico_ok = true;
        return cov;
      }
    }
    return Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov>(x1, x2, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov, false>(
          [](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }, x1, x2, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }(x1, x2, sigma));
    } else {
      bool nico_ok = false;
      auto nico_res = nico_try_chunked(nico_ok);
      if (nico_ok) return nico_res;
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    bool nico_ok = false;
    auto nico_res = nico_try_chunked(nico_ok);
    if (nico_ok) return nico_res;
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Returns a dot product covariance matrix of
 * differing x's. A member of Stan's Gaussian Process Library.
 *
 * \f$k(x,x') = \sigma^2 + x \cdot x'\f$
 *
 * A dot product covariance matrix is the same covariance matrix
 * as in bayesian regression with \f$N(0,1)\f$ priors on regression coefficients
 * and a \f$N(0,\sigma^2)\f$ prior on the constant function. See Rasmussen and
 * Williams et al 2006, Chapter 4.
 *
 * @tparam T_x1 type of first std::vector of double
 * @tparam T_x2 type of second std::vector of double
 * @tparam T_sigma type of sigma
 *
 * @param x1 std::vector of elements that can be used in dot_product
 * @param x2 std::vector of elements that can be used in dot_product
 * @param sigma is the constant function that can be used in stan::math::square
 * @return dot product covariance matrix that is not always symmetric
 * @throw std::domain_error if sigma < 0, nan or inf
 *   or if x1 or x2 are nan or inf
 */
template <typename T_x1, typename T_x2, typename T_sigma>
Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1,
              -1>
gp_dot_prod_cov(const std::vector<T_x1> &x1, const std::vector<T_x2> &x2,
                const T_sigma &sigma) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (agent 087, 25 Nov: the cross form of numbers, chunk by chunk in functions/gp_dot_prod_cov.hpp)
  if constexpr (::nico::chunked_functions::a_gp_cross_covariance_takes<T_x1, T_x2, T_sigma>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x1.size()) * static_cast<long>(x2.size()))) {
      return ::nico::chunked_functions::gp_dot_prod_cov_by_chunks<
          Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1>>(x1, x2, sigma);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  auto nico_body_of_the_call = [&]() -> Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1> {
    //// (cut SB6 (4): the stop is the lambda's first statement, SB6 (2)'s form; it counts the result's x1 by x2)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_dot_prod_cov",
                                                                  static_cast<long>(x1.size()) * static_cast<long>(x2.size()));
#endif
  check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
  check_finite("gp_dot_prod_cov", "sigma", sigma);

  size_t x1_size = x1.size();
  size_t x2_size = x2.size();
  check_finite("gp_dot_prod_cov", "x1", x1);
  check_finite("gp_dot_prod_cov", "x2", x2);

  Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1,
                -1>
      cov(x1_size, x2_size);

  if (x1_size == 0 || x2_size == 0) {
    return cov;
  }

  T_sigma sigma_sq = square(sigma);

  for (size_t i = 0; i < x1_size; ++i) {
    for (size_t j = 0; j < x2_size; ++j) {
      cov(i, j) = sigma_sq + x1[i] * x2[j];
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x1, T_x2, T_sigma>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value
                  && is_stan_scalar<T_x1>::value && is_stan_scalar<T_x2>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n1 = static_cast<Eigen::Index>(x1.size());
      const Eigen::Index n2 = static_cast<Eigen::Index>(x2.size());
      const bool can_cut1 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n1)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n1)));
      const bool can_cut2 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n2)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n2)));
      const bool cut1 = can_cut1 && (!can_cut2 || n1 >= n2);
      const bool cut2 = can_cut2 && !cut1;
      if (cut1 || cut2) {
        check_nonnegative("gp_dot_prod_cov", "sigma", sigma);
        check_finite("gp_dot_prod_cov", "sigma", sigma);
        const T_sigma sigma_sq = square(sigma);
        if (cut1) {
          bool x2_held = false;
          vec_t x2_v;
          if constexpr (std::is_same<T_x2, v_t>::value) {
            x2_held = ::nico::auto_chunking::is_a_held_op_array(x2)
                      || ::nico::auto_chunking::is_a_nuisance_array(x2);
            if (x2_held) { x2_v = to_vector(x2); check_finite("gp_dot_prod_cov", "x2", min(x2_v)); check_finite("gp_dot_prod_cov", "x2", max(x2_v)); }
          }
          if (!x2_held) check_finite("gp_dot_prod_cov", "x2", x2);
          if constexpr (std::is_same<T_x1, double>::value) {
            double* const x1_v_arena = ::nico::auto_chunking::numbers_on_the_arena(n1);
            std::memcpy(x1_v_arena, x1.data(), static_cast<std::size_t>(n1) * sizeof(double));
            Eigen::Map<const Eigen::Matrix<double, -1, 1>> x1_v(x1_v_arena, n1);
            check_finite("gp_dot_prod_cov", "x1", min(x1_v));
            check_finite("gp_dot_prod_cov", "x1", max(x1_v));
            return internal::nico_gpdp_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
              const v_t x2j = internal::nico_gpdp_scalar_at(x2, x2_v, x2_held, j);
              return add(sigma_sq, multiply(x1_v, x2j));
            }, nico_ok);
          } else {
            vec_t x1_v = internal::nico_gpdp_build_scalar_vec(x1, n1);
            if (reinterpret_cast<const col_st_t&>(x1_v).nico_holds_an_operation()) {
              check_finite("gp_dot_prod_cov", "x1", min(x1_v));
              check_finite("gp_dot_prod_cov", "x1", max(x1_v));
              return internal::nico_gpdp_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                const v_t x2j = internal::nico_gpdp_scalar_at(x2, x2_v, x2_held, j);
                return add(sigma_sq, multiply(x1_v, x2j));
              }, nico_ok);
            }
          }
        } else {
          bool x1_held = false;
          vec_t x1_v;
          if constexpr (std::is_same<T_x1, v_t>::value) {
            x1_held = ::nico::auto_chunking::is_a_held_op_array(x1)
                      || ::nico::auto_chunking::is_a_nuisance_array(x1);
            if (x1_held) { x1_v = to_vector(x1); check_finite("gp_dot_prod_cov", "x1", min(x1_v)); check_finite("gp_dot_prod_cov", "x1", max(x1_v)); }
          }
          if (!x1_held) check_finite("gp_dot_prod_cov", "x1", x1);
          if constexpr (std::is_same<T_x2, double>::value) {
            double* const x2_v_arena = ::nico::auto_chunking::numbers_on_the_arena(n2);
            std::memcpy(x2_v_arena, x2.data(), static_cast<std::size_t>(n2) * sizeof(double));
            Eigen::Map<const Eigen::Matrix<double, -1, 1>> x2_v(x2_v_arena, n2);
            check_finite("gp_dot_prod_cov", "x2", min(x2_v));
            check_finite("gp_dot_prod_cov", "x2", max(x2_v));
            return internal::nico_gpdp_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
              const v_t x1i = internal::nico_gpdp_scalar_at(x1, x1_v, x1_held, i);
              return add(sigma_sq, multiply(x2_v, x1i));
            }, nico_ok);
          } else {
            vec_t x2_v = internal::nico_gpdp_build_scalar_vec(x2, n2);
            if (reinterpret_cast<const col_st_t&>(x2_v).nico_holds_an_operation()) {
              check_finite("gp_dot_prod_cov", "x2", min(x2_v));
              check_finite("gp_dot_prod_cov", "x2", max(x2_v));
              return internal::nico_gpdp_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                const v_t x1i = internal::nico_gpdp_scalar_at(x1, x1_v, x1_held, i);
                return add(sigma_sq, multiply(x2_v, x1i));
              }, nico_ok);
            }
          }
        }
      }
    }
    return Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2), decltype(sigma)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov>(x1, x2, sigma)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_dot_prod_cov, false>(
          [](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }, x1, x2, sigma);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2), decltype(sigma)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_dot_prod_cov(nico_a...); }(x1, x2, sigma));
    } else {
      bool nico_ok = false;
      auto nico_res = nico_try_chunked(nico_ok);
      if (nico_ok) return nico_res;
      return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
    }
  } else {
    bool nico_ok = false;
    auto nico_res = nico_try_chunked(nico_ok);
    if (nico_ok) return nico_res;
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
