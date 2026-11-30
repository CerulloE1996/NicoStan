#ifndef STAN_MATH_PRIM_FUN_GP_MATERN52_COV_HPP
#define STAN_MATH_PRIM_FUN_GP_MATERN52_COV_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_matern52_cov_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/divide_columns.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/square.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/abs.hpp>
#include <stan/math/prim/fun/add.hpp>
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/elt_multiply.hpp>
#include <stan/math/prim/fun/inv.hpp>
#include <stan/math/prim/fun/inv_square.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/prim/fun/minus.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cstring>
#endif
#include <stan/math/prim/fun/squared_distance.hpp>
#include <cmath>
#include <vector>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename T_v, typename V = stan::math::var_value<double>>
inline bool nico_gpm52_any_vec_held(const std::vector<T_v>& x) {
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
nico_gpm52_build_scalar_vec(const std::vector<T_x>& x, const Eigen::Index n) {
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
nico_gpm52_build_coord_vec(const std::vector<T_v>& x, const Eigen::Index n,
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
nico_gpm52_scalar_at(const std::vector<T_x>& x,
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
nico_gpm52_pack_columns(const Eigen::Index n1, const Eigen::Index n2,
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
nico_gpm52_pack_rows(const Eigen::Index n1, const Eigen::Index n2,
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
 * Returns a Matern 5/2 covariance matrix with one input vector
 *
 * \f[ k(x, x') = \sigma^2\bigg(1 +
 *  \frac{\sqrt{5}d(x, x')}{l} + \frac{5d(x, x')^2}{3l^2}\bigg)
 *   exp\bigg(-\frac{5 d(x, x')}{l}\bigg)
 * \f]
 *
 * where \f$ d(x, x') \f$ is the Euclidean distance.
 *
 * @tparam T_x type of elements contained in vector x
 * @tparam T_s type of element of sigma, the magnitude
 * @tparam T_l type of elements of length scale
 *
 * @param x std::vector of elements that can be used in stan::math::distance
 * @param length_scale length scale
 * @param sigma standard deviation that can be used in stan::math::square
 * @throw std::domain error if sigma <= 0, l <= 0, or x is nan or inf
 *
 */
template <typename T_x, typename T_s, typename T_l>
inline typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1,
                              -1>
gp_matern52_cov(const std::vector<T_x> &x, const T_s &sigma,
                const T_l &length_scale) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/gp_matern52_cov.hpp (agent 040, 25 Nov): x.size() x x.size()
  ////  elements more than min(48, chunk_size - 1); the points data, read in place; sigma and l numbers or vars)
  if constexpr (::nico::chunked_functions::a_gp_covariance_takes<T_x, T_s, T_l>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()) * static_cast<long>(x.size()))) {
      return ::nico::chunked_functions::gp_matern52_cov_by_chunks<
          typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1>>(x, sigma, length_scale);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs above min(48, chunk_size - 1) elements)
  auto nico_body_of_the_call = [&]() -> typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1> {
    //// (cut SB6 (4): the stop is the lambda's first statement, SB6 (2)'s form; it counts the result's x.size() squared)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_matern52_cov",
                                                                  static_cast<long>(x.size()) * static_cast<long>(x.size()));
#endif
  using std::exp;
  using std::sqrt;

  size_t x_size = x.size();
  Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1>
      cov(x_size, x_size);

  if (x_size == 0) {
    return cov;
  }

  for (size_t n = 0; n < x_size; ++n) {
    check_not_nan("gp_matern52_cov", "x", x[n]);
  }

  check_positive_finite("gp_matern52_cov", "magnitude", sigma);
  check_positive_finite("gp_matern52_cov", "length scale", length_scale);

  T_s sigma_sq = square(sigma);
  T_l root_5_inv_l = sqrt(5.0) / length_scale;
  T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));

  size_t block_size = 10;
  for (size_t jb = 0; jb < x_size; jb += block_size) {
    for (size_t ib = jb; ib < x_size; ib += block_size) {
      size_t j_end = std::min(x_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        cov.coeffRef(j, j) = sigma_sq;
        size_t i_end = std::min(x_size, ib + block_size);
        for (size_t i = std::max(ib, j + 1); i < i_end; ++i) {
          return_type_t<T_x> sq_distance = squared_distance(x[i], x[j]);
          return_type_t<T_x> dist = sqrt(sq_distance);
          cov.coeffRef(j, i) = cov.coeffRef(i, j)
              = sigma_sq
                * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_distance)
                * exp(-root_5_inv_l * dist);
        }
      }
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x, T_s, T_l>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n = static_cast<Eigen::Index>(x.size());
      const char *function = "gp_matern52_cov";
      if (n > 0 && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        if constexpr (is_stan_scalar<T_x>::value) {
          check_positive_finite(function, "magnitude", sigma);
          check_positive_finite(function, "length scale", length_scale);
          const T_s sigma_sq = square(sigma);
          const T_l root_5_inv_l = std::sqrt(5.0) / length_scale; const T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));
          if constexpr (std::is_same<T_x, double>::value) {
            double* const xv_arena = ::nico::auto_chunking::numbers_on_the_arena(n);
            std::memcpy(xv_arena, x.data(), static_cast<std::size_t>(n) * sizeof(double));
            Eigen::Map<const Eigen::Matrix<double, -1, 1>> xv(xv_arena, n);
            check_not_nan(function, "x", min(xv));
            return internal::nico_gpm52_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
              const v_t xj = v_t(x[static_cast<std::size_t>(j)]);
              const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
            }, nico_ok);
          } else {
            bool x_held = false;
            if constexpr (std::is_same<T_x, v_t>::value) {
              x_held = ::nico::auto_chunking::is_a_held_op_array(x)
                       || ::nico::auto_chunking::is_a_nuisance_array(x);
            }
            vec_t xv = internal::nico_gpm52_build_scalar_vec(x, n);
            if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
              check_not_nan(function, "x", min(xv));
              return internal::nico_gpm52_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
                const v_t xj = internal::nico_gpm52_scalar_at(x, xv, x_held, j);
                const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
              }, nico_ok);
            }
          }
        } else if constexpr (is_eigen_vector<T_x>::value) {
          const bool any_held = internal::nico_gpm52_any_vec_held(x);
          const size_t x_obs_size = stan::math::size(x[0]);
          for (Eigen::Index i = 0; i < n; i++) {
            check_size_match(function, "x row", x_obs_size, "x's other row", stan::math::size(x[static_cast<std::size_t>(i)]));
            if (any_held) check_not_nan(function, "x", min(x[static_cast<std::size_t>(i)]));
            else check_not_nan(function, "x", x[static_cast<std::size_t>(i)]);
          }
          check_positive_finite(function, "magnitude", sigma);
          check_positive_finite(function, "length scale", length_scale);
          const T_s sigma_sq = square(sigma);
          const T_l root_5_inv_l = std::sqrt(5.0) / length_scale; const T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));
          vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n));
          if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
            if (x_obs_size == 1 && !any_held) {
              vec_t xv = internal::nico_gpm52_build_coord_vec(x, n, 0, seed);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                return internal::nico_gpm52_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
                  const v_t xj = v_t(x[static_cast<std::size_t>(j)].coeff(0));
                  const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
                }, nico_ok);
              }
            }
            return internal::nico_gpm52_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
              vec_t acc = seed;
              for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n; i0 += nico_piece) {
                const Eigen::Index blk = (n - i0 < nico_piece) ? (n - i0) : nico_piece;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  const Eigen::Index i = i0 + q;
                  if (i == j) {
                    chunk_v.coeffRef(q) = v_t(sigma_sq);
                  } else {
                    const auto sq_dist = squared_distance(x[static_cast<std::size_t>(i)], x[static_cast<std::size_t>(j)]); const auto dist = sqrt(sq_dist);
                    chunk_v.coeffRef(q) = v_t(sigma_sq * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_dist) * exp(-root_5_inv_l * dist));
                  }
                }
                acc = append_row(acc, chunk_v);
              }
              return tail(acc, static_cast<int>(n));
            }, nico_ok);
          }
        }
      } else if constexpr (is_eigen_vector<T_x>::value) {
        if (n > 0 && n <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n * n)) && x[0].size() > 0) {
          const bool any_held = internal::nico_gpm52_any_vec_held(x);
          if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x[0].size())) || any_held)
              && ::nico::auto_chunking::buffer_can_wait(x[0].size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x[0].size()))) {
            const size_t x_obs_size = stan::math::size(x[0]);
            for (Eigen::Index i = 0; i < n; i++) {
              check_size_match(function, "x row", x_obs_size, "x's other row", stan::math::size(x[static_cast<std::size_t>(i)]));
              check_not_nan(function, "x", min(x[static_cast<std::size_t>(i)]));
            }
            check_positive_finite(function, "magnitude", sigma);
            check_positive_finite(function, "length scale", length_scale);
            const T_s sigma_sq = square(sigma);
            const T_l root_5_inv_l = std::sqrt(5.0) / length_scale; const T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));
            Eigen::Matrix<v_t, -1, -1> cov = ::nico::chunked_var::stans_own_body([&]() { return Eigen::Matrix<v_t, -1, -1>(n, n); });
            for (Eigen::Index j = 0; j < n; j++) {
              cov.coeffRef(j, j) = sigma_sq;
              for (Eigen::Index i = j + 1; i < n; i++) {
                const auto sq_dist = squared_distance(x[static_cast<std::size_t>(i)], x[static_cast<std::size_t>(j)]); const auto dist = sqrt(sq_dist);
                const v_t val = sigma_sq * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_dist) * exp(-root_5_inv_l * dist);
                cov.coeffRef(i, j) = val;
                cov.coeffRef(j, i) = val;
              }
            }
            nico_ok = true;
            return cov;
          }
        }
      }
    }
    return typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(sigma), decltype(length_scale)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov>(x, sigma, length_scale)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov, false>(
          [](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }, x, sigma, length_scale);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(sigma), decltype(length_scale)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }(x, sigma, length_scale));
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
 * Returns a Matern 5/2 covariance matrix with one input vector
 * with automatic relevance determination (ARD).
 *
 * \f[ k(x, x') = \sigma^2\bigg(1 +
 *  \sqrt{5}\sqrt{\sum_{k=1}^{K}\frac{d(x, x')^2}{l_k^2}} +
 *  \frac{5}{3} \sqrt{\sum_{k=1}^{K}\frac{d(x, x')^2}{l_k^2}}\bigg)
 *  exp\bigg(-\frac{5}{3}\bigg(\sqrt{\sum_{k=1}^K{\frac{d(x, x')^2}{l_k^2}}
 *  }\bigg)\bigg)
 * \f]
 *
 * where \f$ d(x, x') \f$ is the Euclidean distance.
 *
 * @tparam T_x type of elements contained in vector x
 * @tparam T_s type of element of sigma, the magnitude
 * @tparam T_l type of elements in vector of length scale
 *
 * @param x std::vector of elements that can be used in stan::math::distance
 * @param length_scale length scale
 * @param sigma standard deviation that can be used in stan::math::square
 * @throw std::domain error if sigma <= 0, l <= 0, or x is nan or inf
 * @throw std::invalid_argument if length scale size != dimension of x
 */
template <typename T_x, typename T_s, typename T_l>
inline typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1,
                              -1>
gp_matern52_cov(const std::vector<Eigen::Matrix<T_x, -1, 1>> &x,
                const T_s &sigma, const std::vector<T_l> &length_scale) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type;
    ////  it counts the result's x.size() squared)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_matern52_cov",
                                                                  static_cast<long>(x.size()) * static_cast<long>(x.size()));
#endif
  using std::exp;

  size_t x_size = x.size();
  Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1>
      cov(x_size, x_size);
  if (x_size == 0) {
    return cov;
  }

  size_t l_size = length_scale.size();
  for (size_t n = 0; n < x_size; ++n) {
    check_not_nan("gp_matern52_cov", "x", x[n]);
  }

  check_positive_finite("gp_matern52_cov", "magnitude", sigma);
  check_positive_finite("gp_matern52_cov", "length scale", length_scale);
  check_size_match("gp_matern52_cov", "x dimension", x[0].size(),
                   "number of length scales", l_size);

  T_s sigma_sq = square(sigma);
  double root_5 = sqrt(5.0);
  double five_thirds = 5.0 / 3.0;

  std::vector<Eigen::Matrix<return_type_t<T_x, T_l>, -1, 1>> x_new
      = divide_columns(x, length_scale);
  size_t block_size = 10;

  for (size_t jb = 0; jb < x_size; jb += block_size) {
    for (size_t ib = jb; ib < x_size; ib += block_size) {
      size_t j_end = std::min(x_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        cov.coeffRef(j, j) = sigma_sq;
        size_t i_end = std::min(x_size, ib + block_size);
        for (size_t i = std::max(ib, j + 1); i < i_end; ++i) {
          return_type_t<T_x, T_l> sq_distance
              = squared_distance(x_new[i], x_new[j]);
          return_type_t<T_x, T_l> dist = sqrt(sq_distance);
          cov.coeffRef(j, i) = cov.coeffRef(i, j)
              = sigma_sq * (1.0 + root_5 * dist + five_thirds * sq_distance)
                * exp(-root_5 * dist);
        }
      }
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x, T_s, T_l>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n = static_cast<Eigen::Index>(x.size());
      const char *function = "gp_matern52_cov";
      if (n > 0 && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        const bool any_held = internal::nico_gpm52_any_vec_held(x);
        for (Eigen::Index i = 0; i < n; i++) {
          if (any_held) check_not_nan(function, "x", min(x[static_cast<std::size_t>(i)]));
          else check_not_nan(function, "x", x[static_cast<std::size_t>(i)]);
        }
        check_positive_finite(function, "magnitude", sigma);
        check_positive_finite(function, "length scale", length_scale);
        const Eigen::Index D = static_cast<Eigen::Index>(length_scale.size());
        check_size_match(function, "x dimension", x[0].size(), "number of length scales", D);
        const T_s sigma_sq = square(sigma);
        vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n));
        if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
          if (D == 1 && !any_held) {
            const T_l root_5_inv_l = std::sqrt(5.0) / length_scale[0];
            vec_t xv = internal::nico_gpm52_build_coord_vec(x, n, 0, seed);
            if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
              return internal::nico_gpm52_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
                const v_t xj = v_t(x[static_cast<std::size_t>(j)].coeff(0));
                const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
              }, nico_ok);
            }
          }
          //// (the D inverse squared length scales in the store of the evaluation made once, taken only when cached)
          static_assert(sizeof(T_l) == sizeof(double), "a length scale fits in one number");
          T_l* inv_l_sq = nullptr;
          const bool use_cache = (D > 0 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(D)));
          if (use_cache) {
            inv_l_sq = reinterpret_cast<T_l*>(::nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(D)));
            for (Eigen::Index d = 0; d < D; d++) new (&inv_l_sq[static_cast<std::size_t>(d)]) T_l(T_l(1.0) / square(length_scale[static_cast<std::size_t>(d)]));
          }
          return internal::nico_gpm52_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
            vec_t acc = seed;
            for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n; i0 += nico_piece) {
              const Eigen::Index blk = (n - i0 < nico_piece) ? (n - i0) : nico_piece;
              Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
              for (Eigen::Index q = 0; q < blk; q++) {
                const Eigen::Index i = i0 + q;
                if (i == j) {
                  chunk_v.coeffRef(q) = v_t(sigma_sq);
                } else {
                  return_type_t<T_x, T_l> sq_dist = 0.0;
                  bool any_nz = false;
                  for (Eigen::Index d = 0; d < D; d++) {
                    const auto dx = x[static_cast<std::size_t>(i)].coeff(d) - x[static_cast<std::size_t>(j)].coeff(d);
                    if (value_of(dx) != 0.0 || !std::is_same<T_x, double>::value) {
                      any_nz = true;
                      const T_l w = use_cache ? inv_l_sq[static_cast<std::size_t>(d)] : (T_l(1.0) / square(length_scale[static_cast<std::size_t>(d)]));
                      sq_dist += square(dx) * w;
                    }
                  }
                  chunk_v.coeffRef(q) = any_nz ? v_t(sigma_sq * (1.0 + std::sqrt(5.0) * sqrt(sq_dist) + (5.0 / 3.0) * sq_dist) * exp(-std::sqrt(5.0) * sqrt(sq_dist))) : v_t(sigma_sq);
                }
              }
              acc = append_row(acc, chunk_v);
            }
            return tail(acc, static_cast<int>(n));
          }, nico_ok);
        }
      }
    }
    return typename Eigen::Matrix<return_type_t<T_x, T_s, T_l>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(sigma), decltype(length_scale)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov>(x, sigma, length_scale)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov, false>(
          [](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }, x, sigma, length_scale);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(sigma), decltype(length_scale)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }(x, sigma, length_scale));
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
 * Returns a Matern 5/2 covariance matrix with two different input vectors
 *
 * \f[ k(x, x') = \sigma^2\bigg(1 +
 *  \frac{\sqrt{5}d(x, x')}{l} + \frac{5d(x, x')^2}{3l^2}\bigg)
 *   exp\bigg(-\frac{5 d(x, x')}{l}\bigg)
 * \f]
 *
 * where \f$ d(x, x') \f$ is the Euclidean distance.
 *
 * @tparam T_x1 type of elements contained in vector x1
 * @tparam T_x2 type of elements contained in vector x2
 * @tparam T_s type of element of sigma, the magnitude
 * @tparam T_l type of elements of length scale
 *
 * @param x1 std::vector of elements that can be used in
 * stan::math::distance
 * @param x2 std::vector of elements that can be used in
 * stan::math::distance
 * @param length_scale length scale
 * @param sigma standard deviation that can be used in stan::math::square
 * @throw std::domain error if sigma <= 0, l <= 0, or x is nan or inf
 *
 */
template <typename T_x1, typename T_x2, typename T_s, typename T_l>
inline typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>,
                              -1, -1>
gp_matern52_cov(const std::vector<T_x1> &x1, const std::vector<T_x2> &x2,
                const T_s &sigma, const T_l &length_scale) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1, -1> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type;
    ////  it counts the result's x1 by x2)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_matern52_cov",
                                                                  static_cast<long>(x1.size()) * static_cast<long>(x2.size()));
#endif
  using std::exp;

  size_t x1_size = x1.size();
  size_t x2_size = x2.size();
  Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1,
                -1>
      cov(x1_size, x2_size);

  if (x1_size == 0 || x2_size == 0) {
    return cov;
  }

  for (size_t n = 0; n < x1_size; ++n) {
    check_not_nan("gp_matern52_cov", "x1", x1[n]);
  }
  for (size_t n = 0; n < x2_size; ++n) {
    check_not_nan("gp_matern52_cov", "x1", x2[n]);
  }

  check_positive_finite("gp_matern52_cov", "magnitude", sigma);
  check_positive_finite("gp_matern52_cov", "length scale", length_scale);

  T_s sigma_sq = square(sigma);
  T_l root_5_inv_l = sqrt(5.0) / length_scale;
  T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));

  size_t block_size = 10;

  for (size_t ib = 0; ib < x1_size; ib += block_size) {
    for (size_t jb = 0; jb < x2_size; jb += block_size) {
      size_t j_end = std::min(x2_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        size_t i_end = std::min(x1_size, ib + block_size);
        for (size_t i = ib; i < i_end; ++i) {
          return_type_t<T_x1, T_x2> sq_distance
              = squared_distance(x1[i], x2[j]);
          return_type_t<T_x1, T_x2> dist = sqrt(sq_distance);
          cov.coeffRef(i, j)
              = sigma_sq
                * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_distance)
                * exp(-root_5_inv_l * dist);
        }
      }
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x1, T_x2, T_s, T_l>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n1 = static_cast<Eigen::Index>(x1.size());
      const Eigen::Index n2 = static_cast<Eigen::Index>(x2.size());
      const char *function = "gp_matern52_cov";
      const bool can_cut1 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n1)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n1)));
      const bool can_cut2 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n2)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n2)));
      const bool cut1 = can_cut1 && (!can_cut2 || n1 >= n2);
      const bool cut2 = can_cut2 && !cut1;
      if constexpr (is_stan_scalar<T_x1>::value && is_stan_scalar<T_x2>::value) {
        if (cut1 || cut2) {
          check_positive_finite(function, "magnitude", sigma);
          check_positive_finite(function, "length scale", length_scale);
          const T_s sigma_sq = square(sigma);
          const T_l root_5_inv_l = std::sqrt(5.0) / length_scale; const T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));
          if (cut1) {
            bool x2_held = false;
            vec_t x2_v;
            if constexpr (std::is_same<T_x2, v_t>::value) {
              x2_held = ::nico::auto_chunking::is_a_held_op_array(x2)
                        || ::nico::auto_chunking::is_a_nuisance_array(x2);
              if (x2_held) { x2_v = to_vector(x2); check_not_nan(function, "x2", min(x2_v)); }
            }
            if (!x2_held) {
              for (Eigen::Index j = 0; j < n2; j++) check_not_nan(function, "x2", x2[static_cast<std::size_t>(j)]);
            }
            if constexpr (std::is_same<T_x1, double>::value) {
              double* const xv_arena = ::nico::auto_chunking::numbers_on_the_arena(n1);
              std::memcpy(xv_arena, x1.data(), static_cast<std::size_t>(n1) * sizeof(double));
              Eigen::Map<const Eigen::Matrix<double, -1, 1>> xv(xv_arena, n1);
              check_not_nan(function, "x1", min(xv));
              return internal::nico_gpm52_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                const v_t xj = internal::nico_gpm52_scalar_at(x2, x2_v, x2_held, j);
                const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
              }, nico_ok);
            } else {
              vec_t xv = internal::nico_gpm52_build_scalar_vec(x1, n1);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                check_not_nan(function, "x1", min(xv));
                return internal::nico_gpm52_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                  const v_t xj = internal::nico_gpm52_scalar_at(x2, x2_v, x2_held, j);
                  const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
                }, nico_ok);
              }
            }
          } else {
            bool x1_held = false;
            vec_t x1_v;
            if constexpr (std::is_same<T_x1, v_t>::value) {
              x1_held = ::nico::auto_chunking::is_a_held_op_array(x1)
                        || ::nico::auto_chunking::is_a_nuisance_array(x1);
              if (x1_held) { x1_v = to_vector(x1); check_not_nan(function, "x1", min(x1_v)); }
            }
            if (!x1_held) {
              for (Eigen::Index i = 0; i < n1; i++) check_not_nan(function, "x1", x1[static_cast<std::size_t>(i)]);
            }
            if constexpr (std::is_same<T_x2, double>::value) {
              double* const xv_arena = ::nico::auto_chunking::numbers_on_the_arena(n2);
              std::memcpy(xv_arena, x2.data(), static_cast<std::size_t>(n2) * sizeof(double));
              Eigen::Map<const Eigen::Matrix<double, -1, 1>> xv(xv_arena, n2);
              check_not_nan(function, "x2", min(xv));
              return internal::nico_gpm52_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                const v_t xj = internal::nico_gpm52_scalar_at(x1, x1_v, x1_held, i);
                const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
              }, nico_ok);
            } else {
              vec_t xv = internal::nico_gpm52_build_scalar_vec(x2, n2);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                check_not_nan(function, "x2", min(xv));
                return internal::nico_gpm52_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                  const v_t xj = internal::nico_gpm52_scalar_at(x1, x1_v, x1_held, i);
                  const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
                }, nico_ok);
              }
            }
          }
        }
      } else if constexpr (is_eigen_vector<T_x1>::value && is_eigen_vector<T_x2>::value) {
        const bool any_held = (n1 > 0 && internal::nico_gpm52_any_vec_held(x1))
                              || (n2 > 0 && internal::nico_gpm52_any_vec_held(x2));
        if (cut1 || cut2) {
          const size_t x1_obs_size = stan::math::size(x1[0]);
          for (Eigen::Index i = 0; i < n1; i++) {
            check_size_match(function, "x1's row", x1_obs_size, "x1's other row", stan::math::size(x1[static_cast<std::size_t>(i)]));
            if (any_held) check_not_nan(function, "x1", min(x1[static_cast<std::size_t>(i)]));
            else check_not_nan(function, "x1", x1[static_cast<std::size_t>(i)]);
          }
          for (Eigen::Index j = 0; j < n2; j++) {
            check_size_match(function, "x1's row", x1_obs_size, "x2's other row", stan::math::size(x2[static_cast<std::size_t>(j)]));
            if (any_held) check_not_nan(function, "x2", min(x2[static_cast<std::size_t>(j)]));
            else check_not_nan(function, "x2", x2[static_cast<std::size_t>(j)]);
          }
          check_positive_finite(function, "magnitude", sigma);
          check_positive_finite(function, "length scale", length_scale);
          const T_s sigma_sq = square(sigma);
          const T_l root_5_inv_l = std::sqrt(5.0) / length_scale; const T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));
          const Eigen::Index n_cut = cut1 ? n1 : n2;
          vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n_cut));
          if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
            if (x1_obs_size == 1 && !any_held) {
              vec_t xv = cut1
                  ? internal::nico_gpm52_build_coord_vec(x1, n1, 0, seed)
                  : internal::nico_gpm52_build_coord_vec(x2, n2, 0, seed);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                if (cut1) {
                  return internal::nico_gpm52_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                    const v_t xj = v_t(x2[static_cast<std::size_t>(j)].coeff(0));
                    const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
                  }, nico_ok);
                } else {
                  return internal::nico_gpm52_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                    const v_t xj = v_t(x1[static_cast<std::size_t>(i)].coeff(0));
                    const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
                  }, nico_ok);
                }
              }
            }
            if (cut1) {
              return internal::nico_gpm52_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                vec_t acc = seed;
                for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n1; i0 += nico_piece) {
                  const Eigen::Index blk = (n1 - i0 < nico_piece) ? (n1 - i0) : nico_piece;
                  Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index q = 0; q < blk; q++) {
                    const Eigen::Index i = i0 + q;
                    const auto sq_dist = squared_distance(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]); const auto dist = sqrt(sq_dist);
                    chunk_v.coeffRef(q) = v_t(sigma_sq * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_dist) * exp(-root_5_inv_l * dist));
                  }
                  acc = append_row(acc, chunk_v);
                }
                return tail(acc, static_cast<int>(n1));
              }, nico_ok);
            } else {
              return internal::nico_gpm52_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                vec_t acc = seed;
                for (Eigen::Index j0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); j0 < n2; j0 += nico_piece) {
                  const Eigen::Index blk = (n2 - j0 < nico_piece) ? (n2 - j0) : nico_piece;
                  Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index q = 0; q < blk; q++) {
                    const Eigen::Index j = j0 + q;
                    const auto sq_dist = squared_distance(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]); const auto dist = sqrt(sq_dist);
                    chunk_v.coeffRef(q) = v_t(sigma_sq * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_dist) * exp(-root_5_inv_l * dist));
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
          const size_t x1_obs_size = stan::math::size(x1[0]);
          for (Eigen::Index i = 0; i < n1; i++) {
            check_size_match(function, "x1's row", x1_obs_size, "x1's other row", stan::math::size(x1[static_cast<std::size_t>(i)]));
            check_not_nan(function, "x1", min(x1[static_cast<std::size_t>(i)]));
          }
          for (Eigen::Index j = 0; j < n2; j++) {
            check_size_match(function, "x1's row", x1_obs_size, "x2's other row", stan::math::size(x2[static_cast<std::size_t>(j)]));
            check_not_nan(function, "x2", min(x2[static_cast<std::size_t>(j)]));
          }
          check_positive_finite(function, "magnitude", sigma);
          check_positive_finite(function, "length scale", length_scale);
          const T_s sigma_sq = square(sigma);
          const T_l root_5_inv_l = std::sqrt(5.0) / length_scale; const T_l inv_l_sq_5_3 = 5.0 / (3.0 * square(length_scale));
          Eigen::Matrix<v_t, -1, -1> cov = ::nico::chunked_var::stans_own_body([&]() { return Eigen::Matrix<v_t, -1, -1>(n1, n2); });
          for (Eigen::Index j = 0; j < n2; j++) {
            for (Eigen::Index i = 0; i < n1; i++) {
              const auto sq_dist = squared_distance(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]); const auto dist = sqrt(sq_dist);
              cov.coeffRef(i, j) = sigma_sq * (1.0 + root_5_inv_l * dist + inv_l_sq_5_3 * sq_dist) * exp(-root_5_inv_l * dist);
            }
          }
          nico_ok = true;
          return cov;
        }
      }
    }
    return typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2), decltype(sigma), decltype(length_scale)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov>(x1, x2, sigma, length_scale)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov, false>(
          [](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }, x1, x2, sigma, length_scale);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2), decltype(sigma), decltype(length_scale)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }(x1, x2, sigma, length_scale));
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
 * Returns a Matern 5/2 covariance matrix with two input vectors
 * with automatic relevance determination (ARD).
 *
 * \f[ k(x, x') = \sigma^2\bigg(1 +
 *  \sqrt{5}\sqrt{\sum_{k=1}^{K}\frac{d(x, x')^2}{l_k^2}} +
 *  \frac{5}{3} \sqrt{\sum_{k=1}^{K}\frac{d(x, x')^2}{l_k^2}}\bigg)
 *  exp\bigg(-\frac{5}{3}\bigg(\sqrt{\sum_{k=1}^K{\frac{d(x, x')^2}{l_k^2}}
 *  }\bigg)\bigg)
 * \f]
 *
 * where \f$ d(x, x') \f$ is the Euclidean distance.
 *
 * @tparam T_x1 type of elements contained in vector x1
 * @tparam T_x2 type of elements contained in vector x2
 * @tparam T_s type of element of sigma, the  magnitude
 * @tparam T_l type of elements in vector of length scale
 *
 * @param x1 std::vector of elements that can be used in
 * stan::math::distance
 * @param x2 std::vector of elements that can be used in
 * stan::math::distance
 * @param length_scale length scale
 * @param sigma standard deviation that can be used in stan::math::square
 * @throw std::domain error if sigma <= 0, l <= 0, or x is nan or inf
 * @throw std::invalid_argument if length scale size != dimension of x1 or
 * x2
 *
 */
template <typename T_x1, typename T_x2, typename T_s, typename T_l>
inline typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>,
                              -1, -1>
gp_matern52_cov(const std::vector<Eigen::Matrix<T_x1, -1, 1>> &x1,
                const std::vector<Eigen::Matrix<T_x2, -1, 1>> &x2,
                const T_s &sigma, const std::vector<T_l> &length_scale) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1, -1> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type;
    ////  it counts the result's x1 by x2)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_matern52_cov",
                                                                  static_cast<long>(x1.size()) * static_cast<long>(x2.size()));
#endif
  using std::exp;

  size_t x1_size = x1.size();
  size_t x2_size = x2.size();
  Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1,
                -1>
      cov(x1_size, x2_size);

  if (x1_size == 0 || x2_size == 0) {
    return cov;
  }

  size_t l_size = length_scale.size();

  for (size_t n = 0; n < x1_size; ++n) {
    check_not_nan("gp_matern52_cov", "x1", x1[n]);
  }
  for (size_t n = 0; n < x2_size; ++n) {
    check_not_nan("gp_matern52_cov", "x1", x2[n]);
  }

  check_positive_finite("gp_matern52_cov", "magnitude", sigma);
  check_positive_finite("gp_matern52_cov", "length scale", length_scale);
  check_size_match("gp_matern52_cov", "x dimension", x1[0].size(),
                   "number of length scales", l_size);
  check_size_match("gp_matern52_cov", "x dimension", x2[0].size(),
                   "number of length scales", l_size);

  T_s sigma_sq = square(sigma);
  double root_5 = sqrt(5.0);
  double five_thirds = 5.0 / 3.0;

  std::vector<Eigen::Matrix<return_type_t<T_x1, T_l>, -1, 1>> x1_new
      = divide_columns(x1, length_scale);
  std::vector<Eigen::Matrix<return_type_t<T_x2, T_l>, -1, 1>> x2_new
      = divide_columns(x2, length_scale);
  size_t block_size = 10;

  for (size_t ib = 0; ib < x1_size; ib += block_size) {
    for (size_t jb = 0; jb < x2_size; jb += block_size) {
      size_t j_end = std::min(x2_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        size_t i_end = std::min(x1_size, ib + block_size);
        for (size_t i = ib; i < i_end; ++i) {
          return_type_t<T_x1, T_x2, T_l> sq_distance
              = squared_distance(x1_new[i], x2_new[j]);
          return_type_t<T_x1, T_x2, T_l> dist = sqrt(sq_distance);
          cov.coeffRef(i, j)
              = sigma_sq * (1.0 + root_5 * dist + five_thirds * sq_distance)
                * exp(-root_5 * dist);
        }
      }
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x1, T_x2, T_s, T_l>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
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
        const char *function = "gp_matern52_cov";
        const bool any_held = internal::nico_gpm52_any_vec_held(x1) || internal::nico_gpm52_any_vec_held(x2);
        for (Eigen::Index i = 0; i < n1; i++) {
          if (any_held) check_not_nan(function, "x1", min(x1[static_cast<std::size_t>(i)]));
          else check_not_nan(function, "x1", x1[static_cast<std::size_t>(i)]);
        }
        for (Eigen::Index j = 0; j < n2; j++) {
          if (any_held) check_not_nan(function, "x2", min(x2[static_cast<std::size_t>(j)]));
          else check_not_nan(function, "x2", x2[static_cast<std::size_t>(j)]);
        }
        check_positive_finite(function, "magnitude", sigma);
        check_positive_finite(function, "length scale", length_scale);
        const Eigen::Index D = static_cast<Eigen::Index>(length_scale.size());
        for (Eigen::Index i = 0; i < n1; i++) check_size_match(function, "x1's row", stan::math::size(x1[static_cast<std::size_t>(i)]), "number of length scales", D);
        for (Eigen::Index j = 0; j < n2; j++) check_size_match(function, "x2's row", stan::math::size(x2[static_cast<std::size_t>(j)]), "number of length scales", D);
        const T_s sigma_sq = square(sigma);
        const Eigen::Index n_cut = cut1 ? n1 : n2;
        vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n_cut));
        if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
          if (D == 1 && !any_held) {
            const T_l root_5_inv_l = std::sqrt(5.0) / length_scale[0];
            vec_t xv = cut1
                ? internal::nico_gpm52_build_coord_vec(x1, n1, 0, seed)
                : internal::nico_gpm52_build_coord_vec(x2, n2, 0, seed);
            if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
              if (cut1) {
                return internal::nico_gpm52_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                  const v_t xj = v_t(x2[static_cast<std::size_t>(j)].coeff(0));
                  const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
                }, nico_ok);
              } else {
                return internal::nico_gpm52_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                  const v_t xj = v_t(x1[static_cast<std::size_t>(i)].coeff(0));
                  const auto r_v = multiply(abs(subtract(xv, xj)), root_5_inv_l); return multiply(sigma_sq, elt_multiply(add(add(1.0, r_v), multiply(square(r_v), 1.0 / 3.0)), exp(minus(r_v))));
                }, nico_ok);
              }
            }
          }
          //// (the D inverse squared length scales in the store of the evaluation made once, taken only when cached)
          static_assert(sizeof(T_l) == sizeof(double), "a length scale fits in one number");
          T_l* inv_l_sq = nullptr;
          const bool use_cache = (D > 0 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(D)));
          if (use_cache) {
            inv_l_sq = reinterpret_cast<T_l*>(::nico::auto_chunking::numbers_of_the_evaluation(static_cast<long>(D)));
            for (Eigen::Index d = 0; d < D; d++) new (&inv_l_sq[static_cast<std::size_t>(d)]) T_l(T_l(1.0) / square(length_scale[static_cast<std::size_t>(d)]));
          }
          if (cut1) {
            return internal::nico_gpm52_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
              vec_t acc = seed;
              for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n1; i0 += nico_piece) {
                const Eigen::Index blk = (n1 - i0 < nico_piece) ? (n1 - i0) : nico_piece;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  const Eigen::Index i = i0 + q;
                  return_type_t<T_x1, T_x2, T_l> sq_dist = 0.0;
                  bool any_nz = false;
                  for (Eigen::Index d = 0; d < D; d++) {
                    const auto dx = x1[static_cast<std::size_t>(i)].coeff(d) - x2[static_cast<std::size_t>(j)].coeff(d);
                    if (value_of(dx) != 0.0 || !std::is_same<T_x1, double>::value || !std::is_same<T_x2, double>::value) {
                      any_nz = true;
                      const T_l w = use_cache ? inv_l_sq[static_cast<std::size_t>(d)] : (T_l(1.0) / square(length_scale[static_cast<std::size_t>(d)]));
                      sq_dist += square(dx) * w;
                    }
                  }
                  chunk_v.coeffRef(q) = any_nz ? v_t(sigma_sq * (1.0 + std::sqrt(5.0) * sqrt(sq_dist) + (5.0 / 3.0) * sq_dist) * exp(-std::sqrt(5.0) * sqrt(sq_dist))) : v_t(sigma_sq);
                }
                acc = append_row(acc, chunk_v);
              }
              return tail(acc, static_cast<int>(n1));
            }, nico_ok);
          } else {
            return internal::nico_gpm52_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
              vec_t acc = seed;
              for (Eigen::Index j0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); j0 < n2; j0 += nico_piece) {
                const Eigen::Index blk = (n2 - j0 < nico_piece) ? (n2 - j0) : nico_piece;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  const Eigen::Index j = j0 + q;
                  return_type_t<T_x1, T_x2, T_l> sq_dist = 0.0;
                  bool any_nz = false;
                  for (Eigen::Index d = 0; d < D; d++) {
                    const auto dx = x1[static_cast<std::size_t>(i)].coeff(d) - x2[static_cast<std::size_t>(j)].coeff(d);
                    if (value_of(dx) != 0.0 || !std::is_same<T_x1, double>::value || !std::is_same<T_x2, double>::value) {
                      any_nz = true;
                      const T_l w = use_cache ? inv_l_sq[static_cast<std::size_t>(d)] : (T_l(1.0) / square(length_scale[static_cast<std::size_t>(d)]));
                      sq_dist += square(dx) * w;
                    }
                  }
                  chunk_v.coeffRef(q) = any_nz ? v_t(sigma_sq * (1.0 + std::sqrt(5.0) * sqrt(sq_dist) + (5.0 / 3.0) * sq_dist) * exp(-std::sqrt(5.0) * sqrt(sq_dist))) : v_t(sigma_sq);
                }
                acc = append_row(acc, chunk_v);
              }
              return tail(acc, static_cast<int>(n2));
            }, nico_ok);
          }
        }
      }
    }
    return typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_s, T_l>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2), decltype(sigma), decltype(length_scale)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov>(x1, x2, sigma, length_scale)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_matern52_cov, false>(
          [](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }, x1, x2, sigma, length_scale);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2), decltype(sigma), decltype(length_scale)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_matern52_cov(nico_a...); }(x1, x2, sigma, length_scale));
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
