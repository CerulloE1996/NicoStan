#ifndef STAN_MATH_PRIM_FUN_GP_PERIODIC_COV_HPP
#define STAN_MATH_PRIM_FUN_GP_PERIODIC_COV_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/gp_periodic_cov_declared.hpp>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/err.hpp>
#include <stan/math/prim/fun/constants.hpp>
#include <stan/math/prim/fun/distance.hpp>
#include <stan/math/prim/fun/Eigen.hpp>
#include <stan/math/prim/fun/exp.hpp>
#include <stan/math/prim/fun/inv_square.hpp>
#include <stan/math/prim/fun/sin.hpp>
#include <stan/math/prim/fun/square.hpp>
#ifdef NICOSTAN_AUTO_CHUNKING
#include <stan/math/prim/fun/append_row.hpp>
#include <stan/math/prim/fun/min.hpp>
#include <stan/math/prim/fun/multiply.hpp>
#include <stan/math/prim/fun/rep_vector.hpp>
#include <stan/math/prim/fun/subtract.hpp>
#include <stan/math/prim/fun/tail.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <cstring>
#endif
#include <cmath>
#include <vector>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename T_v, typename V = stan::math::var_value<double>>
inline bool nico_gpper_any_vec_held(const std::vector<T_v>& x) {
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
nico_gpper_build_scalar_vec(const std::vector<T_x>& x, const Eigen::Index n) {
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
nico_gpper_build_coord_vec(const std::vector<T_v>& x, const Eigen::Index n,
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
nico_gpper_scalar_at(const std::vector<T_x>& x,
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
nico_gpper_pack_columns(const Eigen::Index n1, const Eigen::Index n2,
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
nico_gpper_pack_rows(const Eigen::Index n1, const Eigen::Index n2,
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
 * Returns a periodic covariance matrix \f$ \mathbf{K} \f$ using the input \f$
 * \mathbf{X} \f$. The elements of \f$ \mathbf{K} \f$ are defined as \f$
 * \mathbf{K}_{ij} = k(\mathbf{X}_i,\mathbf{X}_j), \f$ where \f$ \mathbf{X}_i
 * \f$ is the \f$i\f$-th row of \f$ \mathbf{X} \f$ and \n \f$
 * k(\mathbf{x},\mathbf{x}^\prime) = \sigma^2 \exp\left(-\frac{2\sin^2(\pi
 * |\mathbf{x}-\mathbf{x}^\prime|/p)}{\ell^2}\right), \f$ \n where \f$ \sigma^2
 * \f$, \f$ \ell \f$ and \f$ p \f$ are the signal variance, length-scale and
 * period.
 *
 * @tparam T_x type of std::vector elements of x.
 *   T_x can be a scalar, an Eigen::Vector, or an Eigen::RowVector.
 * @tparam T_sigma type of sigma
 * @tparam T_l type of length-scale
 * @tparam T_p type of period
 *
 * @param x std::vector of input elements.
 *   This function assumes that all elements of x have the same size.
 * @param sigma standard deviation of the signal
 * @param l length-scale
 * @param p period
 * @return periodic covariance matrix
 * @throw std::domain_error if sigma <= 0, l <= 0, p <= 0 or
 *   x is nan or infinite
 */
template <typename T_x, typename T_sigma, typename T_l, typename T_p>
inline typename Eigen::Matrix<return_type_t<T_x, T_sigma, T_l, T_p>,
                              -1, -1>
gp_periodic_cov(const std::vector<T_x> &x, const T_sigma &sigma, const T_l &l,
                const T_p &p) {
#ifdef NICOSTAN_AUTO_CHUNKING
  //// (chunk by chunk in its own file, functions/gp_periodic_cov.hpp (agent 040, 25 Nov): x.size() x x.size()
  ////  elements at least min(49, chunk_size); the points data, read in place; sigma, l and p numbers or vars)
  if constexpr (::nico::chunked_functions::a_gp_covariance_takes<T_x, T_sigma, T_l, T_p>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(x.size()) * static_cast<long>(x.size()))) {
      //// (agent 087, 25 Nov, #2's ruling 1: this prim form is never stock's rev vari (rev/fun/gp_periodic_cov.hpp takes
      ////  l and p both vars), so no hand partials: Stan's own element through the chunked routes)
      // return ::nico::chunked_functions::gp_periodic_cov_by_chunks<
      //     typename Eigen::Matrix<return_type_t<T_x, T_sigma, T_l, T_p>, -1, -1>>(x, sigma, l, p);
      return ::nico::chunked_functions::gp_periodic_cov_of_the_prim_forms_by_chunks<
          typename Eigen::Matrix<return_type_t<T_x, T_sigma, T_l, T_p>, -1, -1>>(x, sigma, l, p);
    }
  }
  //// (no chunked route took the call: Stan's own whole body never runs at min(49, chunk_size) elements or more)
  auto nico_body_of_the_call = [&]() -> typename Eigen::Matrix<return_type_t<T_x, T_sigma, T_l, T_p>, -1, -1> {
    //// (cut SB6 (4): the stop is the lambda's first statement, SB6 (2)'s form; it counts the result's x.size() squared)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_periodic_cov",
                                                                  static_cast<long>(x.size()) * static_cast<long>(x.size()));
#endif
  const char *fun = "gp_periodic_cov";
  check_positive(fun, "signal standard deviation", sigma);
  check_positive(fun, "length-scale", l);
  check_positive(fun, "period", p);
  for (size_t n = 0; n < x.size(); ++n) {
    check_not_nan(fun, "element of x", x[n]);
  }

  Eigen::Matrix<return_type_t<T_x, T_sigma, T_l, T_p>, -1,
                -1>
      cov(x.size(), x.size());

  size_t x_size = x.size();
  if (x_size == 0) {
    return cov;
  }

  T_sigma sigma_sq = square(sigma);
  T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
  T_p pi_div_p = pi() / p;
  size_t block_size = 10;

  for (size_t jb = 0; jb < x_size; jb += block_size) {
    for (size_t ib = jb; ib < x_size; ib += block_size) {
      size_t j_end = std::min(x_size, jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        cov.coeffRef(j, j) = sigma_sq;
        size_t i_end = std::min(x_size, ib + block_size);
        for (size_t i = std::max(ib, j + 1); i < i_end; ++i) {
          cov.coeffRef(j, i) = cov.coeffRef(i, j)
              = sigma_sq
                * exp(square(sin(pi_div_p * distance(x[i], x[j])))
                      * neg_two_inv_l_sq);
        }
      }
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> typename Eigen::Matrix<return_type_t<T_x, T_sigma, T_l, T_p>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x, T_sigma, T_l, T_p>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n = static_cast<Eigen::Index>(x.size());
      const char *fun = "gp_periodic_cov";
      if (n > 0 && ::nico::auto_chunking::buffer_can_wait(n)
          && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n))) {
        if constexpr (is_stan_scalar<T_x>::value) {
          check_positive(fun, "signal standard deviation", sigma);
          check_positive(fun, "length-scale", l);
          check_positive(fun, "period", p);
          const T_sigma sigma_sq = square(sigma);
          const T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
          const T_p pi_div_p = pi() / p;
          if constexpr (std::is_same<T_x, double>::value) {
            double* const xv_arena = ::nico::auto_chunking::numbers_on_the_arena(n);
            std::memcpy(xv_arena, x.data(), static_cast<std::size_t>(n) * sizeof(double));
            Eigen::Map<const Eigen::Matrix<double, -1, 1>> xv(xv_arena, n);
            check_not_nan(fun, "element of x", min(xv));
            return internal::nico_gpper_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
              return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, v_t(x[static_cast<std::size_t>(j)]))))), neg_two_inv_l_sq)));
            }, nico_ok);
          } else {
            bool x_held = false;
            if constexpr (std::is_same<T_x, v_t>::value) {
              x_held = ::nico::auto_chunking::is_a_held_op_array(x)
                       || ::nico::auto_chunking::is_a_nuisance_array(x);
            }
            vec_t xv = internal::nico_gpper_build_scalar_vec(x, n);
            if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
              check_not_nan(fun, "element of x", min(xv));
              return internal::nico_gpper_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
                const v_t xj = internal::nico_gpper_scalar_at(x, xv, x_held, j);
                return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, xj)))), neg_two_inv_l_sq)));
              }, nico_ok);
            }
          }
        } else if constexpr (is_eigen_vector<T_x>::value) {
          const bool any_held = internal::nico_gpper_any_vec_held(x);
          check_positive(fun, "signal standard deviation", sigma);
          check_positive(fun, "length-scale", l);
          check_positive(fun, "period", p);
          for (Eigen::Index i = 0; i < n; i++) {
            if (any_held) check_not_nan(fun, "element of x", min(x[static_cast<std::size_t>(i)]));
            else check_not_nan(fun, "element of x", x[static_cast<std::size_t>(i)]);
          }
          const T_sigma sigma_sq = square(sigma);
          const T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
          const T_p pi_div_p = pi() / p;
          vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n));
          if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
            if (x[0].size() == 1 && !any_held) {
              vec_t xv = internal::nico_gpper_build_coord_vec(x, n, 0, seed);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                return internal::nico_gpper_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
                  return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, v_t(x[static_cast<std::size_t>(j)].coeff(0)))))), neg_two_inv_l_sq)));
                }, nico_ok);
              }
            }
            return internal::nico_gpper_pack_columns(n, n, [&](Eigen::Index j) -> vec_t {
              vec_t acc = seed;
              for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n; i0 += nico_piece) {
                const Eigen::Index blk = (n - i0 < nico_piece) ? (n - i0) : nico_piece;
                Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                for (Eigen::Index q = 0; q < blk; q++) {
                  const Eigen::Index i = i0 + q;
                  chunk_v.coeffRef(q) = (i == j)
                      ? v_t(sigma_sq)
                      : v_t(sigma_sq * exp(square(sin(pi_div_p * distance(x[static_cast<std::size_t>(i)], x[static_cast<std::size_t>(j)]))) * neg_two_inv_l_sq));
                }
                acc = append_row(acc, chunk_v);
              }
              return tail(acc, static_cast<int>(n));
            }, nico_ok);
          }
        }
      } else if constexpr (is_eigen_vector<T_x>::value) {
        if (n > 0 && n <= 6 && !::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(n * n)) && x[0].size() > 0) {
          const bool any_held = internal::nico_gpper_any_vec_held(x);
          if ((::nico::auto_chunking::bigger_than_min_of_50_and_chunk_size(static_cast<long>(x[0].size())) || any_held)
              && ::nico::auto_chunking::buffer_can_wait(x[0].size())
              && ::nico::auto_chunking::rows_are_cut(static_cast<long>(x[0].size()))) {
            check_positive(fun, "signal standard deviation", sigma);
            check_positive(fun, "length-scale", l);
            check_positive(fun, "period", p);
            for (Eigen::Index i = 0; i < n; i++) check_not_nan(fun, "element of x", min(x[static_cast<std::size_t>(i)]));
            Eigen::Matrix<v_t, -1, -1> cov = ::nico::chunked_var::stans_own_body([&]() { return Eigen::Matrix<v_t, -1, -1>(n, n); });
            const T_sigma sigma_sq = square(sigma);
            const T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
            const T_p pi_div_p = pi() / p;
            for (Eigen::Index j = 0; j < n; j++) {
              cov.coeffRef(j, j) = sigma_sq;
              for (Eigen::Index i = j + 1; i < n; i++) {
                const v_t val = sigma_sq * exp(square(sin(pi_div_p * distance(x[static_cast<std::size_t>(i)], x[static_cast<std::size_t>(j)]))) * neg_two_inv_l_sq);
                cov.coeffRef(j, i) = val;
                cov.coeffRef(i, j) = val;
              }
            }
            nico_ok = true;
            return cov;
          }
        }
      }
    }
    return typename Eigen::Matrix<return_type_t<T_x, T_sigma, T_l, T_p>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x), decltype(sigma), decltype(l), decltype(p)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_periodic_cov>(x, sigma, l, p)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_periodic_cov, false>(
          [](const auto&... nico_a) { return gp_periodic_cov(nico_a...); }, x, sigma, l, p);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x), decltype(sigma), decltype(l), decltype(p)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_periodic_cov(nico_a...); }(x, sigma, l, p));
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
 * Returns a periodic covariance matrix \f$ \mathbf{K} \f$ using inputs
 * \f$ \mathbf{X}_1 \f$ and \f$ \mathbf{X}_2 \f$.
 * The elements of \f$ \mathbf{K} \f$ are defined as
 * \f$ \mathbf{K}_{ij} = k(\mathbf{X}_{1_i},\mathbf{X}_{2_j}), \f$ where
 * \f$ \mathbf{X}_{1_i} \f$ and \f$ \mathbf{X}_{2_j} \f$  are the \f$i\f$-th
 * and \f$j\f$-th rows of \f$ \mathbf{X}_1 \f$ and \f$ \mathbf{X}_2 \f$ and
 * \n \f$ k(\mathbf{x},\mathbf{x}^\prime) = \sigma^2
 * \exp\left(-\frac{2\sin^2(\pi
 * |\mathbf{x}-\mathbf{x}^\prime|/p)}{\ell^2}\right), \f$ \n where \f$
 * \sigma^2 \f$, \f$ \ell \f$ and \f$ p \f$ are the signal variance,
 * length-scale and period.
 *
 * @tparam T_x1 type of std::vector elements of x1
 *   T_x1 can be a scalar, an Eigen::Vector, or an Eigen::RowVector.
 * @tparam T_x2 type of std::vector elements of x2
 *   T_x2 can be a scalar, an Eigen::Vector, or an Eigen::RowVector.
 * @tparam T_sigma type of sigma
 * @tparam T_l type of length-scale
 * @tparam T_p type of period
 *
 * @param x1 std::vector of first input elements
 * @param x2 std::vector of second input elements.
 *   This function assumes that all the elements of x1 and x2 have the same
 * sizes.
 * @param sigma standard deviation of the signal
 * @param l length-scale
 * @param p period
 * @return periodic covariance matrix
 * @throw std::domain_error if sigma <= 0, l <= 0, p <= 0 ,
 *   x1 or x2 is nan or infinite
 */
template <typename T_x1, typename T_x2, typename T_sigma, typename T_l,
          typename T_p>
inline typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma, T_l, T_p>,
                              -1, -1>
gp_periodic_cov(const std::vector<T_x1> &x1, const std::vector<T_x2> &x2,
                const T_sigma &sigma, const T_l &l, const T_p &p) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma, T_l, T_p>, -1, -1> {
    //// (cut SB6 (4), cdb946f3's 06:5x class: the named stop as the lambda's first statement, for every operand type;
    ////  it counts the result's x1 by x2)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("gp_periodic_cov",
                                                                  static_cast<long>(x1.size()) * static_cast<long>(x2.size()));
#endif
  const char *fun = "gp_periodic_cov";
  check_positive(fun, "signal standard deviation", sigma);
  check_positive(fun, "length-scale", l);
  check_positive(fun, "period", p);
  for (size_t n = 0; n < x1.size(); ++n) {
    check_not_nan(fun, "element of x1", x1[n]);
  }
  for (size_t n = 0; n < x2.size(); ++n) {
    check_not_nan(fun, "element of x2", x2[n]);
  }

  Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma, T_l, T_p>, -1,
                -1>
      cov(x1.size(), x2.size());
  if (x1.size() == 0 || x2.size() == 0) {
    return cov;
  }

  T_sigma sigma_sq = square(sigma);
  T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
  T_p pi_div_p = pi() / p;
  size_t block_size = 10;

  for (size_t ib = 0; ib < x1.size(); ib += block_size) {
    for (size_t jb = 0; jb < x2.size(); jb += block_size) {
      size_t j_end = std::min(x2.size(), jb + block_size);
      for (size_t j = jb; j < j_end; ++j) {
        size_t i_end = std::min(x1.size(), ib + block_size);
        for (size_t i = ib; i < i_end; ++i) {
          cov.coeffRef(i, j)
              = sigma_sq
                * exp(square(sin(pi_div_p * distance(x1[i], x2[j])))
                      * neg_two_inv_l_sq);
        }
      }
    }
  }
  return cov;
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  auto nico_try_chunked = [&](bool& nico_ok) -> typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma, T_l, T_p>, -1, -1> {
    nico_ok = false;
    using v_t = return_type_t<T_x1, T_x2, T_sigma, T_l, T_p>;
    if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
      using vec_t = Eigen::Matrix<v_t, -1, 1>;
      using col_st_t = Eigen::DenseStorage<v_t, -1, -1, 1, 0>;
      const Eigen::Index n1 = static_cast<Eigen::Index>(x1.size());
      const Eigen::Index n2 = static_cast<Eigen::Index>(x2.size());
      const char *fun = "gp_periodic_cov";
      const bool can_cut1 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n1)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n1)));
      const bool can_cut2 = (n1 > 0 && n2 > 0 && ::nico::auto_chunking::buffer_can_wait(n2)
                             && ::nico::auto_chunking::rows_are_cut(static_cast<long>(n2)));
      const bool cut1 = can_cut1 && (!can_cut2 || n1 >= n2);
      const bool cut2 = can_cut2 && !cut1;
      if constexpr (is_stan_scalar<T_x1>::value && is_stan_scalar<T_x2>::value) {
        if (cut1 || cut2) {
          check_positive(fun, "signal standard deviation", sigma);
          check_positive(fun, "length-scale", l);
          check_positive(fun, "period", p);
          const T_sigma sigma_sq = square(sigma);
          const T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
          const T_p pi_div_p = pi() / p;
          if (cut1) {
            bool x2_held = false;
            vec_t x2_v;
            if constexpr (std::is_same<T_x2, v_t>::value) {
              x2_held = ::nico::auto_chunking::is_a_held_op_array(x2)
                        || ::nico::auto_chunking::is_a_nuisance_array(x2);
              if (x2_held) { x2_v = to_vector(x2); check_not_nan(fun, "element of x2", min(x2_v)); }
            }
            if (!x2_held) {
              for (Eigen::Index j = 0; j < n2; j++) check_not_nan(fun, "element of x2", x2[static_cast<std::size_t>(j)]);
            }
            if constexpr (std::is_same<T_x1, double>::value) {
              double* const xv_arena = ::nico::auto_chunking::numbers_on_the_arena(n1);
              std::memcpy(xv_arena, x1.data(), static_cast<std::size_t>(n1) * sizeof(double));
              Eigen::Map<const Eigen::Matrix<double, -1, 1>> xv(xv_arena, n1);
              check_not_nan(fun, "element of x1", min(xv));
              return internal::nico_gpper_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                const v_t x2j = internal::nico_gpper_scalar_at(x2, x2_v, x2_held, j);
                return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, x2j)))), neg_two_inv_l_sq)));
              }, nico_ok);
            } else {
              vec_t xv = internal::nico_gpper_build_scalar_vec(x1, n1);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                check_not_nan(fun, "element of x1", min(xv));
                return internal::nico_gpper_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                  const v_t x2j = internal::nico_gpper_scalar_at(x2, x2_v, x2_held, j);
                  return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, x2j)))), neg_two_inv_l_sq)));
                }, nico_ok);
              }
            }
          } else {
            bool x1_held = false;
            vec_t x1_v;
            if constexpr (std::is_same<T_x1, v_t>::value) {
              x1_held = ::nico::auto_chunking::is_a_held_op_array(x1)
                        || ::nico::auto_chunking::is_a_nuisance_array(x1);
              if (x1_held) { x1_v = to_vector(x1); check_not_nan(fun, "element of x1", min(x1_v)); }
            }
            if (!x1_held) {
              for (Eigen::Index i = 0; i < n1; i++) check_not_nan(fun, "element of x1", x1[static_cast<std::size_t>(i)]);
            }
            if constexpr (std::is_same<T_x2, double>::value) {
              double* const xv_arena = ::nico::auto_chunking::numbers_on_the_arena(n2);
              std::memcpy(xv_arena, x2.data(), static_cast<std::size_t>(n2) * sizeof(double));
              Eigen::Map<const Eigen::Matrix<double, -1, 1>> xv(xv_arena, n2);
              check_not_nan(fun, "element of x2", min(xv));
              return internal::nico_gpper_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                const v_t x1i = internal::nico_gpper_scalar_at(x1, x1_v, x1_held, i);
                return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, x1i)))), neg_two_inv_l_sq)));
              }, nico_ok);
            } else {
              vec_t xv = internal::nico_gpper_build_scalar_vec(x2, n2);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                check_not_nan(fun, "element of x2", min(xv));
                return internal::nico_gpper_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                  const v_t x1i = internal::nico_gpper_scalar_at(x1, x1_v, x1_held, i);
                  return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, x1i)))), neg_two_inv_l_sq)));
                }, nico_ok);
              }
            }
          }
        }
      } else if constexpr (is_eigen_vector<T_x1>::value && is_eigen_vector<T_x2>::value) {
        const bool any_held = (n1 > 0 && internal::nico_gpper_any_vec_held(x1))
                              || (n2 > 0 && internal::nico_gpper_any_vec_held(x2));
        if (cut1 || cut2) {
          check_positive(fun, "signal standard deviation", sigma);
          check_positive(fun, "length-scale", l);
          check_positive(fun, "period", p);
          for (Eigen::Index i = 0; i < n1; i++) {
            if (any_held) check_not_nan(fun, "element of x1", min(x1[static_cast<std::size_t>(i)]));
            else check_not_nan(fun, "element of x1", x1[static_cast<std::size_t>(i)]);
          }
          for (Eigen::Index j = 0; j < n2; j++) {
            if (any_held) check_not_nan(fun, "element of x2", min(x2[static_cast<std::size_t>(j)]));
            else check_not_nan(fun, "element of x2", x2[static_cast<std::size_t>(j)]);
          }
          const T_sigma sigma_sq = square(sigma);
          const T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
          const T_p pi_div_p = pi() / p;
          const Eigen::Index n_cut = cut1 ? n1 : n2;
          vec_t seed = rep_vector(v_t(0.0), static_cast<int>(n_cut));
          if (reinterpret_cast<const col_st_t&>(seed).nico_holds_an_operation()) {
            if (x1[0].size() == 1 && !any_held) {
              vec_t xv = cut1
                  ? internal::nico_gpper_build_coord_vec(x1, n1, 0, seed)
                  : internal::nico_gpper_build_coord_vec(x2, n2, 0, seed);
              if (reinterpret_cast<const col_st_t&>(xv).nico_holds_an_operation()) {
                if (cut1) {
                  return internal::nico_gpper_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                    return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, v_t(x2[static_cast<std::size_t>(j)].coeff(0)))))), neg_two_inv_l_sq)));
                  }, nico_ok);
                } else {
                  return internal::nico_gpper_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                    return multiply(sigma_sq, exp(multiply(square(sin(multiply(pi_div_p, subtract(xv, v_t(x1[static_cast<std::size_t>(i)].coeff(0)))))), neg_two_inv_l_sq)));
                  }, nico_ok);
                }
              }
            }
            if (cut1) {
              return internal::nico_gpper_pack_columns(n1, n2, [&](Eigen::Index j) -> vec_t {
                vec_t acc = seed;
                for (Eigen::Index i0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); i0 < n1; i0 += nico_piece) {
                  const Eigen::Index blk = (n1 - i0 < nico_piece) ? (n1 - i0) : nico_piece;
                  Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index q = 0; q < blk; q++) {
                    chunk_v.coeffRef(q) = sigma_sq * exp(square(sin(pi_div_p * distance(x1[static_cast<std::size_t>(i0 + q)], x2[static_cast<std::size_t>(j)]))) * neg_two_inv_l_sq);
                  }
                  acc = append_row(acc, chunk_v);
                }
                return tail(acc, static_cast<int>(n1));
              }, nico_ok);
            } else {
              return internal::nico_gpper_pack_rows(n1, n2, [&](Eigen::Index i) -> vec_t {
                vec_t acc = seed;
                for (Eigen::Index j0 = 0, nico_piece = std::max<Eigen::Index>(1, std::min<Eigen::Index>(48, static_cast<Eigen::Index>(::nico::auto_chunking::chunk_size_of_the_model()) - 1)); j0 < n2; j0 += nico_piece) {
                  const Eigen::Index blk = (n2 - j0 < nico_piece) ? (n2 - j0) : nico_piece;
                  Eigen::Map<vec_t> chunk_v(::nico::auto_chunking::vars_on_the_arena(blk), blk);
                  for (Eigen::Index q = 0; q < blk; q++) {
                    chunk_v.coeffRef(q) = sigma_sq * exp(square(sin(pi_div_p * distance(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j0 + q)]))) * neg_two_inv_l_sq);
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
          check_positive(fun, "signal standard deviation", sigma);
          check_positive(fun, "length-scale", l);
          check_positive(fun, "period", p);
          for (Eigen::Index i = 0; i < n1; i++) check_not_nan(fun, "element of x1", min(x1[static_cast<std::size_t>(i)]));
          for (Eigen::Index j = 0; j < n2; j++) check_not_nan(fun, "element of x2", min(x2[static_cast<std::size_t>(j)]));
          Eigen::Matrix<v_t, -1, -1> cov = ::nico::chunked_var::stans_own_body([&]() { return Eigen::Matrix<v_t, -1, -1>(n1, n2); });
          const T_sigma sigma_sq = square(sigma);
          const T_l neg_two_inv_l_sq = -2.0 * inv_square(l);
          const T_p pi_div_p = pi() / p;
          for (Eigen::Index j = 0; j < n2; j++) {
            for (Eigen::Index i = 0; i < n1; i++) {
              cov.coeffRef(i, j) = sigma_sq * exp(square(sin(pi_div_p * distance(x1[static_cast<std::size_t>(i)], x2[static_cast<std::size_t>(j)]))) * neg_two_inv_l_sq);
            }
          }
          nico_ok = true;
          return cov;
        }
      }
    }
    return typename Eigen::Matrix<return_type_t<T_x1, T_x2, T_sigma, T_l, T_p>, -1, -1>();
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(x1), decltype(x2), decltype(sigma), decltype(l), decltype(p)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_periodic_cov>(x1, x2, sigma, l, p)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_gp_periodic_cov, false>(
          [](const auto&... nico_a) { return gp_periodic_cov(nico_a...); }, x1, x2, sigma, l, p);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(x1), decltype(x2), decltype(sigma), decltype(l), decltype(p)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return gp_periodic_cov(nico_a...); }(x1, x2, sigma, l, p));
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
