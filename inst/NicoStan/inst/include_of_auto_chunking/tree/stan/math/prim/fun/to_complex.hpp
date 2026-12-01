#ifndef STAN_MATH_PRIM_FUN_TO_COMPLEX_HPP
#define STAN_MATH_PRIM_FUN_TO_COMPLEX_HPP
#ifdef NICOSTAN_AUTO_CHUNKING
#include <NicoStan/auto_chunking_in_var/every_call.hpp>
#include <NicoStan/auto_chunking_in_var/functions/real_and_imaginary_parts_of_an_array_of_complex_vars_declared.hpp>
#include <NicoStan/auto_chunking_in_var/functions/stop_of_stans_whole_body_declared.hpp>
#include <stan/math/prim/fun/col.hpp>
#include <stan/math/prim/fun/to_vector.hpp>
#include <type_traits>
#include <vector>
#endif

#include <stan/math/prim/meta.hpp>
#include <stan/math/prim/meta/return_type.hpp>
#include <complex>

namespace stan {
namespace math {
#ifdef NICOSTAN_AUTO_CHUNKING
namespace internal {

template <typename X>
inline bool to_complex_has_held(const X& x) {
  using d_t = std::decay_t<X>;
  using v_t = value_type_t<d_t>;
  if constexpr (std::is_same<v_t, stan::math::var_value<double>>::value) {
    if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, 1>>::value) {
      return reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(x)
          .nico_holds_an_operation();
    } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, 1, -1>>::value) {
      return reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(x)
          .nico_holds_an_operation();
    } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, -1>>::value) {
      const auto& st
          = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(x);
      return st.nico_in_columns() || st.nico_in_rows();
    } else if constexpr (std::is_same<d_t, std::vector<v_t>>::value) {
      return ::nico::auto_chunking::is_a_held_op_array(x)
             || ::nico::auto_chunking::is_a_nuisance_array(x);
    }
  } else if constexpr (is_std_vector<d_t>::value) {
    for (const auto& el : x) {
      if (to_complex_has_held(el)) {
        return true;
      }
    }
  }
  return false;
}

template <typename T>
struct to_complex_eig_reader {
  using d_t = std::decay_t<T>;
  using v_t = stan::math::var_value<double>;
  const T& src;
  Eigen::Matrix<v_t, -1, 1> rv_vec;
  Eigen::Matrix<v_t, -1, 1> cur_col;
  bool is_held_vec = false;
  bool is_held_rv = false;
  bool is_col_mat = false;
  bool is_row_mat = false;

  explicit to_complex_eig_reader(const T& s) : src(s) {
    if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, 1>>::value) {
      is_held_vec = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, 1, 0>&>(s)
                        .nico_holds_an_operation();
    } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, 1, -1>>::value) {
      is_held_rv = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, 1, -1, 0>&>(s)
                       .nico_holds_an_operation();
      if (is_held_rv) {
        rv_vec = to_vector(s);
      }
    } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, -1>>::value) {
      const auto& st
          = reinterpret_cast<const Eigen::DenseStorage<v_t, -1, -1, -1, 0>&>(s);
      is_col_mat = st.nico_in_columns();
      is_row_mat = !is_col_mat && st.nico_in_rows();
    }
  }

  inline void select_col(const Eigen::Index j) {
    if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, -1>>::value) {
      if (is_col_mat) {
        cur_col = col(src, static_cast<size_t>(j + 1));
      }
    }
  }

  inline auto get(const Eigen::Index i, const Eigen::Index j) const {
    if constexpr (is_stan_scalar<d_t>::value) {
      return src;
    } else if constexpr (is_std_vector<d_t>::value) {
      return src[static_cast<size_t>(i + j)];
    } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, 1>>::value) {
      return is_held_vec ? ::nico::auto_chunking::element_of_a_held_vector(src, i)
                         : src.coeff(i, j);
    } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, 1, -1>>::value) {
      return is_held_rv ? ::nico::auto_chunking::element_of_a_held_vector(rv_vec, j)
                        : src.coeff(i, j);
    } else if constexpr (std::is_same<d_t, Eigen::Matrix<v_t, -1, -1>>::value) {
      if (is_col_mat) {
        return ::nico::auto_chunking::element_of_a_held_vector(cur_col, i);
      }
      if (is_row_mat) {
        v_t out_v;
        if (::nico::auto_chunking::element_of_a_matrix_held_in_rows(src, i, j, out_v)) {
          return out_v;
        }
      }
      return src.coeff(i, j);
    } else {
      return src.coeff(i, j);
    }
  }
};

template <typename Res, typename T1, typename T2>
inline Res to_complex_held_apply(const T1& re, const T2& im) {
  using d1_t = std::decay_t<T1>;
  using d2_t = std::decay_t<T2>;
  if constexpr (is_std_vector<Res>::value) {
    if constexpr (is_std_vector<d1_t>::value && is_std_vector<d2_t>::value) {
      check_matching_sizes("Binary function", "x", re, "y", im);
    }
    const size_t N = [&]() {
      if constexpr (is_std_vector<d1_t>::value) return re.size();
      else return im.size();
    }();
    Res out(N);
    using elem_res_t = typename Res::value_type;
    if constexpr (is_std_vector<d1_t>::value || is_std_vector<d2_t>::value) {
      using v_t = stan::math::var_value<double>;
      const bool h1 = [&]() {
        if constexpr (std::is_same<d1_t, std::vector<v_t>>::value) {
          return ::nico::auto_chunking::is_a_held_op_array(re)
                 || ::nico::auto_chunking::is_a_nuisance_array(re);
        }
        return false;
      }();
      const bool h2 = [&]() {
        if constexpr (std::is_same<d2_t, std::vector<v_t>>::value) {
          return ::nico::auto_chunking::is_a_held_op_array(im)
                 || ::nico::auto_chunking::is_a_nuisance_array(im);
        }
        return false;
      }();
      if constexpr ((std::is_same<d1_t, std::vector<v_t>>::value || is_stan_scalar<d1_t>::value)
                    && (std::is_same<d2_t, std::vector<v_t>>::value || is_stan_scalar<d2_t>::value)) {
        Eigen::Matrix<v_t, -1, 1> v1, v2;
        if constexpr (std::is_same<d1_t, std::vector<v_t>>::value) {
          if (h1) v1 = to_vector(re);
        }
        if constexpr (std::is_same<d2_t, std::vector<v_t>>::value) {
          if (h2) v2 = to_vector(im);
        }
        for (size_t i = 0; i < N; i++) {
          auto read_re = [&]() {
            if constexpr (is_stan_scalar<d1_t>::value) return re;
            else return h1 ? ::nico::auto_chunking::element_of_a_held_vector(v1, static_cast<Eigen::Index>(i)) : re[i];
          };
          auto read_im = [&]() {
            if constexpr (is_stan_scalar<d2_t>::value) return im;
            else return h2 ? ::nico::auto_chunking::element_of_a_held_vector(v2, static_cast<Eigen::Index>(i)) : im[i];
          };
          out[i] = std::complex<stan::real_return_t<decltype(read_re()), decltype(read_im())>>(
              read_re(), read_im());
        }
        return out;
      } else {
        for (size_t i = 0; i < N; i++) {
          if constexpr (is_std_vector<d1_t>::value && is_std_vector<d2_t>::value) {
            out[i] = to_complex_held_apply<elem_res_t>(re[i], im[i]);
          } else if constexpr (is_std_vector<d1_t>::value) {
            out[i] = to_complex_held_apply<elem_res_t>(re[i], im);
          } else {
            out[i] = to_complex_held_apply<elem_res_t>(re, im[i]);
          }
        }
        return out;
      }
    }
  } else {
    if constexpr (is_eigen<d1_t>::value && is_eigen<d2_t>::value) {
      check_matching_dims("Binary function", "x", re, "y", im);
    } else if constexpr (!is_stan_scalar<d1_t>::value && !is_stan_scalar<d2_t>::value) {
      check_matching_sizes("Binary function", "x", re, "y", im);
    }
    const Eigen::Index rows = [&]() {
      if constexpr (is_eigen<d1_t>::value) return re.rows();
      else return im.rows();
    }();
    const Eigen::Index cols = [&]() {
      if constexpr (is_eigen<d1_t>::value) return re.cols();
      else return im.cols();
    }();
    Res out(rows, cols);
    to_complex_eig_reader<d1_t> r1(re);
    to_complex_eig_reader<d2_t> r2(im);
    for (Eigen::Index j = 0; j < cols; j++) {
      r1.select_col(j);
      r2.select_col(j);
      for (Eigen::Index i = 0; i < rows; i++) {
        out.coeffRef(i, j) = std::complex<stan::real_return_t<d1_t, d2_t>>(
            r1.get(i, j), r2.get(i, j));
      }
    }
    return out;
  }
}

}  // namespace internal
#endif

/**
 * Return a complex value from a real component and an imaginary component.
 * Default values for both components is 0.
 *
 * @tparam T type of real component
 * @tparam S type of imaginary component
 * @param[in] re real component (default = 0)
 * @param[in] im imaginary component (default = 0)
 * @return complex value with specified real and imaginary components
 */
template <typename T = double, typename S = double,
          require_all_not_container_t<T, S>* = nullptr>
constexpr inline std::complex<stan::real_return_t<T, S>> to_complex(
    const T& re = 0, const S& im = 0) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() -> std::complex<stan::real_return_t<T, S>> {
#endif
  return std::complex<stan::real_return_t<T, S>>(re, im);
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(re), decltype(im)>::value) {
    using nico_plain_of_the_call
        = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_complex>(re, im)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_complex, false>(
          [](const auto&... nico_a) { return to_complex(nico_a...); }, re, im);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(re), decltype(im)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_complex(nico_a...); }(re, im));
    } else {
      return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    }
  } else {
    return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
  }
#endif
}

/**
 * Return a complex valued container
 * from a real component and an imaginary component.
 *
 * @tparam T type of real component
 * @tparam S type of imaginary component
 * @param[in] re real component
 * @param[in] im imaginary component
 * @return complex valued container with specified real and imaginary components
 */
template <typename T1, typename T2, require_any_container_t<T1, T2>* = nullptr,
          require_all_st_stan_scalar<T1, T2>* = nullptr>
inline auto to_complex(const T1& re, const T2& im) {
#ifdef NICOSTAN_AUTO_CHUNKING
  auto nico_body_of_the_call = [&]() {
    //// (cut SB6 (4), cdb946f3's 08:3x point: the named stop as the lambda's first statement, for every operand type)
    ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_complex",
                                                                  std::max(::nico::chunked_functions::elements_of_an_operand(re),
                                                                           ::nico::chunked_functions::elements_of_an_operand(im)));
#endif
  return apply_scalar_binary(re, im, [&](const auto& c, const auto& d) {
    return stan::math::to_complex(c, d);
  });
#ifdef NICOSTAN_AUTO_CHUNKING
  };
  using nico_plain_of_the_call
      = ::nico::chunked_var::plain_result_of_every_call_t<decltype(nico_body_of_the_call())>;
  //// (a column of complex autodiff variables made from two columns of autodiff variables, bigger than
  ////  min(48, chunk_size - 1): held as its TWO PARTS, the operation of re and the operation of im
  ////  (storage_of_a_vector_of_var.hpp, nico_storage_of_a_vector_of_complex_vars), no element made. Stock's element,
  ////  std::complex<var_value<double>>(re_i, im_i) (:229), copies the two autodiff variables, so each part of the result
  ////  IS its source's element: read through its source's own operation (held_operation_handle_of,
  ////  operations_piece_03.hpp :6, after bind, as element_of_a_held_vector binds). get_real and get_imag read it as that
  ////  part; any other reader of its elements stops by name)
  //// (cut TC2: either part may also be a column of numbers, plain or a Map, the other a column of vars; its
  ////  operation is the identity operation over the numbers (bind's cut_numbers / small_numbers), as stock's element
  ////  makes the number a constant var. A column of vars with one number stops by name below, never the whole Res)
  if constexpr ((std::is_same<std::decay_t<T1>, Eigen::Matrix<var_value<double>, -1, 1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Matrix<double, -1, 1>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                 || std::is_same<std::decay_t<T1>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                && (std::is_same<std::decay_t<T2>, Eigen::Matrix<var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<double, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)
                && (std::is_same<std::decay_t<T1>, Eigen::Matrix<var_value<double>, -1, 1>>::value
                    || std::is_same<std::decay_t<T2>, Eigen::Matrix<var_value<double>, -1, 1>>::value)
                && std::is_same<nico_plain_of_the_call, Eigen::Matrix<std::complex<var_value<double>>, -1, 1>>::value) {
    if (::nico::chunked_functions::runs_by_chunks(static_cast<long>(re.size()))) {
      check_matching_sizes("to_complex", "real part", re, "imaginary part", im);
      const long n = static_cast<long>(re.size());
      const std::uintptr_t real_part = ::nico::chunked_functions::operation_of_a_column_of_vars(re);
      const std::uintptr_t imaginary_part = ::nico::chunked_functions::operation_of_a_column_of_vars(im);
      if (real_part != 0 && imaginary_part != 0) {
        nico_plain_of_the_call z;
        auto& storage_of_z = reinterpret_cast<Eigen::DenseStorage<std::complex<var_value<double>>, -1, -1, 1, 0>&>(z);
        storage_of_z.nico_hold_the_two_parts(real_part, imaginary_part, re.size());
        return z;
      }
      ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_complex of two columns no operand binds", n);
    }
  }
  if constexpr (!is_constant_all<T1, T2>::value) {
    if (::nico::auto_chunking::more_than_one_chunk()
        && ::nico::auto_chunking::buffers_go_on_the_arena()
        && (internal::to_complex_has_held(re) || internal::to_complex_has_held(im))) {
      //// (cut TC2 b: a column of vars with one number, either side, has no two-part hold: stopped by name here,
      ////  never the whole Res of the held apply)
      if constexpr ((std::is_same<std::decay_t<T1>, Eigen::Matrix<var_value<double>, -1, 1>>::value
                     && stan::is_stan_scalar<std::decay_t<T2>>::value)
                    || (stan::is_stan_scalar<std::decay_t<T1>>::value
                        && std::is_same<std::decay_t<T2>, Eigen::Matrix<var_value<double>, -1, 1>>::value)) {
        ::nico::chunked_functions::stop_if_stans_whole_body_would_run("to_complex of a column of vars and one number",
                                                                      std::max(::nico::chunked_functions::elements_of_an_operand(re),
                                                                               ::nico::chunked_functions::elements_of_an_operand(im)));
      }
      return internal::to_complex_held_apply<nico_plain_of_the_call>(re, im);
    }
  }
  if constexpr (::nico::chunked_var::every_call_may_be_taken<
                    decltype(nico_body_of_the_call()), decltype(re), decltype(im)>::value) {
    if (::nico::chunked_var::every_call_is_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_complex>(re, im)) {
      return ::nico::chunked_var::every_call_taken<nico_plain_of_the_call, ::nico::chunked_var::call::of_to_complex, false>(
          [](const auto&... nico_a) { return to_complex(nico_a...); }, re, im);
    }
    if constexpr (::nico::chunked_var::every_call_is_given_a_moved_matrix_of_vars<decltype(re), decltype(im)>::value) {
      return nico_plain_of_the_call([](const auto&... nico_a) { return to_complex(nico_a...); }(re, im));
    } else {
      return ::nico::chunked_var::stans_own_body(nico_body_of_the_call);
    }
  } else {
    return nico_plain_of_the_call(::nico::chunked_var::stans_own_body(nico_body_of_the_call));
  }
#endif
}

}  // namespace math
}  // namespace stan

#endif
