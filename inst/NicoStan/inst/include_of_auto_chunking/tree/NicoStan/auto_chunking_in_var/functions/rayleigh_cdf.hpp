#pragma once
//// rayleigh_cdf, chunk by chunk (the one density design, his BayesMVP pattern, MVOP_lp_grad_MD_AD_fns.hpp 527-562):
//// Stan's own maths of stan/math/prim/prob/rayleigh_cdf.hpp, term for term and in its order (inv_sigma = 1 / sigma,
//// inv_sigma_square, exp_val = exp(-0.5 y^2 inv_sigma^2), cdf = prod(1 - exp_val), its partials through common_deriv),
//// written into the store of the evaluation made once instead of the containers Stan makes. Each chunk runs Stan's own
//// Eigen expressions on the chunk's view of the operands (values_of_the_chunk), its to_ref intermediates held in the
//// one workspace of the chunks, taken once and reused for every chunk. Every partial of Stan holds the factor cdf, the
//// product over all the rows: each row's partial is written without it, the product is made up across the chunks,
//// and the factor is applied in the reverse as it reads the partials (no second pass over the store). The one node's
//// reverse adds the adjoint times the partials chunk by chunk. Nothing bigger than min(50, chunk_size) is made.
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (cut EX4 c: Task 20b streaming node of rayleigh_cdf over a pure-numbers held sigma, the WB1 form
////  (weibull_lccdf.hpp): 6 scalar and pointer fields on Stan's arena, nothing of R. Sigma's partial, stock's
////  partials<1> = -y_val * inv_sigma * common_deriv, common_deriv = y_val * inv_sigma_square * exp_val / (1.0 -
////  exp_val) * cdf (prim/prob/rayleigh_cdf.hpp), the product cdf kept from the forward, worked out again in the
////  reverse chunk by chunk, inv_sigma and inv_sigma_square in the chain's scratch of the forward (tag 2811281660L, the
////  same size, so the same block), exp_val in the helper's adjs room)
class node_of_streamed_rayleigh_cdf final : public stan::math::vari {

public:
      const long sigma_place_;
      const long R_;
      const long rows_of_a_chunk_;
      const double* const y_ptr_;
      const double y_scalar_;
      const double cdf_;

      node_of_streamed_rayleigh_cdf(const double value,
                                    const long sigma_place,
                                    const long R,
                                    const long rows_of_a_chunk,
                                    const double* const y_ptr,
                                    const double y_scalar)
          : stan::math::vari(value),
            sigma_place_(sigma_place),
            R_(R),
            rows_of_a_chunk_(rows_of_a_chunk),
            y_ptr_(y_ptr),
            y_scalar_(y_scalar),
            cdf_(value) {}

      void chain() final {

            namespace ac = ::nico::auto_chunking;
            if (adj_ == 0.0) return;
            const ac::state_of_the_thread& th = ac::state_of_this_thread();
            if (__builtin_expect(ac::off_tls_aux().c09_seeded_pass_of_the_evaluation == th.evaluations, 0)) return;
            const double seed = adj_;
            const double cdf = cdf_;
            const long chunk_cap = std::min(R_, rows_of_a_chunk_);
            double* const ex4_buf
                = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281660L>>(3 * chunk_cap).data();
            stream_pure_numbers_held_reverse(sigma_place_,
                                             R_,
                                             rows_of_a_chunk_,
                                             [&](const long b, const long m, const double* const vals, double* const adjs) {
                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> inv_sigma(ex4_buf, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> inv_sigma_square(ex4_buf + chunk_cap, m);
                                                   Eigen::Map<Eigen::Array<double, -1, 1>> exp_then_adjs(adjs, m);
                                                   //// (stock's inv_sigma = inv(sigma_val), inv_sigma_square = square(inv_sigma), exp_val =
                                                   ////  exp(-0.5 * square(y_val) * inv_sigma_square))
                                                   inv_sigma = sigma_val.inverse();
                                                   inv_sigma_square = inv_sigma.square();
                                                   if (y_ptr_ != nullptr) {
                                                         const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr_ + b, m);
                                                         exp_then_adjs = (-0.5 * y_val.square() * inv_sigma_square).exp();
                                                         exp_then_adjs = seed * (-y_val * inv_sigma * (y_val * inv_sigma_square * exp_then_adjs / (1.0 - exp_then_adjs) * cdf));
                                                   } else {
                                                         exp_then_adjs = (-0.5 * (y_scalar_ * y_scalar_) * inv_sigma_square).exp();
                                                         exp_then_adjs = seed * (-y_scalar_ * inv_sigma * (y_scalar_ * inv_sigma_square * exp_then_adjs / (1.0 - exp_then_adjs) * cdf));
                                                   }
                                             });

      }

};

template <typename T_y, typename T_scale>
stan::return_type_t<T_y, T_scale> rayleigh_cdf_by_chunks(const T_y& y,
                                                         const T_scale& sigma) {

      static constexpr const char* function = "rayleigh_cdf";
      stan::math::check_consistent_sizes(function, "Random variable", y, "Scale parameter", sigma);
      const long R = static_cast<long>(stan::math::max_size(y, sigma));
      //// (cut EX4 c: Task 20b streaming when sigma is a pure-numbers held DAG and y numbers that persist (guard 1); any
      ////  other operands, or a stream the helper does not take, take the path below)
      if constexpr (std::is_same<std::decay_t<T_scale>, Eigen::Matrix<stan::math::var, -1, 1>>::value
                    && (std::is_arithmetic<std::decay_t<T_y>>::value
                        || std::is_same<std::decay_t<T_y>, std::vector<double>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, -1, 1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Matrix<double, 1, -1>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<Eigen::Matrix<double, -1, 1>>>::value
                        || std::is_same<std::decay_t<T_y>, Eigen::Map<const Eigen::Matrix<double, -1, 1>>>::value)) {
            constexpr bool ex4_y_is_a_number = std::is_arithmetic<std::decay_t<T_y>>::value;
            const bool y_persists = [&]() -> bool {
                  if constexpr (ex4_y_is_a_number) {
                        return true;
                  } else {
                        return static_cast<long>(y.size()) == R && !::nico::auto_chunking::is_on_the_stack(&y)
                               && !::nico::auto_chunking::is_on_the_stack(y.data());
                  }
            }();
            long held_place = -1;
            if (R > 0 && y_persists && can_stream_pure_numbers_held_operand(sigma, R, held_place)) {
                  const long stream_chunk = rows_of_a_chunk_by_the_calculator(R, 0);
                  const long chunk_cap = std::min(R, stream_chunk);
                  //// (three chunks of doubles: inv_sigma, inv_sigma_square, exp_val, each held apart as stock's to_ref)
                  double* const ex4_buf
                      = ::nico::made_once_per_chain::vector_of_the_chain<double, std::integral_constant<long, 2811281660L>>(3 * chunk_cap).data();
                  const double* const y_ptr = [&]() -> const double* {
                        if constexpr (ex4_y_is_a_number) {
                              return nullptr;
                        } else {
                              return y.data();
                        }
                  }();
                  const double y_sc = [&]() -> double {
                        if constexpr (ex4_y_is_a_number) {
                              return static_cast<double>(y);
                        } else {
                              return 0.0;
                        }
                  }();
                  double cdf = 1.0;
                  bool a_y_below_0 = false;
                  bool has_bad_sigma = false;
                  double first_bad_sigma = 0.0;
                  if (stream_pure_numbers_held_forward(held_place,
                                                       R,
                                                       stream_chunk,
                                                       [&](const long b, const long c, const double* const vals) {
                                                             const Eigen::Map<const Eigen::Array<double, -1, 1>> sigma_val(vals, c);
                                                             //// (guard 3: Stan's checks on the chunk; a chunk out of bounds is not computed)
                                                             if (!has_bad_sigma && !(sigma_val > 0.0).all()) {
                                                                   for (long k = 0; k < c; k++) {
                                                                         if (!(vals[k] > 0.0)) {
                                                                               has_bad_sigma = true;
                                                                               first_bad_sigma = vals[k];
                                                                               break;
                                                                         }
                                                                   }
                                                             }
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> inv_sigma(ex4_buf, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> inv_sigma_square(ex4_buf + chunk_cap, c);
                                                             Eigen::Map<Eigen::Array<double, -1, 1>> exp_val(ex4_buf + 2 * chunk_cap, c);
                                                             if (y_ptr != nullptr) {
                                                                   const Eigen::Map<const Eigen::Array<double, -1, 1>> y_val(y_ptr + b, c);
                                                                   if (!(y_val >= 0.0).all()) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma) return;
                                                                   inv_sigma = sigma_val.inverse();
                                                                   inv_sigma_square = inv_sigma.square();
                                                                   exp_val = (-0.5 * y_val.square() * inv_sigma_square).exp();
                                                             } else {
                                                                   if (!(y_sc >= 0.0)) a_y_below_0 = true;
                                                                   if (a_y_below_0 || has_bad_sigma) return;
                                                                   inv_sigma = sigma_val.inverse();
                                                                   inv_sigma_square = inv_sigma.square();
                                                                   exp_val = (-0.5 * (y_sc * y_sc) * inv_sigma_square).exp();
                                                             }
                                                             //// (stock's cdf = prod(1 - exp_val), chunk by chunk as exponential_cdf.hpp :73)
                                                             cdf *= (1 - exp_val).prod();
                                                       })) {
                        //// (guard 3: Stan's checks in stock's order: y, then sigma)
                        if (a_y_below_0) stan::math::check_nonnegative(function, "Random variable", y);
                        if (has_bad_sigma) stan::math::check_positive(function, "Scale parameter", first_bad_sigma);
                        return stan::math::var(new node_of_streamed_rayleigh_cdf(cdf, held_place, R, stream_chunk, y_ptr, y_sc));
                  }
            }
      }
      //// (cut MW3: the calculator's bytes of a row; before, chunk_size_of(R), kept)
      // const long rows_of_a_chunk = ::nico::auto_chunking::chunk_size_of(R);
      const long rows_of_a_chunk = rows_of_a_chunk_by_the_calculator(R, bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>());
      //// (the partials of a column kept in the store of the evaluation (kind 0) while one operand's R of them fit in one
      ////  chunk's bytes, the calculator's measure of a thread's cache share; past it, worked out again by the reverse
      ////  chunk by chunk from Stan's own partial lines below (kind 3), as inv_gamma_lpdf.hpp:29-44; kind 3 only when
      ////  its columns of vars outnumber its columns of numbers, which operand_of copies into the store for the reverse)
      constexpr long bytes_of_a_row = bytes_of_a_row_of<T_y>() + bytes_of_a_row_of<T_scale>();
      constexpr int columns_of_vars
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && !stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && !stan::is_constant_all<T_scale>::value);
      constexpr int columns_of_numbers
          = static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_y>>::value && stan::is_constant_all<T_y>::value)
            + static_cast<int>(!stan::is_stan_scalar<std::decay_t<T_scale>>::value && stan::is_constant_all<T_scale>::value);
      //// (cut CF1r, as CF1w: every column of vars is of kind 3, its stock line, cdf inside, worked out in the reverse once
      ////  cdf is known; the kind chosen before, kept)
      // const int kind_of_the_partials
      //     = columns_of_vars > columns_of_numbers && R * static_cast<long>(sizeof(double)) > rows_of_a_chunk * bytes_of_a_row
      //           ? 3 : 0;
      (void)columns_of_numbers;
      (void)bytes_of_a_row;
      const int kind_of_the_partials = columns_of_vars > 0 ? 3 : 0;
      //// (operands 0, 1: y, sigma)
      operand_run_by_chunks o[2] = {operand_of(y, R, kind_of_the_partials), operand_of(sigma, R, kind_of_the_partials)};
      operand_run_by_chunks& y_o = o[0];
      operand_run_by_chunks& sigma_o = o[1];
      constexpr bool y_has_vars = !stan::is_constant_all<T_y>::value;
      constexpr bool sigma_has_vars = !stan::is_constant_all<T_scale>::value;
      //// (Stan's square and prod of a number or of a chunk's array: Eigen's own square and prod, as Stan's prim square
      ////  and prod of an array; a number is the same number on each of the chunk's m rows)
      const auto square_of = [](const auto& e) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return static_cast<double>(e) * static_cast<double>(e);
            } else {
                  return e.square();
            }
      };
      const auto prod_of = [](const auto& e, const long m) {
            if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                  return std::pow(static_cast<double>(e), static_cast<double>(m));
            } else {
                  return static_cast<double>(e.prod());
            }
      };
      double cdf = 1.0;
      bool every_row_checks = true;
      workspace_of_a_chunk w_inv_sigma, w_inv_sigma_square, w_exp_val, w_common_deriv;
      for (long s = 0; s < R; s += rows_of_a_chunk) {
            const long n = std::min(R - s, rows_of_a_chunk);
            fill_the_rows_of(y_o, y, s, n);
            fill_the_rows_of(sigma_o, sigma, s, n);
            const auto y_val = values_of_the_chunk(y_o, y, s, n);
            const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, n);
            //// (Stan's checks: y nonnegative; sigma positive)
            every_row_checks = every_row_checks && every_one_of(y_val >= 0.0) && every_one_of(sigma_val > 0.0);
            const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, n);
            const auto inv_sigma_square = w_inv_sigma_square.hold(square_of(inv_sigma), n);
            const auto exp_val = w_exp_val.hold(exp_of(-0.5 * square_of(y_val) * inv_sigma_square), n);
            //// (cut IL1b: stock's prod(1 - exp_val) (:55), int 1 with doubles, no packets: one sequential product over
            ////  every row, each element multiplied in turn, carried through the chunks. Before, a chunk's packet prod)
            // cdf *= prod_of(1.0 - exp_val, n);
            if constexpr (std::is_arithmetic<std::decay_t<decltype(exp_val)>>::value) {
                  cdf *= prod_of(1 - exp_val, n);
            } else {
                  const auto one_minus_exp_val = 1 - exp_val;
                  for (long i = 0; i < n; i++) cdf *= one_minus_exp_val.coeff(i, 0);
            }
            //// (cut CF1r: no partial here, as cdf is not known yet; the one-number operands after the chunks, every column
            ////  in the reverse. The block before, kept, never compiled)
#if 0
            //// (Stan's partials without the factor cdf; a column of kind 3 takes none here, the reverse works it out
            ////  again chunk by chunk, and take_the_partials_of_the_chunk returns at once for it. common_deriv made only
            ////  when some operand takes its partial here: a column of kind 0, or a scalar var's sum)
            if constexpr (y_has_vars || sigma_has_vars) {
                  const bool a_partial_is_taken_here
                      = (y_has_vars && !(y_o.is_a_column && y_o.kind_of_the_partial == 3))
                        || (sigma_has_vars && !(sigma_o.is_a_column && sigma_o.kind_of_the_partial == 3));
                  if (a_partial_is_taken_here) {
                        const auto common_deriv
                            = w_common_deriv.hold(y_val * inv_sigma_square * exp_val / (1.0 - exp_val), n);
                        if constexpr (y_has_vars) {
                              take_the_partials_of_the_chunk(y_o, s, n, common_deriv);
                        }
                        if constexpr (sigma_has_vars) {
                              take_the_partials_of_the_chunk(sigma_o, s, n, -y_val * inv_sigma * common_deriv);
                        }
                  }
            }
#endif  //// (end of the forward's partials before cut CF1r)
      }
      //// (the loop of one element at a time this body replaces, kept)
      // for (long s = 0; s < R; s += rows_of_a_chunk) {
      //       const long n = std::min(R - s, rows_of_a_chunk);
      //       fill_the_rows_of(y_o, y, s, n);
      //       fill_the_rows_of(sigma_o, sigma, s, n);
      //       for (long i = s; i < s + n; i++) {
      //             const double y_i = y_o.value(i);
      //             const double sigma_i = sigma_o.value(i);
      //             //// (Stan's checks: y nonnegative; sigma positive)
      //             every_row_checks = every_row_checks && y_i >= 0 && sigma_i > 0;
      //             const double inv_sigma = 1.0 / sigma_i;
      //             const double inv_sigma_square = inv_sigma * inv_sigma;
      //             const double exp_val = std::exp(-0.5 * (y_i * y_i) * inv_sigma_square);
      //             cdf *= 1 - exp_val;
      //             //// (Stan's partials without the factor cdf)
      //             const double common_deriv = y_i * inv_sigma_square * exp_val / (1.0 - exp_val);
      //             if constexpr (y_has_vars) {
      //                   y_o.take_the_partial(i, common_deriv);
      //             }
      //             if constexpr (sigma_has_vars) {
      //                   sigma_o.take_the_partial(i, -y_i * inv_sigma * common_deriv);
      //             }
      //       }
      // }
      if (!every_row_checks) {
            //// (a row out of bounds: Stan's own checks on the whole operands, in Stan's order, throw Stan's message)
            stan::math::check_nonnegative(function, "Random variable", stan::math::value_of(y));
            stan::math::check_positive(function, "Scale parameter", stan::math::value_of(sigma));
      }
      //// (the factor cdf of every partial, now that the product over all the rows is made: a column's factor applied
      ////  in the reverse as it reads the partials, a scalar's sum multiplied once)
      //// (cut CF1r, as CF1w: no factor on any partial. A one-number operand with vars takes stock's line with cdf
      ////  inside, common_deriv = y inv_sigma_square exp_val / (1 - exp_val) cdf, summed as stock's broadcast does, in a
      ////  second pass of the chunks on the forward's own pieces; every column of vars is of kind 3, its line in the
      ////  reverse below. The factor put on before, kept)
      // times_every_partial(o, cdf);
      const bool y_is_one_number = y_has_vars && !y_o.is_a_column;
      const bool sigma_is_one_number = sigma_has_vars && !sigma_o.is_a_column;
      if (y_is_one_number || sigma_is_one_number) {
            for (long s = 0; s < R; s += rows_of_a_chunk) {
                  const long m = std::min(R - s, rows_of_a_chunk);
                  fill_the_rows_of(y_o, y, s, m);
                  fill_the_rows_of(sigma_o, sigma, s, m);
                  const auto y_val = values_of_the_chunk(y_o, y, s, m);
                  const auto sigma_val = values_of_the_chunk(sigma_o, sigma, s, m);
                  const auto inv_sigma = w_inv_sigma.hold(1.0 / sigma_val, m);
                  const auto inv_sigma_square = w_inv_sigma_square.hold(square_of(inv_sigma), m);
                  const auto exp_val = w_exp_val.hold(exp_of(-0.5 * square_of(y_val) * inv_sigma_square), m);
                  const auto common_deriv = w_common_deriv.hold(y_val * inv_sigma_square * exp_val / (1.0 - exp_val) * cdf, m);
                  if (y_is_one_number) {
                        y_o.partial_of_the_scalar += sum_of_the_chunk(common_deriv, m);
                  }
                  if (sigma_is_one_number) {
                        sigma_o.partial_of_the_scalar += sum_of_the_chunk(-y_val * inv_sigma * common_deriv, m);
                  }
            }
      }
      // for (int k = 0; k < 2; k++) {
      //       operand_run_by_chunks& ok = o[k];
      //       if (!ok.has_vars) continue;
      //       if (ok.is_a_column) {
      //             ok.factor_of_the_partials *= cdf;
      //       } else {
      //             ok.partial_of_the_scalar *= cdf;
      //       }
      // }
      if (kind_of_the_partials == 3) {
            //// (Stan's own partial lines of rayleigh_cdf, as the chunk loop above takes them, without the factor cdf,
            ////  which is the column's factor_of_the_partials, applied by the reverse: for y common_deriv =
            ////  y * inv_sigma_square * exp_val / (1 - exp_val), for sigma -y * inv_sigma * common_deriv; the operands'
            ////  values read from their own records in the store, nothing captured)
            //// (cut CF1r: the lines keep cdf, one number, and run stock's to_ref sequence (prim/prob/rayleigh_cdf.hpp :47-66),
            ////  each one assignment of its own: inv_sigma, inv_sigma_square and exp_val into the forward's own pieces
            ////  (Eigen's packet exp), common_deriv = y inv_sigma_square exp_val / (1 - exp_val) cdf into y's partial room
            ////  (or sigma's when y has none), then sigma's -y inv_sigma common_deriv. A column with no plain values has its
            ////  chunk's values copied first: y into sigma's room (or y's), sigma into inv_sigma's piece. A one-number
            ////  operand is its double. The kind-2 lines before, kept as a comment in the file's history)
            const auto lines = [cdf, room_of_inv_sigma = w_inv_sigma.place, room_of_inv_sigma_square = w_inv_sigma_square.place,
                                room_of_exp_val = w_exp_val.place](const operand_run_by_chunks* operands,
                                                                  const long s,
                                                                  const long m,
                                                                  double* const* rooms) {

                  const operand_run_by_chunks& y_r = operands[0];
                  const operand_run_by_chunks& sigma_r = operands[1];
                  double* const y_room = rooms[0];
                  double* const sigma_room = rooms[1];
                  if (y_r.is_a_column && m > 0) (void)y_r.value(s);
                  if (sigma_r.is_a_column && m > 0) (void)sigma_r.value(s);
                  const bool y_is_held_here = y_r.is_a_column && y_r.plain_values == nullptr;
                  const bool sigma_is_held_here = sigma_r.is_a_column && sigma_r.plain_values == nullptr;
                  double* const room_of_a_held_y = (sigma_room != nullptr) ? sigma_room : y_room;
                  double* const room_of_common_deriv = (y_room != nullptr) ? y_room : sigma_room;
                  const bool the_rooms_are_there
                      = (!sigma_r.is_a_column || (room_of_inv_sigma != nullptr && room_of_inv_sigma_square != nullptr))
                        && room_of_exp_val != nullptr
                        && (!y_is_held_here || (room_of_a_held_y != nullptr && !(y_room == nullptr && sigma_room != nullptr)));
                  if (m > 0 && the_rooms_are_there && room_of_common_deriv != nullptr) {
                        if (y_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_a_held_y[i] = y_r.value(s + i);
                        }
                        if (sigma_is_held_here) {
                              for (long i = 0; i < m; i++) room_of_inv_sigma[i] = sigma_r.value(s + i);
                        }
                        const double* const values_of_y = y_is_held_here ? room_of_a_held_y : y_r.plain_values + (y_r.is_a_column ? s : 0);
                        const double* const values_of_sigma
                            = sigma_is_held_here ? room_of_inv_sigma : sigma_r.plain_values + (sigma_r.is_a_column ? s : 0);
                        const auto square_of = [](const auto& e) {
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(e)>>::value) {
                                    return static_cast<double>(e) * static_cast<double>(e);
                              } else {
                                    return e.square();
                              }
                        };
                        const auto the_lines_of_the_chunk = [&](const auto& y_val, const auto& sigma_val) {
                              const auto inv_sigma = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(sigma_val)>>::value) {
                                          return 1.0 / static_cast<double>(sigma_val);
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_inv_sigma, m) = 1.0 / sigma_val;
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_inv_sigma, m);
                                    }
                              }();
                              const auto inv_sigma_square = [&]() {
                                    if constexpr (std::is_arithmetic<std::decay_t<decltype(inv_sigma)>>::value) {
                                          return inv_sigma * inv_sigma;
                                    } else {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(room_of_inv_sigma_square, m) = inv_sigma.square();
                                          return Eigen::Map<const Eigen::Array<double, -1, 1>>(room_of_inv_sigma_square, m);
                                    }
                              }();
                              if constexpr (std::is_arithmetic<std::decay_t<decltype(-0.5 * square_of(y_val) * inv_sigma_square)>>::value) {
                                    ::nico::auto_chunking::never_run_unchunked("rayleigh_cdf's lines with every operand a number", m);
                              } else {
                                    Eigen::Map<Eigen::Array<double, -1, 1>> exp_val(room_of_exp_val, m);
                                    exp_val = (-0.5 * square_of(y_val) * inv_sigma_square).exp();
                                    Eigen::Map<Eigen::Array<double, -1, 1>> common_deriv(room_of_common_deriv, m);
                                    common_deriv = y_val * inv_sigma_square * exp_val / (1.0 - exp_val) * cdf;
                                    if (sigma_room != nullptr) {
                                          Eigen::Map<Eigen::Array<double, -1, 1>>(sigma_room, m) = -y_val * inv_sigma * common_deriv;
                                    }
                              }
                        };
                        const auto with_sigma = [&](const auto& y_val) {
                              if (sigma_r.is_a_column) {
                                    the_lines_of_the_chunk(y_val, Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_sigma, m));
                              } else {
                                    the_lines_of_the_chunk(y_val, sigma_r.value(s));
                              }
                        };
                        if (y_r.is_a_column) {
                              with_sigma(Eigen::Map<const Eigen::Array<double, -1, 1>>(values_of_y, m));
                        } else {
                              with_sigma(y_r.value(s));
                        }
                        return;
                  }
                  //// (a chunk the lines above cannot take, a held column with no room for its values, stops by name)
                  if (m > 0 && room_of_common_deriv != nullptr) {
                        ::nico::auto_chunking::never_run_unchunked("rayleigh_cdf's lines with a held column and no room for its values", m);
                  }

            };
            return stan::math::var(new node_of_a_function_run_by_chunks<2, partial_lines_of_every_column_at_once<decltype(lines)>>(cdf, o, R, rows_of_a_chunk, partial_lines_of_every_column_at_once<decltype(lines)>{lines}));
      }
      return stan::math::var(new node_of_a_function_run_by_chunks<2>(cdf, o, R, rows_of_a_chunk));

}

}  // namespace chunked_functions
}  // namespace nico
