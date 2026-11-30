#pragma once

//// -------------------------------------------------------------------------------------------------------------
//// What Stan's own reductions need of the connection before their pieces run. log_sum_exp of R rows (R cut) is
//// M + log(sum over the pieces of exp(log_sum_exp(piece) - M)), M the largest value: M is read here, piece by
//// piece on reduce_sum_static's pieces. A parameter's vars, or a made vector's, are read as they are; a held
//// vector's rows are made one piece at a time, in a nest of their own, and are gone with it. Nothing of R rows
//// is made, and the pieces' readers are not bound (no closing is open).
//// -------------------------------------------------------------------------------------------------------------

#include <NicoStan/auto_chunking_in_var/connection.hpp>
#include <stan/math/prim/fun/sort_indices.hpp>

#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_var {

//// reduce_sum_static's pieces of [begin, end): halved at begin + size / 2 while a piece has more than chunk_size
//// rows; g(first row, number of rows) on each, in order
template <typename G>
inline void for_each_piece_of(Eigen::Index begin,
                              Eigen::Index end,
                              Eigen::Index chunk_size,
                              const G& g) {

      if (end - begin > chunk_size) {
            const Eigen::Index middle = begin + (end - begin) / 2;
            for_each_piece_of(begin, middle, chunk_size, g);
            for_each_piece_of(middle, end, chunk_size, g);
      } else {
            g(begin, end - begin);
      }

}

//// (NaN is skipped, as std::max skips it: a NaN row makes its piece's log_sum_exp NaN, and so the call's)
template <typename T>
inline double nico_max_of_the_values(const T& x) {

      using X = std::decay_t<T>;
      //// (an Eigen container's rows are its values in column-major order, as the pieces read them)
      const Eigen::Index R = rows_of_the_operand(x);
      double M = -std::numeric_limits<double>::infinity();
      auto take = [&M](const auto& rows_of_the_piece) {

            const double largest = rows_of_the_piece.val().template maxCoeff<Eigen::PropagateNumbers>();
            if (largest > M) M = largest;

      };
      chunked_state* state = held_state_of(x);
      const var* vars = nullptr;
      if (state != nullptr) {
            vars = state->vars_of_a_parameter();
      } else if constexpr (values_in_one_block<X>::value) {
            vars = x.data();
      }
      for_each_piece_of(0, R, chunk_size_of(R), [&](Eigen::Index begin, Eigen::Index n) {

            if (vars != nullptr) {
                  take(Eigen::Map<const var_vector>(vars + begin, n));
            } else if (state != nullptr) {
                  stan::math::nested_rev_autodiff nest;
                  piece_scope scope;
                  take(state->rows_in(begin, n));
            } else {
                  take(x.reshaped().segment(begin, n));
            }

      });
      return M;

}

//// the values of a var container read piece by piece on reduce_sum_static's pieces, in column-major order:
//// take(values of the piece, first value of the piece) on each, in order; a parameter's or a made container's
//// values read where they lie, a held container's numbers made one piece at a time in a nest of its own (gone
//// with it), no var made where its states make their numbers
template <typename T,
          typename G>
inline void nico_for_each_piece_of_the_values(const T& x,
                                              const G& take) {

      using X = std::decay_t<T>;
      const Eigen::Index R = static_cast<Eigen::Index>(x.size());
      chunked_state* state = held_state_of(x);
      const var* vars = nullptr;
      if (state != nullptr) {
            vars = state->vars_of_a_parameter();
      } else if constexpr (values_in_one_block<X>::value) {
            vars = x.data();
      }
      for_each_piece_of(0, R, chunk_size_of(R), [&](Eigen::Index begin, Eigen::Index n) {

            if (vars != nullptr) {
                  take(Eigen::Map<const var_vector>(vars + begin, n).val(), begin);
            } else if (state != nullptr) {
                  stan::math::nested_rev_autodiff nest;
                  piece_scope scope;
                  walk_of_numbers_scope numbers;
                  double* values = stan::math::ChainableStack::instance_->memalloc_.alloc_array<double>(n);
                  state->numbers_in(begin, n, values);
                  take(Eigen::Map<const Eigen::Matrix<double, -1, 1>>(values, n), begin);
            } else {
                  take(x.reshaped().segment(begin, n).val(), begin);
            }

      });

}

//// the position (from 0, the values in column-major order) of the largest value (largest true) or the smallest,
//// the first one when several are equal, as Eigen's maxCoeff and minCoeff fold the values in order: a NaN in
//// first place stays, a later NaN is passed over
template <typename T>
inline Eigen::Index nico_index_of_the_extreme(const T& x,
                                              bool largest) {

      Eigen::Index best = 0;
      double best_value = 0;
      bool first = true;
      nico_for_each_piece_of_the_values(x, [&](const auto& values_of_the_piece, Eigen::Index begin) {

            for (Eigen::Index i = 0; i < values_of_the_piece.size(); ++i) {
                  const double v = values_of_the_piece.coeff(i);
                  if (first || (largest ? best_value < v : v < best_value)) {
                        best_value = v;
                        best = begin + i;
                        first = false;
                  }
            }

      });
      return best;

}

//// the number of values less than the value at position s (from 0, column-major), as Stan's rank counts them
//// (a NaN is less than nothing, and nothing is less than a NaN)
template <typename T>
inline int nico_number_of_values_below(const T& x,
                                       Eigen::Index s) {

      double threshold = 0;
      if (chunked_state* state = held_state_of(x)) {
            stan::math::nested_rev_autodiff nest;
            piece_scope scope;
            walk_of_numbers_scope numbers;
            state->numbers_in(s, 1, &threshold);
      } else {
            threshold = x.reshaped().coeff(s).val();
      }
      int below = 0;
      nico_for_each_piece_of_the_values(x, [&](const auto& values_of_the_piece, Eigen::Index begin) {

            below += (values_of_the_piece.array() < threshold).template cast<int>().sum();

      });
      number_chunked += 1;
      return below;

}

//// Stan's sort_indices (from 1) of R values: the values read piece by piece into numbers, then Stan's own sort
//// of them (the same comparisons in the same order, so the same indices, ties included)
template <bool ascending,
          typename T>
inline std::vector<int> nico_sort_indices(const T& x) {

      std::vector<double> values(static_cast<std::size_t>(x.size()));
      nico_for_each_piece_of_the_values(x, [&values](const auto& values_of_the_piece, Eigen::Index begin) {

            for (Eigen::Index i = 0; i < values_of_the_piece.size(); ++i) {
                  values[begin + i] = values_of_the_piece.coeff(i);
            }

      });
      number_chunked += 1;
      return stan::math::sort_indices<ascending>(values);

}

////
//// ---- Stan's cumulative_sum of R rows (R cut): each piece its carry plus the cumulative sum of its rows ------
////
//// (piece p of reduce_sum_static's pieces starts at row firsts_[p] (then R); its carry is the total of the rows
//// before it, a var of the statement's tape, read by each piece as a shared outer var)
template <typename Op>
struct scan_state final : public chunked_state {

      Op x_;
      std::vector<Eigen::Index> firsts_;
      std::vector<var> carries_;

      scan_state(Eigen::Index rows,
                 Op&& x,
                 std::vector<Eigen::Index>&& firsts,
                 std::vector<var>&& carries) : chunked_state(rows),
                                               x_(std::move(x)),
                                               firsts_(std::move(firsts)),
                                               carries_(std::move(carries)) {}

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            //// (each piece read: its sums made once, up to the last of its rows read)
            const std::size_t pieces = carries_.size();
            std::vector<Eigen::Index> last(pieces, 0);
            for (Eigen::Index i = 0; i < n; ++i) {
                  const std::size_t p = piece_of(idx[i]);
                  last[p] = std::max(last[p], static_cast<Eigen::Index>(idx[i]) + 1 - firsts_[p]);
            }
            std::vector<var*> sums(pieces, nullptr);
            for (std::size_t p = 0; p < pieces; ++p) {
                  if (last[p] == 0) continue;
                  sums[p] = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(last[p]);
                  write_the_sums(p, last[p], sums[p]);
            }
            for (Eigen::Index i = 0; i < n; ++i) {
                  const std::size_t p = piece_of(idx[i]);
                  out[i] = sums[p][idx[i] - firsts_[p]];
            }

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            const Eigen::Index end = begin + n;
            std::size_t p = piece_of(begin);
            while (begin < end) {
                  const Eigen::Index last = std::min(end, firsts_[p + 1]);
                  const Eigen::Index m = last - firsts_[p];
                  var* sums = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(m);
                  write_the_sums(p, m, sums);
                  std::copy(sums + (begin - firsts_[p]), sums + m, out);
                  out += last - begin;
                  begin = last;
                  ++p;
            }

      }

 private:

      std::size_t piece_of(Eigen::Index row) const {

            const auto after = std::upper_bound(firsts_.begin(), firsts_.end(), row);
            return static_cast<std::size_t>(after - firsts_.begin()) - 1;

      }
      //// the first m cumulative sums of piece p: its carry plus Stan's cumulative sum of its first m rows (found
      //// from the rows' own namespace when the piece is made)
      void write_the_sums(std::size_t p,
                          Eigen::Index m,
                          var* out) {

            const auto sums = cumulative_sum(x_.piece(firsts_[p], m));
            if (p == 0) {
                  for (Eigen::Index i = 0; i < m; ++i) out[i] = sums.coeff(i);
                  return;
            }
            const var carry = outer_var_of_the_piece(carries_[p]);
            for (Eigen::Index i = 0; i < m; ++i) out[i] = carry + sums.coeff(i);

      }

};

template <typename V>
inline V nico_defer_cumulative_sum(const V& x) {

      const Eigen::Index R = static_cast<Eigen::Index>(x.size());
      std::vector<Eigen::Index> firsts;
      for_each_piece_of(0, R, chunk_size_of(R), [&firsts](Eigen::Index begin,
                                                          Eigen::Index) { firsts.push_back(begin); });
      firsts.push_back(R);
      //// (the carry of piece p + 1: the carry of piece p plus the total of its rows, a closing of that one piece
      //// through the copy of nico_reduce_sum_static)
      auto total = [](const auto& x_) { return stan::math::sum(x_); };
      std::vector<var> carries(firsts.size() - 1);
      for (std::size_t p = 0; p + 2 < firsts.size(); ++p) {
            const int n = static_cast<int>(firsts[p + 1] - firsts[p]);
            closing_state* closing = new rowwise_closing<decltype(total), decltype(hold(x))>(total,
                                                                                             firsts[p],
                                                                                             hold(x));
            closing->adds_in_the_forward_pass_ = false;
            const std::uintptr_t the_closing = reinterpret_cast<std::uintptr_t>(closing);
            using copy_of_nico_reduce_sum_static
                = stan::math::internal::nico::reduce_sum_impl<closing_of_the_piece,
                                                                       void,
                                                                       var,
                                                                       rows_counter,
                                                                       std::uintptr_t>;
            var total_of_the_piece = copy_of_nico_reduce_sum_static()(rows_counter(0, n),
                                                                       false,
                                                                       n,
                                                                       nullptr,
                                                                       std::uintptr_t(the_closing));
            closing->every_piece_has_run_ = true;
            carries[p + 1] = p == 0 ? total_of_the_piece : carries[p] + total_of_the_piece;
      }
      constant_returned = nullptr;
      number_chunked += 1;
      using held_x = decltype(hold_to_defer(x));
      auto* state = new scan_state<held_x>(R, hold_to_defer(x), std::move(firsts), std::move(carries));
      V held;
      storage_of(held).nico_defer(state, R);
      return held;

}

}  // namespace chunked_var
}  // namespace nico

#include <NicoStan/auto_chunking_in_var/products_cut_in_tiles.hpp>
