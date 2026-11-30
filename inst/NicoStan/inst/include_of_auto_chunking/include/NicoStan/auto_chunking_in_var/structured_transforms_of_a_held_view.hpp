#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_STRUCTURED_TRANSFORMS_OF_A_HELD_VIEW_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_STRUCTURED_TRANSFORMS_OF_A_HELD_VIEW_HPP

//// The deserializer's coupled constrained reads of a held container (ordered, positive_ordered, simplex,
//// sum_to_zero, stochastic_column, stochastic_row, unit_vector), on reduce_sum_static's pieces of its rows:
//// - a running value (ordered's last value, simplex's stick, sum_to_zero's sum of the rows after) is carried
////   from piece to piece: each carry a closing of one piece, the copy of nico_reduce_sum_static, of the piece's
////   rows and the carry before it, Stan's own steps from that carry on;
//// - the values a held state: each piece Stan's own steps on its rows from its carry, made when a piece reads
////   them;
//// - the log-Jacobian a closing over the same pieces, Stan's own steps from each piece's carry;
//// - stochastic_row: each row on its own, Stan's own transform of each piece's rows;
//// - unit_vector: the total dot_self a closing, then each piece's values divided by its square root.
//// A read that is not of a held container is Stan's own, unchanged.

#include <NicoStan/auto_chunking_in_var/connection.hpp>
#include <stan/math/rev.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace nico {
namespace chunked_var {

enum class structured_kind {
      ordered,
      positive_ordered,
      simplex,
      sum_to_zero,
      stochastic_column,
      stochastic_row,
      unit_vector
};

////
//// ---- Stan's own steps of one column of one piece, from its carry --------------------------------------------
////
//// (x: the piece's n rows of one column, x[-1] the row before them when the steps read it; carry: the running
//// value the piece starts from, nullptr for the piece that has none; b: the piece's first row, R the column's
//// rows; out: the piece's values, n of them (n + 1 for the last piece when the result has one row more), or
//// nullptr; returned: the carry of the next piece, or of the piece before for a sum of the rows after)

//// ordered: y[0] = x[0], y[i] = y[i - 1] + exp(x[i]); log-Jacobian the sum of x but its first row
struct ordered_steps {

      static constexpr Eigen::Index lookback = 0;
      static constexpr Eigen::Index extra = 0;
      static constexpr bool carried_forward = true;

      template <typename S>
      static S values(const S* x,
                      Eigen::Index n,
                      const S* carry,
                      Eigen::Index,
                      Eigen::Index,
                      bool,
                      S* out) {

            using stan::math::exp;
            S y = carry == nullptr ? x[0] : *carry + exp(x[0]);
            if (out != nullptr) out[0] = y;
            for (Eigen::Index i = 1; i < n; ++i) {
                  y = y + exp(x[i]);
                  if (out != nullptr) out[i] = y;
            }
            return y;

      }
      template <typename S>
      static S log_jacobian(const S* x,
                            Eigen::Index n,
                            const S*,
                            Eigen::Index b,
                            Eigen::Index) {

            const Eigen::Index skip = b == 0 ? 1 : 0;
            if (n - skip <= 0) return S(0.0);
            return stan::math::sum(Eigen::Map<const Eigen::Matrix<S, -1, 1>>(x + skip, n - skip));

      }

};

//// positive_ordered: y[0] = exp(x[0]), y[i] = y[i - 1] + exp(x[i]); log-Jacobian the sum of x
struct positive_ordered_steps {

      static constexpr Eigen::Index lookback = 0;
      static constexpr Eigen::Index extra = 0;
      static constexpr bool carried_forward = true;

      template <typename S>
      static S values(const S* x,
                      Eigen::Index n,
                      const S* carry,
                      Eigen::Index,
                      Eigen::Index,
                      bool,
                      S* out) {

            using stan::math::exp;
            S y = carry == nullptr ? exp(x[0]) : *carry + exp(x[0]);
            if (out != nullptr) out[0] = y;
            for (Eigen::Index i = 1; i < n; ++i) {
                  y = y + exp(x[i]);
                  if (out != nullptr) out[i] = y;
            }
            return y;

      }
      template <typename S>
      static S log_jacobian(const S* x,
                            Eigen::Index n,
                            const S*,
                            Eigen::Index,
                            Eigen::Index) {

            return stan::math::sum(Eigen::Map<const Eigen::Matrix<S, -1, 1>>(x, n));

      }

};

//// simplex (and each column of stochastic_column): Stan's stick-breaking, z = inv_logit(x[k] - log(R - k)),
//// x[k] = stick * z, stick -= x[k], the last row the stick left; the stick is the carry
struct simplex_steps {

      static constexpr Eigen::Index lookback = 0;
      static constexpr Eigen::Index extra = 1;
      static constexpr bool carried_forward = true;

      template <typename S>
      static S values(const S* x,
                      Eigen::Index n,
                      const S* carry,
                      Eigen::Index b,
                      Eigen::Index R,
                      bool last,
                      S* out) {

            using stan::math::inv_logit;
            S stick = carry == nullptr ? S(1.0) : *carry;
            for (Eigen::Index j = 0; j < n; ++j) {
                  const double log_R_minus_k = std::log(static_cast<double>(R - (b + j)));
                  const S z = inv_logit(x[j] - log_R_minus_k);
                  const S x_k = stick * z;
                  if (out != nullptr) out[j] = x_k;
                  stick = stick - x_k;
            }
            if (last && out != nullptr) out[n] = stick;
            return stick;

      }
      template <typename S>
      static S log_jacobian(const S* x,
                            Eigen::Index n,
                            const S* carry,
                            Eigen::Index b,
                            Eigen::Index R) {

            using stan::math::inv_logit;
            using stan::math::log;
            using stan::math::log1p_exp;
            S stick = carry == nullptr ? S(1.0) : *carry;
            S lp(0.0);
            for (Eigen::Index j = 0; j < n; ++j) {
                  const double eq_share = -std::log(static_cast<double>(R - (b + j)));
                  const S adj_y_k = x[j] + eq_share;
                  const S z = inv_logit(adj_y_k);
                  const S x_k = stick * z;
                  lp += log(stick);
                  lp -= log1p_exp(-adj_y_k);
                  lp -= log1p_exp(adj_y_k);
                  stick = stick - x_k;
            }
            return lp;

      }

};

//// sum_to_zero: Stan's loop from the last row back, w = y[i - 1] / sqrt(i (i + 1)), sum_w += w, z[i - 1] +=
//// sum_w, z[i] -= w i; the carry is sum_w of the rows after the piece, and each piece reads the row before it
//// (its first value's own term); the last value, z[R], is the last piece's
struct sum_to_zero_steps {

      static constexpr Eigen::Index lookback = 1;
      static constexpr Eigen::Index extra = 1;
      static constexpr bool carried_forward = false;

      template <typename S>
      static S values(const S* x,
                      Eigen::Index n,
                      const S* carry,
                      Eigen::Index b,
                      Eigen::Index,
                      bool last,
                      S* out) {

            using stan::math::inv_sqrt;
            const Eigen::Index e = b + n;
            S sum_w = carry == nullptr ? S(0.0) : *carry;
            for (Eigen::Index i = e; i > b; --i) {
                  const double m = static_cast<double>(i);
                  const S w = x[i - 1 - b] * inv_sqrt(m * (m + 1));
                  sum_w += w;
                  if (out == nullptr) continue;
                  out[i - 1 - b] = sum_w;
                  if (i < e) {
                        out[i - b] -= w * m;
                  } else if (last) {
                        out[n] = S(0.0) - w * m;
                  }
            }
            if (out != nullptr && b > 0) {
                  const double m = static_cast<double>(b);
                  const S w = x[-1] * inv_sqrt(m * (m + 1));
                  out[0] -= w * m;
            }
            return sum_w;

      }
      template <typename S>
      static S log_jacobian(const S*,
                            Eigen::Index,
                            const S*,
                            Eigen::Index,
                            Eigen::Index) {

            return S(0.0);

      }

};

////
//// ---- The pieces, and a closing run through the copy of nico_reduce_sum_static -------------------------------
////
//// the first row of each of reduce_sum_static's pieces of R rows, then R
inline std::vector<Eigen::Index> firsts_of_the_pieces(Eigen::Index R) {

      std::vector<Eigen::Index> firsts;
      for_each_piece_of(0, R, chunk_size_of(R), [&firsts](Eigen::Index begin,
                                                          Eigen::Index) { firsts.push_back(begin); });
      firsts.push_back(R);
      return firsts;

}

//// the piece of row r (a row past the last piece's rows is the last piece's)
inline std::size_t piece_of_the_row(const std::vector<Eigen::Index>& firsts,
                                    Eigen::Index r) {

      const auto after = std::upper_bound(firsts.begin(), firsts.end() - 1, r);
      return static_cast<std::size_t>(after - firsts.begin()) - 1;

}

//// the closing's value of R rows in pieces of chunk_size rows, through the copy of nico_reduce_sum_static
inline var value_through_the_copy(closing_state* closing,
                                  Eigen::Index R,
                                  int chunk_size) {

      const std::uintptr_t the_closing = reinterpret_cast<std::uintptr_t>(closing);
      using copy_of_nico_reduce_sum_static
          = stan::math::internal::nico::reduce_sum_impl<closing_of_the_piece,
                                                                 void,
                                                                 var,
                                                                 rows_counter,
                                                                 std::uintptr_t>;
      var sum = copy_of_nico_reduce_sum_static()(rows_counter(0, static_cast<int>(R)),
                                                 false,
                                                 chunk_size,
                                                 nullptr,
                                                 std::uintptr_t(the_closing));
      closing->every_piece_has_run_ = true;
      constant_returned = nullptr;
      return sum;

}

////
//// ---- The carries: each one a closing of one piece, from the carry before it ---------------------------------
////
//// (the rows of piece p of column c and its own carry: the carry it gives on)
template <typename Steps>
struct carry_closing final : public closing_state {

      chunked_state* x_;
      Eigen::Index R_;
      Eigen::Index c_;
      Eigen::Index b_;
      Eigen::Index n_;
      bool last_;
      bool has_a_carry_;
      var carry_;

      carry_closing(chunked_state* x,
                    Eigen::Index R,
                    Eigen::Index c,
                    Eigen::Index b,
                    Eigen::Index n,
                    bool last,
                    bool has_a_carry,
                    const var& carry) : x_(x), R_(R), c_(c), b_(b), n_(n), last_(last), has_a_carry_(has_a_carry),
                                        carry_(carry) {}

      var value_of_the_piece(Eigen::Index,
                             Eigen::Index,
                             std::ostream*) override {

            const Eigen::Index L = (Steps::lookback > 0 && b_ > 0) ? 1 : 0;
            Eigen::Map<const var_vector> rows = x_->rows_in(b_ - L, n_ + L);
            const var* column = rows.data() + c_ * (n_ + L) + L;
            var carry;
            const var* from = nullptr;
            if (has_a_carry_) {
                  carry = outer_var_of_the_piece(carry_);
                  from = &carry;
            }
            return Steps::template values<var>(column, n_, from, b_, R_, last_, nullptr);

      }
      var zero_node_of_the_piece(Eigen::Index,
                                 Eigen::Index) override {

            return var(0.0);

      }

};

//// the carries of every piece of every column (carries[p * M + c] the one piece p of column c starts from; an
//// unused one is left empty)
template <typename Steps>
inline std::vector<var> carries_of_the_pieces(chunked_state* x,
                                              Eigen::Index R,
                                              Eigen::Index M,
                                              const std::vector<Eigen::Index>& firsts) {

      const std::size_t P = firsts.size() - 1;
      std::vector<var> carries(P * static_cast<std::size_t>(M));
      auto one = [&](std::size_t p,
                     std::size_t to,
                     Eigen::Index c,
                     bool has_a_carry) {

            const Eigen::Index b = firsts[p];
            const Eigen::Index n = firsts[p + 1] - b;
            const var from = has_a_carry ? carries[p * M + c] : var();
            closing_state* closing = new carry_closing<Steps>(x, R, c, b, n, p + 1 == P, has_a_carry, from);
            carries[to * M + c] = value_through_the_copy(closing, n, static_cast<int>(n));

      };
      for (Eigen::Index c = 0; c < M; ++c) {
            if constexpr (Steps::carried_forward) {
                  for (std::size_t p = 0; p + 1 < P; ++p) one(p, p + 1, c, p > 0);
            } else {
                  for (std::size_t p = P - 1; p > 0; --p) one(p, p - 1, c, p + 1 < P);
            }
      }
      return carries;

}

//// true when piece p of P starts from a carry
template <typename Steps>
inline bool has_a_carry(std::size_t p,
                        std::size_t P) {

      return Steps::carried_forward ? p > 0 : p + 1 < P;

}

////
//// ---- The values: a held state, each piece made from its carry when a piece reads it -------------------------
////
template <typename Steps>
struct carried_state final : public chunked_state {

      chunked_state* x_;
      const Eigen::Index R_;
      std::vector<Eigen::Index> firsts_;
      std::vector<var> carries_;

      carried_state(chunked_state* x,
                    Eigen::Index R,
                    Eigen::Index M,
                    std::vector<Eigen::Index>&& firsts,
                    std::vector<var>&& carries) : chunked_state(R + Steps::extra, M),
                                                  x_(x),
                                                  R_(R),
                                                  firsts_(std::move(firsts)),
                                                  carries_(std::move(carries)) {}

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            //// (each piece read made once, every column of it)
            const std::size_t P = firsts_.size() - 1;
            std::vector<var*> made(P, nullptr);
            for (Eigen::Index i = 0; i < n; ++i) {
                  const std::size_t p = piece_of_the_row(firsts_, idx[i]);
                  if (made[p] == nullptr) {
                        made[p] = stan::math::ChainableStack::instance_->memalloc_.alloc_array<var>(
                            rows_of_the_piece(p) * cols_);
                        write_the_piece<var>(p, made[p]);
                  }
                  const Eigen::Index m = rows_of_the_piece(p);
                  for (Eigen::Index c = 0; c < cols_; ++c) {
                        out[i + c * n] = made[p][idx[i] - firsts_[p] + c * m];
                  }
            }

      }

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            copy_the_pieces<var>(begin, n, out);

      }
      void make_numbers(Eigen::Index begin,
                        Eigen::Index n,
                        double* out) override {

            copy_the_pieces<double>(begin, n, out);

      }

 private:

      //// the piece's values: its rows, and the result's extra row for the last piece
      Eigen::Index rows_of_the_piece(std::size_t p) const {

            const bool last = p + 2 == firsts_.size();
            return firsts_[p + 1] - firsts_[p] + (last ? Steps::extra : 0);

      }
      //// every column of piece p (column c from c * its rows), as vars on the current tape or as numbers
      template <typename S>
      void write_the_piece(std::size_t p,
                           S* out) {

            const std::size_t P = firsts_.size() - 1;
            const Eigen::Index b = firsts_[p];
            const Eigen::Index n = firsts_[p + 1] - b;
            const Eigen::Index m = rows_of_the_piece(p);
            const Eigen::Index L = (Steps::lookback > 0 && b > 0) ? 1 : 0;
            const S* rows;
            if constexpr (std::is_same<S, var>::value) {
                  rows = x_->rows_in(b - L, n + L).data();
            } else {
                  rows = x_->numbers_of_rows(b - L, n + L);
            }
            for (Eigen::Index c = 0; c < cols_; ++c) {
                  S carry;
                  const S* from = nullptr;
                  if (has_a_carry<Steps>(p, P)) {
                        if constexpr (std::is_same<S, var>::value) {
                              carry = outer_var_of_the_piece(carries_[p * cols_ + c]);
                        } else {
                              carry = carries_[p * cols_ + c].val();
                        }
                        from = &carry;
                  }
                  Steps::template values<S>(rows + c * (n + L) + L, n, from, b, R_, p + 1 == P, out + c * m);
            }

      }
      //// rows [begin, begin + n) of every column (local index i + c * n), each piece they lie in made once
      template <typename S>
      void copy_the_pieces(Eigen::Index begin,
                           Eigen::Index n,
                           S* out) {

            const Eigen::Index end = begin + n;
            Eigen::Index row = begin;
            while (row < end) {
                  const std::size_t p = piece_of_the_row(firsts_, row);
                  const Eigen::Index m = rows_of_the_piece(p);
                  const Eigen::Index last = std::min(end, firsts_[p] + m);
                  S* made = stan::math::ChainableStack::instance_->memalloc_.alloc_array<S>(m * cols_);
                  write_the_piece<S>(p, made);
                  for (Eigen::Index c = 0; c < cols_; ++c) {
                        std::copy(made + (row - firsts_[p]) + c * m,
                                  made + (last - firsts_[p]) + c * m,
                                  out + (row - begin) + c * n);
                  }
                  row = last;
            }

      }

};

////
//// ---- The log-Jacobian: a closing over the same pieces, each from its carry ----------------------------------
////
template <typename Steps>
struct jacobian_closing final : public closing_state {

      chunked_state* x_;
      Eigen::Index R_;
      Eigen::Index M_;
      std::vector<Eigen::Index> firsts_;
      std::vector<var> carries_;

      jacobian_closing(chunked_state* x,
                       Eigen::Index R,
                       Eigen::Index M,
                       const std::vector<Eigen::Index>& firsts,
                       const std::vector<var>& carries) : x_(x),
                                                          R_(R),
                                                          M_(M),
                                                          firsts_(firsts),
                                                          carries_(carries) {}

      var value_of_the_piece(Eigen::Index begin,
                             Eigen::Index n,
                             std::ostream*) override {

            const std::size_t P = firsts_.size() - 1;
            const std::size_t p = piece_of_the_row(firsts_, begin);
            if (firsts_[p] != begin || firsts_[p + 1] != begin + n) {
                  throw std::logic_error("a piece of the log-Jacobian is not one of the carries' pieces");
            }
            const Eigen::Index L = (Steps::lookback > 0 && begin > 0) ? 1 : 0;
            Eigen::Map<const var_vector> rows = x_->rows_in(begin - L, n + L);
            var lp(0.0);
            for (Eigen::Index c = 0; c < M_; ++c) {
                  var carry;
                  const var* from = nullptr;
                  if (has_a_carry<Steps>(p, P)) {
                        carry = outer_var_of_the_piece(carries_[p * M_ + c]);
                        from = &carry;
                  }
                  const var* column = rows.data() + c * (n + L) + L;
                  var one = Steps::template log_jacobian<var>(column, n, from, begin, R_);
                  lp = M_ == 1 ? one : lp + one;
            }
            return lp;

      }
      var zero_node_of_the_piece(Eigen::Index,
                                 Eigen::Index) override {

            return var(0.0);

      }

};

//// the values held, and the log-Jacobian added to lp: x held, of R rows and M columns
template <typename Steps,
          bool Jacobian,
          typename Plain,
          typename LP>
inline Plain nico_carried_read(chunked_state* x,
                               Eigen::Index R,
                               Eigen::Index M,
                               LP& lp) {

      std::vector<Eigen::Index> firsts = firsts_of_the_pieces(R);
      std::vector<var> carries = carries_of_the_pieces<Steps>(x, R, M, firsts);
      number_chunked += 1;
      if constexpr (Jacobian) {
            closing_state* closing = new jacobian_closing<Steps>(x, R, M, firsts, carries);
            number_chunked += 1;
            lp += value_through_the_copy(closing, R, chunk_size_of(R));
      }
      auto* state = new carried_state<Steps>(x, R, M, std::move(firsts), std::move(carries));
      Plain held;
      if constexpr (std::is_same<Plain, var_matrix>::value) {
            storage_of(held).nico_defer(state, R + Steps::extra, M);
      } else {
            storage_of(held).nico_defer(state, R + Steps::extra);
      }
      return held;

}

////
//// ---- stochastic_row: each row its own simplex, Stan's own transform of each piece's rows --------------------
////
struct stochastic_rows_of_the_piece {

      template <typename X>
      auto operator()(const X& x) const {

            return stan::math::eval(stan::math::stochastic_row_constrain(x));

      }
      template <typename X>
      auto numbers(const X& x) const {

            return stan::math::eval(stan::math::stochastic_row_constrain(x));

      }

};

struct log_jacobian_of_stochastic_rows {

      template <typename X>
      auto operator()(const X& x) const {

            stan::return_type_t<X> lp = 0;
            stan::math::stochastic_row_constrain(x, lp);
            return lp;

      }

};

template <bool Jacobian,
          typename LP>
inline var_matrix nico_stochastic_row_read(const var_matrix& x,
                                           LP& lp) {

      if constexpr (Jacobian) {
            lp += nico_close_rowwise(log_jacobian_of_stochastic_rows{}, as_rows<var_matrix>{x});
      }
      const Eigen::Index R = x.rows();
      const Eigen::Index K = x.cols() + 1;
      auto* state = new rowwise_state<stochastic_rows_of_the_piece, var_matrix_rows>(
          R, K, stochastic_rows_of_the_piece{}, hold_matrix_rows(x));
      number_chunked += 1;
      var_matrix held;
      storage_of(held).nico_defer(state, R, K);
      return held;

}

////
//// ---- unit_vector: the total dot_self first, then each piece's values divided by its square root -------------
////
struct dot_self_of_the_piece {

      template <typename X>
      auto operator()(const X& x) const {

            return stan::math::dot_self(x);

      }

};

struct divided_by_the_norm {

      template <typename X,
                typename N>
      auto operator()(const X& x,
                      const N& norm) const {

            return stan::math::eval(stan::math::divide(x, norm));

      }
      template <typename X,
                typename N>
      auto numbers(const X& x,
                   const N& norm) const {

            return stan::math::eval(stan::math::divide(x, norm));

      }

};

template <bool Jacobian,
          typename LP>
inline var_vector nico_unit_vector_read(const var_vector& x,
                                        LP& lp) {

      stan::math::check_nonzero_size("unit_vector", "y", x);
      const var dot_self_of_x = nico_close_rowwise(dot_self_of_the_piece{}, x);
      const var norm = stan::math::sqrt(dot_self_of_x);
      var_vector held = nico_defer_rowwise_as<var_vector>(x.rows(), x.cols(), divided_by_the_norm{}, x, norm);
      if constexpr (Jacobian) {
            lp -= 0.5 * dot_self_of_x;
      }
      return held;

}

////
//// ---- Stan's own read ----------------------------------------------------------------------------------------
////
template <structured_kind Kind,
          bool Jacobian,
          typename X,
          typename LP>
inline auto stans_own_structured_read(const X& x,
                                      LP& lp) {

      if constexpr (Kind == structured_kind::ordered) {
            return stan::math::ordered_constrain<Jacobian>(x, lp);
      } else if constexpr (Kind == structured_kind::positive_ordered) {
            return stan::math::positive_ordered_constrain<Jacobian>(x, lp);
      } else if constexpr (Kind == structured_kind::simplex) {
            return stan::math::simplex_constrain<Jacobian>(x, lp);
      } else if constexpr (Kind == structured_kind::sum_to_zero) {
            return stan::math::sum_to_zero_constrain<Jacobian>(x, lp);
      } else if constexpr (Kind == structured_kind::stochastic_column) {
            return stan::math::stochastic_column_constrain<Jacobian>(x, lp);
      } else if constexpr (Kind == structured_kind::stochastic_row) {
            return stan::math::stochastic_row_constrain<Jacobian>(x, lp);
      } else {
            return stan::math::eval(stan::math::unit_vector_constrain<Jacobian>(x, lp));
      }

}

////
//// ---- The deserializer's coupled constrained read ------------------------------------------------------------
////
//// (an Eigen container of vars held by a state: the routes above; anything else, an array included (the
//// deserializer reads an array element by element): Stan's own read)
template <structured_kind Kind,
          bool Jacobian,
          typename T,
          typename LP>
inline auto structured_read(T&& x,
                            LP& lp) {

      using X = std::decay_t<T>;
      constexpr bool vector = std::is_same<X, var_vector>::value;
      constexpr bool matrix = std::is_same<X, var_matrix>::value;
      if constexpr (stan::is_eigen<X>::value && stan::is_var<stan::scalar_type_t<X>>::value
                    && std::is_same<X, stan::plain_type_t<X>>::value
                    && (vector || matrix)) {
            using Plain = std::decay_t<decltype(stans_own_structured_read<Kind, Jacobian>(x, lp))>;
            chunked_state* state = held_state_of(x);
            if (state == nullptr) {
                  return Plain(stans_own_structured_read<Kind, Jacobian>(x, lp));
            }
            if constexpr (Kind == structured_kind::ordered && vector) {
                  return nico_carried_read<ordered_steps, Jacobian, Plain>(state, x.rows(), 1, lp);
            } else if constexpr (Kind == structured_kind::positive_ordered && vector) {
                  return nico_carried_read<positive_ordered_steps, Jacobian, Plain>(state, x.rows(), 1, lp);
            } else if constexpr (Kind == structured_kind::simplex && vector) {
                  return nico_carried_read<simplex_steps, Jacobian, Plain>(state, x.rows(), 1, lp);
            } else if constexpr (Kind == structured_kind::sum_to_zero && vector) {
                  return nico_carried_read<sum_to_zero_steps, Jacobian, Plain>(state, x.rows(), 1, lp);
            } else if constexpr (Kind == structured_kind::stochastic_column && matrix) {
                  return nico_carried_read<simplex_steps, Jacobian, Plain>(state, x.rows(), x.cols(), lp);
            } else if constexpr (Kind == structured_kind::stochastic_row && matrix) {
                  return Plain(nico_stochastic_row_read<Jacobian>(x, lp));
            } else if constexpr (Kind == structured_kind::unit_vector && vector) {
                  return Plain(nico_unit_vector_read<Jacobian>(x, lp));
            } else {
                  return Plain(stans_own_structured_read<Kind, Jacobian>(x, lp));
            }
      } else {
            return stans_own_structured_read<Kind, Jacobian>(std::forward<T>(x), lp);
      }

}

}  // namespace chunked_var
}  // namespace nico

#endif
