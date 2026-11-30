#pragma once
//// Stan's own checks, made row by row on an operand of the helper when a row is out of bounds (the cold path of a
//// function run chunk by chunk): each row read where the helper reads it (its numbers, its nodes or the nuisance
//// block), and Stan's scalar check called on the first row that fails, named as Stan names a row of a vector
//// ("name[i]", Stan's index from 1), so Stan's own message is thrown. Nothing is made whole: an operand read from the
//// nuisance block is never made into a vector of values (value_of on it would be a vector of N made during sampling).
#include <NicoStan/auto_chunking_in_var/functions/operands_of_a_function_run_by_chunks.hpp>
#include <stan/math/prim/err.hpp>
#include <cmath>
#include <string>

namespace nico {
namespace chunked_functions {

enum class stans_check_of_a_row { finite, positive_finite, nonnegative, positive, not_nan };

inline bool row_passes(const stans_check_of_a_row kind,
                       const double v) {

      switch (kind) {
            case stans_check_of_a_row::finite:
                  return std::isfinite(v);
            case stans_check_of_a_row::positive_finite:
                  return std::isfinite(v) && v > 0;
            case stans_check_of_a_row::nonnegative:
                  return v >= 0;
            case stans_check_of_a_row::positive:
                  return v > 0;
            case stans_check_of_a_row::not_nan:
                  return !std::isnan(v);
      }
      return true;

}
//// (Stan's check of one row, by its name; it throws Stan's message)
inline void stans_check_of_one_row(const char* function,
                                   const char* name,
                                   const stans_check_of_a_row kind,
                                   const double v) {

      switch (kind) {
            case stans_check_of_a_row::finite:
                  stan::math::check_finite(function, name, v);
                  break;
            case stans_check_of_a_row::positive_finite:
                  stan::math::check_positive_finite(function, name, v);
                  break;
            case stans_check_of_a_row::nonnegative:
                  stan::math::check_nonnegative(function, name, v);
                  break;
            case stans_check_of_a_row::positive:
                  stan::math::check_positive(function, name, v);
                  break;
            case stans_check_of_a_row::not_nan:
                  stan::math::check_not_nan(function, name, v);
                  break;
      }

}
//// (the rows of an operand of R rows, or its one number: Stan's check on the first that fails)
inline void stans_check_on_the_rows(const char* function,
                                    const char* name,
                                    const operand_run_by_chunks& o,
                                    const long R,
                                    const stans_check_of_a_row kind) {

      if (!o.is_a_column) {
            if (!row_passes(kind, o.number)) stans_check_of_one_row(function, name, kind, o.number);
            return;
      }
      for (long i = 0; i < R; i++) {
            const double v = o.value(i);
            if (row_passes(kind, v)) continue;
            const std::string name_of_the_row = std::string(name) + "[" + std::to_string(i + stan::error_index::value)
                                                + "]";
            stans_check_of_one_row(function, name_of_the_row.c_str(), kind, v);
      }

}

}  // namespace chunked_functions
}  // namespace nico
