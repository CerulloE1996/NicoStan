#pragma once
//// (what stan/io/deserializer.hpp's read_constrain_lb / ub / lub read to run Stan's own constrain chunk by chunk;
////  defined in functions/elementwise_constrain_run_by_chunks.hpp, each name's maths in functions/<name>.hpp)
#include <NicoStan/auto_chunking_in_var/functions/declarations_of_the_functions_run_by_chunks.hpp>

namespace nico {
namespace chunked_functions {

//// (y a plain column of vars of more than min(50, chunk_size) rows, cut, read by chunks)
template <typename T>
bool elementwise_constrain_runs_by_chunks(const T& y);
//// (of: the name's maths, holding its bounds; lp: the log density the Jacobian terms are added into, when Jacobian)
template <bool Jacobian, typename Of, typename T>
stan::plain_type_t<T> elementwise_constrain_by_chunks(const Of& of,
                                                      const T& y,
                                                      stan::math::var* lp);
//// (each name's entry, defined in functions/<name>.hpp: a finite bound or bounds of numbers)
template <bool Jacobian, typename T>
stan::plain_type_t<T> lb_constrain_by_chunks(double lb,
                                             const T& y,
                                             stan::math::var* lp);
template <bool Jacobian, typename T>
stan::plain_type_t<T> ub_constrain_by_chunks(double ub,
                                             const T& y,
                                             stan::math::var* lp);
template <bool Jacobian, typename T>
stan::plain_type_t<T> lub_constrain_by_chunks(double lb,
                                              double ub,
                                              const T& y,
                                              stan::math::var* lp);
//// (#3 26 Nov 07:4x: lub_constrain with a column of finite number bounds, one lower and one upper per row (Stan's
////  matrix-bounds overloads, rev/constraint/lub_constrain.hpp 562-738, none infinite); L and U are the bounds as
////  the caller gave them (a plain vector or an Eigen expression such as y - 1), each row read where it is, so no
////  copy of either is made; defined in functions/lub_constrain.hpp)
template <typename L, typename U>
struct lub_constrain_with_bounds_by_rows_run_by_chunks;
//// (offset and multiplier: two finite numbers, the multiplier positive; functions/offset_multiplier_constrain.hpp)
template <bool Jacobian, typename T>
stan::plain_type_t<T> offset_multiplier_constrain_by_chunks(double offset,
                                                            double multiplier,
                                                            const T& y,
                                                            stan::math::var* lp);

}  // namespace chunked_functions
}  // namespace nico
