#ifndef NICOSTAN_AUTO_CHUNKING_IN_VAR_MAP_ROUTE_OF_AUTO_CHUNKING_HPP
#define NICOSTAN_AUTO_CHUNKING_IN_VAR_MAP_ROUTE_OF_AUTO_CHUNKING_HPP

#include <NicoStan/auto_chunking_in_var/connection.hpp>
#include <NicoStan/auto_chunking_in_var/nico_map_rect.hpp>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nico {
namespace chunked_var {

//// Hold the map recipe, not its outputs; each read selects from the original jobs.
template <typename Recipe>
class map_output_state : public chunked_state {

      std::shared_ptr<Recipe> recipe_;

 protected:

      void make_rows(Eigen::Index begin,
                     Eigen::Index n,
                     var* out) override {

            while (n > 0) {
                  const std::size_t job = recipe_->job_containing(begin);
                  const Eigen::Index first = recipe_->output_begin(job);
                  const Eigen::Index width = recipe_->output_size(job);
                  const Eigen::Index local = begin - first;
                  if (local < 0 || local >= width) {
                        throw std::logic_error("map output does not belong to its job");
                  }
                  const Eigen::Index count = std::min(n, width - local);
                  const auto values = recipe_->job_outputs(job, local, count);
                  if (values.size() != count) {
                        throw std::logic_error("map output selection has the wrong size");
                  }
                  for (Eigen::Index i = 0; i < count; ++i) out[i] = values.coeff(i);
                  begin += count;
                  n -= count;
                  out += count;
            }

      }

      void make_rows_at(const int* idx,
                        Eigen::Index n,
                        var* out) override {

            if (n <= 0) return;
            std::vector<std::pair<Eigen::Index, Eigen::Index>> selected;
            selected.reserve(static_cast<std::size_t>(n));
            for (Eigen::Index i = 0; i < n; ++i) selected.emplace_back(idx[i], i);
            std::sort(selected.begin(), selected.end());
            std::vector<Eigen::Index> local_rows;
            local_rows.reserve(static_cast<std::size_t>(n));
            Eigen::Index start = 0;
            while (start < n) {
                  const Eigen::Index index = selected[start].first;
                  const std::size_t job = recipe_->job_containing(index);
                  const Eigen::Index first = recipe_->output_begin(job);
                  const Eigen::Index width = recipe_->output_size(job);
                  if (index < first || index - first >= width) {
                        throw std::logic_error("map output does not belong to its job");
                  }
                  Eigen::Index stop = start + 1;
                  while (stop < n && selected[stop].first - first < width) ++stop;
                  local_rows.clear();
                  for (Eigen::Index i = start; i < stop; ++i) {
                        if (i == start || selected[i].first != selected[i - 1].first) {
                              local_rows.push_back(selected[i].first - first);
                        }
                  }
                  const Eigen::Index count = static_cast<Eigen::Index>(local_rows.size());
                  const auto values = recipe_->job_outputs_at(job, local_rows.data(), count);
                  if (values.size() != count) {
                        throw std::logic_error("map output selection has the wrong size");
                  }
                  Eigen::Index row = 0;
                  for (Eigen::Index i = start; i < stop; ++i) {
                        if (i != start && selected[i].first != selected[i - 1].first) ++row;
                        out[selected[i].second] = values.coeff(row);
                  }
                  start = stop;
            }

      }

 public:

      explicit map_output_state(std::shared_ptr<Recipe> recipe)
            : chunked_state(recipe->size()), recipe_(std::move(recipe)) {

      }

};

//// Input owners are retained on each consumer tape before the executor registers its replay callback.
template <typename Recipe,
          typename Inputs>
class owned_map_recipe {

      std::shared_ptr<const Inputs> inputs_;
      std::shared_ptr<Recipe> recipe_;

 public:

      owned_map_recipe(std::shared_ptr<const Inputs> inputs,
                       std::shared_ptr<Recipe> recipe)
            : inputs_(std::move(inputs)), recipe_(std::move(recipe)) {

      }

      Eigen::Index size() const { return recipe_->size(); }
      std::size_t job_containing(Eigen::Index index) const { return recipe_->job_containing(index); }
      Eigen::Index output_begin(std::size_t job) const { return recipe_->output_begin(job); }
      Eigen::Index output_size(std::size_t job) const { return recipe_->output_size(job); }

      var_vector job_outputs(std::size_t job,
                             Eigen::Index first,
                             Eigen::Index count) const {

            auto owner = inputs_;
            stan::math::make_chainable_ptr(std::move(owner));
            return recipe_->job_outputs(job, first, count);

      }

      var_vector job_outputs_at(std::size_t job,
                                const Eigen::Index* local_rows,
                                Eigen::Index count) const {

            auto owner = inputs_;
            stan::math::make_chainable_ptr(std::move(owner));
            return recipe_->job_outputs_at(job, local_rows, count);

      }

};

//// Pointees own their storage or retain its owner; owning a borrowed descriptor alone is not sufficient.
template <typename Shared,
          typename Jobs>
struct map_input_owners {

      std::shared_ptr<const Shared> shared;
      std::shared_ptr<const Jobs> jobs;
      std::shared_ptr<const std::vector<std::vector<double>>> real_data;
      std::shared_ptr<const std::vector<std::vector<int>>> integer_data;

};

//// Connect the copied map executor without copying its inputs or assembling all its outputs.
template <typename F,
          typename Shared,
          typename Jobs,
          typename Type>
inline auto nico_owned_map_recipe(std::shared_ptr<const Shared> shared,
                                  std::shared_ptr<const Jobs> jobs,
                                  std::shared_ptr<const std::vector<std::vector<double>>> real_data,
                                  std::shared_ptr<const std::vector<std::vector<int>>> integer_data,
                                  const Type& derivative_type,
                                  Eigen::Index output_width) {

      if (!shared || !jobs || !real_data || !integer_data) {
            throw std::logic_error("map input owner is null");
      }
      using inputs_type = map_input_owners<Shared, Jobs>;
      std::shared_ptr<const inputs_type> inputs = std::make_shared<inputs_type>(inputs_type{
          std::move(shared), std::move(jobs), std::move(real_data), std::move(integer_data)});
      auto recipe = stan::math::internal::nicostan_map_rect_hold_jobs<F>(
          *inputs->shared, *inputs->jobs, *inputs->real_data, *inputs->integer_data,
          derivative_type, output_width);
      using recipe_type = typename decltype(recipe)::element_type;
      return std::make_shared<owned_map_recipe<recipe_type, inputs_type>>(std::move(inputs), std::move(recipe));

}

//// The state retains its recipe; owned recipes also retain the input owners on each consumer tape.
template <typename Recipe>
inline var_vector nico_hold_map_outputs(std::shared_ptr<Recipe> recipe) {

      if (!recipe) throw std::logic_error("map output recipe is null");
      const Eigen::Index size = recipe->size();
      if (size < 0) throw std::logic_error("map output size is negative");
      var_vector out;
      if (size == 0) {
            out.resize(0);
            return out;
      }
      storage_of(out).nico_defer(new map_output_state<Recipe>(std::move(recipe)), size);
      return out;

}

}  // namespace chunked_var
}  // namespace nico

#endif
