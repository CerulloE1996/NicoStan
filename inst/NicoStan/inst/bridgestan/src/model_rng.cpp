#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
#include <NicoStan/auto_chunking_in_var/nuisance_deserializer_input.hpp>
#endif
#include "model_rng.hpp"
#include "version.hpp"
#include <stan/io/ends_with.hpp>
#include <stan/io/json/json_data.hpp>
#include <stan/io/empty_var_context.hpp>
#include <stan/io/var_context.hpp>
#include <stan/model/model_base.hpp>
#include <stan/math.hpp>
#include <stan/math/prim/meta.hpp>
#include <stan/version.hpp>
#ifdef BRIDGESTAN_AD_HESSIAN
#include <stan/math/mix.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <ostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// whenever we are doing autodiff in a threaded context, we need to
// ensure a thread-local ChainableStack exists. This macro is invoked in
// each function that could need it.
#ifdef STAN_THREADS
#define BRIDGESTAN_PREPARE_AD_FOR_THREADING() \
  static thread_local stan::math::ChainableStack thread_instance
#else
#define BRIDGESTAN_PREPARE_AD_FOR_THREADING()
#endif

// globals for Stan model output
std::streambuf* buf = nullptr;
std::ostream* outstream = &std::cout;

/**
 * Allocate and return a new model as a reference given the specified
 * data context, seed, and message stream.  This function is defined
 * in the generated model class.
 *
 * @param[in] data_context context for reading model data
 * @param[in] seed random seed for transformed data block
 * @param[in] msg_stream stream to which to send messages printed by the model
 */
stan::model::model_base& new_model(stan::io::var_context& data_context,
                                   unsigned int seed, std::ostream* msg_stream);

/**
 * Convert the specified sequence of names to comma-separated value
 * format.  This does a heap allocation, so the resulting string
 * must be freed to prevent a memory leak.  The CSV is output
 * without additional space around the commas.
 *
 * @param names sequence of names to convert
 * @return CSV formatted sequence of names
 */
char* to_csv(const std::vector<std::string>& names) {
  std::stringstream ss;
  for (size_t i = 0; i < names.size(); ++i) {
    if (i > 0)
      ss << ',';
    ss << names[i];
  }
  std::string s = ss.str();
  const char* s_c = s.c_str();
  return strdup(s_c);
}

bs_model::bs_model(const char* data, unsigned int seed) {
  if (data == nullptr) {
    stan::io::empty_var_context data_context;
    model_ = &new_model(data_context, seed, outstream);
  } else {
    std::string data_str(data);
    if (data_str.empty()) {
      stan::io::empty_var_context data_context;
      model_ = &new_model(data_context, seed, outstream);
    } else {
      if (stan::io::ends_with(".json", data_str)) {
        std::ifstream in(data_str);
        if (!in.good())
          throw std::runtime_error("Cannot read input file: " + data_str);
        stan::json::json_data data_context(in);
        in.close();
        model_ = &new_model(data_context, seed, outstream);
      } else {
        std::istringstream json(data_str);
        stan::json::json_data data_context(json);
        model_ = &new_model(data_context, seed, outstream);
      }
    }
  }

  std::string model_name = model_->model_name();
  const char* model_name_c = model_name.c_str();
  name_ = strdup(model_name_c);

  std::stringstream info;
  info << "BridgeStan version: " << bridgestan::MAJOR_VERSION << '.'
       << bridgestan::MINOR_VERSION << '.' << bridgestan::PATCH_VERSION
       << std::endl;
  info << "Stan version: " << stan::MAJOR_VERSION << '.' << stan::MINOR_VERSION
       << '.' << stan::PATCH_VERSION << std::endl;

  info << "Stan C++ Defines:" << std::endl;
#ifdef STAN_THREADS
  info << "\tSTAN_THREADS=true" << std::endl;
#else
  info << "\tSTAN_THREADS=false" << std::endl;
#endif
#ifdef STAN_MPI
  info << "\tSTAN_MPI=true" << std::endl;
#else
  info << "\tSTAN_MPI=false" << std::endl;
#endif
#ifdef STAN_OPENCL
  info << "\tSTAN_OPENCL=true" << std::endl;
#else
  info << "\tSTAN_OPENCL=false" << std::endl;
#endif
#ifdef STAN_NO_RANGE_CHECKS
  info << "\tSTAN_NO_RANGE_CHECKS=true" << std::endl;
#else
  info << "\tSTAN_NO_RANGE_CHECKS=false" << std::endl;
#endif
#ifdef STAN_CPP_OPTIMS
  info << "\tSTAN_CPP_OPTIMS=true" << std::endl;
#else
  info << "\tSTAN_CPP_OPTIMS=false" << std::endl;
#endif
#ifdef BRIDGESTAN_AD_HESSIAN
  info << "\tBRIDGESTAN_AD_HESSIAN=true" << std::endl;
#else
  info << "\tBRIDGESTAN_AD_HESSIAN=false" << std::endl;
#endif

  info << "Stan Compiler Details:" << std::endl;
  for (auto s : model_->model_compile_info()) {
    info << '\t' << s << std::endl;
  }

  model_info_ = strdup(info.str().c_str());

  std::vector<std::string> names;
  model_->unconstrained_param_names(names, false, false);
  param_unc_names_ = to_csv(names);
  param_unc_num_ = names.size();

  names.clear();
  model_->constrained_param_names(names, false, false);
  param_names_ = to_csv(names);
  param_num_ = names.size();

  names.clear();
  model_->constrained_param_names(names, true, false);
  param_tp_names_ = to_csv(names);
  param_tp_num_ = names.size();

  names.clear();
  model_->constrained_param_names(names, false, true);
  param_gq_names_ = to_csv(names);
  param_gq_num_ = names.size();

  names.clear();
  model_->constrained_param_names(names, true, true);
  param_tp_gq_names_ = to_csv(names);
  param_tp_gq_num_ = names.size();
}

bs_model::~bs_model() noexcept {
  delete (model_);
  free(name_);
  free(model_info_);
  free(param_unc_names_);
  free(param_names_);
  free(param_tp_names_);
  free(param_gq_names_);
  free(param_tp_gq_names_);
}

const char* bs_model::name() const { return name_; }

const char* bs_model::model_info() const { return model_info_; }

const char* bs_model::param_names(bool include_tp, bool include_gq) const {
  if (include_tp && include_gq)
    return param_tp_gq_names_;
  if (include_tp)
    return param_tp_names_;
  if (include_gq)
    return param_gq_names_;
  return param_names_;
}

const char* bs_model::param_unc_names() const { return param_unc_names_; }

int bs_model::param_unc_num() const { return param_unc_num_; }

int bs_model::param_num(bool include_tp, bool include_gq) const {
  if (include_tp && include_gq)
    return param_tp_gq_num_;
  if (include_tp)
    return param_tp_num_;
  if (include_gq)
    return param_gq_num_;
  return param_num_;
}

void bs_model::param_unconstrain(const double* theta, double* theta_unc) const {
  Eigen::Matrix<double, -1, 1> params = Eigen::Matrix<double, -1, 1>::Map(theta, param_num_);
  Eigen::Matrix<double, -1, 1> unc_params;
  model_->unconstrain_array(params, unc_params, outstream);
  Eigen::Matrix<double, -1, 1>::Map(theta_unc, unc_params.size()) = unc_params;
}

void bs_model::param_unconstrain_json(const char* json,
                                      double* theta_unc) const {
  std::stringstream in(json);
  stan::json::json_data inits_context(in);
  Eigen::Matrix<double, -1, 1> params_unc;
  model_->transform_inits(inits_context, params_unc, outstream);
  Eigen::Matrix<double, -1, 1>::Map(theta_unc, params_unc.size()) = params_unc;
}

void bs_model::param_constrain(bool include_tp, bool include_gq,
                               const double* theta_unc, double* theta,
                               stan::rng_t& rng) const {
  Eigen::Matrix<double, -1, 1> params_unc = Eigen::Matrix<double, -1, 1>::Map(theta_unc, param_unc_num_);
  Eigen::Matrix<double, -1, 1> params;
  model_->write_array(rng, params_unc, params, include_tp, include_gq,
                      outstream);
  Eigen::Matrix<double, -1, 1>::Map(theta, params.size()) = params;
}

auto bs_model::make_model_lambda(bool propto, bool jacobian) const {
  return [model = this->model_, propto, jacobian](auto& x) {
    // log_prob() requires non-const but doesn't modify its argument
    auto& params
        = const_cast<Eigen::Matrix<stan::scalar_type_t<decltype(x)>, -1, 1>&>(
            x);
    if (propto) {
      if (jacobian) {
        return model->log_prob_propto_jacobian(params, outstream);
      } else {
        return model->log_prob_propto(params, outstream);
      }
    } else {
      if (jacobian) {
        return model->log_prob_jacobian(params, outstream);
      } else {
        return model->log_prob(params, outstream);
      }
    }
  };
}

void bs_model::log_density(bool propto, bool jacobian, const double* theta_unc,
                           double* val) const {
  Eigen::Matrix<double, -1, 1> params_unc = Eigen::Matrix<double, -1, 1>::Map(theta_unc, param_unc_num_);

  if (propto) {
    // need to have vars, otherwise the result is 0 since everything is
    // treated as a constant
    BRIDGESTAN_PREPARE_AD_FOR_THREADING();
    try {
      Eigen::Matrix<stan::math::var, -1, 1> params_unc_var(
          params_unc);
      if (jacobian) {
        *val
            = model_->log_prob_propto_jacobian(params_unc_var, outstream).val();
      } else {
        *val = model_->log_prob_propto(params_unc_var, outstream).val();
      }
    } catch (...) {
      // because we created vars on the stack, we need to recover memory
      stan::math::recover_memory();
      throw;  // re-caught by top level exception logic
    }
    // also recover memory if no exception was thrown
    stan::math::recover_memory();
  } else {
    if (jacobian) {
      *val = model_->log_prob_jacobian(params_unc, outstream);
    } else {
      *val = model_->log_prob(params_unc, outstream);
    }
  }
}

void bs_model::log_density_gradient(bool propto, bool jacobian,
                                    const double* theta_unc, double* val,
                                    double* grad) const {
  BRIDGESTAN_PREPARE_AD_FOR_THREADING();
  auto logp = make_model_lambda(propto, jacobian);
  int N = param_unc_num_;
#ifdef NICOSTAN_AUTO_CHUNKING
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
  stan::math::nested_rev_autodiff nicostan_nested;
  auto* nicostan_input = nico::chunked_var::current_nuisance_gradient_input_of_this_chain_if_any();
  const bool nicostan_input_matches = nicostan_input != nullptr
      && nicostan_input->values == theta_unc
      && nicostan_input->gradient == grad;
  const int nicostan_prefix = nicostan_input_matches
      ? nicostan_input->nuisance_size : 0;
  if (nicostan_prefix < 0 || nicostan_prefix > N)
    throw std::invalid_argument("invalid nuisance input size");
  if (nicostan_input_matches) nicostan_input->consumed = true;
  nico::chunked_var::nuisance_gradient_scope nicostan_mask_input(nullptr, nullptr, 0);
  const int nicostan_main_size = N - nicostan_prefix;
  Eigen::Matrix<stan::math::var, -1, 1>& nicostan_parameters
      = ::nico::made_once_per_chain::vector_of_the_chain<stan::math::var,
            ::nico::made_once_per_chain::the_parameters_of_the_gradient_of_the_chain>(nicostan_main_size);
  for (int i = 0; i < nicostan_main_size; i++) {
    nicostan_parameters.coeffRef(i) = stan::math::var(theta_unc[nicostan_prefix + i]);
  }
  nico::chunked_var::nuisance_deserializer_scope nicostan_read_scope(nicostan_parameters.data(), nicostan_main_size, nicostan_prefix,
                                                                     &nicostan_parameters);
  //// (the nuisance prefix of grad is the block's gradient: zeroed where first written, the rest after the reverse)
#else
  //// (NicoStan lean slicing: no copy of the parameters and no heap allocation per gradient)
  stan::math::nested_rev_autodiff nicostan_nested;
  Eigen::Matrix<stan::math::var, -1, 1>& nicostan_parameters
      = ::nico::made_once_per_chain::vector_of_the_chain<stan::math::var,
            ::nico::made_once_per_chain::the_parameters_of_the_gradient_of_the_chain>(N);
  for (int i = 0; i < N; i++) {
    nicostan_parameters.coeffRef(i) = stan::math::var(theta_unc[i]);
  }
#endif
  if (stan::math::internal::nicostan_nuisance_block != nullptr) {
    stan::math::internal::nicostan_nuisance_block->identity_of_the_main_tape =
        stan::math::ChainableStack::instance_;
    stan::math::internal::nicostan_nuisance_block->nested_depth_of_the_main_tape =
        stan::math::ChainableStack::instance_->nested_var_stack_sizes_.size();
  }
  //// (a throw in the gradient: the nodes it made are on the arena the nested scope gives back, so the catch below
  ////  forgets every one of them, as the walk after the reverse does, and none is read by the next gradient)
  try {
  stan::math::var nicostan_log_density = logp(nicostan_parameters);
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
  if (nicostan_prefix > 0 && !nicostan_read_scope.claimed)
    throw std::logic_error("nuisance deserializer was not connected");
#endif
  *val = nicostan_log_density.val();
  stan::math::grad(nicostan_log_density.vi_);
  stan::math::internal::nicostan_zero_the_rest_of_the_nuisance_gradient(stan::math::internal::nicostan_nuisance_block);
  //// (NicoStan's nuisance block: the adjoints of the nuisance values read on the main tape)
  if (stan::math::internal::nicostan_nuisance_block != nullptr) {
    stan::math::internal::nicostan_nuisance_block_t* nicostan_block =
        stan::math::internal::nicostan_nuisance_block;
    auto& nicostan_node_of_every_value =
        nicostan_block->nodes_by_value_on_the_main_tape;
    const int nicostan_end = nicostan_block->end_of_the_values_read_on_the_main_tape;
    for (int value = nicostan_block->first_value_read_on_the_main_tape; value < nicostan_end; value++) {
      stan::math::vari*& node = nicostan_node_of_every_value[value];
      if (node == nullptr) continue;
      nicostan_block->gradient[value] += node->adj_;
      node = nullptr;
    }
    nicostan_block->first_value_read_on_the_main_tape = std::numeric_limits<int>::max();
    nicostan_block->end_of_the_values_read_on_the_main_tape = 0;
    nicostan_block->identity_of_the_main_tape = nullptr;
    nicostan_block->nested_depth_of_the_main_tape =
        std::numeric_limits<std::size_t>::max();
  }
  } catch (...) {
    //// (every node of the gradient that threw forgotten, its adjoint not read, as its arena is given back)
    if (stan::math::internal::nicostan_nuisance_block != nullptr) {
      stan::math::internal::nicostan_nuisance_block_t* nicostan_block =
          stan::math::internal::nicostan_nuisance_block;
      auto& nicostan_node_of_every_value =
          nicostan_block->nodes_by_value_on_the_main_tape;
      const int nicostan_end = nicostan_block->end_of_the_values_read_on_the_main_tape;
      for (int value = nicostan_block->first_value_read_on_the_main_tape; value < nicostan_end; value++) {
        nicostan_node_of_every_value[value] = nullptr;
      }
      nicostan_block->first_value_read_on_the_main_tape = std::numeric_limits<int>::max();
      nicostan_block->end_of_the_values_read_on_the_main_tape = 0;
      nicostan_block->identity_of_the_main_tape = nullptr;
      nicostan_block->nested_depth_of_the_main_tape =
          std::numeric_limits<std::size_t>::max();
    }
    throw;
  }
#ifdef NICOSTAN_NUISANCE_INPUT_ENABLED
  for (int i = 0; i < nicostan_main_size; i++) {
    grad[nicostan_prefix + i] = nicostan_parameters.coeff(i).adj();
  }
#else
  for (int i = 0; i < N; i++) {
    grad[i] = nicostan_parameters.coeff(i).adj();
  }
#endif
#else
  Eigen::Matrix<double, -1, 1> params_unc = Eigen::Matrix<double, -1, 1>::Map(theta_unc, N);
  stan::math::gradient(logp, params_unc, *val, grad, grad + N);
#endif
}

void bs_model::log_density_hessian(bool propto, bool jacobian,
                                   const double* theta_unc, double* val,
                                   double* grad, double* hessian) const {
  BRIDGESTAN_PREPARE_AD_FOR_THREADING();
  auto logp = make_model_lambda(propto, jacobian);
  int N = param_unc_num_;
  Eigen::Map<const Eigen::Matrix<double, -1, 1>> params_unc(theta_unc, N);
  Eigen::Matrix<double, -1, 1> grad_vec(N);
  Eigen::Matrix<double, -1, -1> hess_mat(N, N);

#ifdef BRIDGESTAN_AD_HESSIAN
  stan::math::hessian(logp, params_unc, *val, grad_vec, hess_mat);
#else
  stan::math::internal::finite_diff_hessian_auto(logp, params_unc, *val,
                                                 grad_vec, hess_mat);
#endif

  Eigen::Matrix<double, -1, 1>::Map(grad, N) = grad_vec;
  Eigen::Matrix<double, -1, -1>::Map(hessian, N, N) = hess_mat;
}

void bs_model::log_density_hessian_vector_product(bool propto, bool jacobian,
                                                  const double* theta_unc,
                                                  const double* vector,
                                                  double* val,
                                                  double* hvp) const {
  BRIDGESTAN_PREPARE_AD_FOR_THREADING();
  auto logp = make_model_lambda(propto, jacobian);
  int N = param_unc_num_;
  Eigen::Map<const Eigen::Matrix<double, -1, 1>> params_unc(theta_unc, N);
  Eigen::Map<const Eigen::Matrix<double, -1, 1>> v(vector, N);
  Eigen::Matrix<double, -1, 1> hvp_vec(N);

#ifdef BRIDGESTAN_AD_HESSIAN
  stan::math::hessian_times_vector(logp, params_unc, v, *val, hvp_vec);
#else
  stan::math::internal::finite_diff_hessian_times_vector_auto(logp, params_unc,
                                                              v, *val, hvp_vec);
#endif

  Eigen::Matrix<double, -1, 1>::Map(hvp, N) = hvp_vec;
}
