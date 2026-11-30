
#pragma once

 


#include <cstring>
#include <random>

  

#include <Eigen/Dense>
 
 
 

#include <unsupported/Eigen/SpecialFunctions>
 
 
 
 
 
 
 
 
 

 
//// HMC sampler functions   ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


 
 
 
 
 
ALWAYS_INLINE  bool check_divergence(   double log_ratio,
                                        HMCResult &result_input) {
  
  
      if (result_input.check_state_valid() == false) { 
        return true;
      }
  
      if (!std::isfinite(log_ratio)) {
        return true;  // Reject non-finite proposals
      }
      
      // Eigen::Matrix<double, -1, -1> lp_and_grad_outs_copy = result_input.lp_and_grad_outs();
      
      /// first check is any NaN or Inf values 
      // if (is_NaN_or_Inf_Eigen(lp_and_grad_outs_copy) == true) {
      if (is_NaN_or_Inf_Eigen(result_input.lp_and_grad_outs()) == true) {
     
            // for (int i = 0; i < lp_and_grad_outs.size(); ++i) {
            //   if (std::isnan(lp_and_grad_outs(i)) || std::isinf(lp_and_grad_outs(i))) {
            //     std::cout  << "NaN or Inf detected at indices: "  << "\n"   ;
            //     std::cout  << i << " "  << "\n"    << std::endl; 
            //   }
            // }
            
            return true;
        
      }
      
      //// now check for large energy changes: energy_change = H(proposal) - H(start) = - log_ratio; only a RISE of
      //// more than energy_threshold is a divergence (as in Stan); a fall is a valid proposal, accepted with
      //// probability 1
      {
          const double energy_change = - log_ratio;
          const double energy_threshold = 1000.0;
        
          if (energy_change > energy_threshold) {
            return true;
          }
      }
    
      return false; // If no issues detected
  
} 



 
 
 
 
 
// ALWAYS_INLINE  bool proposal_div(     const double log_ratio,
//                                       const double energy_new,
//                                       const double energy_old) {
// 
//    if (!std::isfinite(log_ratio)) {
//      return true;  // Reject non-finite proposals
//    }
// 
//    // if (std::abs(log_ratio) > 10000) {
//    //   return true;  // Reject suspiciously large energy differences
//    // }
// 
//    return false;
// 
// }

//  
//  
// 
// ALWAYS_INLINE  void check_numeric_stability(const Eigen::Matrix<double, -1, 1> &vec, 
//                              const std::string &name) {
//   
//   if (vec.hasNaN()) {
//     throw std::runtime_error("NaN detected in " + name);
//   }
//   if (!vec.allFinite()) {
//     throw std::runtime_error("Inf detected in " + name);
//   }
//   
// }
// 







inline  void leapfrog_integrator_dense_M_standard_HMC_main_InPlace(    Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                              Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                              Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                              const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                              const Eigen::Matrix<double, -1, -1> &M_inv_dense_main,
                                                                              const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                              const int L_ii,
                                                                              const double eps,
                                                                              const std::string &Model_type,
                                                                              const bool force_autodiff,
                                                                              const bool force_PartialLog,
                                                                              const bool multi_attempts,
                                                                              const std::string &grad_option,
                                                                              const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                              const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                              std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                              const int n_threads_WCP,
                                                                              std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                                 const std::string &,
                                                                                                 const bool, const bool, const bool,
                                                                                                 const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                 const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                 const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                                 const std::string &,
                                                                                                 const Model_fn_args_struct &,
                                                                                                 const Stan_model_struct &,
                                                                                                 std::vector<LC_MVP_workspace_struct> &,
                                                                                                 const int &)> fn_lp_grad_InPlace

) {

      const int N = Model_args_as_cpp_struct.N;
      const int n_nuisance =  Model_args_as_cpp_struct.n_nuisance;
      const int n_params_main = Model_args_as_cpp_struct.n_params_main;
      const int n_params = n_params_main + n_nuisance;

      const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place by fn_lp_grad_InPlace (no copy)

      for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }

            // Update velocity (first half step)
            //Eigen::Matrix<double, -1, 1> temp_1 = M_inv_dense_main * grad_main;
            velocity_main_vec_proposed_ref.noalias() += (0.5 * eps) * (M_inv_dense_main * grad_main);   //// one GEMV into the velocity, no product temporary

            //// updae params by full step
            theta_main_vec_proposed_ref.array()  +=  eps *     velocity_main_vec_proposed_ref.array() ;

            //// Update lp and gradients
            fn_lp_grad_InPlace( lp_and_grad_outs,
                                Model_type,
                                force_autodiff,
                                force_PartialLog,
                                multi_attempts,
                                theta_main_vec_proposed_ref,
                                theta_us_vec_initial_ref,
                                y_ref,
                                grad_option,
                                Model_args_as_cpp_struct,
                                Stan_model_as_cpp_struct,
                                LC_MVP_ws_structs,
                                n_threads_WCP);
            if (!std::isfinite(lp_and_grad_outs(0))) return; 
            //// grad_main =   lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   (grad_main is a view of lp_and_grad_outs)

            // Update velocity (second half step)
            //Eigen::Matrix<double, -1, 1> temp_2 = M_inv_dense_main * grad_main;
            velocity_main_vec_proposed_ref.noalias() += (0.5 * eps) * (M_inv_dense_main * grad_main);   //// one GEMV into the velocity, no product temporary

      } // End of leapfrog steps

}






 
 
 
 
 
 
 
 
 
 
 
 
 
 
 



inline  void leapfrog_integrator_diag_M_standard_HMC_main_InPlace(       Eigen::Matrix<double, -1, 1> &velocity_main_vec_proposed_ref,
                                                                                Eigen::Matrix<double, -1, 1> &theta_main_vec_proposed_ref,
                                                                                Eigen::Matrix<double, -1, 1> &lp_and_grad_outs,
                                                                                const Eigen::Matrix<double, -1, 1> &theta_us_vec_initial_ref,
                                                                                const Eigen::Matrix<double, -1, 1> &M_inv_main_vec,
                                                                                const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                                const int L_ii,
                                                                                const double eps,
                                                                                const std::string &Model_type,
                                                                                const bool force_autodiff,
                                                                                const bool force_PartialLog,
                                                                                const bool multi_attempts,
                                                                                const std::string &grad_option,
                                                                                const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                                const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                                std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                                const int n_threads_WCP,
                                                                                std::function<void(Eigen::Ref<Eigen::Matrix<double, -1, 1>>,
                                                                                                                   const std::string &,
                                                                                                                   const bool, const bool, const bool,
                                                                                                                   const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                                   const Eigen::Ref<const Eigen::Matrix<double, -1, 1>>,
                                                                                                                   const Eigen::Ref<const Eigen::Matrix<int, -1, -1>>,
                                                                                                                   const std::string &,
                                                                                                                   const Model_fn_args_struct &,
                                                                                                                   const Stan_model_struct &, 
                                                                                                                   std::vector<LC_MVP_workspace_struct> &,
                                                                                                                   const int &)> fn_lp_grad_InPlace

) {

      const int N = Model_args_as_cpp_struct.N;
      const int n_nuisance =  Model_args_as_cpp_struct.n_nuisance;
      const int n_params_main = Model_args_as_cpp_struct.n_params_main;
      const int n_params = n_params_main + n_nuisance;

      const auto grad_main = lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   //// a view of lp_and_grad_outs, filled in place by fn_lp_grad_InPlace (no copy)

      //// Stan's divergence test at every leapfrog step (base_nuts.hpp tests each new point against
      //// the energy at the start of the trajectory): a rise of more than energy_threshold_of_the_steps
      //// ends the trajectory with lp = -inf, so that the proposal is rejected and counted as a divergence
      const double energy_threshold_of_the_steps = 1000.0;
      const double energy_at_the_start =
            - lp_and_grad_outs(0)
            + 0.5 * (velocity_main_vec_proposed_ref.array().square() / M_inv_main_vec.array()).sum();

      //// (the passes of a step over the main values fused into one loop an element: the closing half kick of a step,
      ////  its energy term, and the next step's half kick and drift all use the same gradient, so each element is read
      ////  and written once a step, as the nuisance block's chunk-local step does; each element's arithmetic is the same
      ////  as the separate passes', in the same order; only the energy's sum is added up element by element)
      const double half_eps = 0.5 * eps;
      const int n_main = static_cast<int>(velocity_main_vec_proposed_ref.size());
      double* const velocity = velocity_main_vec_proposed_ref.data();
      double* const theta = theta_main_vec_proposed_ref.data();
      const double* const M_inv = M_inv_main_vec.data();
      const double* const grad = lp_and_grad_outs.data() + 1 + n_nuisance;
      //// (the first step's half kick and drift, before its gradient)
      for (int i = 0; i < n_main; i++) {
            velocity[i] += half_eps * M_inv[i] * grad[i];
            theta[i] += eps * velocity[i];
      }

      for (int l = 0; l < L_ii; l++) {
            if (Model_args_as_cpp_struct.burnin_leapfrog_steps != nullptr) {
                ++(*Model_args_as_cpp_struct.burnin_leapfrog_steps);
            }

            //// Update lp and gradients
            fn_lp_grad_InPlace( lp_and_grad_outs,
                                Model_type,
                                force_autodiff,
                                force_PartialLog,
                                multi_attempts,
                                theta_main_vec_proposed_ref,
                                theta_us_vec_initial_ref,
                                y_ref,
                                grad_option,
                                Model_args_as_cpp_struct,
                                Stan_model_as_cpp_struct,
                                LC_MVP_ws_structs,
                                n_threads_WCP);
            if (!std::isfinite(lp_and_grad_outs(0))) return;
            //// grad_main =   lp_and_grad_outs.segment(1 + n_nuisance, n_params_main);   (grad_main is a view of lp_and_grad_outs)

            //// (the closing half kick and the energy term; then, for every step but the last, the next step's half kick
            ////  and drift with the same gradient, in the same loop. When the energy rises too far the proposal is
            ////  rejected with lp = -inf, so the values the fused loop has moved on are never used)
            const bool another_step_follows = (l + 1 < L_ii);
            double twice_kinetic_energy = 0.0;
            if (another_step_follows) {
                  for (int i = 0; i < n_main; i++) {
                        double v = velocity[i] + half_eps * M_inv[i] * grad[i];
                        twice_kinetic_energy += v * v / M_inv[i];
                        v += half_eps * M_inv[i] * grad[i];
                        velocity[i] = v;
                        theta[i] += eps * v;
                  }
            } else {
                  for (int i = 0; i < n_main; i++) {
                        const double v = velocity[i] + half_eps * M_inv[i] * grad[i];
                        twice_kinetic_energy += v * v / M_inv[i];
                        velocity[i] = v;
                  }
            }
            {
                  const double energy_of_the_step = - lp_and_grad_outs(0) + 0.5 * twice_kinetic_energy;
                  if (energy_of_the_step - energy_at_the_start > energy_threshold_of_the_steps) {
                        lp_and_grad_outs(0) = - std::numeric_limits<double>::infinity();
                        return;
                  }
            }
      } // End of leapfrog steps

}












 
 
 
 
 
 
 
 
 
 


 
 
template<typename T = RNG_TYPE_dqrng>
inline  void                                        fn_standard_HMC_main_only_single_iter_InPlace_process(  HMCResult &result_input,
                                                                                                                   T &rng_main,
                                                                                                                   const std::string &Model_type,
                                                                                                                   const bool  force_autodiff,
                                                                                                                   const bool  force_PartialLog,
                                                                                                                   const bool  multi_attempts,
                                                                                                                   const Eigen::Matrix<int, -1, -1> &y_ref,
                                                                                                                   const Model_fn_args_struct &Model_args_as_cpp_struct,
                                                                                                                   EHMC_fn_args_struct  &EHMC_args_as_cpp_struct, /// pass by ref. to modify (???)
                                                                                                                   const EHMC_Metric_struct   &EHMC_Metric_struct_as_cpp_struct,
                                                                                                                   const Stan_model_struct &Stan_model_as_cpp_struct,
                                                                                                                   std::vector<LC_MVP_workspace_struct> &LC_MVP_ws_structs,
                                                                                                                   const int n_threads_WCP
) {


    //// important params
    const int N = Model_args_as_cpp_struct.N;
    const int n_nuisance =  Model_args_as_cpp_struct.n_nuisance;
    const int n_params_main = Model_args_as_cpp_struct.n_params_main;
    const int n_params = n_params_main + n_nuisance;
  
    const std::string grad_option = "main_only";  
     
    const std::string metric_shape_main = EHMC_Metric_struct_as_cpp_struct.metric_shape_main;
    
    double U_x_initial =  0.0 ; 
    double U_x_prop =  0.0 ; 
    double log_posterior_prop =  0.0 ; 
    double log_posterior_0  =   0.0 ;  
    double log_ratio = 0.0;
    double energy_old = 0.0;
    double energy_new = 0.0;
    
    /// result_input.store_current_state(); // sets initial theta and velocity to current theta and velocity
    result_input.main_theta_vec_0() =  result_input.main_theta_vec();
    result_input.us_theta_vec_0() =    result_input.us_theta_vec();
   
  {

      {
          //// Eigen::Matrix<double, -1, 1> std_norm_vec_main = Eigen::Matrix<double, -1, 1>::Zero(n_params_main);
          generate_random_std_norm_vec_InPlace(result_input.main_velocity_0_vec(), rng_main);
          //// (dense: the product into main_velocity_vec_proposed, overwritten below, then copied back: no temporary)
          if (metric_shape_main == "dense") {
                result_input.main_velocity_vec_proposed().noalias() = EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main_chol * result_input.main_velocity_0_vec();
                result_input.main_velocity_0_vec() = result_input.main_velocity_vec_proposed();
          }
          if (metric_shape_main == "diag")  result_input.main_velocity_0_vec().array() = result_input.main_velocity_0_vec().array() *  (EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec).array().sqrt() ; 
      }
     
    {
      
 
      { 
        
      try {
        
                result_input.main_velocity_vec_proposed()  =   result_input.main_velocity_0_vec(); // set initial velocity
                result_input.main_theta_vec_proposed() =       result_input.main_theta_vec();   // set to CURRENT theta   
      
                //// ---------------------------------------------------------------------------------------------------------------///    Perform L leapfrogs   ///------------------------------------------
                if (EHMC_args_as_cpp_struct.tau_main < EHMC_args_as_cpp_struct.eps_main) {
                        EHMC_args_as_cpp_struct.tau_main = EHMC_args_as_cpp_struct.eps_main; 
                }
                //// Draw + assign tau_ii:
                if (!EHMC_args_as_cpp_struct.randomize_tau) {
                  EHMC_args_as_cpp_struct.tau_main_ii = EHMC_args_as_cpp_struct.tau_main;
                } else if (!EHMC_args_as_cpp_struct.use_given_tau_main_ii) {
                  EHMC_args_as_cpp_struct.tau_main_ii = fn_generate_burnin_tau_ii( LC_MVP_ws_structs, EHMC_args_as_cpp_struct.tau_main,
                                                                                   rng_main,
                                                                                   true);
                }
                if (EHMC_args_as_cpp_struct.tau_main_ii < EHMC_args_as_cpp_struct.eps_main) { 
                        EHMC_args_as_cpp_struct.tau_main_ii = EHMC_args_as_cpp_struct.eps_main; 
                }
                //// Compute L_ii:
                const int L_ii = fn_number_of_leapfrog_steps_from_tau_eps_and_max_L(
                    EHMC_args_as_cpp_struct.tau_main_ii,
                    EHMC_args_as_cpp_struct.eps_main,
                    EHMC_args_as_cpp_struct.max_L);
                EHMC_args_as_cpp_struct.L_main_ii = L_ii;  //// recorded per iteration with debug = TRUE
                
                //// initial lp  (and grad)
                //// (only when lp_and_grad_outs is not already at the current state: with no nuisance block, the last
                ////  main-only iteration of this call left it there, accepted or rejected (reject_proposal_main puts
                ////  back lp_and_grad_outs_0), as the nuisance path's current_lp_grad_valid keeps it; the flag is set
                ////  false by EHMC_single_threaded_samp_fns.hpp at the start of each call and before any other step)
                if (!result_input.main_lp_and_grad_are_at_the_current_state) {
                      fn_lp_grad_InPlace( result_input.lp_and_grad_outs(),
                                          Model_type,
                                          force_autodiff,
                                          force_PartialLog,
                                          multi_attempts,
                                          result_input.main_theta_vec(),
                                          result_input.us_theta_vec(),
                                          y_ref,
                                          grad_option,
                                          Model_args_as_cpp_struct,
                                          Stan_model_as_cpp_struct,
                                          LC_MVP_ws_structs,
                                          n_threads_WCP);
                }
                result_input.main_lp_and_grad_are_at_the_current_state = (n_nuisance == 0);

                result_input.lp_and_grad_outs_0() = result_input.lp_and_grad_outs(); // ----
                
                log_posterior_0 =  result_input.lp_and_grad_outs()(0);
                U_x_initial = - log_posterior_0; //// initial energy
                
                if (metric_shape_main == "dense") { 
                  
                          leapfrog_integrator_dense_M_standard_HMC_main_InPlace(      result_input.main_velocity_vec_proposed(),
                                                                                      result_input.main_theta_vec_proposed(),
                                                                                      result_input.lp_and_grad_outs(),
                                                                                      result_input.us_theta_vec(),
                                                                                      EHMC_Metric_struct_as_cpp_struct.M_inv_dense_main,
                                                                                      y_ref,
                                                                                      L_ii,
                                                                                      EHMC_args_as_cpp_struct.eps_main,
                                                                                      Model_type,
                                                                                      force_autodiff, force_PartialLog, multi_attempts,
                                                                                      grad_option,
                                                                                      Model_args_as_cpp_struct,
                                                                                      Stan_model_as_cpp_struct, 
                                                                                      LC_MVP_ws_structs,
                                                                                      n_threads_WCP,
                                                                                      fn_lp_grad_InPlace);
                  
                } else { 
                  
                          leapfrog_integrator_diag_M_standard_HMC_main_InPlace(       result_input.main_velocity_vec_proposed(),
                                                                                      result_input.main_theta_vec_proposed(),
                                                                                      result_input.lp_and_grad_outs(),
                                                                                      result_input.us_theta_vec(),
                                                                                      EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec,
                                                                                      y_ref,
                                                                                      L_ii,
                                                                                      EHMC_args_as_cpp_struct.eps_main,
                                                                                      Model_type,
                                                                                      force_autodiff, force_PartialLog, multi_attempts,
                                                                                      grad_option,
                                                                                      Model_args_as_cpp_struct,
                                                                                      Stan_model_as_cpp_struct, 
                                                                                      LC_MVP_ws_structs,
                                                                                      n_threads_WCP,
                                                                                      fn_lp_grad_InPlace);
                  
                }
                
                //// proposed lp  
                log_posterior_prop =  result_input.lp_and_grad_outs()(0);
                if (EHMC_args_as_cpp_struct.record_kinetic_energy_tau_derivatives) result_input.record_kinetic_energy_rate_main();
                U_x_prop = - log_posterior_prop; // initial energy
              
                //////////////////////////////////////////////////////////////////    M-H acceptance step  (i.e, Accept/Reject step)
                energy_old = U_x_initial;
                energy_new = U_x_prop;
                
                if (metric_shape_main == "dense") {
                    
                    // energy_old += 0.5 * result_input.main_velocity_0_vec().transpose() * EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_0_vec();
                    // energy_new += 0.5 * result_input.main_velocity_vec_proposed().transpose() * EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_vec_proposed();
                    //// (M v into the chain runtime workspace's vector, made before sampling, then v' (M v); nothing made here)
                    {
                          Eigen::Matrix<double, -1, 1>& M_times_the_velocity =
                                fn_chain_runtime_workspace(LC_MVP_ws_structs).dense_metric_times_a_main_vector;
                          M_times_the_velocity.noalias() = EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_0_vec();
                          energy_old += 0.5 * result_input.main_velocity_0_vec().dot(M_times_the_velocity);
                          M_times_the_velocity.noalias() = EHMC_Metric_struct_as_cpp_struct.M_dense_main * result_input.main_velocity_vec_proposed();
                          energy_new += 0.5 * result_input.main_velocity_vec_proposed().dot(M_times_the_velocity);
                    }
                    log_ratio = - energy_new + energy_old;
                    
                } else if (metric_shape_main == "diag") {
                  
                    energy_old +=  0.5 * (result_input.main_velocity_0_vec().array().square() * (1.0 / EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec.array())).sum();
                    energy_new +=  0.5 * (result_input.main_velocity_vec_proposed().array().square() * (1.0 / EHMC_Metric_struct_as_cpp_struct.M_inv_main_vec.array())).sum();
                    log_ratio = - energy_new + energy_old;
                  
                }
       
              if  (check_divergence(log_ratio, result_input) == true)    { /// if main_div, reject proposal 
                  
                          //// if  div, reject proposal 
                          result_input.main_div() = 1;  
                          result_input.main_p_jump() = 0.0;
                          result_input.reject_proposal_main(false, true);  // # reject proposal
                
              } else {  // if no main_div, carry on with MH step 
                
                          result_input.main_div() = 0;
                          result_input.main_p_jump() = std::min(1.0, stan::math::exp(log_ratio));
                          
                          const double rand_unif = generate_random_std_uniform(rng_main);
                          const double log_rand_unif = stan::math::log(rand_unif);
    
                          if  (log_rand_unif > log_ratio)   {  // # reject proposal
                                 result_input.reject_proposal_main(false, true);  // # reject proposal
                          } else {   
                                 result_input.accept_proposal_main(false, false); // # accept proposal
                          }
                      
              }

      } catch (...) {
            //// (a diagnostic: the message of the first failed gradient of this chain, written to stderr; the
            ////  failure is recorded below as before; message_of_the_first_failed_gradient_of_each_chain.hpp)
            try {
                  throw;
            } catch (const std::exception &failed_gradient) {
                  fn_write_the_message_of_the_first_failed_gradient_of_this_chain(LC_MVP_ws_structs,
                                                                                 "main parameters",
                                                                                 failed_gradient.what());
                  if (failed_gradient.what() != nullptr
                      && std::strstr(
                             failed_gradient.what(),
                             "auto-chunking") != nullptr) {
                        throw;
                  }
            } catch (...) {
                  fn_write_the_message_of_the_first_failed_gradient_of_this_chain(LC_MVP_ws_structs,
                                                                                 "main parameters",
                                                                                 "not a std::exception");
            }
        
                // std::cout << "  Could not evaluate lp_grad function when sampling main parameters " << ")\n";
          
                result_input.main_div() = 1; // record as div 
                result_input.main_p_jump() = 0.0; // Set p_jump to zero
                result_input.reject_proposal_main(false, true); // # reject proposal
             
              
      }
      


    }   
      
    }
    

  }
   


}








 
 
 
 
 
 
 
 
 
 
 



