##
## ==== R_fn_reported_quantities_for_tau_criteria.R ==============================================================
##
## ---- The directional derivative of the reported quantities along a velocity (for the tau criteria of the -----
## ---- burn-in) -------------------------------------------------------------------------------------------------
##
## The reported quantities f(theta_main) are the model's: reported_quantities_function given to $sample(), or, when it
## is NULL, fn_reported_quantities_function_of_the_model(init_object, n_params_main), which a model package defines for
## its own built-in models (NicoStan's own, in R_fn_model_backend.R, returns NULL: a Stan model has none built in).
##
## fn_directional_derivative_of_reported_quantities(reported_quantities_function, theta_main, velocity_main,
## step_size_in_theta) returns d/dt f(theta + t v) at t = 0 for every chain (column), by central finite
## differences, (f(theta + h v) - f(theta - h v)) / (2 h), where the h of each chain makes the largest absolute
## move in theta, h max|v|, equal to step_size_in_theta (a chain with zero velocity has derivative 0).
##
##
##
##
## ---- fn_directional_derivative_of_reported_quantities ---------------------------------------------------------
##
fn_directional_derivative_of_reported_quantities <-  function( reported_quantities_function,
                                                               theta_main,
                                                               velocity_main,
                                                               step_size_in_theta) {

        fn_stop <-  function(...) {

              stop(paste0("fn_directional_derivative_of_reported_quantities: ", ...), call. = FALSE)
        }

        if (!is.function(reported_quantities_function)) fn_stop("reported_quantities_function is not a function.")
        if (is.null(dim(theta_main)))     theta_main <-  matrix(theta_main, ncol = 1)
        if (is.null(dim(velocity_main)))  velocity_main <-  matrix(velocity_main, ncol = 1)
        if (!identical(dim(theta_main), dim(velocity_main))) {
              fn_stop("theta_main and velocity_main differ in shape.")
        }
        if (!is.numeric(step_size_in_theta) || (length(step_size_in_theta) != 1) ||
            !is.finite(step_size_in_theta) || (step_size_in_theta <= 0)) {
              fn_stop("step_size_in_theta must be one positive number.")
        }
        n_chains <-  ncol(theta_main)
        ##
        ## ---- the step in t of each chain, such that its largest absolute move in theta is step_size_in_theta (a
        ##      chain with zero velocity does not move, and its derivative is 0):
        ##
        largest_absolute_velocity_of_chain <-  apply(abs(velocity_main), 2, max)
        step_in_t_of_chain <-  step_size_in_theta / largest_absolute_velocity_of_chain
        step_in_t_of_chain[!is.finite(step_in_t_of_chain)] <-  step_size_in_theta
        move_in_theta <-  velocity_main * rep(step_in_t_of_chain, each = nrow(velocity_main))
        ##
        ## ---- one call for both sides of every chain (columns 1, ..., n_chains: + move; then: - move):
        ##
        reported_quantities_both_sides <-  reported_quantities_function(cbind(theta_main + move_in_theta,
                                                                              theta_main - move_in_theta))
        directional_derivative <-  (reported_quantities_both_sides[, seq_len(n_chains), drop = FALSE] -
                                    reported_quantities_both_sides[, n_chains + seq_len(n_chains),
                                                                   drop = FALSE]) /
                                   rep(2 * step_in_t_of_chain, each = nrow(reported_quantities_both_sides))
        ##
        return(directional_derivative)

}
