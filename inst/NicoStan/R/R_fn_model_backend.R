#### =============================================================================================================
## R_fn_model_backend.R
##
## ---- Bind the shared R implementation to a package's existing native/model operations -------------------------
##
.nicostan_model_types <-  "Stan"
.nicostan_provider_package <-  "NicoStan"
##
## ---- General hooks of the sampler that a model package (e.g. BayesMVP) defines for its own built-in models; the
##      backend below takes the provider's functions first, so the package's own definitions win for its models.
##      NicoStan is general: its own defaults know nothing of any model (a Stan model has no inputs to re-order, and no
##      built-in reported quantities):
##
## (the model's own inputs indexed by ordinal test, put into fitted ordinal-slot order by reorder_cols_MVP)
fn_put_model_inputs_in_fitted_ordinal_slot_order <-  function( model_args_list,
                                                               ord_of_fitted) {

        return(model_args_list)

}
## (the parameter families of the model's built-in reported quantities, for interest_only and the min ESS; NULL = none)
fn_parameter_families_of_the_reported_quantities <-  function(Model_type) {

        return(NULL)

}
## (the function of the model's built-in reported quantities, for the tau criteria; NULL = none)
fn_reported_quantities_function_of_the_model <-  function( init_object,
                                                           n_params_main) {

        return(NULL)

}
## (the marginal LOO of a fit, each person's likelihood with the nuisance values integrated out, for $marginal_loo() of the
##  summary object: a model package gives it for its own built-in models, e.g. BayesMVP's fn_marginal_loo_of_a_fit(); NicoStan
##  has none for a user's Stan model, whose nuisance values it cannot integrate out)
fn_marginal_loo_of_a_fit <-  function( Model_type,
                                       main_trace,
                                       init_object,
                                       n_draws_per_chain,
                                       n_nuisance_values,
                                       n_threads,
                                       seed) {

        stop(paste0("$marginal_loo() is given by the model package for its own built-in models (BayesMVP: MVP, MVOP, LC_MVP, LC_MVOP, ",
                    "CLC_MVOP); there is none for Model_type = \"", Model_type, "\""))

}

#' Create a package-local interface to the common sampler
#'
#' The provider is the model package namespace. Shared R function bodies remain
#' in NicoStan; their enclosing environment supplies the provider's existing
#' native wrappers and model helpers. Gradient evaluations remain in C++.
#'
#' @param provider An environment containing the model package operations.
#' @param model_types Model types implemented by the provider.
#' @return An environment containing the shared functions and R6 generators.
#' @export
fn_create_model_backend <-  function( provider,
                                      model_types) {

        if (!is.environment(provider)) stop("is.environment(provider) is not TRUE")
        if (!is.character(model_types)) stop("is.character(model_types) is not TRUE")
        if (!(length(model_types) > 0)) stop("length(model_types) > 0 is not TRUE")
        core_namespace <-  environment(fn_create_model_backend)
        backend <-  list2env(list(), parent = core_namespace)
        ##
        ## Provider closures retain their own namespace, including registered .Call symbols.
        ##
        for (name in ls(provider, all.names = TRUE)) {
                value <-  get(name, envir = provider, inherits = FALSE)
                if (is.function(value)) assign(name, value, envir = backend)
        }
        ##
        ## The source-generated list excludes Rcpp wrappers and package load hooks.
        ## Each backend gets its own lexical bindings; there is no global provider switch.
        ##
        for (name in .nicostan_shared_function_names) {
                if (exists(name, envir = backend, inherits = FALSE)) next
                value <-  get(name, envir = core_namespace, inherits = FALSE)
                environment(value) <-  backend
                assign(name, value, envir = backend)
        }
        backend$.nicostan_model_types <-  model_types
        backend$.nicostan_provider_package <-  if (isNamespace(provider)) unname(getNamespaceName(provider)) else
                                               NULL
        ##
        fn_bind_class <-  function( prototype) {

                public_methods <-  prototype$public_methods
                public_methods$clone <-  NULL
                return(R6::R6Class(classname = prototype$classname,
                                  public = c(prototype$public_fields, public_methods),
                                  private = c(prototype$private_fields, prototype$private_methods),
                                  active = prototype$active,
                                  lock_objects = prototype$lock_objects,
                                  class = prototype$class,
                                  portable = prototype$portable,
                                  lock_class = prototype$lock_class,
                                  cloneable = prototype$cloneable,
                                  parent_env = backend))

        }
        backend$MVP_model <-  fn_bind_class(prototype = MVP_model)
        backend$MVP_plot_and_diagnose <-  fn_bind_class(prototype = MVP_plot_and_diagnose)
        return(backend)

}






















