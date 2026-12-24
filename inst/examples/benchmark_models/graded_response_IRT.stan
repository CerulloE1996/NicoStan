//
// Samejima's graded response model (GRM; Samejima 1969, Psychometrika Monograph Supplement 17) for ordinal item
// responses, in its slope-intercept form on the logistic metric: N persons each answer every one of J items
// with one of K ordered categories 1, ..., K (complete data; the responses are sorted by person, so that each
// person's J responses are contiguous). For person n and item j,
//   P(Y_nj >= k) = inv_logit(a_j theta_n - c_j,k-1),  k = 2, ..., K,
// with the person's ability theta_n, the item's discrimination a_j > 0 and its ordered cutpoints
// c_j,1 < ... < c_j,K-1 (logit scale; the thresholds on the ability scale are b_jk = c_jk / a_j), i.e.
//   y ~ ordered_logistic(a[item] .* theta[person], c[item])
// (Stan's vectorised ordered logistic, with the cutpoint vector of each response's item).
//
// The abilities theta (N) are the nuisance block (named with nuisance_params; NicoStan samples it, with its
// standard normal prior, by diffusion-pathspace HMC); their N(0, 1) prior fixes the location and the
// scale of the latent trait, and a_j > 0 its sign. The main block is a (J) and c (J x (K - 1)), i.e. J K
// unconstrained coordinates (100 for J = 20 items with K = 5 categories).
//
// Priors: a_j ~ lognormal(0, 0.5) (median 1, 95% prior interval 0.38 to 2.66: weakly informative over the usual
// range of discriminations on the logistic metric, about 0.5 to 2.5); every cutpoint c_jk ~ N(0, 5^2), on the
// ordered vector of each item (weak for an intercept on the logit scale: c_jk = a_j b_jk lies within about -6 to
// 6 for discriminations up to 2.5 and thresholds within -2.5 to 2.5); theta_n ~ N(0, 1).
//
data {
    int<lower=1> N;                                  // number of persons
    int<lower=1> J;                                  // number of items
    int<lower=2> K;                                  // number of ordered response categories
    int<lower=1> n_responses;                        // number of responses (N J: complete data)
    array[n_responses] int<lower=1, upper=N> person; // person of each response (responses sorted by person)
    array[n_responses] int<lower=1, upper=J> item;   // item of each response
    array[n_responses] int<lower=1, upper=K> y;      // response category of each response
}
transformed data {
    // the responses grouped by item (each item's in the order of its persons): item j's responses are
    // item_offset[j] + 1 to item_offset[j + 1] of y_by_item and person_by_item
    array[J] int n_responses_of_item = rep_array(0, J);
    for (r in 1:n_responses) {
        n_responses_of_item[item[r]] += 1;
    }
    array[J + 1] int item_offset;
    item_offset[1] = 0;
    for (j in 1:J) {
        item_offset[j + 1] = item_offset[j] + n_responses_of_item[j];
    }
    array[n_responses] int y_by_item;
    array[n_responses] int person_by_item;
    {
        array[J] int filled = rep_array(0, J);
        for (r in 1:n_responses) {
            filled[item[r]] += 1;
            y_by_item[item_offset[item[r]] + filled[item[r]]] = y[r];
            person_by_item[item_offset[item[r]] + filled[item[r]]] = person[r];
        }
    }
}
parameters {
    vector[N] theta;                                 // abilities: standard normal nuisance block (named with nuisance_params)
    vector<lower=0>[J] a;                            // item discriminations
    array[J] ordered[K - 1] c;                       // item cutpoints (logit scale), ordered within each item
}
model {
    // Priors
    a ~ lognormal(0, 0.5);
    for (j in 1:J) {
        c[j] ~ normal(0, 5);
    }

    // The abilities: the nuisance block's standard normal prior
    theta ~ std_normal();

    // Likelihood
    // y ~ ordered_logistic(a[item] .* theta[person], c[item]);
    // (the same likelihood with the responses grouped by item: one ordered logistic statement per item, with the
    //  item's own discrimination and its one cutpoint vector shared by all its responses, in place of a copy of
    //  the item's cutpoints for every response)
    for (j in 1:J) {
        if (item_offset[j + 1] > item_offset[j]) {
            y_by_item[(item_offset[j] + 1):item_offset[j + 1]] ~ ordered_logistic(
                  a[j] * theta[person_by_item[(item_offset[j] + 1):item_offset[j + 1]]], c[j]);
        }
    }
}
