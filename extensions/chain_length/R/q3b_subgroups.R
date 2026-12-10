# Q3b: calibrate subgroup readers, then compare pure, mixed and default chains.
#
# (a) Learning rate from text divergence. A subgroup whose divergence is k times
#     the average is assumed to keep k times as much of its own view:
#       1 - retention_sub = k * (1 - retention_default),
#     where retention is the model share of the prior-to-writer cutoff gap that
#     a reader closes. eta_sub is found by bisection.
# (b) Starting view: mu_b (prior cutoff) and c_s (self-label shift) are fitted
#     to the subgroup's observed by-position means of Vincent yes, self yes and
#     logit prevalence (21 targets, Study 3). Subgroup readers are simulated as
#     "shadow" readers of the ordinary mixed chains, which is how they took part.
# Usage (from the R/ folder): Rscript q3b_subgroups.R <results-dir> <out-dir>
#   (needs q3_divergence_by_reader.csv from q3a in <out-dir>)
args <- commandArgs(TRUE); res_dir <- if (length(args) > 0) args[1] else "../../../results"
out_dir <- if (length(args) > 1) args[2] else "."
source("chain_model.R")
p <- read_params(file.path(res_dir, "fit_s3adj_balanced_lag.json"))

retention <- function(eta, mu_b, C = 40000, seed = 3) {
  set.seed(seed)
  l <- learn(rep(PHI_DSM, C), rep(B_DSM, C), mu_b, p$s_b, eta)
  mean((l$b - l$b0) / (B_DSM - l$b0))
}
eta_for_ratio <- function(k, mu_b) {
  target <- 1 - k * (1 - retention(p$eta, mu_b)); lo <- 1e-4; hi <- 0.999
  for (i in 1:30) { mid <- (lo + hi) / 2; if (retention(mid, mu_b) < target) lo <- mid else hi <- mid }
  (lo + hi) / 2
}

x <- read.csv(file.path(out_dir, "q3_divergence_by_reader.csv"))
x <- x[x$study == 3, ]
x$Pl <- qlogis(pmin(pmax(x$P, 0.5), 99.5) / 100)
groups <- list("Age 18-34" = x$age_group == "18-34", "Age 35-49" = x$age_group == "35-49",
               "Age 50+" = x$age_group == "50+", "Past diagnosis" = x$past_dx == 1,
               "No past diagnosis" = x$past_dx == 0)
k_all <- mean(x$div, na.rm = TRUE)
calib <- list()
for (nm in names(groups)) {
  sub <- x[groups[[nm]], ]
  k <- mean(sub$div, na.rm = TRUE) / k_all
  eta_s <- eta_for_ratio(k, p$mu_b)
  obs <- sapply(c("V", "S", "Pl"), function(v) tapply(sub[[v]], sub$gen, mean))
  nn <- as.numeric(table(sub$gen))
  se <- cbind(sqrt(pmax(obs[, 1] * (1 - obs[, 1]), .01) / nn),
              sqrt(pmax(obs[, 2] * (1 - obs[, 2]), .01) / nn),
              tapply(sub$Pl, sub$gen, sd) / sqrt(nn))
  loss <- function(th) {
    o <- simulate_chains(p, C = 20000, G = 7, seed = 7, shadow = list(mu_b = th[1], eta = eta_s, c_s = th[2]))
    pred <- cbind(colMeans(o$shadow$V), colMeans(o$shadow$S), colMeans(o$shadow$P))
    sum(((pred - obs) / se)^2)
  }
  fits <- lapply(list(c(p$mu_b, p$c_s), c(p$mu_b - .2, p$c_s + .3)), function(x0)
    optim(x0, loss, method = "Nelder-Mead", control = list(maxit = 120, reltol = 1e-4)))
  best <- fits[[which.min(sapply(fits, `[[`, "value"))]]
  calib[[nm]] <- data.frame(group = nm, n = nrow(sub), share = mean(groups[[nm]]),
    divergence = mean(sub$div, na.rm = TRUE), divergence_ratio = k, eta = eta_s,
    mu_b = best$par[1], c_s = best$par[2], start_breadth = 1 - pnorm(best$par[1]), chi2_21 = best$value)
  print(calib[[nm]], digits = 3)
}
calib <- do.call(rbind, calib)
write.csv(calib, file.path(out_dir, "q3_subgroup_parameters.csv"), row.names = FALSE)

# --- pure vs mixed vs default chains ---
G <- 30; C <- 20000; sims <- list()
run <- function(label, groups_mat, gp) {
  o <- simulate_chains(p, C = C, G = G, seed = 11, groups = groups_mat, gp = gp)
  data.frame(setting = label, gen = 1:G, breadth = colMeans(o$breadth), V = colMeans(o$V), S = colMeans(o$S))
}
for (dim in list(c("Age 18-34", "Age 35-49", "Age 50+"), c("Past diagnosis", "No past diagnosis"))) {
  gp <- calib[match(dim, calib$group), c("mu_b", "eta", "c_s")]
  for (i in seq_along(dim)) sims[[length(sims) + 1]] <- cbind(dimension = dim[1], run(paste("Pure:", dim[i]), matrix(i, C, G), gp))
  shares <- calib$share[match(dim, calib$group)]; shares <- shares / sum(shares)
  set.seed(9); mix <- matrix(sample(seq_along(dim), C * G, TRUE, shares), C, G)
  sims[[length(sims) + 1]] <- cbind(dimension = dim[1], run("Mixed (observed shares)", mix, gp))
  sims[[length(sims) + 1]] <- cbind(dimension = dim[1], run("Default fit", matrix(1L, C, G), NULL))
}
sims <- do.call(rbind, sims)
write.csv(sims, file.path(out_dir, "q3_pure_vs_mixed.csv"), row.names = FALSE)
plateau <- aggregate(cbind(breadth, V, S) ~ dimension + setting, sims[sims$gen > 20, ], mean)
print(plateau, digits = 3)
