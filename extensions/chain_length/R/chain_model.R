# Boundary-learning chain model (R port of src/chain_model.py).
#
# A reader labels a person x = (inattention, hyperactivity) as ADHD when
#   cos(phi) * x1 + sin(phi) * x2 > b.
# Category breadth = 1 - pnorm(b). The first reader learns from the DSM
# reference (phi = 45 degrees, b = qnorm(0.95), i.e. 5% breadth).
# Each reader starts from their own prior, reads n labelled examples from the
# previous reader (half inside, half outside that reader's category), and after
# each disagreement moves angle and cutoff a fraction eta towards the writer's.

PHI_DSM <- pi / 4
B_DSM   <- qnorm(0.95)
S_PHI   <- 15 * pi / 180

# Prior angle: normal around 45 degrees (SD 15), truncated to [0, 90] degrees.
prior_angle <- function(C, spread = S_PHI) {
  lo <- pnorm((0 - PHI_DSM) / spread); hi <- pnorm((pi / 2 - PHI_DSM) / spread)
  u <- lo + runif(C) * (hi - lo)
  pmin(pmax(PHI_DSM + spread * qnorm(u), 0), pi / 2)
}

# Labelled examples from writers with rules (phi_t, b_t): returns arrays
# x1, x2 (C x n) and lab (C x n, TRUE = "is ADHD").
sample_examples <- function(phi_t, b_t, n = 10) {
  C <- length(phi_t)
  lab <- matrix(FALSE, C, n); lab[, seq_len(n %/% 2)] <- TRUE
  pb <- pnorm(b_t)
  U <- matrix(runif(C * n), C, n)
  t <- ifelse(lab, qnorm(pb + U * (1 - pb)), qnorm(U * pb))   # distance along normal
  t <- pmin(pmax(t, -8), 8)
  s <- matrix(rnorm(C * n), C, n)                              # position along the line
  list(x1 = t * cos(phi_t) - s * sin(phi_t),
       x2 = t * sin(phi_t) + s * cos(phi_t), lab = lab)
}

# One generation of reading: readers with prior mean mu_b (vector or scalar),
# spread s_b and learning rate eta learn from writers (phi_t, b_t).
learn <- function(phi_t, b_t, mu_b, s_b, eta, n = 10) {
  C <- length(phi_t)
  phi <- prior_angle(C); b0 <- mu_b + s_b * rnorm(C); b <- b0
  ex <- sample_examples(phi_t, b_t, n)
  for (j in seq_len(n)) {
    mine <- cos(phi) * ex$x1[, j] + sin(phi) * ex$x2[, j] > b
    dis <- mine != ex$lab[, j]
    phi <- ifelse(dis, phi + eta * (phi_t - phi), phi)
    b   <- ifelse(dis, b + eta * (b_t - b), b)
  }
  list(phi = phi, b = b, b0 = b0)
}

# Survey answers from a reader's final rule.
respond <- function(phi, b, p, c_s) {
  C <- length(b)
  prev <- pmin(pmax(1 - pnorm(b), 1e-4), 1 - 1e-4)
  list(
    P = qlogis(prev) + p$sig_p * rnorm(C),
    V = as.numeric((cos(phi) + sin(phi)) * p$v - b + p$sig_r * rnorm(C) > 0),
    S = as.numeric(cos(phi) * rnorm(C) + sin(phi) * rnorm(C) - b + c_s + p$sig_r * rnorm(C) > 0),
    breadth = 1 - pnorm(b))
}

# Simulate C independent chains of G readers.
# groups: C x G integer matrix of subgroup ids (1-based); gp: data frame with
# one row per subgroup and columns mu_b, eta, c_s. Other parameters come from p.
# shadow: optional list(mu_b, eta, c_s) for a non-transmitting reader at each
# position who reads the same text as the real reader.
simulate_chains <- function(p, C = 20000, G = 7, seed = 1, groups = NULL, gp = NULL,
                            shadow = NULL, n = 10) {
  set.seed(seed)
  if (is.null(gp)) gp <- data.frame(mu_b = p$mu_b, eta = p$eta, c_s = p$c_s)
  if (is.null(groups)) groups <- matrix(1L, C, G)
  out <- lapply(c(V = 1, S = 1, P = 1, breadth = 1), function(z) matrix(NA_real_, C, G))
  sh <- if (!is.null(shadow)) lapply(c(V = 1, S = 1, P = 1), function(z) matrix(NA_real_, C, G))
  phi_t <- rep(PHI_DSM, C); b_t <- rep(B_DSM, C)
  for (g in seq_len(G)) {
    k <- groups[, g]
    if (!is.null(shadow)) {
      l2 <- learn(phi_t, b_t, shadow$mu_b, p$s_b, shadow$eta, n)
      r2 <- respond(l2$phi, l2$b, p, shadow$c_s)
      for (nm in names(sh)) sh[[nm]][, g] <- r2[[nm]]
    }
    l <- learn(phi_t, b_t, gp$mu_b[k], p$s_b, gp$eta[k], n)
    r <- respond(l$phi, l$b, p, gp$c_s[k])
    for (nm in names(out)) out[[nm]][, g] <- r[[nm]]
    phi_t <- l$phi; b_t <- l$b
  }
  out$shadow <- sh
  out
}

read_params <- function(path) jsonlite::fromJSON(path)$params

# Two-sided power of a one-sample test of chain-level differences d with C chains.
power_from_diff <- function(d, C, z_crit = qnorm(0.975)) {
  z <- abs(mean(d)) / (sd(d) / sqrt(C))
  pnorm(z - z_crit) + pnorm(-z - z_crit)
}
