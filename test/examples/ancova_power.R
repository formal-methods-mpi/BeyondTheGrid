library(dplyr)
library(MKpower)

round(power.ancova(n = c(34, 24, 24), mu = c(400, 450, 500), var = 9900, nr.covs = 10, sig.level = 0.05)$power, 4)

library(Superpower)

power_oneway_ancova(
  mu = c(400, 450, 500),
  n_cov = 3,
  sd = sqrt(10000), # or calculate with r2
  r2 = 0.4,
  alpha_level = .05,
  n = c(21, 21, 21),
  round_up = FALSE,
  type = "exact"
)

power_oneway_ancova(
  mu = c(400, 450, 500),
  n_cov = 10,
  sd = sqrt(9900),
  r2 = 1e-10,
  alpha_level = .05,
  n = c(34, 24, 24),
  round_up = TRUE,
  type = "exact"
)

rho <- 0.5
sigma2_Y <- 10000
sigma2 <- sigma2_Y * (1 - rho^2)

power_oneway_ancova(
  mu = c(400, 450, 500),
  n_cov = 5,
  sd = sqrt(sigma2),
  r2 = 1e-10,
  alpha_level = .05,
  n = c(18, 18, 18),
  round_up = TRUE,
  type = "exact"
)
power_oneway_ancova(
  mu = c(410, 450, 490),
  n_cov = 7,
  sd = sqrt(10000),
  r2 = 0.9^2,
  alpha_level = .05,
  n = c(10, 10, 10),
  round_up = TRUE,
  type = "exact"
)

power_oneway_ancova(
  mu = c(410, 450, 490),
  n_cov = 7,
  sd = sqrt(10000),
  r2 = 0.9^2,
  alpha_level = .05,
  n = c(800, 800, 800),
  round_up = TRUE,
  type = "exact"
)


###### Power DECREASES with n (numerical artifact, not statistics) ############
## Same arguments as the very first call above -- only n changes. Effect size,
## covariates, r2 and alpha are all held fixed, so power must increase with n.
## Superpower reports the opposite.
##
## Cause: for n_cov > 0 the Shieh (2020) power is a noncentral-F power averaged
## over a Beta((v+1)/2, n_cov/2) weight for the random covariates. As
## v = N_total - groups - n_cov grows, that Beta collapses onto b = 1 (sd ~ 1e-3
## by n = 800), and the fixed integration grid no longer resolves it, so mass is
## lost and power is understated -- the more so the larger n gets.

power_oneway_ancova(
  mu = c(400, 450, 500),
  n_cov = 3,
  sd = sqrt(10000),
  r2 = 0.4,
  alpha_level = .05,
  n = c(50, 50, 50),
  round_up = FALSE,
  type = "exact"
)$power
## 99.959757

power_oneway_ancova(
  mu = c(400, 450, 500),
  n_cov = 3,
  sd = sqrt(10000),
  r2 = 0.4,
  alpha_level = .05,
  n = c(800, 800, 800),
  round_up = FALSE,
  type = "exact"
)$power
## 97.040415  -- 16x the sample size, ~3 percentage points LESS power.
## Adaptive quadrature on the same integral gives 100.00000 for both.







library(rstatix)
## Test ANCOVA calculation
ancova_data <- read.csv(here::here("data", "ancova_data.csv")) 

ancova_data |>
  anova_test(Y ~ covariate_1 + covariate_2 + covariate_3 + covariate_4 + covariate_5 + covariate_6 + group)

library(emmeans)

mod <- lm(
  Y ~ group +
    covariate_1 +
    covariate_2 +
    covariate_3 +
    covariate_4 +
    covariate_5 +
    covariate_6,
  data = ancova_data
)

emmeans(mod, "group")


###### Check ANCOVA
ancova_data <- read.csv(here::here("data", "ancova_simulated_data.csv"))
ancova_data$group <- factor(ancova_data$group)                                                                                                               
m_full <- lm(Y ~ group + covariate_1 + covariate_2, data = ancova_data)
m_red  <- lm(Y ~ covariate_1 + covariate_2, data = ancova_data)

anova(m_red, m_full)

## with rstatix, out of the box
anova_test(ancova_data, Y ~ group + covariate_1 + covariate_2)