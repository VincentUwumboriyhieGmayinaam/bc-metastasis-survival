# STAGE 8b - FLEXIBLE PARAMETRIC (Royston-Parmar) MODELS, M3 covariates
# Why: the Weibull model (Stage 8) forces one baseline shape and one shape for all subtypes;
# its implied HRs (1.8-2.5) disagree with the grouped-time HRs (3.1-4.2).
# A spline on the log cumulative hazard removes the shape restriction (8b.1), and
# subtype-specific spline coefficients test whether the subtype effect varies over time (8b.2).
# Each fit is repeated with month-60 events interval-censored in (54,60] and (48,60] (8b.3).
suppressMessages({library(survival); library(flexsurv)})
d <- read.csv("data/clean/bc_model.csv")
d$subtype <- factor(d$subtype, levels = c("HR+/HER2-", "HER2+", "Triple negative"))
d$stage_grp <- factor(d$stage_grp, c("0-II", "III")); d$node_grp <- factor(d$node_grp, c("N0-1", "N2", "N3"))
d$histology_grp <- factor(d$histology_grp, c("IDC", "Non-IDC"))
d$ethnicity <- factor(d$ethnicity, c("Akan", "Ewe", "Ga/Adangbe", "Other"))
rhs <- "subtype + age + stage_grp + node_grp + histology_grp + ethnicity"
dec <- list()
decide <- function(step, check, result, decision, reason)
  dec[[length(dec) + 1]] <<- data.frame(step = step, check = check, result = result,
                                        decision = decision, reason = reason)

surv_lhs <- function(version) {
  if (version == "right-censored") return("Surv(time_months, event_metastasis)")
  w <- as.numeric(sub(".*\\((\\d+),60\\]", "\\1", version))
  d$lo <<- ifelse(d$event_metastasis == 1 & d$time_months == 60, w, d$time_months)
  d$hi <<- ifelse(d$event_metastasis == 1, d$time_months, NA)
  "Surv(lo, hi, type = 'interval2')"
}

versions <- c("right-censored", "interval-censored (54,60]", "interval-censored (48,60]")
hr_rows <- list(); aic_rows <- list(); tvc_rows <- list()
for (v in versions) {
  lhs <- surv_lhs(v)
  # 8b.1 number of internal knots by AIC (PH scale = log cumulative hazard).
  # Default knots sit at quantiles of ALL event times; with 43% of events at month 60 the
  # inner knots collide with the boundary knot and fits fail. Knots are therefore placed at
  # quantiles of log event times BEFORE month 60; boundary knots = first event time and 60.
  ev_t <- d$time_months[d$event_metastasis == 1]
  early <- log(ev_t[ev_t < 60])
  bk <- c(log(min(ev_t)), log(60))
  knots_for <- function(k) if (k == 0) NULL else quantile(early, seq(0, 1, length.out = k + 2)[-c(1, k + 2)])
  fits <- lapply(0:4, function(k) tryCatch(
    flexsurvspline(as.formula(paste(lhs, "~", rhs)), data = d, k = k, knots = knots_for(k),
                   bknots = if (k == 0) NULL else bk, scale = "hazard"),
    error = function(e) NULL))
  aics <- sapply(fits, function(f) if (is.null(f)) NA else AIC(f))
  aic_rows[[v]] <- data.frame(data = v, knots = 0:4, AIC = aics)
  kbest <- which.min(aics) - 1
  fb <- fits[[kbest + 1]]
  decide("8b.1", paste("Spline knots by AIC,", v),
         paste(sprintf("k=%d: %.1f", 0:4, aics), collapse = "; "),
         sprintf("k = %d internal knots (k = 0 is Weibull)", kbest),
         "Lowest AIC; k > 0 means the Weibull baseline is too rigid")
  cf <- fb$res
  for (term in grep("^subtype", rownames(cf), value = TRUE))
    hr_rows[[length(hr_rows) + 1]] <- data.frame(data = v, knots = kbest, term = term,
      HR = exp(cf[term, "est"]), lo = exp(cf[term, "L95%"]), hi = exp(cf[term, "U95%"]))

  # 8b.2 time-varying subtype effect: subtype-specific gamma1 (shape) - LRT vs PH spline model
  ftv <- tryCatch(flexsurvspline(as.formula(paste(lhs, "~", rhs)), data = d, k = kbest,
                                 knots = knots_for(kbest), bknots = if (kbest == 0) NULL else bk,
                                 scale = "hazard", anc = list(gamma1 = ~ subtype)),
                  error = function(e) NULL)
  if (!is.null(ftv)) {
    lr <- 2 * (ftv$loglik - fb$loglik); p <- pchisq(lr, 2, lower.tail = FALSE)
    tvc_rows[[v]] <- data.frame(data = v, LR = lr, df = 2, p = p, AIC_PH = AIC(fb), AIC_TVC = AIC(ftv))
    decide("8b.2", paste("Does the subtype effect vary over time? (subtype-specific shape),", v),
           sprintf("LR = %.2f, df = 2, p = %.3g; AIC PH %.1f vs time-varying %.1f", lr, p, AIC(fb), AIC(ftv)),
           ifelse(p < 0.05, "Non-proportional: report time-specific HRs", "PH adequate for subtype"),
           "Same question as Stage 7.7, answered with a smooth baseline")
    if (v == "right-censored") ftv_main <- ftv
  }
}
hr <- do.call(rbind, hr_rows); aic <- do.call(rbind, aic_rows); tvc <- do.call(rbind, tvc_rows)
write.csv(hr, "outputs/stage8/flexible_parametric_hr.csv", row.names = FALSE)
write.csv(aic, "outputs/stage8/flexible_parametric_knots_aic.csv", row.names = FALSE)
write.csv(tvc, "outputs/stage8/flexible_parametric_tvc_lrt.csv", row.names = FALSE)

# HR over time from the time-varying model (subtype vs reference, other covariates at reference)
if (exists("ftv_main")) {
  tt <- c(12, 24, 36, 48, 59)
  nd <- data.frame(subtype = factor(c("HR+/HER2-", "HER2+", "Triple negative"), levels(d$subtype)),
                   age = median(d$age), stage_grp = factor("0-II", levels(d$stage_grp)),
                   node_grp = factor("N0-1", levels(d$node_grp)),
                   histology_grp = factor("IDC", levels(d$histology_grp)),
                   ethnicity = factor("Akan", levels(d$ethnicity)))
  hz <- summary(ftv_main, newdata = nd, type = "hazard", t = tt, ci = FALSE, tidy = TRUE)
  hz$subtype <- rep(levels(d$subtype), each = length(tt))
  w <- reshape(hz[, c("time", "est", "subtype")], idvar = "time", timevar = "subtype", direction = "wide")
  tv <- data.frame(month = w$time, HR_HER2pos = w$`est.HER2+` / w$`est.HR+/HER2-`,
                   HR_TNBC = w$`est.Triple negative` / w$`est.HR+/HER2-`)
  write.csv(tv, "outputs/stage8/flexible_parametric_hr_over_time.csv", row.names = FALSE)
  decide("8b.2", "HR over time from the time-varying spline model (right-censored)",
         paste(sprintf("month %g: HER2+ %.2f, TNBC %.2f", tv$month, tv$HR_HER2pos, tv$HR_TNBC), collapse = "; "),
         "Shows how the subtype effect changes over follow-up", "Point estimates; covariates at reference")
}

gt <- read.csv("outputs/stage7/discrete_time_vs_cox.csv")
gt <- gt[gt$model == "M3_fully_adjusted", ]
rc <- hr[hr$data == "right-censored", ]
decide("8b.3", "Royston-Parmar PH HR vs grouped-time HR vs Weibull (M3)",
       paste(sprintf("%s: RP %.2f (%.2f-%.2f)", sub("subtype", "", rc$term), rc$HR, rc$lo, rc$hi), collapse = "; "),
       sprintf("Grouped-time: HER2+ %.2f, TNBC %.2f", gt$HR_discrete[1], gt$HR_discrete[2]),
       "Agreement between RP and grouped-time = Weibull's shape restriction caused its lower HRs")
log <- read.csv("outputs/stage8/decision_log.csv")
write.csv(rbind(log, do.call(rbind, dec)), "outputs/stage8/decision_log.csv", row.names = FALSE)
print(aic); print(hr, digits = 3); print(tvc, digits = 3)
if (exists("tv")) print(tv, digits = 3)
