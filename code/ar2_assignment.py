"""
ISM-E1005 Additional Assignment - AR(2) simulation, fitting, forecasting
and stress tests.  Run: python3 ar2_assignment.py
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

OUT = "figs"
rng = np.random.default_rng(2026)

# ---------------------------------------------------------------- settings
PHI = np.array([0.5, 0.3])      # true AR coefficients
SIGMA = 1.0                     # sd of white noise
N_TRAIN, N_TEST = 100, 10
Z90 = stats.norm.ppf(0.95)      # 1.645 for a two-sided 90% interval
BURN = 500                      # burn-in removes the effect of x0 = x(-1) = 0


def simulate_ar(phi, n, sigma=1.0, burn=BURN, rng=rng):
    """Simulate a zero-mean AR(p). Each value is built from the previous
    p values, so the dependency structure is generated recursively."""
    p = len(phi)
    m = n + burn
    e = rng.normal(0, sigma, m)             # Gaussian white noise
    x = np.zeros(m)
    for t in range(p, m):
        x[t] = phi @ x[t - p:t][::-1] + e[t]
    return x[burn:]


def theoretical_acf(phi, nlags):
    """Yule-Walker recursion for AR(2): rho1 = phi1/(1-phi2),
    rho_k = phi1 rho_{k-1} + phi2 rho_{k-2}."""
    r = np.zeros(nlags + 1)
    r[0] = 1
    r[1] = phi[0] / (1 - phi[1])
    for k in range(2, nlags + 1):
        r[k] = phi[0] * r[k - 1] + phi[1] * r[k - 2]
    return r


# ======================================================= PART 1: simulate
x = simulate_ar(PHI, N_TRAIN + N_TEST)
train, test = x[:N_TRAIN], x[N_TRAIN:]
roots = np.roots([-PHI[1], -PHI[0], 1])   # roots of 1 - 0.5L - 0.3L^2
gamma0 = SIGMA**2 * (1 - PHI[1]) / ((1 + PHI[1]) * ((1 - PHI[1])**2 - PHI[0]**2))

# ======================================================= PART 2: fit
fit = ARIMA(train, order=(2, 0, 0), trend="c").fit()
# NOTE: in statsmodels' ARIMA the "const" parameter is the process MEAN mu,
# so the regression intercept is c = mu * (1 - phi1 - phi2)
mu_hat, phi1_hat, phi2_hat, s2_hat = fit.params
c_hat = mu_hat * (1 - phi1_hat - phi2_hat)
se = fit.bse
phi_hat = np.array([phi1_hat, phi2_hat])
roots_hat = np.roots([-phi2_hat, -phi1_hat, 1])
lb_p = float(acorr_ljungbox(fit.resid, lags=[10], model_df=2)["lb_pvalue"].iloc[0])

# ======================================================= PART 3-4: forecasts
xf = np.concatenate([train, test])
fc_fit, fc_true = [], []
for t in range(N_TRAIN, N_TRAIN + N_TEST):
    fc_fit.append(c_hat + phi1_hat * xf[t - 1] + phi2_hat * xf[t - 2])
    fc_true.append(PHI[0] * xf[t - 1] + PHI[1] * xf[t - 2])
fc_fit, fc_true = np.array(fc_fit), np.array(fc_true)
# cross-check against statsmodels' own one-step predictions (same parameters)
sm_pred = fit.apply(xf).predict(start=N_TRAIN, end=N_TRAIN + N_TEST - 1)
assert np.allclose(sm_pred, fc_fit), "manual forecasts differ from statsmodels"
err = test - fc_fit
sd_hat = np.sqrt(s2_hat)
lo, hi = fc_fit - Z90 * sd_hat, fc_fit + Z90 * sd_hat
inside = (test >= lo) & (test <= hi)

# naive benchmark: x_hat(t) = x(t-1)
fc_naive = xf[N_TRAIN - 1:N_TRAIN + N_TEST - 1]

res = {
    "true_phi": PHI.tolist(), "sigma2": SIGMA**2,
    "roots_true": roots.tolist(), "gamma0_true": gamma0,
    "train_mean": float(train.mean()), "train_var": float(train.var()),
    "mu_hat": mu_hat, "c_hat": c_hat, "phi1_hat": phi1_hat, "phi2_hat": phi2_hat,
    "s2_hat": s2_hat, "se": se.tolist(), "roots_hat": roots_hat.tolist(), "ljungbox10_p": lb_p,
    "acf_theory": theoretical_acf(PHI, 5).tolist(),
    "acf_sample": acf(train, nlags=5).tolist(),
    "pacf_sample": pacf(train, nlags=5).tolist(),
    "test": test.tolist(), "fc_fit": fc_fit.tolist(), "fc_true": fc_true.tolist(),
    "lo": lo.tolist(), "hi": hi.tolist(), "inside": inside.tolist(),
    "rmse_fit": float(np.sqrt(np.mean(err**2))),
    "mae_fit": float(np.mean(np.abs(err))),
    "rmse_true": float(np.sqrt(np.mean((test - fc_true)**2))),
    "rmse_naive": float(np.sqrt(np.mean((test - fc_naive)**2))),
    "rmse_mean": float(np.sqrt(np.mean(test**2))),
    "pi_halfwidth": float(Z90 * sd_hat),
}

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(8, 3))
t_all = np.arange(1, N_TRAIN + N_TEST + 1)
ax.plot(t_all[:N_TRAIN], train, color="#3b6ea5", lw=1, label="Training data (t = 1-100)")
ax.plot(t_all[N_TRAIN:], test, "o-", color="black", ms=4, lw=1, label="True test values")
ax.plot(t_all[N_TRAIN:], fc_fit, "s--", color="#d1495b", ms=4, lw=1, label="One-step forecast")
ax.fill_between(t_all[N_TRAIN:], lo, hi, color="#d1495b", alpha=0.15, label="90% prediction interval")
ax.axvline(N_TRAIN + 0.5, color="grey", lw=0.8, ls=":")
ax.set_xlabel("t"); ax.set_ylabel(r"$x_t$")
ax.legend(fontsize=7, loc="lower left", ncol=2, frameon=False)
ax.set_title(r"Simulated AR(2): $x_t = 0.5\,x_{t-1} + 0.3\,x_{t-2} + \varepsilon_t$", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_series.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(8, 2.6))
lags = np.arange(1, 13)
band = 1.96 / np.sqrt(N_TRAIN)
axs[0].bar(lags - 0.2, acf(train, nlags=12)[1:], 0.4, color="#3b6ea5", label="Sample")
axs[0].bar(lags + 0.2, theoretical_acf(PHI, 12)[1:], 0.4, color="#9cb8d6", label="Theoretical")
axs[0].axhline(band, ls="--", color="grey", lw=0.7); axs[0].axhline(-band, ls="--", color="grey", lw=0.7)
axs[0].set_title("ACF (decays gradually)", fontsize=9); axs[0].legend(fontsize=7, frameon=False)
th_pacf = np.zeros(12); th_pacf[0] = theoretical_acf(PHI, 1)[1]; th_pacf[1] = PHI[1]
axs[1].bar(lags - 0.2, pacf(train, nlags=12)[1:], 0.4, color="#3b6ea5", label="Sample")
axs[1].bar(lags + 0.2, th_pacf, 0.4, color="#9cb8d6", label="Theoretical")
axs[1].axhline(band, ls="--", color="grey", lw=0.7); axs[1].axhline(-band, ls="--", color="grey", lw=0.7)
axs[1].set_title("PACF (cuts off after lag 2)", fontsize=9)
for a in axs:
    a.axhline(0, color="black", lw=0.5); a.set_xlabel("lag")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_acf.png", dpi=200); plt.close(fig)

with open("results_main.json", "w") as f:
    json.dump(res, f, indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
print(fit.summary())
