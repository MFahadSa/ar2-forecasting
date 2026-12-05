"""
Part 5: stress tests by Monte Carlo simulation (R repetitions each).
Models are fitted by least squares (conditional OLS with intercept), which
is fast and, for AR models, practically equal to maximum likelihood.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(7)
PHI = np.array([0.5, 0.3]); SIGMA = 1.0; Z90 = stats.norm.ppf(0.95)
R = 2000; OUT = "figs"


def simulate_ar(phi, n, burn=500):
    p = len(phi); m = n + burn
    e = rng.normal(0, SIGMA, m); x = np.zeros(m)
    for t in range(p, m):
        x[t] = phi @ x[t - p:t][::-1] + e[t]
    return x[burn:]


def design(x, p, start, end):
    """Rows t = start..end-1 with regressors 1, x_{t-1}, ..., x_{t-p}."""
    X = np.column_stack([np.ones(end - start)] +
                        [x[start - k:end - k] for k in range(1, p + 1)])
    return X, x[start:end]


def fit_ar(train, p):
    X, y = design(train, p, p, len(train))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    s2 = resid @ resid / (len(y) - (p + 1))
    return b, s2, float(np.mean(resid**2))


def one_step(x, b, p, start, end):
    X, y = design(x, p, start, end)
    return X @ b, y


res = {}

# ------------------------------------------------ A: training size
A = {}
for n in [20, 30, 50, 100, 200, 500, 2000]:
    pe, mse, cov, w = [], [], [], []
    for _ in range(R):
        x = simulate_ar(PHI, n + 10)
        b, s2, _ = fit_ar(x[:n], 2)
        f, y = one_step(x, b, 2, n, n + 10)
        pe.append(np.sum((b[1:] - PHI)**2)); mse.append(np.mean((y - f)**2))
        cov.append(np.mean(np.abs(y - f) <= Z90 * np.sqrt(s2))); w.append(2 * Z90 * np.sqrt(s2))
    A[n] = dict(param_rmse=float(np.sqrt(np.mean(pe))),
                test_mse=float(np.mean(mse)), coverage=float(np.mean(cov)),
                pi_width=float(np.mean(w)))
res["A_train_size"] = A

# also mean of phi estimates for small n (bias)
bias = {}
for n in [20, 50, 100, 500]:
    est = np.array([fit_ar(simulate_ar(PHI, n), 2)[0][1:] for _ in range(R)])
    bias[n] = est.mean(0).tolist()
res["A_bias"] = bias

# ------------------------------------------------ B: test size
B = {}
for m in [5, 10, 30, 100, 500]:
    rm = []
    for _ in range(R):
        x = simulate_ar(PHI, 100 + m)
        b, s2, _ = fit_ar(x[:100], 2)
        f, y = one_step(x, b, 2, 100, 100 + m)
        rm.append(np.sqrt(np.mean((y - f)**2)))
    rm = np.array(rm)
    B[m] = dict(mean=float(rm.mean()), q05=float(np.quantile(rm, .05)),
                q95=float(np.quantile(rm, .95)), sd=float(rm.std()))
res["B_test_size"] = B

# ------------------------------------------------ C: wrong number of lags
C = {}
for n in [40, 100]:
    C[n] = {}
    for p in [1, 2, 3, 5, 10, 20]:
        if p + 5 >= n:
            continue
        tr, te = [], []
        for _ in range(R):
            x = simulate_ar(PHI, n + 50)
            b, s2, trm = fit_ar(x[:n], p)
            f, y = one_step(x, b, p, n, n + 50)
            tr.append(trm); te.append(np.mean((y - f)**2))
        C[n][p] = dict(train_mse=float(np.mean(tr)), test_mse=float(np.mean(te)))
res["C_order"] = C

# AIC order selection frequency (n=100, common sample of 100-10 rows)
counts = np.zeros(11)
for _ in range(1000):
    x = simulate_ar(PHI, 100); best, bp = np.inf, 0
    for p in range(0, 11):
        X, y = design(x, p, 10, 100) if p > 0 else (np.ones((90, 1)), x[10:100])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b; aic = 90 * np.log(r @ r / 90) + 2 * (p + 1)
        if aic < best: best, bp = aic, p
    counts[bp] += 1
res["C_aic_freq"] = (counts / counts.sum()).tolist()

# ------------------------------------------------ D: outliers in training data
D = {}
for k in [0, 1, 3, 5, 10]:
    est, s2s, te, cov = [], [], [], []
    for _ in range(R):
        x = simulate_ar(PHI, 110)
        tr = x[:100].copy()
        if k:
            pos = rng.choice(np.arange(2, 100), k, replace=False)
            tr[pos] += 8 * SIGMA * rng.choice([-1, 1], k)   # additive outliers
        xx = np.concatenate([tr, x[100:]])
        b, s2, _ = fit_ar(tr, 2)
        f, y = one_step(xx, b, 2, 100, 110)
        est.append(b[1:]); s2s.append(s2); te.append(np.mean((y - f)**2))
        cov.append(np.mean(np.abs(y - f) <= Z90 * np.sqrt(s2)))
    est = np.array(est)
    D[k] = dict(phi1=float(est[:, 0].mean()), phi2=float(est[:, 1].mean()),
                s2=float(np.mean(s2s)), pi_width=float(np.mean(2 * Z90 * np.sqrt(s2s))),
                test_mse=float(np.mean(te)), coverage=float(np.mean(cov)))
res["D_outliers_train"] = D

# ------------------------------------------------ E: one outlier in the test period
# error of each one-step forecast relative to the clean case, outlier at h=3
E = np.zeros((R, 10))
for r in range(R):
    x = simulate_ar(PHI, 110)
    b, s2, _ = fit_ar(x[:100], 2)
    xo = x.copy(); xo[102] += 8 * SIGMA
    f, y = one_step(xo, b, 2, 100, 110)
    E[r] = (y - f)**2
res["E_test_outlier_sqerr"] = E.mean(0).tolist()
res["E_test_outlier_outside"] = (np.sqrt(E) > Z90 * 1.0).mean(0).tolist()

json.dump(res, open("results_experiments.json", "w"), indent=1)

# ------------------------------------------------ figures
fig, axs = plt.subplots(1, 3, figsize=(9, 2.7))
ns = list(A)
axs[0].plot(ns, [A[n]["test_mse"] for n in ns], "o-", color="#d1495b")
axs[0].axhline(1, ls="--", color="grey", lw=0.8)
axs[0].text(300, 1.06, "noise floor $\\sigma^2 = 1$", fontsize=7, color="grey")
axs[0].set_xscale("log"); axs[0].set_xlabel("training size n"); axs[0].set_ylabel("test MSE")
axs[0].set_title("A. Forecast error vs n", fontsize=9)
axs[1].plot(ns, [A[n]["coverage"] for n in ns], "o-", color="#3b6ea5")
axs[1].axhline(0.9, ls="--", color="grey", lw=0.8)
axs[1].set_xscale("log"); axs[1].set_xlabel("training size n"); axs[1].set_ylabel("share inside PI")
axs[1].set_title("A. Actual coverage of 90% PI", fontsize=9)
ms = list(B)
axs[2].errorbar(range(len(ms)), [B[m]["mean"] for m in ms],
                yerr=[[B[m]["mean"] - B[m]["q05"] for m in ms], [B[m]["q95"] - B[m]["mean"] for m in ms]],
                fmt="o", color="#2a9d8f", capsize=3)
axs[2].set_xticks(range(len(ms))); axs[2].set_xticklabels(ms)
axs[2].set_xlabel("test size m"); axs[2].set_ylabel("test RMSE")
axs[2].set_title("B. Test RMSE, 5-95% range", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_sizes.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(8, 2.7))
for n, col in [(100, "#3b6ea5"), (40, "#d1495b")]:
    ps = [p for p in C[n] if not (n == 40 and p == 20)]
    axs[0].plot(ps, [C[n][p]["train_mse"] for p in ps], "o--", color=col, label=f"train, n={n}")
    axs[0].plot(ps, [C[n][p]["test_mse"] for p in ps], "o-", color=col, label=f"test, n={n}")
axs[0].axhline(1, ls=":", color="grey", lw=0.8)
axs[0].set_xlabel("AR order p fitted (true p = 2)"); axs[0].set_ylabel("MSE")
axs[0].set_title("C. Train vs test MSE (n=40, p=20 omitted)", fontsize=9)
axs[0].legend(fontsize=7, frameon=False, ncol=2)
axs[1].plot(np.arange(1, 11), E.mean(0), "o-", color="#d1495b")
axs[1].axhline(1, ls=":", color="grey", lw=0.8)
axs[1].set_xlabel("test point h (outlier added at h = 3)"); axs[1].set_ylabel("mean squared error")
axs[1].set_yscale("log")
axs[1].set_title("E. One outlier in the test data", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_order_outlier.png", dpi=200); plt.close(fig)
print(json.dumps(res, indent=1))
