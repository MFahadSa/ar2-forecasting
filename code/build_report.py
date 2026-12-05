import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table,
                                TableStyle, PageBreak, Preformatted, KeepTogether)

D = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("Serif", D + "DejaVuSerif.ttf"))
pdfmetrics.registerFont(TTFont("Serif-B", D + "DejaVuSerif-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Serif-I", D + "DejaVuSerif-Italic.ttf"))
pdfmetrics.registerFont(TTFont("Mono", D + "DejaVuSansMono.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-B")

m = json.load(open("results_main.json")); e = json.load(open("results_experiments.json"))
f = lambda v, d=3: f"{v:.{d}f}"

body = ParagraphStyle("b", fontName="Serif", fontSize=8.9, leading=11.9, alignment=TA_JUSTIFY, spaceAfter=4)
h1 = ParagraphStyle("h1", fontName="Serif-B", fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=2)
sub = ParagraphStyle("s", fontName="Serif", fontSize=9, leading=12, alignment=TA_CENTER, spaceAfter=8)
h2 = ParagraphStyle("h2", fontName="Serif-B", fontSize=10.8, leading=14, spaceBefore=6, spaceAfter=3)
cap = ParagraphStyle("c", fontName="Serif-I", fontSize=8, leading=10, alignment=TA_CENTER, spaceAfter=6)
eq = ParagraphStyle("eq", fontName="Serif", fontSize=9.5, leading=13, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5)
code = ParagraphStyle("code", fontName="Mono", fontSize=6.3, leading=7.6)
cell = ParagraphStyle("cell", fontName="Serif", fontSize=7.8, leading=9.5, alignment=TA_CENTER)

P = lambda t, s=body: Paragraph(t, s)
def fig(path, w=17):
    from PIL import Image as PI
    im = PI.open(path); r = im.size[1] / im.size[0]
    return Image(path, width=w * cm, height=w * r * cm)
def table(rows, widths, header=True):
    t = Table([[Paragraph(str(c), cell) for c in r] for r in rows], colWidths=[w * cm for w in widths])
    st = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#999999")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf3")))
    t.setStyle(TableStyle(st)); return t

S = []
S += [P("Additional Assignment: Simulating, Fitting and Stress-Testing an AR(2) Model", h1),
      P("ISM-E1005 Forecasting Methods in Business Analytics, Autumn 2026<br/>Name: ______________________ &nbsp;&nbsp; Student number: ____________", sub)]

# ---------------------------------------------------------------- 1
S += [P("1. Model and simulation", h2),
      P("I chose a stationary autoregressive model of order two, AR(2):"),
      P("x<sub>t</sub> = φ<sub>1</sub>x<sub>t−1</sub> + φ<sub>2</sub>x<sub>t−2</sub> + ε<sub>t</sub>, &nbsp;&nbsp; "
        "φ<sub>1</sub> = 0.5, φ<sub>2</sub> = 0.3, &nbsp;&nbsp; ε<sub>t</sub> ~ IID N(0, σ<super>2</super> = 1).", eq),
      P("Today’s value depends on the two previous values plus a new Gaussian shock, a simple description of, for example, "
        "demand that has momentum. The model is stationary because both roots of the AR polynomial "
        "1 − 0.5L − 0.3L<super>2</super> lie outside the unit circle: L ≈ 1.17 and L ≈ −2.84. Its theoretical properties are: "
        "mean 0, variance γ<sub>0</sub> = σ<super>2</super>(1−φ<sub>2</sub>) / [(1+φ<sub>2</sub>)((1−φ<sub>2</sub>)<super>2</super>−φ<sub>1</sub><super>2</super>)] = "
        f"{f(m['gamma0_true'],2)}, ACF given by the Yule–Walker recursion ρ<sub>1</sub> = φ<sub>1</sub>/(1−φ<sub>2</sub>) = 0.714, "
        "ρ<sub>k</sub> = φ<sub>1</sub>ρ<sub>k−1</sub> + φ<sub>2</sub>ρ<sub>k−2</sub> (gradual decay), and a PACF that is 0.714 at lag 1, "
        "φ<sub>2</sub> = 0.3 at lag 2 and zero after lag 2."),
      P("<b>Respecting the dependency structure.</b> The data cannot be drawn independently. Each value was generated recursively "
        "from the two previous values in Python (seed 2026). Starting values x<sub>−1</sub> = x<sub>0</sub> = 0 are not draws from the "
        "stationary distribution, so I simulated 500 extra burn-in values first and discarded them. After the burn-in, the influence of the "
        "starting values has decayed (it shrinks roughly like 0.85<super>k</super>, where 0.85 = 1/1.17 is the largest inverse root), so the kept "
        "110 points are a sample from the stationary process. Points 1–100 are the training set and points 101–110 the test set (Figure 1)."),
      fig("figs/fig1_series.png", 15.5),
      P("Figure 1. Simulated series (training data t = 1–100), with the one-step forecasts and 90% prediction intervals for t = 101–110 from Sections 3–4.", cap)]

# ---------------------------------------------------------------- 2
rows = [["Quantity", "Theoretical", "Estimated (t = 1–100)", "Std. error", "True value in 95% CI?"],
        ["φ<sub>1</sub>", "0.500", f(m['phi1_hat']), f(m['se'][1]), "yes"],
        ["φ<sub>2</sub>", "0.300", f(m['phi2_hat']), f(m['se'][2]), "yes"],
        ["Mean μ", "0", f(m['mu_hat']), f(m['se'][0]), "yes"],
        ["σ<super>2</super>", "1.000", f(m['s2_hat']), f(m['se'][3]), "yes"],
        ["φ<sub>1</sub> + φ<sub>2</sub> (persistence)", "0.800", f(m['phi1_hat'] + m['phi2_hat']), "–", "–"],
        ["Roots of AR polynomial", "1.17, −2.84", f"{m['roots_hat'][1]:.2f}, {m['roots_hat'][0]:.2f}", "–", "stationary"],
        ["Variance γ<sub>0</sub>", f(m['gamma0_true'], 2), f"{m['train_var']:.2f} (sample)", "–", "–"],
        ["ACF lag 1 / 2 / 3", "0.71 / 0.66 / 0.54", " / ".join(f(v, 2) for v in m['acf_sample'][1:4]) + " (sample)", "–", "–"],
        ["PACF lag 1 / 2 / 3", "0.71 / 0.30 / 0", " / ".join(f(v, 2) for v in m['pacf_sample'][1:4]) + " (sample)", "–", "–"]]
S += [P("2. Fitting the model and comparing it with the theoretical model", h2),
      P("I fitted an AR(2) with an unknown mean to the first 100 observations by maximum likelihood (statsmodels ARIMA(2,0,0)). "
        "In practice the true mean is unknown, so it was estimated rather than fixed at zero."),
      table(rows, [4.4, 2.6, 3.6, 2.0, 3.2]), Spacer(1, 4),
      P("All estimates are close to the true values and every 95% confidence interval (estimate ± 1.96·SE) contains the true parameter. "
        "The individual estimates are noisy: φ<sub>1</sub> is overestimated and φ<sub>2</sub> underestimated, each by less than one standard error. "
        "Their sum, which measures how persistent the process is, is almost exact (0.790 vs 0.800). This happens because x<sub>t−1</sub> and "
        "x<sub>t−2</sub> are strongly correlated (ρ<sub>1</sub> ≈ 0.71), so with 100 points the data cannot cleanly separate the two "
        "coefficients. The fitted model is also stationary, and its residuals pass the diagnostic checks: Ljung–Box p = " + f(m['ljungbox10_p'],2) + " (no remaining "
        "autocorrelation up to lag 10) and Jarque–Bera p = 0.62 (normality not rejected). The sample ACF decays gradually and the sample PACF cuts off "
        "after lag 2, exactly the AR(2) fingerprint (Figure 2), so the model would also be identified correctly from the data alone."),
      fig("figs/fig2_acf.png", 13.5),
      P("Figure 2. Sample (training data) vs theoretical ACF and PACF. Dashed lines: ±1.96/√100 significance bands.", cap)]

# ---------------------------------------------------------------- 3 & 4
rows = [["t", "True x<sub>t</sub>", "Forecast x̂<sub>t</sub>", "Error", "Forecast with true φ", "90% PI", "Inside?"]]
for i in range(10):
    rows.append([101 + i, f(m['test'][i], 2), f(m['fc_fit'][i], 2), f(m['test'][i] - m['fc_fit'][i], 2),
                 f(m['fc_true'][i], 2), f"[{m['lo'][i]:.2f}, {m['hi'][i]:.2f}]", "yes" if m['inside'][i] else "<b>no</b>"])
S += [P("3. One-step forecasts for the last 10 points", h2),
      P("The best linear one-step forecast is the conditional expectation given the past. For the fitted model it is "
        "x̂<sub>t</sub> = ĉ + φ̂<sub>1</sub>x<sub>t−1</sub> + φ̂<sub>2</sub>x<sub>t−2</sub>, where ĉ = μ̂(1 − φ̂<sub>1</sub> − φ̂<sub>2</sub>) "
        f"= {f(m['c_hat'])}. The parameters were estimated once, on t = 1–100. For each test point the actually observed previous two "
        "values were used (rolling one-step forecasts with fixed parameters). My manual forecasts were checked against statsmodels’ own "
        "predictions and are identical."),
      table(rows, [1.0, 1.9, 2.2, 1.6, 2.8, 3.3, 1.5]), Spacer(1, 4),
      table([["Forecast method on t = 101–110", "RMSE", "MAE"],
             ["Fitted AR(2)", f(m['rmse_fit']), f(m['mae_fit'])],
             ["AR(2) with the true parameters (best possible)", f(m['rmse_true']), "–"],
             ["Naive: x̂<sub>t</sub> = x<sub>t−1</sub>", f(m['rmse_naive']), "–"],
             ["Mean: x̂<sub>t</sub> = 0", f(m['rmse_mean']), "–"]], [8, 2, 2]), Spacer(1, 4),
      P(f"The fitted model’s RMSE ({f(m['rmse_fit'],2)}) is close to σ = 1, the irreducible noise level that no forecast can beat, "
        "and clearly better than the naive and mean forecasts. The forecasts follow the series because each new forecast uses the latest "
        "observations. The largest errors come from shocks that the past cannot reveal: at t = 104 the series drops to −0.53 and at t = 108 it "
        "jumps to 2.08, whereas the forecasts were 1.27 and 0.11. This is the ε<sub>t</sub> term, which is unpredictable by construction. "
        "Interestingly, the fitted model scored slightly better than the true model on these 10 points. That is luck: with only 10 test "
        "points the RMSE itself is very noisy (Section 5B)."),
      P("4. 90% prediction intervals", h2),
      P("For a one-step forecast the forecast error is the next shock, x<sub>t</sub> − x̂<sub>t</sub> = ε<sub>t</sub> ~ N(0, σ<super>2</super>), "
        "if the parameters are known. A 90% interval is therefore x̂<sub>t</sub> ± z<sub>0.95</sub>σ̂ = x̂<sub>t</sub> ± 1.645·"
        f"{f(m['s2_hat']**0.5)} = x̂<sub>t</sub> ± {f(m['pi_halfwidth'],2)}. "
        "All intervals have the same width because every one-step forecast error has the same variance σ<super>2</super>. Multi-step "
        "intervals would widen with the horizon, since shocks accumulate. 8 of the 10 true values fall inside, whereas about 9 would be "
        "expected on average. With only 10 points this is not a sign of a problem: the probability of 8 or fewer hits for a correctly "
        "calibrated 90% interval is about 26% (binomial). Both misses (t = 104 and t = 108) are the large surprise shocks discussed above. "
        "The interval ignores the uncertainty in the estimated parameters, which makes it slightly too narrow; Section 5A shows that this "
        "matters only for small training sets.")]

# ---------------------------------------------------------------- 5
A = e["A_train_size"]; B = e["B_test_size"]; C = e["C_order"]; Do = e["D_outliers_train"]; E = e["E_test_outlier_sqerr"]
ab = e["A_bias"]
S += [P("5. Making things go wrong: stress tests", h2),
      P("To study when and why the method fails I repeated the whole procedure (simulate, fit, forecast) 2,000 times per setting "
        "(Monte Carlo). For speed the models were fitted by least squares with an intercept, which for AR models is practically "
        "equivalent to maximum likelihood. Unless stated otherwise the true model is the AR(2) above with 100 training and 10 test points."),
      P("<b>A. Amount of training data.</b> With little data the parameter estimates are both noisy and biased towards zero. Average "
        f"(φ̂<sub>1</sub>, φ̂<sub>2</sub>) was ({f(ab['20'][0],2)}, {f(ab['20'][1],2)}) for n = 20, ({f(ab['100'][0],2)}, {f(ab['100'][1],2)}) "
        f"for n = 100 and ({f(ab['500'][0],2)}, {f(ab['500'][1],2)}) for n = 500, against the true (0.50, 0.30). The small-sample bias of "
        "autoregressive estimates makes the process look less persistent than it is. Worse parameters give worse forecasts: "
        f"test MSE falls from {f(A['20']['test_mse'],2)} at n = 20 to {f(A['100']['test_mse'],2)} at n = 100 and {f(A['2000']['test_mse'],2)} at "
        "n = 2000, approaching the noise floor σ<super>2</super> = 1 (Figure 3, left). Beyond about 100 points extra data helps little, "
        "because the remaining error is pure noise. More importantly, the 90% intervals become <i>over-confident</i> with small samples. "
        f"Their real coverage is only {f(A['20']['coverage']*100,0)}% at n = 20 and {f(A['50']['coverage']*100,0)}% at n = 50 (Figure 3, middle). "
        "The interval x̂ ± 1.645σ̂ accounts for the next shock but not for the error in φ̂, and σ̂ is itself underestimated when "
        "few points are used. This is the bias–variance picture from the lectures: small n means high estimation variance."),
      P("<b>B. Amount of test data.</b> Ten test points are enough to <i>compute</i> forecasts but not to <i>evaluate</i> them reliably. "
        f"Across repetitions the test RMSE from 5 points ranged from {f(B['5']['q05'],2)} to {f(B['5']['q95'],2)} (5–95% range), and from 10 "
        f"points from {f(B['10']['q05'],2)} to {f(B['10']['q95'],2)}. With 100 points the range is {f(B['100']['q05'],2)}–{f(B['100']['q95'],2)} "
        "(Figure 3, right). A small test set can therefore make a good model look bad, or the wrong model look better than the right one, "
        "purely by chance. This explains the result in Section 3, where the fitted model beat the true model. It is why time series "
        "cross-validation over several consecutive blocks is preferable to a single short hold-out period."),
      KeepTogether([fig("figs/fig3_sizes.png", 15.5),
      P("Figure 3. Effect of training size n on test MSE and on the actual coverage of the nominal 90% interval (2,000 repetitions each), "
        "and the spread of the test RMSE for different test sizes m.", cap)])]

rowsC = [["Fitted order p", "1", "2 (true)", "3", "5", "10", "20"]]
for n in ["100", "40"]:
    rowsC.append([f"n = {n}: train MSE"] + [f(C[n][p]['train_mse'], 2) if p in C[n] else "–" for p in ["1", "2", "3", "5", "10", "20"]])
    rowsC.append([f"n = {n}: test MSE"] + [f(C[n][p]['test_mse'], 2) if p in C[n] else "–" for p in ["1", "2", "3", "5", "10", "20"]])
rowsC[3][-1] = "≈ 0.00"
S += [KeepTogether([P("<b>C. Wrong number of features (lags).</b> I fitted AR(p) models with p = 1…20 to data from the true AR(2), using 50 test "
        "points to evaluate them."),
      table(rowsC, [3.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6])]), Spacer(1, 4),
      P("Training error always decreases as lags are added, so it cannot be used to choose the model. Test error is U-shaped with its "
        "minimum at the true order p = 2. <b>Under-fitting</b> (p = 1) leaves out the dependence on x<sub>t−2</sub>: test MSE 1.15 instead of "
        "1.04 at n = 100. That is bias, and the residuals would remain autocorrelated. <b>Over-fitting</b> (large p) fits noise: every extra "
        "coefficient is estimated with error and adds variance to the forecast. The damage depends on how many parameters there are per "
        f"observation. At n = 100, AR(20) has test MSE {f(C['100']['20']['test_mse'],2)}. At n = 40, AR(10) already has "
        f"{f(C['40']['10']['test_mse'],2)}, and AR(20), with 21 parameters for 20 usable rows, fits the training data <i>perfectly</i> (MSE ≈ 0) "
        f"but has a test MSE of {f(C['40']['20']['test_mse'],0)}, which is catastrophic. In practice the order would be chosen by validation or an "
        f"information criterion: AIC picked p = 2 in {f(e['C_aic_freq'][2]*100,0)}% of 1,000 samples (n = 100), p = 1 in "
        f"{f(e['C_aic_freq'][1]*100,0)}% and p ≥ 3 in {f(sum(e['C_aic_freq'][3:])*100,0)}%. So even a sound selection rule "
        "picks the wrong order fairly often when n = 100."),
      KeepTogether([fig("figs/fig4_order_outlier.png", 14.5),
      P("Figure 4. Left: mean training (dashed) and test (solid) MSE by fitted AR order. Right: mean squared one-step error at each test "
        "point when a single +8σ outlier is added to the test data at h = 3 (2,000 repetitions).", cap)])]

rowsD = [["Outliers in training data (±8σ)", "0", "1", "3", "5", "10"],
         ["Mean φ̂<sub>1</sub> (true 0.5)"] + [f(Do[k]['phi1'], 2) for k in Do],
         ["Mean φ̂<sub>2</sub> (true 0.3)"] + [f(Do[k]['phi2'], 2) for k in Do],
         ["Mean σ̂<super>2</super> (true 1)"] + [f(Do[k]['s2'], 2) for k in Do],
         ["Mean width of 90% PI"] + [f(Do[k]['pi_width'], 2) for k in Do],
         ["Test MSE (clean test data)"] + [f(Do[k]['test_mse'], 2) for k in Do],
         ["Coverage of 90% PI"] + [f"{Do[k]['coverage']*100:.0f}%" for k in Do]]
S += [P("<b>D. Outliers in the training data.</b> I added k additive outliers of size ±8σ at random training positions, for example a "
        "data-entry error or a one-off event. The test data were left clean."),
      table(rowsD, [5.4, 1.9, 1.9, 1.9, 1.9, 1.9]), Spacer(1, 4),
      P("Least squares squares the errors, so a few extreme points dominate the fit. An additive outlier appears once as the response and "
        "twice as a regressor (at t+1 and t+2), and the large unrelated value weakens the estimated link between neighbouring observations. "
        f"The AR coefficients are therefore biased towards zero: a single outlier among 100 points already moves φ̂<sub>1</sub> from 0.48 to "
        f"{f(Do['1']['phi1'],2)}, and with 10 outliers the model looks almost like white noise. The forecasts consequently lose their "
        f"memory and test MSE rises from {f(Do['0']['test_mse'],2)} to {f(Do['10']['test_mse'],2)}. At the same time σ̂<super>2</super> is inflated "
        f"({f(Do['1']['s2'],2)} with one outlier, {f(Do['10']['s2'],1)} with ten), so the prediction intervals become far too wide: nominal 90% "
        f"intervals cover {f(Do['3']['coverage']*100,0)}–{f(Do['10']['coverage']*100,0)}% of clean data. The model is wrong in a way that looks "
        "‘safe’, but in a business setting such intervals would mean excessive safety stock. Remedies: plot the data and residuals, "
        "remove or model the outliers (e.g. with intervention dummies), or use robust estimation."),
      P("<b>E. An outlier in the test period.</b> A single +8σ outlier at test point h = 3 (Figure 4, right) produces a huge error at that "
        f"point (mean squared error {f(E[2],0)}). Because the forecasts use the observed past, the outlier is also fed into the next two "
        f"forecasts: x̂<sub>h=4</sub> is pushed up by φ̂<sub>1</sub>·8 ≈ 4 and x̂<sub>h=5</sub> by φ̂<sub>2</sub>·8 ≈ 2.4, giving squared errors "
        f"{f(E[3],0)} and {f(E[4],1)}. From h = 6 onwards errors are normal again, because an AR(2) only remembers two lags. The prediction "
        f"interval missed the true value at h = 3 in 100% and at h = 4 in {f(e['E_test_outlier_outside'][3]*100,0)}% of the repetitions. One "
        "bad observation therefore spoils p + 1 forecasts in an AR(p) model."),
      P("6. Conclusions", h2),
      P("(1) When the model is correct and the training data are adequate (n ≈ 100 or more), an AR(2) is estimated well, its one-step "
        "forecasts reach almost the theoretical minimum error σ<super>2</super>, and Gaussian 90% intervals are well calibrated. "
        "(2) Small training sets give biased, noisy coefficients and over-confident intervals; small test sets make the accuracy estimate "
        "itself unreliable. "
        "(3) Too few lags cause bias and too many cause variance. Training error always rewards complexity, so the order must be chosen "
        "with validation data or an information criterion, and the danger of over-fitting grows with the ratio of parameters to observations. "
        "(4) Least squares is not robust: a few outliers flatten the dependence structure, inflate σ̂ and make intervals uselessly wide, and a "
        "single outlier in new data corrupts the following p forecasts. Checking plots, residual diagnostics and the stability of the "
        "estimates is therefore as important as the forecasting formula itself.")]

S += [PageBreak(), P("Appendix: Python code", h2),
      P("Two scripts reproduce every number and figure: <i>ar2_assignment.py</i> (Parts 1–4) and <i>experiments.py</i> (Part 5). "
        "Python 3, numpy 2.5, scipy 1.18, statsmodels 0.15, matplotlib.")]
for fn in ["ar2_assignment.py", "experiments.py"]:
    S += [P(f"<b>{fn}</b>"), Preformatted(open(fn).read(), code), Spacer(1, 8)]

def page(c, d):
    c.saveState(); c.setFont("Serif", 7.5)
    c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"{d.page}"); c.restoreState()

doc = SimpleDocTemplate("Additional_assignment_AR2.pdf", pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                        title="ISM-E1005 Additional Assignment - AR(2)", author="")
doc.build(S, onFirstPage=page, onLaterPages=page)
print("built")
