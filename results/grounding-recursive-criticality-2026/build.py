"""Numbers and figures for the grounding study (revised). Run: python3 build.py
Writes fig/*.pdf and numbers.tex (LaTeX macros for every number quoted in the text)."""
import numpy as np, matplotlib, json
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 8,
    "axes.linewidth": 0.6, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 5, "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.pad_inches": 0.02, "axes.grid": False,
})
INK, INK2, MUTE, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#cfcec9"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
W = 5.5
ln = np.log
rng = np.random.default_rng(1)
N = 500_000
q = lambda a: np.percentile(a, [5, 50, 95])
def logn(med, p95): return med * np.exp(rng.normal(0, ln(p95 / med) / 1.645, N))
def logu(lo, hi): return np.exp(rng.uniform(ln(lo), ln(hi), N))
M = {}                                     # macros
def put(name, arr, d=2):
    lo, md, hi = q(arr); M[name] = f"{md:.{d}f}"; M[name + "Lo"] = f"{lo:.{d}f}"; M[name + "Hi"] = f"{hi:.{d}f}"

# ------------------------------------------------------------------ data
PPL = [("GPT-3.5", 2022.20, 0.986), ("GPT-4", 2023.20, 0.913), ("GPT-4 Turbo", 2023.87, 0.909),
       ("GPT-4o", 2024.37, 0.904), ("GPT-4.5", 2025.12, 0.876), ("GPT-4.1", 2025.29, 0.902),
       ("GPT-5", 2025.62, 0.893), ("GPT-5.2", 2025.95, 0.888), ("GPT-5.3-Codex", 2026.12, 0.871),
       ("GPT-5.5", 2026.29, 0.848), ("GPT-5.6 Sol", 2026.54, 0.828), ("GPT-6 Astra", 2026.71, 0.783),
       ("GPT-6.2 Astra", 2026.87, 0.761)]
INTERNAL = (2026.87, 0.732)
P = {n: (t, l) for n, t, l in PPL}
rate = lambda a, b: ln(P[a][1] / P[b][1]) / (P[b][0] - P[a][0])
pre, y26 = rate("GPT-4", "GPT-5.2"), rate("GPT-5.2", "GPT-6.2 Astra")
h1, h2 = rate("GPT-5.2", "GPT-5.6 Sol"), rate("GPT-5.6 Sol", "GPT-6.2 Astra")
cad_pre = (P["GPT-5.2"][0] - P["GPT-4"][0]) / 6
cad_26 = (P["GPT-6.2 Astra"][0] - P["GPT-5.2"][0]) / 5
lead = (P["GPT-6.2 Astra"][1] - INTERNAL[1]) / ((P["GPT-5.2"][1] - P["GPT-6.2 Astra"][1]) / (P["GPT-6.2 Astra"][0] - P["GPT-5.2"][0]))
M.update(lossPre=f"{pre:.3f}", lossNow=f"{y26:.3f}", lossRatio=f"{y26/pre:.0f}", lossHalf=f"{h2/h1:.1f}",
         cadPre=f"{cad_pre:.2f}", cadNow=f"{cad_26:.2f}", leadMonths=f"{lead*12:.1f}",
         effCompute=f"{np.exp(ln(0.888/0.761)/0.05):.0f}")

# ------------------------------------------------------------------ pace multiples from published fits
v0 = ln(2) / (8 / 12)                       # training compute for fixed performance halves every 8 months (Ho et al. 2024)
alpha = rng.uniform(0.035, 0.07, N); dlnC = rng.uniform(1.0, 1.9, N)
k_loss = (y26 / alpha - dlnC) / v0          # OpenAI loss converted to cost efficiency
# Google DeepMind index: slope 0.091/month [0.071, 0.108] before 1 Apr 2026, 0.118 [0.053, 0.171] after
k_gdm = rng.normal(0.118, (0.171 - 0.053) / 3.92, N) / rng.normal(0.091, (0.108 - 0.071) / 3.92, N)
gdm_lo, gdm_md, gdm_hi = np.percentile(k_gdm, [2.5, 50, 97.5])
TH = (105 / 110, (105 / 30.44) / 4.94, (105 / 30.44) / 2.08)   # 110 days (2.08-4.94 months) against the preceding 105 days
put("kloss", k_loss, 1)
M.update(vZero=f"{v0:.2f}", kgdm=f"{0.118/0.091:.1f}", kgdmLo=f"{gdm_lo:.1f}", kgdmHi=f"{gdm_hi:.1f}",
         PkgdmAbove=f"{100*np.mean(k_gdm>1):.0f}", gdmBound=f"{1-0.091/0.118:.2f}",
         thRatio=f"{TH[0]:.2f}", thLo=f"{TH[1]:.1f}", thHi=f"{TH[2]:.1f}")

# ------------------------------------------------------------------ Monte Carlo for Anthropic
p_el = logu(0.15, 0.6); r_cog = logu(0.4, 3.6)          # Davidson & Houlden (2025)
sig_src = p_el / r_cog                                  # hardness in the source parameterisation
sig_alt = 2 * sig_src                                   # twice the source value (labour share omitted)
k = logn(2.0, 3.0)                                      # METR: 2x, range 1.3-3x
s = rng.beta(6, 2, N)                                   # METR: about 80% of the acceleration due to AI
u_half = rng.uniform(0.25, 0.75, N)                     # share of the AI effect that comes from better models
z = np.abs(rng.normal(0, 1, N)); tau = rng.uniform(0.2, 0.4, N)
A = s * (k - 1) / k                                     # settled-pace term
def Rset(sig, u, scale):
    if scale == 0:
        # At a steady pace, attribute fraction 1-u of the AI contribution to expanding deployment.
        return u * A
    # All rising scenarios assume constant deployment and counterfactual pace.
    # Holding the sampled log pace growth constant over the lag gives v(t)/v(t-tau) = exp(mu*tau).
    mu = scale * z
    return np.exp(mu * tau) * (A + mu / (sig * v0 * k))
SETS = [("settled", "settled pace", sig_src, 1.0, 0.0),
        ("half", "settled, half wider use", sig_src, u_half, 0.0),
        ("mA", "rising, scale 0.15", sig_src, 1.0, 0.15),
        ("mB", "rising, scale 0.3", sig_src, 1.0, 0.30),
        ("mC", "rising, scale 0.6", sig_src, 1.0, 0.60),
        ("alt", "scale 0.3, hardness ×2", sig_alt, 1.0, 0.30)]
RS = {}
for key, lab, sg, u, sc in SETS:
    r = Rset(sg, u, sc); RS[key] = r; put("R" + key, r)
    M["P" + key] = f"{100*np.mean(r>1):.0f}"
    sub = r < 1
    M["Dbl" + key] = f"{100*np.mean(2*r[sub]>=1):.0f}"; M["Tpl" + key] = f"{100*np.mean(3*r[sub]>=1):.0f}"
R1, R2 = RS["settled"], RS["mB"]
put("sigma", sig_src); put("sigmaAlt", sig_alt); put("rho", sig_src * v0)
M.update(RAnth=f"{0.8*0.9/1.9:.2f}", RAnthHalf=f"{0.5*0.8*0.9/1.9:.2f}", sigSpan=f"{q(sig_src)[2]/q(sig_src)[0]:.0f}",
         needFactor=f"{1/np.median(R1):.1f}", needLo=f"{1/q(R1)[2]:.1f}", needHi=f"{1/q(R1)[0]:.1f}",
         perTenth=f"{0.1/(0.25*v0*1.9):.1f}", settleYears=f"{1/(0.25*1.18*v0):.0f}",
         settleRate=f"{0.25*1.18*v0:.2f}", settleYearsAlt=f"{1/(0.5*1.18*v0):.1f}")
# remaining model parameters under the settled reading and under the rising reading (0.3 per year)
v_now = k * v0; dlnU = logn(ln(3.9), ln(3.9) * 1.5); gain = dlnU / (0.5 * (v0 + v_now))
put("vnow", v_now); put("gain", gain)
for tag, R_ in (("S", R1), ("U", R2)):
    g = R_ * sig_src; chi = np.clip(g / gain, 0, 1)
    lam_s = v_now * sig_src * (R_ - 1) / (1 + v_now * sig_src * R_ * tau)
    put("g" + tag, g); put("chi" + tag, chi); put("lam" + tag, lam_s)

# ------------------------------------------------------------------ scenario simulation
# d ln v/dt = rho - sigma(x) v(t) + g v(t - tau) forward from November 2026, three readings of the same measurements.
T0 = 2026.85; SIG0 = 0.25; VCF = 1.18 * v0; U0 = 1.9 / 1.18
def simulate(R0, finite=False, t0=2025.0, t1=2030.0, dt=0.002, tau_=0.3, beta=2.0, H=8.0):
    rho_ = SIG0 * VCF; g = R0 * SIG0; n = int(round((t1 - t0) / dt)) + 1; t = t0 + dt * np.arange(n)
    lv = np.where(t < 2025.75, ln(VCF), ln(VCF * U0))            # measured: average multiple since October 2025
    sig = np.full(n, SIG0); dx = 0.0; lag = int(round(tau_ / dt)); i0 = int(np.searchsorted(t, T0))
    for i in range(i0 + 1, n):
        v_prev = np.exp(lv[i - 1]); v_lag = np.exp(lv[i - 1 - lag])
        if finite:
            dx += v_prev * dt; sig[i - 1] = beta / max(H - dx, 1e-3)
        lv[i] = lv[i - 1] + dt * (rho_ - sig[i - 1] * v_prev + g * v_lag)
    sig[-1] = sig[-2]
    return t, g / sig, np.exp(lv) / VCF
SIM = {"A": simulate(0.0), "B": simulate(0.4), "C": simulate(1.2), "D": simulate(1.2, finite=True)}
at = lambda t, y, T: float(np.interp(T, t, y))
tA, RA_, pA = SIM["A"]; tB, RB_, pB = SIM["B"]; tC, RC_, pC = SIM["C"]; tD, RD_, pD = SIM["D"]
post = tD > T0
M.update(uNow=f"{U0:.1f}", simAone=f"{at(tA,pA,T0+1):.2f}", simAtwo=f"{at(tA,pA,T0+2):.2f}", simAend=f"{at(tA,pA,2029.5):.1f}",
         simBend=f"{at(tB,pB,2029.5):.2f}", simBtwo=f"{at(tB,pB,T0+2):.2f}",
         simCone=f"{at(tC,pC,T0+1):.1f}", simCtwo=f"{at(tC,pC,T0+2):.1f}", simCend=f"{at(tC,pC,2029.5):.0f}",
         simCnine=f"{at(tC,pC,2029.0):.1f}",
         simDpeak=f"{pD[post].max():.1f}", simDpeakT=f"{float(tD[post][np.argmax(pD[post])]):.1f}",
         simDcross=f"{float(tD[post][np.argmax(RD_[post] < 1.0)]):.1f}", simDend=f"{at(tD,pD,2029.5):.1f}",
         simDRend=f"{at(tD,RD_,2029.5):.2f}", ratioAB=f"{at(tA,pA,T0+2)/at(tB,pB,T0+2):.2f}",
         ratioCBone=f"{at(tC,pC,T0+1)/at(tB,pB,T0+1):.2f}")

# Time for the constant-hardness R=1.2 trajectory to double its own starting pace.
double_pace = 2 * at(tC, pC, T0)
crossing = np.flatnonzero((tC > T0) & (pC >= double_pace))[0]
bracket = slice(crossing - 1, crossing + 1)
double_years = np.interp(double_pace, pC[bracket], tC[bracket]) - T0

# Compare paces two years after the same initial history, in units of the input-driven pace.
t_below, _, pace_below = simulate(0.95)
t_above, _, pace_above = simulate(1.05)
below_two = at(t_below, pace_below, T0 + 2)
above_two = at(t_above, pace_above, T0 + 2)
M.update(simCdoubleYears=f"{double_years:.1f}", simNearBelowTwo=f"{below_two:.2f}",
         simNearAboveTwo=f"{above_two:.2f}", simNearGapPct=f"{100 * (above_two / below_two - 1):.0f}")

# ------------------------------------------------------------------ numerical check of the exact estimator (Appendix B)
def check_run(g, sigma, eta_fn, rho=0.3, tau_=0.3, T=6.0, dt=0.0005):
    n = int(T / dt) + 1; t = dt * np.arange(n); lag = int(round(tau_ / dt)); vs = rho / sigma
    x = np.zeros(n); xc = np.zeros(n); v = np.zeros(n); vc = np.zeros(n); dep = 0.0
    for i in range(n):
        xl = x[i - lag] if i >= lag else vs * (t[i] - tau_)          # history at the steady pace
        dep += eta_fn(t[i]) * dt; lnr = ln(vs) + rho * t[i]
        v[i] = np.exp(lnr - sigma * x[i] + g * (xl + vs * tau_) + dep); vc[i] = np.exp(lnr - sigma * xc[i])
        if i + 1 < n: x[i + 1] = x[i] + v[i] * dt; xc[i + 1] = xc[i] + vc[i] * dt
    def exact(T_):
        i = int(T_ / dt); m = (ln(v[i + 1]) - ln(v[i - 1])) / (2 * dt); mc = (ln(vc[i + 1]) - ln(vc[i - 1])) / (2 * dt)
        return v[i] / v[i - lag] * (1 - vc[i] / v[i] + (m - mc - eta_fn(t[i])) / (sigma * v[i]))
    settled = lambda T_: 1 - vc[int(T_ / dt)] / v[int(T_ / dt)]
    return exact, settled
ramp = lambda t: 0.4 if 1 < t < 2 else 0.0
ex_sup, st_sup = check_run(0.30, 0.25, lambda t: 0.0)
ex_dep, st_dep = check_run(0.00, 0.25, ramp)
ex_mix, st_mix = check_run(0.10, 0.25, ramp)
err = max(abs(ex_sup(T_) - 1.2) for T_ in (1.5, 3, 5)) + max(abs(ex_dep(T_)) for T_ in (1.5, 3, 5)) + max(abs(ex_mix(T_) - 0.4) for T_ in (1.5, 3, 5))
assert err < 5e-3, err
M.update(chkSupA=f"{st_sup(1.5):.2f}", chkSupC=f"{st_sup(5):.2f}", chkDep=f"{st_dep(3):.2f}")

with open("numbers.tex", "w") as fh:
    for k_, v_ in M.items(): fh.write(f"\\newcommand{{\\val{k_}}}{{{v_}}}\n")
json.dump(M, open("numbers.json", "w"), indent=1)
print(json.dumps(M, indent=1))

# ================================================================== figures
RL = r"$\mathcal{R}_{\mathrm{AI}}$"
def panel(ax, letter, title, **kw):
    ax.set_title(f"{letter}  {title}", color=INK, **kw)
def hgrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

# ---- Fig 1b: response to a one-off gain (v sigma = 0.5 per year, delay 0.3 years)
def response(Rv, vs=0.5, tau_=0.3, T=6.0, dt=0.002):
    n = int(T / dt) + 1; xi = np.zeros(n); xi[0] = 1.0; lag = int(round(tau_ / dt))
    for i in range(1, n):
        xl = xi[i - 1 - lag] if i - 1 - lag >= 0 else 0.0
        xi[i] = xi[i - 1] + dt * (-vs * xi[i - 1] + vs * Rv * xl)
    return dt * np.arange(n), xi
fig = plt.figure(figsize=(2.4, 1.5)); ax = fig.add_axes([0.155, 0.27, 0.50, 0.70])
ends = {}
for Rv, col in ((1.5, ORANGE), (1.0, MUTE), (0.5, BLUE)):
    t, xi = response(Rv); ax.plot(t, xi, color=col, lw=1.6, solid_capstyle="round"); ends[Rv] = xi[-1]
tr = ax.get_yaxis_transform()
for Rv, word in ((1.5, "compounds"), (1.0, "persists"), (0.5, "fades")):
    ax.text(1.05, {1.5: ends[1.5] - 0.1, 1.0: ends[1.0] + 0.12, 0.5: ends[0.5] - 0.12}[Rv], RL + f" = {Rv:g}\n{word}", color=INK, fontsize=7.5, ha="left", va="center", transform=tr, linespacing=1.1)
M_dip = float(response(1.5)[1][int(0.3 / 0.002)])
ax.set_xlim(0, 6); ax.set_ylim(0, 3.0); ax.set_yticks([0, 1, 2, 3]); ax.set_xticks([0, 2, 4, 6]); hgrid(ax)
ax.set_xlabel("Years after a one-off gain"); ax.set_ylabel("Size of the gain")
fig.savefig("fig/fig1b.pdf"); plt.close(fig)

# ---- Fig 2: pace
H = 1.58; fig = plt.figure(figsize=(W, H)); b0 = 0.42 / H; h0 = 1 - b0 - 0.25 / H
a1 = fig.add_axes([0.085, b0, 0.335, h0]); a2 = fig.add_axes([0.735, b0, 0.205, h0])
ts = [p[1] for p in PPL]; ls = [p[2] for p in PPL]
a1.axvspan(2025.95, 2027.05, color=ORANGE, alpha=0.08, lw=0)
a1.plot(ts, ls, color=BLUE, lw=1.4, zorder=2, solid_joinstyle="round")
a1.plot(ts, ls, "o", ms=4.0, mfc=BLUE, mec="white", mew=0.9, zorder=3)
a1.plot([INTERNAL[0]], [INTERNAL[1]], "s", ms=3.8, mfc="white", mec=BLUE, mew=1.2, zorder=3)
for nm, dx, dy, ha in (("GPT-3.5", 0.12, 0.004, "left"), ("GPT-4", -0.06, -0.022, "right"), ("GPT-4.5", 0.0, -0.022, "center"),
                       ("GPT-6.2 Astra", -0.14, -0.002, "right")):
    a1.text(P[nm][0] + dx, P[nm][1] + dy, nm, fontsize=7, color=INK2, ha=ha, va="center")
a1.text(INTERNAL[0] - 0.14, INTERNAL[1] - 0.006, "internal model", fontsize=7, color=INK2, ha="right", va="center")
a1.text(2024.55, 0.953, "2023–25\nloss falls 1% a year", fontsize=7.5, color=INK, ha="center", va="center", linespacing=1.1)
a1.text(2026.50, 0.953, "2026\n17% a year", fontsize=7.5, color=INK, ha="center", va="center", linespacing=1.1)
a1.set_xlim(2022, 2027.05); a1.set_ylim(0.70, 1.0); a1.set_xticks(range(2022, 2028)); hgrid(a1)
a1.set_ylabel("Base-model log-perplexity"); a1.set_xlabel("Release or evaluation date")
panel(a1, "a", "OpenAI pretraining loss")
kl_lo, kl_md, kl_hi = q(k_loss)
rows = [("Anthropic internal models", 1.9, 1.5, 2.8, True),
        ("All developers pooled", 1.4, None, None, False),
        ("Google DeepMind internal index", 0.118 / 0.091, gdm_lo, gdm_hi, False),
        ("Public time horizons", TH[0], TH[1], TH[2], False),
        ("OpenAI loss, converted to cost", kl_md, kl_lo, kl_hi, False)]
a2.axvline(1, color=INK2, lw=0.8)
for i, (lab, md, lo, hi, solid) in enumerate(rows):
    y = len(rows) - 1 - i
    if i == 0: a2.plot([1.1, 2.9], [y, y], color=MUTE, lw=0.7, solid_capstyle="butt", zorder=1)
    if lo is not None: a2.plot([lo, hi], [y, y], color=BLUE, lw=1.6, solid_capstyle="round", zorder=2)
    a2.plot([md], [y], "o", ms=5, mfc=BLUE if solid else "white", mec="white" if solid else BLUE, mew=0.9 if solid else 1.2, zorder=3)
    a2.text(1.035, y, f"{md:.1f}×" if abs(md - 0.95) > 0.03 else "0.95×", fontsize=7.5, color=INK, va="center", ha="left", transform=a2.get_yaxis_transform())
a2.set_yticks(range(len(rows))); a2.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.5, color=INK)
a2.tick_params(axis="y", length=0, pad=5); a2.set_xlim(0.4, 3.5); a2.set_ylim(-0.6, len(rows) - 0.4)
a2.set_xticks([1, 2, 3]); a2.set_xticklabels(["1×", "2×", "3×"])
a2.xaxis.grid(True, color=GRID, lw=0.6); a2.set_axisbelow(True); a2.spines["left"].set_visible(False)
a2.set_xlabel("Pace relative to earlier trend"); a2.set_title("b  Pace multiple by measure", color=INK, x=-1.22)
fig.savefig("fig/fig2.pdf"); plt.close(fig)

# ---- Fig 3: participation and task-level benefit
H = 1.58; fig = plt.figure(figsize=(W, H)); b0 = 0.42 / H; h0 = 1 - b0 - 0.25 / H
a1 = fig.add_axes([0.075, b0, 0.335, h0]); a2 = fig.add_axes([0.735, b0, 0.20, h0])
mo = lambda m_: 2026 + (m_ - 0.5) / 12
ser = [([mo(3), mo(10)], [23, 46], BLUE, "-", "OpenAI, 2–4 h tasks unaided"),
       ([mo(3), mo(10)], [13, 35], BLUE, (0, (4, 2)), "OpenAI, 4–8 h tasks unaided"),
       ([mo(2), mo(8)], [0.8, 26], ORANGE, "-", "Anthropic, tasks led by Claude"),
       ([mo(4), mo(9)], [7.5, 11.9], AQUA, "-", "Google DeepMind, delegated changes")]
for xs, ys, col, st, lab in ser:
    a1.plot(xs, ys, color=col, lw=1.6, ls=st, solid_capstyle="round", label=lab)
    a1.plot(xs, ys, "o", ms=4.4, mfc=col, mec="white", mew=0.9, zorder=3, clip_on=False)
a1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.04), handlelength=2.1, labelspacing=0.18, borderpad=0.1, fontsize=7, labelcolor=INK)
a1.set_xlim(2026.0, 2026.84); a1.set_ylim(0, 98); a1.set_yticks([0, 20, 40, 60])
a1.set_xticks([mo(1), mo(4), mo(7), mo(10)]); a1.set_xticklabels(["Jan", "Apr", "Jul", "Oct"]); hgrid(a1)
a1.set_ylabel("Share of tasks (%)"); a1.set_xlabel("2026")
panel(a1, "a", "AI participation in research")
bars = [("Self-reported uplift, Anthropic", 12, BLUE, "12×"), ("Output against no agents, OpenAI", 3, BLUE, "3×"),
        ("Experiments per researcher", 1.68, BLUE, "1.7×"), ("Measured pace, Anthropic", 1.9, ORANGE, "1.9×"),
        ("Measured pace, Google DeepMind", 0.118 / 0.091, ORANGE, "1.3×")]
for i, (lab, val, col, txt) in enumerate(bars):
    y = len(bars) - 1 - i
    a2.barh(y, val - 1, left=1, height=0.5, color=col, lw=0)
    a2.text(val * 1.10, y, txt, fontsize=7.5, color=INK, va="center")
a2.set_xscale("log"); a2.set_xlim(1, 24); a2.set_xticks([1, 2, 4, 8, 16]); a2.set_xticklabels(["1×", "2×", "4×", "8×", "16×"])
a2.minorticks_off(); a2.set_yticks(range(len(bars))); a2.set_yticklabels([b[0] for b in bars][::-1], fontsize=7.5, color=INK)
a2.tick_params(axis="y", length=0, pad=5); a2.set_ylim(-0.55, len(bars) - 0.45)
a2.xaxis.grid(True, color=GRID, lw=0.6); a2.set_axisbelow(True)
a2.set_xlabel("Multiple of the baseline"); a2.set_title("b  Reported benefit and measured pace", color=INK, x=-1.30)
fig.savefig("fig/fig3.pdf"); plt.close(fig)

# ---- Fig 4: what the measurements imply
H = 1.66; fig = plt.figure(figsize=(W, H)); b0 = 0.42 / H; h0 = 1 - b0 - 0.25 / H
a1 = fig.add_axes([0.118, b0, 0.262, h0]); a2 = fig.add_axes([0.70, b0, 0.205, h0])
base, tot = 1.18, 1.9
splits = [("all", 1.0), ("half", 0.5), ("none", 0.0)]
for i, (lab, u) in enumerate(splits):
    y = 2 - i; cut = base + u * (tot - base)
    a1.barh(y, base - 0.012, left=0, height=0.52, color=NEUTRAL, lw=0)
    if u > 0: a1.barh(y, cut - base - (0.012 if u < 1 else 0), left=base, height=0.52, color=ORANGE, lw=0)
    if u < 1: a1.barh(y, tot - cut, left=cut, height=0.52, color=BLUE, lw=0)
    a1.text(tot + 0.07, y, RL + f" = {u*(tot-base)/tot:.2f}" if u > 0 else RL + " = 0", fontsize=7.5, color=INK, va="center", ha="left")
for x0, x1, lab, ha in ((0, base, "pace without AI", "center"), (base, tot, "due to AI", "center")):
    a1.plot([x0 + 0.02, x1 - 0.02], [2.48, 2.48], color=INK2, lw=0.6)
    a1.text(0.5 * (x0 + x1), 2.56, lab, fontsize=7, color=INK, ha=ha, va="bottom")
for xx, col, lab in ((0.02, ORANGE, "better models"), (1.22, BLUE, "wider use")):
    a1.barh(-0.82, 0.12, left=xx, height=0.26, color=col, lw=0, clip_on=False)
    a1.text(xx + 0.17, -0.82, lab, fontsize=7, color=INK, va="center", ha="left")
a1.set_xlim(0, 2.0); a1.set_ylim(-1.1, 3.0); a1.set_xticks([0, 1, 1.9]); a1.set_xticklabels(["0", "1×", "1.9×"])
a1.set_yticks([2, 1, 0]); a1.set_yticklabels([s_[0] for s_ in splits], fontsize=7.5, color=INK); a1.tick_params(axis="y", length=0, pad=4)
a1.spines["left"].set_visible(False)
a1.text(-0.035, 2.56, "better models", fontsize=7, color=INK2, ha="right", va="bottom", transform=a1.get_yaxis_transform())
a1.set_xlabel("Pace relative to pace before October 2025")
a1.set_title("a  Settled pace at Anthropic", color=INK, x=-0.42)
a2.axvline(1, color=ORANGE, lw=1.0)
for i, (key, lab, *_rest) in enumerate(SETS):
    y = len(SETS) - 1 - i; lo, md, hi = q(RS[key])
    a2.plot([max(lo, 0.05), min(hi, 8)], [y, y], color=BLUE, lw=1.6, solid_capstyle="round")
    a2.plot([md], [y], "o", ms=5, mfc=BLUE, mec="white", mew=0.9, zorder=3)
    a2.text(1.06, y, f"{100*np.mean(RS[key]>1):.0f}%", fontsize=7.5, color=INK, va="center", ha="left", transform=a2.get_yaxis_transform())
a2.text(1.06, len(SETS) - 0.28, "above 1", fontsize=7, color=INK2, va="bottom", ha="left", transform=a2.get_yaxis_transform())
a2.set_xscale("log"); a2.set_xlim(0.05, 8); a2.set_xticks([0.1, 0.3, 1, 3]); a2.set_xticklabels(["0.1", "0.3", "1", "3"]); a2.minorticks_off()
a2.set_yticks(range(len(SETS))); a2.set_yticklabels([s_[1] for s_ in SETS][::-1], fontsize=7.5, color=INK)
a2.tick_params(axis="y", length=0, pad=5); a2.set_ylim(-0.6, len(SETS) - 0.4)
a2.xaxis.grid(True, color=GRID, lw=0.6); a2.set_axisbelow(True); a2.spines["left"].set_visible(False)
a2.set_xlabel("Reproduction number " + RL); a2.set_title("b  Estimate under each assumption", color=INK, x=-0.98)
fig.savefig("fig/fig4.pdf"); plt.close(fig)

# ---- Fig 5: three readings
H = 1.5; fig = plt.figure(figsize=(W, H)); b0 = 0.27 / H; h0 = 1 - b0 - 0.25 / H
a1 = fig.add_axes([0.072, b0, 0.265, h0]); a2 = fig.add_axes([0.555, b0, 0.265, h0])
STY = {"A": (BLUE, "-"), "B": (AQUA, "-"), "C": (ORANGE, "-"), "D": (ORANGE, (0, (3, 2)))}
for ax, j in ((a1, 1), (a2, 2)):
    ax.axvspan(T0, 2030, color="#f4f3f0", lw=0)
    for sc in "DCBA":
        t = SIM[sc][0]; y = SIM[sc][j]; sel = (t >= T0) & (t <= 2029.5)
        ax.plot(t[sel], y[sel], color=STY[sc][0], lw=1.6, ls=STY[sc][1], solid_capstyle="round")
    ax.set_xlim(2025.5, 2029.5); ax.set_xticks([2026, 2027, 2028, 2029]); hgrid(ax)
a1.axhline(1, color=INK, lw=0.7); a1.set_ylim(-0.08, 1.6); a1.set_yticks([0, 0.5, 1, 1.5]); a1.set_yticklabels(["0", "0.5", "1", "1.5"])
a1.set_ylabel(RL); panel(a1, "a", "Reproduction number assumed")
a1.text(2025.58, 1.03, "threshold", fontsize=7, color=INK, ha="left", va="bottom")
tr1 = a1.get_yaxis_transform()
for yv, lab in ((1.2, "supercritical"), (0.24, "finite frontier"), (0.43, "subcritical"), (0.0, "wider use only")):
    a1.text(1.04, yv, lab, fontsize=7, color=INK, ha="left", va="center", transform=tr1)
th = SIM["A"][0]; hist = (th >= 2025.5) & (th <= T0)
a2.plot(th[hist], SIM["A"][2][hist], color=INK2, lw=1.2, solid_capstyle="butt")
a2.plot([T0], [U0], "o", ms=4.6, mfc=INK, mec="white", mew=0.9, zorder=5)
a2.set_yscale("log"); a2.set_ylim(0.8, 6); a2.set_yticks([1, 2, 4]); a2.set_yticklabels(["1×", "2×", "4×"]); a2.minorticks_off()
a2.set_ylabel("Pace over\ninput-driven pace", linespacing=1.1); panel(a2, "b", "Pace of progress")
tr2 = a2.get_yaxis_transform()
for yv, lab in ((at(tC, pC, 2029.5), "supercritical"), (1.74, "subcritical"), (1.42, "finite frontier"), (1.16, "wider use only")):
    a2.text(1.04, yv, lab, fontsize=7, color=INK, ha="left", va="center", transform=tr2)
a2.text(2025.62, 1.72, "measured\naverage", fontsize=7, color=INK2, ha="left", va="bottom", linespacing=1.1)
fig.savefig("fig/fig5.pdf"); plt.close(fig)
open("numbers.tex", "a").write(f"\\newcommand{{\\valdip}}{{{M_dip:.2f}}}\n")
print("figures written")
