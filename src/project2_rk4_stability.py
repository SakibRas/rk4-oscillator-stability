import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ==============================================================================
# Project 2: Stability, Convergence, and Energy Drift in a Harmonic Oscillator
# Methods: Explicit Euler, Symplectic Euler (kick-drift), Classical RK4
# ODE: q' = p,  p' = -omega^2 * q   (omega = 1.0, q0 = 1.0, p0 = 0.0)
# Exact: q(t) = cos(omega*t), p(t) = -omega*sin(omega*t), H0 = 0.5
# ==============================================================================

OMEGA = 1.0
Q0, P0 = 1.0, 0.0
H0 = 0.5 * (P0**2 + (OMEGA * Q0)**2)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def exact_solution(t, omega=OMEGA):
    return np.cos(omega * t), -omega * np.sin(omega * t)


def hamiltonian(q, p, omega=OMEGA):
    return 0.5 * (p**2 + (omega * q)**2)


def rhs(q, p, omega=OMEGA):
    return p, -(omega**2) * q


def solve_explicit_euler(h, n_steps, q0=Q0, p0=P0, omega=OMEGA):
    q = np.empty(n_steps + 1, dtype=np.float64)
    p = np.empty(n_steps + 1, dtype=np.float64)
    q[0], p[0] = q0, p0
    for n in range(n_steps):
        dq, dp = rhs(q[n], p[n], omega)
        q[n + 1] = q[n] + h * dq
        p[n + 1] = p[n] + h * dp
    return q, p


def solve_symplectic_euler(h, n_steps, q0=Q0, p0=P0, omega=OMEGA):
    # Kick-drift symplectic Euler (velocity first, then position)
    q = np.empty(n_steps + 1, dtype=np.float64)
    p = np.empty(n_steps + 1, dtype=np.float64)
    q[0], p[0] = q0, p0
    for n in range(n_steps):
        p[n + 1] = p[n] - h * (omega**2) * q[n]
        q[n + 1] = q[n] + h * p[n + 1]
    return q, p


def solve_rk4(h, n_steps, q0=Q0, p0=P0, omega=OMEGA):
    q = np.empty(n_steps + 1, dtype=np.float64)
    p = np.empty(n_steps + 1, dtype=np.float64)
    q[0], p[0] = q0, p0
    for n in range(n_steps):
        qn, pn = q[n], p[n]
        k1q, k1p = rhs(qn, pn, omega)
        k2q, k2p = rhs(qn + 0.5 * h * k1q, pn + 0.5 * h * k1p, omega)
        k3q, k3p = rhs(qn + 0.5 * h * k2q, pn + 0.5 * h * k2p, omega)
        k4q, k4p = rhs(qn + h * k3q, pn + h * k3p, omega)
        q[n + 1] = qn + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        p[n + 1] = pn + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
    return q, p


def rk4_amp_factor(z):
    return 1.0 + z + (z**2) / 2.0 + (z**3) / 6.0 + (z**4) / 24.0


# 1. Convergence study at fixed T = 10.0
T_conv = 10.0
step_counts = np.array([50, 100, 200, 400, 800, 1600])
hs_conv = T_conv / step_counts
q_exact_T, p_exact_T = exact_solution(T_conv)

err_ee = np.empty(len(step_counts))
err_se = np.empty(len(step_counts))
err_rk4 = np.empty(len(step_counts))

for idx, (h, N) in enumerate(zip(hs_conv, step_counts)):
    qe, pe = solve_explicit_euler(h, N)
    qs, ps = solve_symplectic_euler(h, N)
    qr, pr = solve_rk4(h, N)
    err_ee[idx] = np.hypot(qe[-1] - q_exact_T, pe[-1] - p_exact_T)
    err_se[idx] = np.hypot(qs[-1] - q_exact_T, ps[-1] - p_exact_T)
    err_rk4[idx] = np.hypot(qr[-1] - q_exact_T, pr[-1] - p_exact_T)

slope_ee = np.polyfit(np.log10(hs_conv), np.log10(err_ee), 1)[0]
slope_se = np.polyfit(np.log10(hs_conv), np.log10(err_se), 1)[0]
slope_rk4 = np.polyfit(np.log10(hs_conv), np.log10(err_rk4), 1)[0]
slope_ee_fine = np.polyfit(np.log10(hs_conv[-3:]), np.log10(err_ee[-3:]), 1)[0]
slope_se_fine = np.polyfit(np.log10(hs_conv[-3:]), np.log10(err_se[-3:]), 1)[0]

print("=== 1. CONVERGENCE STUDY (T = 10.0, omega = 1.0) ===")
for h, N, e1, e2, e3 in zip(hs_conv, step_counts, err_ee, err_se, err_rk4):
    print(f"N={N:4d} | h={h:.5f} | EE={e1:.3e} | SE={e2:.3e} | RK4={e3:.3e}")
print(f"All-point slope : EE={slope_ee:.4f} | SE={slope_se:.4f} | RK4={slope_rk4:.4f}")
print(f"Finest-3 slope  : EE={slope_ee_fine:.4f} | SE={slope_se_fine:.4f}")

# 2. Long-time energy conservation & phase space (50 periods, h ≈ 0.200)
n_periods = 50
T_long = n_periods * 2.0 * np.pi / OMEGA
N_long = 1571
h_long = T_long / N_long
t_long = np.linspace(0.0, T_long, N_long + 1)

qe_l, pe_l = solve_explicit_euler(h_long, N_long)
qs_l, ps_l = solve_symplectic_euler(h_long, N_long)
qr_l, pr_l = solve_rk4(h_long, N_long)

He_rel = (hamiltonian(qe_l, pe_l) - H0) / H0
Hs_rel = (hamiltonian(qs_l, ps_l) - H0) / H0
Hr_rel = (hamiltonian(qr_l, pr_l) - H0) / H0

R_long = abs(rk4_amp_factor(1j * OMEGA * h_long))
H_tilde_se = 0.5 * (ps_l**2 + (OMEGA * qs_l)**2 - h_long * (OMEGA**2) * qs_l * ps_l)
se_min_th = 1.0 / (1.0 + 0.5 * OMEGA * h_long) - 1.0
se_max_th = 1.0 / (1.0 - 0.5 * OMEGA * h_long) - 1.0

print("\n=== 2. LONG-TIME ENERGY DRIFT (50 periods, T = 100*pi) ===")
print(f"N = {N_long} | h = {h_long:.6f} | H0 = {H0:.6f}")
print(f"EE  final dH/H0 = {He_rel[-1]:+.4e} ({He_rel[-1]*100:+.4e}%)")
print(f"SE  final dH/H0 = {Hs_rel[-1]:+.4e} | min/max = [{Hs_rel.min():+.4e}, {Hs_rel.max():+.4e}]")
print(f"SE  theory band = [{se_min_th:+.4e}, {se_max_th:+.4e}]")
print(f"SE  max |H_tilde - H_tilde0| = {np.max(np.abs(H_tilde_se - H_tilde_se[0])):.3e}")
print(f"RK4 final dH/H0 = {Hr_rel[-1]:+.4e} ({Hr_rel[-1]*100:+.4f}%) | theory = {R_long**(2*N_long)-1:+.4e}")
print(f"RK4 |R(ih)|     = {R_long:.12f}")

# 3. Linear absolute stability limits & empirical RK4 threshold test
roots_rk4 = np.roots([1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 0.0])
real_roots = roots_rk4[(np.abs(roots_rk4.imag) < 1e-10) & (roots_rk4.real < -1e-6)].real
rk4_real_limit = float(np.min(real_roots))
rk4_imag_limit = float(2.0 * np.sqrt(2.0))

print("\n=== 3. STABILITY LIMITS & EMPIRICAL THRESHOLD (N = 60) ===")
print(f"SE  imag-axis limit : omega*h < 2.000000 (strictly for bounded orbits)")
print(f"RK4 real-axis limit : {rk4_real_limit:.6f}")
print(f"RK4 imag-axis limit : +/-{rk4_imag_limit:.6f} (2*sqrt(2))")

N_thr = 60
for h_test in [2.80, rk4_imag_limit, 2.85]:
    qt, pt = solve_rk4(h_test, N_thr)
    rad = np.hypot(qt, pt / OMEGA)
    R_mag = abs(rk4_amp_factor(1j * OMEGA * h_test))
    print(f"h={h_test:.6f} | |R(ih)|={R_mag:.8f} | r({N_thr})={rad[-1]:.6f} | theory={R_mag**N_thr:.6f}")

# --- Figure 1: Convergence Order & Trajectory Comparison ---
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)

axes[0].loglog(hs_conv, err_ee, "o-", color="#1f77b4", label=f"Explicit Euler (slope = {slope_ee:.2f})")
axes[0].loglog(hs_conv, err_se, "s-", color="#ff7f0e", label=f"Symplectic Euler (slope = {slope_se:.2f})")
axes[0].loglog(hs_conv, err_rk4, "^-", color="#2ca02c", label=f"Classical RK4 (slope = {slope_rk4:.2f})")
ref_h = np.array([hs_conv[-1], hs_conv[0]])
axes[0].loglog(ref_h, 0.7 * err_ee[-1] * (ref_h / hs_conv[-1])**1, "k--", alpha=0.5, label=r"$\mathcal{O}(h)$ ref.")
axes[0].loglog(ref_h, 0.4 * err_rk4[-1] * (ref_h / hs_conv[-1])**4, "k:", alpha=0.6, label=r"$\mathcal{O}(h^4)$ ref.")
axes[0].set_xlabel("Step size $h$")
axes[0].set_ylabel(r"Final Euclidean error $\|(q_N, p_N) - (q(T), p(T))\|_2$")
axes[0].set_title(r"Global Error Convergence at $T = 10.0$")
axes[0].grid(True, which="both", alpha=0.3)
axes[0].legend(fontsize=8, loc="upper left")

h_demo, N_demo = 0.25, 100
t_demo = np.linspace(0.0, h_demo * N_demo, N_demo + 1)
t_fine = np.linspace(0.0, h_demo * N_demo, 1000)
q_fine, _ = exact_solution(t_fine)
qe_d, _ = solve_explicit_euler(h_demo, N_demo)
qs_d, _ = solve_symplectic_euler(h_demo, N_demo)
qr_d, _ = solve_rk4(h_demo, N_demo)

axes[1].plot(t_fine, q_fine, "k-", lw=1.2, alpha=0.65, label="Exact")
axes[1].plot(t_demo, qe_d, "--", color="#1f77b4", lw=1.1, label="Explicit Euler (clipped)")
axes[1].plot(t_demo, qs_d, "-.", color="#ff7f0e", lw=1.1, label="Symplectic Euler")
axes[1].plot(t_demo, qr_d, ":", color="#2ca02c", lw=1.8, label="Classical RK4")
axes[1].set_xlabel("Time $t$")
axes[1].set_ylabel("Position $q(t)$")
axes[1].set_title(r"Trajectory Comparison ($h = 0.25$, $\omega = 1.0$)")
axes[1].set_ylim(-5.5, 5.5)
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_convergence_order.png"), dpi=200)
plt.close(fig)

# --- Figure 2: Long-Time Energy Drift & Phase Portrait ---
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)

periods = t_long / (2.0 * np.pi)
axes[0].plot(periods, Hs_rel * 100.0, lw=0.85, alpha=0.85, color="#ff7f0e", label="Symplectic Euler (bounded)")
axes[0].plot(periods, Hr_rel * 100.0, lw=1.8, color="#2ca02c", label=f"Classical RK4 (end: {Hr_rel[-1]*100:+.3f}%)")
axes[0].axhline(0.0, color="k", lw=0.7, ls="--", alpha=0.5)
axes[0].set_xlabel(r"Oscillation periods ($t / 2\pi$)")
axes[0].set_ylabel(r"Relative energy error $(H(t) - H_0) / H_0$ (%)")
axes[0].set_title(r"Energy Error over 50 Periods ($h \approx 0.200$)")
axes[0].set_ylim(-14.5, 16.5)
axes[0].text(
    0.03, 0.04,
    f"Explicit Euler omitted: hits {He_rel[-1]*100:+.2e}%",
    transform=axes[0].transAxes, fontsize=7.6,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.92),
)
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=8, loc="upper left")

theta = np.linspace(0.0, 2.0 * np.pi, 400)
axes[1].plot(np.cos(theta), -np.sin(theta), "k-", lw=1.5, label="Exact circle ($H = 0.5$)")
axes[1].plot(qe_l[:44], pe_l[:44], "--", lw=1.2, color="#1f77b4", label="Explicit Euler (first 44 steps)")
axes[1].plot(qs_l, ps_l, ".", ms=1.2, alpha=0.45, color="#ff7f0e", label="Symplectic Euler (all 1571 steps)")
axes[1].plot(qr_l, pr_l, "-", lw=0.8, alpha=0.8, color="#2ca02c", label="Classical RK4 (all 1571 steps)")
axes[1].set_xlabel("Position $q$")
axes[1].set_ylabel("Momentum $p$")
axes[1].set_title(r"Phase Portrait ($h \approx 0.200$, $T = 100\pi$)")
axes[1].set_aspect("equal", adjustable="box")
axes[1].set_xlim(-2.5, 2.5)
axes[1].set_ylim(-2.5, 2.5)
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=7.3, loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig2_energy_and_phase_space.png"), dpi=200)
plt.close(fig)

# --- Figure 3: Stability Regions & Empirical RK4 Threshold ---
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=150)

x = np.linspace(-3.5, 1.0, 500)
y = np.linspace(-3.5, 3.5, 500)
X, Y = np.meshgrid(x, y)
Z = X + 1j * Y

axes[0].contourf(X, Y, np.abs(rk4_amp_factor(Z)), levels=[0, 1.0], colors=["#c6dbef"], alpha=0.85)
axes[0].contour(X, Y, np.abs(rk4_amp_factor(Z)), levels=[1.0], colors=["#08519c"], linewidths=1.8)
axes[0].contourf(X, Y, np.abs(1.0 + Z), levels=[0, 1.0], colors=["#fdd0a2"], alpha=0.75)
axes[0].contour(X, Y, np.abs(1.0 + Z), levels=[1.0], colors=["#d94801"], linewidths=1.5, linestyles="--")

axes[0].axhline(0, color="k", lw=0.7, alpha=0.5)
axes[0].axvline(0, color="k", lw=0.7, alpha=0.5)
axes[0].plot([0, 0], [-rk4_imag_limit, rk4_imag_limit], "ro", ms=5,
             label=rf"RK4 imag. limit $\pm 2\sqrt{{2}} \approx \pm {rk4_imag_limit:.3f}$")
axes[0].plot([rk4_real_limit], [0], "ks", ms=5,
             label=rf"RK4 real limit $\approx {rk4_real_limit:.3f}$")
handles, _ = axes[0].get_legend_handles_labels()
handles.extend([
    Patch(facecolor="#c6dbef", edgecolor="#08519c", label=r"RK4 $|R(z)| \leq 1$"),
    Patch(facecolor="#fdd0a2", edgecolor="#d94801", ls="--", label=r"Explicit Euler $|R(z)| \leq 1$"),
])
axes[0].set_xlabel(r"$\mathrm{Re}(z) = \mathrm{Re}(\lambda h)$")
axes[0].set_ylabel(r"$\mathrm{Im}(z) = \mathrm{Im}(\lambda h)$")
axes[0].set_title(r"Linear Absolute Stability Regions $|R(z)| \leq 1$")
axes[0].set_aspect("equal", adjustable="box")
axes[0].set_xlim(-3.5, 0.8)
axes[0].set_ylim(-3.3, 3.3)
axes[0].grid(True, alpha=0.3)
axes[0].legend(handles=handles, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

steps_thr = np.arange(N_thr + 1)
for h_test, style, lbl in [
    (2.80, "g-", r"$h = 2.80$ ($|R| < 1$, decays)"),
    (rk4_imag_limit, "k--", rf"$h = 2\sqrt{{2}} \approx 2.8284$ ($|R| = 1$)"),
    (2.85, "r-", r"$h = 2.85$ ($|R| > 1$, grows)"),
]:
    qt, pt = solve_rk4(h_test, N_thr)
    axes[1].semilogy(steps_thr, np.hypot(qt, pt / OMEGA), style, lw=1.7, label=lbl)

axes[1].set_xlabel("Step index $n$")
axes[1].set_ylabel(r"Phase amplitude $r_n = \sqrt{q_n^2 + (p_n/\omega)^2}$")
axes[1].set_title(r"RK4 Empirical Test Near $\omega h = 2\sqrt{2}$ ($N = 60$)")
axes[1].grid(True, which="both", alpha=0.3)
axes[1].legend(fontsize=8, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig3_stability_regions_and_threshold.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"\nSaved 3 figures to: {FIG_DIR}")