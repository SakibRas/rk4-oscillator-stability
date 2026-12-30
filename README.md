# Stability, Convergence, and Energy Drift in a Harmonic Oscillator

Independent computational study comparing three from-scratch ODE integrators—**Explicit Euler**, **kick–drift Symplectic Euler**, and **Classical RK4**—on the undamped simple harmonic oscillator ($q' = p$, $p' = -\omega^2 q$, $\omega = 1.0$, $(q_0, p_0) = (1.0, 0.0)$, $H_0 = 0.500000$) in IEEE 754 `float64` arithmetic without `scipy.integrate`.

**[Read the full project report (PDF)](report/Project_2_RK4_Stability.pdf)**

## Key Results

### 1. Global Convergence Order ($T = 10.0$, $\omega = 1.0$)

| $N$ | Step size $h$ | Explicit Euler | Symplectic Euler | Classical RK4 |
| :---: | :---: | :---: | :---: | :---: |
| 50 | `0.20000` | `1.679e+00` | `6.743e-02` | `1.333e-04` |
| 100 | `0.10000` | `6.460e-01` | `2.998e-02` | `8.333e-06` |
| 200 | `0.05000` | `2.838e-01` | `1.423e-02` | `5.208e-07` |
| 400 | `0.02500` | `1.331e-01` | `6.950e-03` | `3.255e-08` |
| 800 | `0.01250` | `6.449e-02` | `3.437e-03` | `2.035e-09` |
| 1600 | `0.00625` | `3.174e-02` | `1.709e-03` | `1.272e-10` |
| **All-point slope** | — | **1.1341** | **1.0548** | **3.9999** |
| **Finest-3 slope ($N \ge 400$)** | — | **1.0341** | **1.0119** | — |

### 2. Long-Time Energy Drift (50 periods, $T = 100\pi$, $N = 1571$, $h = 0.199974$)

| Method | Final $\Delta H / H_0$ | Observed Range / Exact Formula | Behavior |
| :--- | :---: | :---: | :--- |
| Explicit Euler | `+5.6568e+26` (`+5.6568e+28%`) | $(1 + \omega^2 h^2)^N - 1 = +5.6568 \times 10^{26}$ | Exponential blow-up |
| Symplectic Euler | `-8.2163e-02` (`-8.2163%`) | `[-9.0898e-02, +1.1110e-01]` | Bounded; $\max\lvert\tilde{H}_n - \tilde{H}_0\rvert = 1.554 \times 10^{-15}$ |
| Classical RK4 | `-1.3874e-03` (`-0.1387%`) | $\lvert R(i\omega h)\rvert^{2N} - 1 = -1.3874 \times 10^{-3}$ | Monotonic damping ($\lvert R(i\omega h)\rvert = 0.999999558121$) |

For any fixed $h \in (0, 2\sqrt{2}/\omega)$, RK4's energy decays monotonically toward zero ($H_n/H_0 = \vert{}R(i\omega h)\vert{}^{2n} \to 0$), so the relative energy error approaches $-1$ ($-100\%$) as $T \to \infty$ rather than staying within a small fixed band around $H_0$.

### 3. Linear Stability Limits & RK4 Threshold Test ($N = 60$, $\omega = 1.0$)

- **Symplectic Euler:** strictly $0 < \omega h < 2.000000$ for bounded oscillatory orbits ($\omega h = 2$ is marginal with a defective double eigenvalue $-1$, giving linear growth for generic initial conditions such as $(1,0)$ and bounded period-2 motion only along $p_0 = \omega q_0$; $\omega h > 2$ gives $\vert{}\mu\vert{} > 1$ and exponential growth)
- **Classical RK4:** real-axis limit **`-2.785294`**, theoretical imaginary-axis boundary **`±2.828427`** ($2\sqrt{2}$), tested below, at, and above the boundary:

| Step size $h$ | $\lvert R(i\omega h)\rvert$ | Simulated $r_{60}$ | Theory $\lvert R(i\omega h)\rvert^{60}$ | Regime |
| :---: | :---: | :---: | :---: | :--- |
| `2.800000` | `0.93066728` | `0.013417` | `0.013417` | Decays |
| `2.828427` | `1.00000000` | `1.000000` | `1.000000` | Neutral boundary ($2\sqrt{2}$) |
| `2.850000` | `1.05544680` | `25.478917` | `25.478917` | Grows |

## Repository Structure

```text
rk4-oscillator-stability/
├── src/
│   └── project2_stability.py
├── figures/
│   ├── fig1_convergence_order.png
│   ├── fig2_energy_and_phase_space.png
│   └── fig3_stability_regions_and_threshold.png
├── report/
│   └── Project_2_RK4_Stability.pdf
└── README.md
```

## How to Run

```bash
pip install numpy matplotlib
python src/project2_stability.py
```

Running the script reproduces the console audit and regenerates all three figures inside `figures/`.

## Report

The full technical report (derivations, tables, plots, and references) is available in [`Project_2_RK4_Stability.pdf`](Project_2_RK4_Stability.pdf).
