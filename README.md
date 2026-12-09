# RG-FFTFlow: Renormalization-Group Spectral Normalizing Flows for Intraday Market Distributions

[![Mathematical & Jacobian CI](https://github.com/OlehSavchuk/rg-fftflow/actions/workflows/ci.yml/badge.svg)](https://github.com/OlehSavchuk/rg-fftflow/actions/workflows/ci.yml)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b)](paper/main.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab)](pyproject.toml)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c)](requirements.txt)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**`rg-fftflow`** is a PyTorch framework for **exact-likelihood multi-horizon financial trajectory modeling** and **regime-selective systematic execution**. Originating from spectral normalizing flows for 1D Euclidean $\phi^4$ lattice field theory ([`OlehSavchuk/FFTFlow`](https://github.com/OlehSavchuk/FFTFlow)), this repository introduces **Wilsonian Infrared–Ultraviolet (IR–UV) scale separation** inside an exact isometric Fast Fourier Transform (`RealFFT`) bijection, paired with volatility-anchored heteroskedastic heads and heavy-tailed Student-$t_\nu$ latent bases.

📄 **Research Papers:**
* **1D Intraday Trajectory & Execution Paper:** [*Renormalization-Group Spectral Normalizing Flows for Intraday Market Distributions and Volatility-Managed Execution* (`paper/main.pdf`)](paper/main.pdf)
* **2D Multi-Asset Spatio-Spectral & Neural Regime Paper:** [*Spatio-Spectral Renormalization-Group Normalizing Flows for Multi-Asset Market Distributions and Tail-Managed Portfolios* (`paper/paper_2d_asset_time_rg_fftflow.pdf`)](paper/paper_2d_asset_time_rg_fftflow.pdf)
* **Standalone Flow-Free Neural Regime & Group-Delay Surrogate Paper (`Setup A3`):** [*Flow-Free Neural Regime Execution via Differentiable Schmitt-Trigger Networks and Coherent Group-Delay Fourier Surrogates* (`paper/paper_a3_coherent_dmn.pdf`)](paper/paper_a3_coherent_dmn.pdf)
* **Standalone 10-Coin Phase-Synchronized Co-Shifted DMN Paper (`Models M6/M7`):** [*Cross-Channel Phase-Synchronized Fourier Surrogates and Multi-Asset Schmitt-Trigger Networks for Flow-Free Cryptocurrency Portfolios* (`paper/paper_10coin_coshifted_dmn.pdf`)](paper/paper_10coin_coshifted_dmn.pdf)
* **Standalone S&P 100 Quantitative Stock Engine & Plain-English Guide (`SOTA Equities`):** [*Quantitative Stock Investing From First Principles: A Plain-English and Mathematical Guide to Our Multi-Pillar S&P 100 Neural Engine* (`paper/paper_sota_equities_guide.pdf`)](paper/paper_sota_equities_guide.pdf)

![Multi-Seed 24h-to-8h Benchmark Summary](paper/figures/paper_benchmark_figure.png)

---

## 1. Core Mathematical & Architectural Contributions

1. **Exact Orthogonal `RealFFT` Sandwich (`fftflow/bijectors.py`)**
   * Maps real trajectories $u \in \mathbb{R}^H$ to packed orthonormal Fourier coordinates via `torch.fft.rfft(..., norm="ortho")` with $\sqrt{2}$ interior mode scaling:
     $$\mathcal{F}_{\mathrm{iso}}(u) = \big[ X_0, \; \sqrt{2}\,\mathrm{Re}(X_{1:H/2}), \; \sqrt{2}\,\mathrm{Im}(X_{1:H/2}), \; X_{H/2} \big]^\top \in \mathbb{R}^H$$
   * By Parseval's identity, $\|\mathcal{F}_{\mathrm{iso}}(u)\|_2 \equiv \|u\|_2$, so $\mathcal{F}_{\mathrm{iso}} \in O(H)$ with **exact Jacobian determinant $\log|\det \nabla_u \mathcal{F}_{\mathrm{iso}}(u)| = 0$** (verified against `float64` `torch.autograd.functional.jacobian` + `slogdet` to $< 10^{-12}$ in [`tests/test_fftflow.py`](tests/test_fftflow.py)).
   * Unlike *Fourier Flows* (Alaa et al., ICLR 2021), which invoke FFT/IFFT inside every layer, wrapping $L$ coupling layers inside a single conjugation $\mathcal{F}_{\mathrm{iso}}^{-1} \circ T_\theta \circ \mathcal{F}_{\mathrm{iso}}$ eliminates $2(L-1)$ redundant transforms and initializes cleanly to the identity map.

2. **Wilsonian IR–UV Spectral Scale Separation (`RG-FFTFlow` & `TF-RG-FFTFlow` in `fftflow/rg_flow.py`)**
   * Dense spectral flows allocate equal capacity across all $H$ Fourier bins, overfitting noisy high-frequency microstructure phases on finite financial histories.
   * **Infrared (IR) Subspace ($k \le K_{\mathrm{IR}}$):** Deep conditional RealNVP chain dedicated to macroscopic drift and 24-hour Asian/European/US session harmonics.
   * **Cross-Scale Energy Cascade (`CrossScaleCascade`):** Block-triangular affine coupling scaling **Ultraviolet (UV)** microstructure modes ($k > K_{\mathrm{IR}}$) as an explicit function of IR amplitudes and spectral power ($\tilde{u}_{\mathrm{IR}}, \tilde{u}_{\mathrm{IR}}^{\odot 2}, c_t$):
     $$\tilde{u}_{\mathrm{UV}}^{(0)} = z_{\mathrm{UV}} \odot \exp\!\big(s_{\mathrm{cas}}(\tilde{u}_{\mathrm{IR}}, \tilde{u}_{\mathrm{IR}}^{\odot 2}, c_t)\big) + t_{\mathrm{cas}}(\tilde{u}_{\mathrm{IR}}, \tilde{u}_{\mathrm{IR}}^{\odot 2}, c_t)$$
     yielding exact single-pass log-determinant $\log|\det J| = \log|\det J_{\mathrm{IR}}| + \mathbf{1}^\top s_{\mathrm{cas}} + \log|\det J_{\mathrm{UV}}|$ with **33%–48% fewer parameters** (`334k–433k` vs. `643k` dense RealNVP).
   * **`TF-RG-FFTFlow`:** Appends interleaved even-odd time-domain coupling layers after $\mathcal{F}_{\mathrm{iso}}^{-1}$ paired with a learnable unit-variance **Student-$t_\nu$** base ($\nu \approx 4.5$), resolving localized time-domain jump wavepackets alongside global spectral cycles.

---

## 2. Empirical Results (Strictly Chronological Out-of-Sample)

All benchmarks enforce strict chronological Train / Validation / Test splits with an explicit **$H$-bar embargo gap** so zero future target bars leak across split boundaries.

### A. Multi-Seed Long-Horizon Benchmark (`24h -> 8h` [$L=288 \to H=96$ five-minute bars], 3 Seeds `{42, 43, 44}`)

#### Task A: 96-Step Fat-Tailed Return & Excursion Trajectories (`outputs/paper_benchmark_results.json`)

| Model | Params | Joint NLL ($\downarrow$) | Term CRPS ($\downarrow$) | 8h Excursion Range CRPS ($\downarrow$) | Calib ECE ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GARCH(1,1)-Student-t` | `5` | **`-481.07 ± 0.00`** | `$614.26 ± 0.75` | `$556.23 ± 0.65` | `9.39% ± 0.18%` |
| `Fourier Flows (ICLR 2021)` | `218k` | `-463.75 ± 0.13` | **`$608.97 ± 0.35`** | `$528.93 ± 4.66` | **`3.08% ± 0.15%`** |
| `CFM-TS (Flow Matching ODE)` | `267k` | — | `$646.82 ± 5.08` | `$635.79 ± 5.86` | `7.63% ± 0.40%` |
| `Time-Domain RealNVP (No FFT)` | `643k` | `-477.16 ± 0.18` | `$611.98 ± 3.40` | **`$485.45 ± 3.79`** | `3.74% ± 0.39%` |
| **`Dense Conditional FFT-Flow (Ours)`** | `643k` | `-475.38 ± 0.19` | `$614.69 ± 8.47` | `$486.54 ± 6.22` | `4.35% ± 0.31%` |
| **`RG-FFTFlow (Ours)`** | `334k` | `-471.22 ± 0.17` | `$628.91 ± 7.73` | `$568.75 ± 13.59` | `4.84% ± 1.68%` |
| **`TF-RG-FFTFlow (Ours)`** | `433k` | `-470.95 ± 0.25` | `$629.49 ± 9.79` | `$553.50 ± 26.79` | `4.03% ± 1.73%` |

#### Task B: 96-Step Diurnal Log-Volatility (Parkinson Range) Profiles

| Model | Params | Joint NLL ($\downarrow$) | Profile CRPS ($\downarrow$) | Peak Spike CRPS ($\downarrow$) | Calib ECE ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Fourier Flows (ICLR 2021)` | `218k` | **`58.55 ± 0.05`** | `0.335 ± 0.000` | `0.342 ± 0.002` | `1.78% ± 0.24%` |
| `CFM-TS (Flow Matching ODE)` | `267k` | — | **`0.316 ± 0.001`** | `0.296 ± 0.002` | `6.50% ± 1.54%` |
| `Time-Domain RealNVP (No FFT)` | `643k` | `61.55 ± 0.11` | `0.320 ± 0.001` | `0.297 ± 0.002` | `12.42% ± 0.94%` |
| **`Dense Conditional FFT-Flow (Ours)`** | `643k` | `59.09 ± 0.15` | `0.321 ± 0.002` | `0.316 ± 0.007` | `12.12% ± 5.79%` |
| **`RG-FFTFlow (Ours)`** | **`334k`** | `59.18 ± 0.05` | `0.320 ± 0.001` | `0.289 ± 0.002` (#2) | `3.49% ± 1.85%` |
| **`TF-RG-FFTFlow (Ours)`** | **`433k`** | `59.02 ± 0.10` | `0.319 ± 0.001` | **`0.286 ± 0.001` (#1)** | **`0.94% ± 0.12%` (#1)** |

* **Time–Frequency Duality:** On impulsive returns (Task A), heteroskedastic Student-$t$ `Dense FFT-Flow` improves joint log-likelihood by **`+11.63 nats`** over Gaussian ICLR 2021 `Fourier Flows` and reduces 8h excursion Range CRPS by **`$42.39`–`$149.25`** over `Fourier Flows`, `GARCH-t`, and `CFM-TS`. On cyclical diurnal volatility surfaces (Task B), **every spectral normalizing flow beats `Time-Domain RealNVP` by `+2.37` to `+3.01 nats` (`>21σ`)**, while **`TF-RG-FFTFlow`** wins both **Peak Volatility Spike CRPS (`0.286`)** and **Calibration ECE (`0.94%`, a `13×` reduction over dense flows)** with 33% fewer parameters.

---

### B. Microstructure Cost Realism & 1.7-Year Walk-Forward Strategy (`paper_economic_value.py`)

Consistent with intraday market efficiency, standalone directional trading from 5-minute or unfiltered 2-hour conditional means is **unprofitable after realistic transaction fees** (`-19.9%` at `2 bps` on `5m`; `-36.6%` at `3 bps` on `2h`). Profitable systematic execution requires a strict **division of labor**:
1. **Regime-Selective Signal (Direction):** Multi-scale causal momentum sits **100% in cash ~91.1% of the time**, entering only when 1-week (`84 × 2h`, $|t| > 1.25$) and 24-hour (`12 × 2h`, $|t| > 0.60$) volatility-standardized t-statistics align.
2. **Probabilistic Risk Engine (`ConditionalFFTFlow` & `TF-RG-FFTFlow`):** Governs entry-locked inverse-volatility position sizing, `2.5σ` dynamic stops, and forward excursion fan monitoring.

Evaluated across **4 expanding out-of-sample walk-forward folds (`2025-03` $\to$ `2026-11`, `7,500` two-hour bars $=1.71$ years, `3 bps/leg` fee)** sharing the exact same `272` regime entries (`8.9%` time in market):

| Walk-Forward Strategy (`2h` Bars, `2025-03` $\to$ `2026-11`) | Net Cum. | CAGR | Net Sharpe | Max Drawdown | Calmar | Trades |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0. Buy & Hold BTC` | `-28.50%` | `-17.81%` | `-0.47` | `-55.42%` | `-0.32` | `1` |
| `1. Unfiltered Flow Mean (Always-In)` | `-36.61%` | `-23.39%` | `-2.19` | `-39.77%` | `-0.59` | `6,401` |
| **`2. Multi-Scale Mom — Fixed 1.0x (No Vol Model)`** | **`+34.98%`** | **`+19.16%`** | `+1.00` | `-14.95%` | `+1.28` | `272` |
| `3. Multi-Scale Mom + Rolling-Vol Sizing (No ML)` | `+31.32%` | `+17.26%` | `+1.13` | `-11.89%` | `+1.45` | `272` |
| **`4. Multi-Scale Mom + Cond. FFT-Flow Sizing (Ours)`** | `+27.95%` | `+15.50%` | **`+1.20`** | `-9.72%` | `+1.59` | `272` |
| **`5. Multi-Scale Mom + TF-RG-FFTFlow Sizing (Ours)`** | **`+28.35%`** | **`+15.70%`** | **`+1.20`** | **`-9.83%`** | **`+1.60`** | `272` |
| `6. Long-Only Spot + Flow Sizing (1.0x Cap)` | `+7.94%` | `+4.57%` | `+0.60` | **`-9.50%`** | `+0.48` | `128` |

![Walk-Forward Economic Value & Transaction-Cost Frontier](paper/figures/walkforward_economic_value.png)

* **Fee-Tier Sensitivity:** `TF-RG-FFTFlow` sizing outperforms unscaled momentum across every institutional/maker fee tier (`0 bps`: Sharpe `1.50` vs. `1.27`; `3 bps`: `1.20` vs. `1.00`; `5 bps`: `1.01` vs. `0.82`; `10 bps`: `0.52` vs. `0.37`), breaking even near `15 bps/leg` before turning negative under retail spot taker tiers (`25–40 bps/leg`), motivating BBO limit execution in [`trading_bot.py`](trading_bot.py).

---

### C. 2D `(Asset × Time)` Spatio-Spectral Flow (`AssetTimeRGFFTFlow`) & Neural Regime DMN (`quant_lab/`)

Extending `RG-FFTFlow` to an ex-ante top-10 cryptocurrency universe (`10 Assets × 12 Two-Hour Steps = 120D`, `14,872` uniform `2h` bars across `2023-06 -> 2026-11`), [`fftflow/asset_time_rg_flow.py`](fftflow/asset_time_rg_flow.py) composes training-fold correlation eigenmode whitening ($\Lambda^{-1/2} Q^\top$, exact log-det $-\frac{H}{2}\sum_m \ln\lambda_m$) along the **Asset** axis with isometric `RealFFT` along the **Time** axis and a 3-tier Wilsonian RG cascade (`Macro IR [15D] -> Idio IR [35D] -> Joint UV [70D]`):

| Model / Portfolio (`120D` OOS & `3.4y` / `2024–2026` Walk-Forward) | Params | Joint LL | Basket CRPS | `5% VaR` Breach | `3.4y` Net (Calmar) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Pooled 1D RG-FFTFlow` (No Asset Axis) | `278.9k` | `+395.9` | `190.0 bps` | `24.38%` (`4.9x` err) | — |
| `1.0x Full 2D Time RealNVP` (No FFT/RG) | `324.4k` | **`+471.2`** | `177.0 bps` | `7.09%` | — |
| **`1.0x 2D RG-FFTFlow` (3-Tier Spatio-Spectral RG)** | `319.3k` | `+465.7` | `177.2 bps` | **`4.56%`** (`0.44%` err) | `+44.2%` (**`0.90`**, DD **`-12.5%`**) |
| **`1/10th Full 2D Spectral Flow` (`0.092x` Bottleneck)** | **`29.3k`** | `+464.2` | **`176.0 bps`** | `5.88%` | **`+44.5%`** (**`0.90`**, DD `-12.7%`) |
| **`1/10th 2D RG-FFTFlow` (`0.097x` 3-Tier RG)** | `31.0k` | `+465.6` | `176.2 bps` | **`5.22%`** (**`0.22%` err**) | `+40.0%` (`0.80`, DD `-12.9%`) |

* **Effective Cross-Sectional Breadth ($N_{\mathrm{eff}} = 1.92$):** Systemic market `PC1` explains `71.5%` of 10-coin variance ($N_{\mathrm{eff}} = (\sum\lambda_m)^2/\sum\lambda_m^2 = 1.92$, dropping to `1.25–1.65` in `2025–2026`), explaining why `10-Asset Combo + 2D Flow` cuts `3.4y` MaxDD by **53%** (`-12.5%` vs. `-26.7%`) and lifts Calmar **2.7×** (`0.90` vs. `0.33`) over `Single-Asset BTC + 1D Flow` while nearly tying raw `2025–2026` Sharpe (`1.05` vs. `1.07`).
* **Learned Schmitt-Trigger Regime DMN (`quant_lab/deep_regime_nn.py`):** While standard BCE classifiers lose `-56.5%` (`BTC`) and `-77.5%` (`10-Coin`) to boundary-churn fees, our `871`-parameter differentiable Schmitt-trigger `CostAwareRegimeDMN + 1D RG-Flow` lifts strictly OOS `2024–2026` `BTC` Sharpe **3.4×** (`0.30 -> 1.03`), cuts MaxDD from `-28.5%` to **`-11.7%`**, and lifts Calmar **9.1×** (`0.11 -> 1.00` at `57x` turnover).

![2D Spatio-Spectral Architecture & VaR Calibration](paper/figures/fig2_asset_time_2d_architecture.png)

---

## 3. Repository Structure

```text
rg-fftflow/
├── fftflow/
│   ├── bijectors.py             # Isometric RealFFT (O(H), log|det J|=0), RealNVP, Permute, Chain
│   ├── flow.py                  # FFTFlow & ConditionalFFTFlow (Conv1D-GRU + Student-t base)
│   ├── rg_flow.py               # Wilsonian IR-UV RG-FFTFlow, TF-RG-FFTFlow & CrossScaleCascade
│   ├── asset_time_rg_flow.py    # 2D (Asset x Time) Spatio-Spectral AssetTimeRGFFTFlow & 3-tier RG
│   ├── baselines.py             # GARCH(1,1)-t, ICLR 2021 Fourier Flows, CFM-TS (ODE), Dense Flows
│   └── btc_data.py              # Strictly causal OHLCV windowing & embargoed chronological splits
├── paper/
│   ├── main.tex / main.pdf      # 1D Intraday Trajectory & Volatility-Managed Execution manuscript
│   ├── paper_2d_asset_time_rg_fftflow.tex / .pdf # 12-page 2D Spatio-Spectral & Neural Regime paper
│   └── figures/                 # Multi-seed 1D & 2D publication figures
├── outputs/                     # Saved JSON benchmark summaries across all experiments
├── tests/test_fftflow.py        # Parseval isometry, exact inversion & 1D/2D autograd slogdet suite
├── paper_benchmark.py           # 3-seed 24h->8h benchmark (Task A returns & Task B log-volatility)
├── paper_economic_value.py      # 4-fold 1.71y walk-forward risk-sizing & fee-frontier benchmark
├── quant_lab/                   # 10-coin 2D AssetTimeRGFFTFlow, Group-Delay Surrogates & Schmitt-Trigger DMN lab
├── four_bot_fleet.py            # Unified shared-memory 4-bot runner (#1 M6+2DFlow, #2 M6, #3 A3-BTC, #4 M7+2DFlow)
├── multi_asset_bot.py           # 10-coin Model M6/M7 Co-Shifted DMN + optional 2D RG-FFTFlow CVaR_95 runner
├── a3_dmn_bot.py                # Single-asset BTC Setup A3 Flow-Free Coherent Group-Delay DMN runner
├── train_m6_bot_model.py        # Trains 3-seed production Model M6 10-coin checkpoint (~24 KB)
├── train_a3_bot_model.py        # Trains 3-seed production Setup A3 BTC checkpoint (~24 KB)
├── ablation_benchmark.py        # 5-model controlled ablation (GBM -> Student-t -> RealNVP -> FFTFlow)
├── timeframe_comparison.py      # 3.4-year 2h / 6h / 1d horizon & fee-drag analysis
├── selective_regime_backtest.py # 4-fold expanding 1.7y OOS walk-forward trading evaluation
├── train_strategy_models.py     # Trains & calibrates production 2h/6h checkpoints
├── trading_bot.py               # Paper & CCXT live Perps/Spot execution engine with kill-switch
└── physics_double_well.py       # 144-site 1D Euclidean phi^4 double-well Reverse-KL sampler
```

---

## 4. Quickstart & Reproducibility

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,live]"

# 1. Verify orthogonal RealFFT & exact 1D/2D autograd Jacobian determinants (atol = 1e-10..1e-12)
.venv/bin/python tests/test_fftflow.py

# 2. Fetch public historical 5-minute and 1-hour BTC-USD candles
.venv/bin/python fetch_btc.py
.venv/bin/python fetch_btc_1h.py

# 3. Reproduce 1D & 2D (Asset x Time) benchmarks, 1/10th capacity scaling & Neural Regime DMN
.venv/bin/python paper_benchmark.py
.venv/bin/python paper_economic_value.py
.venv/bin/python quant_lab/stage2_asset_time_flow.py
.venv/bin/python quant_lab/tenth_param_ablation.py
.venv/bin/python quant_lab/historic_full_benchmark.py
.venv/bin/python quant_lab/deep_regime_nn.py

# 4. Run the Unified Shared-Memory 4-Bot Production Fleet (#1 M6+2DFlow, #2 M6, #3 A3-BTC, #4 M7+2DFlow)
.venv/bin/python four_bot_fleet.py --source coinbase --capital-usd 10000 --fee-bps 3 --loop

# Or invoke individual bots standalone:
.venv/bin/python multi_asset_bot.py --source coinbase --engine m6 --use-2d-flow --state-prefix bot1_m6_2dflow --loop
.venv/bin/python multi_asset_bot.py --source coinbase --engine m6 --state-prefix bot2_m6_flowfree --loop
.venv/bin/python a3_dmn_bot.py --source coinbase --mode paper --capital-usd 10000 --fee-bps 3 --loop
.venv/bin/python multi_asset_bot.py --source coinbase --engine m7 --use-2d-flow --state-prefix bot4_m7_2dflow --loop

# 5. Run US Equities Bots #5 (S2) & #6 (S4) + Reproduce 50-Stock S&P 100 Benchmark (2022-2026 OOS)
.venv/bin/python s2_s4_stocks_bot.py --source yahoo --mode paper --capital-usd 10000
# Real-cash US Stocks (Alpaca) & Crypto (CCXT) once keys are added to `.env`:
# .venv/bin/python s2_s4_stocks_bot.py --source yahoo --mode alpaca-live --live-strategy s4 --confirm-live --max-account-usd 1000
# .venv/bin/python four_bot_fleet.py --source coinbase --live-bot bot4 --confirm-live --max-notional-usd 1000 --loop
.venv/bin/python quant_lab/fetch_sota_equities.py
.venv/bin/python quant_lab/sota_equities_engine.py
.venv/bin/python quant_lab/make_sota_equities_figures.py
```

---

## Citation & License

Released under the [GNU General Public License v3.0](LICENSE). If you build on this code or architecture, please cite:

```bibtex
@article{savchuk2026rgfftflow,
  title   = {Renormalization-Group Spectral Normalizing Flows for Intraday Market Distributions and Volatility-Managed Execution},
  author  = {Savchuk, Oleh},
  year    = {2026}
}
```
