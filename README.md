# FFTFlow-BTC: Conditional Spectral Normalizing Flows in PyTorch

A clean PyTorch rewrite and extension of [`OlehSavchuk/FFTFlow`](https://github.com/OlehSavchuk/FFTFlow), adapting its **Fast Fourier Transform + RealNVP Normalizing Flow** architecture from 1D Euclidean lattice physics to **probabilistic 5-minute Bitcoin (`BTC-USD`) price forecasting**.

---

## Key Fixes & Architectural Upgrades

1. **Exact Isometric `RealFFT` Bijector (`fftflow/bijectors.py`)**
   * Uses `torch.fft.rfft(..., norm="ortho")` with $\sqrt{2}$ scaling on interior real/imaginary frequency modes:
     $$y = \big[ X_0, \; \sqrt{2}\,\operatorname{Re}(X_{1:N/2}), \; \sqrt{2}\,\operatorname{Im}(X_{1:N/2}), \; X_{N/2} \big]$$
   * By Parseval's theorem, $\|y\|_2 \equiv \|x\|_2$, making `RealFFT` an **exact orthogonal matrix** ($\det J = \pm 1 \implies \log|\det J| = 0$ identically, verified against autograd `slogdet` to $10^{-12}$), eliminating the placeholder Jacobian constant from the original TFP notebook.
2. **Corrected Bijector Chain & Spectral Mode Pairing**
   * Fixes `Chain` execution order and wraps coupling layers symmetrically with `Permute(perm1)` and `Invert(Permute(perm1))` so `RealNVP` genuinely couples even vs. odd frequency modes (`[Re_k, Im_k]` pairs) in Fourier space.
3. **Conditional Market Forecasting (`ConditionalFFTFlow` in `fftflow/flow.py`)**
   * **Causal Context Encoder (`MarketContextEncoder`):** Summarizes 144 historical 5-minute bars (12 hours of log-returns, Parkinson intrabar high-low range, signed candle body, relative log-volume, momentum, and **strictly causal lookback FFT spectra**) via dilated 1D convolutions + GRU + spectral projection.
   * **Volatility-Anchored Affine Head:** Scales future 12-step (60-minute) return trajectories proportionally to current realized 5-minute volatility $\sigma_t$, preserving calibration across quiet and turbulent BTC regimes.
   * **Heavy-Tailed Student-$t$ Base Distribution:** Learnable degrees-of-freedom $\nu > 2$ captures 5-minute Bitcoin kurtosis and liquidation jumps far better than a Gaussian base.

---

## Repository Structure

```text
fftflow-btc/
├── fftflow/
│   ├── __init__.py
│   ├── bijectors.py       # Orthogonal RealFFT, RealNVP, Permute, Chain, Invert
│   ├── flow.py            # FFTFlow & ConditionalFFTFlow + MarketContextEncoder
│   └── btc_data.py        # Public Coinbase/Binance.US 5m fetcher & causal windowing
├── fetch_btc.py           # CLI to download/cache ~30,000 5m BTC-USD candles
├── train_btc.py           # Walk-forward MLE training, OOS evaluation & plots
├── predict_btc.py         # Live next-60m (12 x 5m) BTC-USD price forecaster
├── physics_double_well.py # PyTorch rewrite of the original 1D double-well sampler
└── tests/
    └── test_fftflow.py    # Orthogonality, invertibility & autograd Jacobian tests
```

---

## Quickstart

```bash
# 1. Run mathematical & Jacobian unit tests
.venv/bin/python tests/test_fftflow.py

# 2. Download ~30,000 historical 5-minute BTC-USD candles (~105 days)
.venv/bin/python fetch_btc.py

# 3. Train ConditionalFFTFlow & run out-of-sample evaluation + plots
.venv/bin/python train_btc.py

# 4. Generate a fresh next-60m (5-minute interval) BTC-USD forecast anytime
.venv/bin/python predict_btc.py --refresh-data

# Optional: run the original 1D double-well lattice physics experiment in PyTorch
.venv/bin/python physics_double_well.py
```
