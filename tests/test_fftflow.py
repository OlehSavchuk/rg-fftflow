"""Verification tests for FFTFlow bijectors, Jacobians, and conditional price prediction."""

import torch

from fftflow import ConditionalFFTFlow, FFTFlow, RGFFTFlow, RealFFT
from fftflow.baselines import FourierFlowICLR2021


def test_realfft_orthogonality_and_invertibility() -> None:
    torch.manual_seed(0)
    dim = 16
    fft = RealFFT(dim=dim)
    x = torch.randn(32, dim, dtype=torch.float64)

    y, ldj_f = fft.forward(x)
    x_rec, ldj_i = fft.inverse(y)

    # Parseval norm preservation (isometry)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-12)
    # Exact reconstruction
    assert torch.allclose(x, x_rec, atol=1e-12)
    assert torch.all(ldj_f == 0.0) and torch.all(ldj_i == 0.0)

    # Full Jacobian matrix check via autograd: |det J| must equal 1 -> log|det J| == 0
    jac = torch.autograd.functional.jacobian(lambda u: fft.forward(u)[0], x[0])
    _, logabsdet = torch.linalg.slogdet(jac)
    assert torch.allclose(logabsdet, torch.tensor(0.0, dtype=torch.float64), atol=1e-12)


def test_fftflow_exact_jacobian_and_invertibility() -> None:
    torch.manual_seed(42)
    dim = 12
    flow = FFTFlow(dim=dim, num_layers=4, hidden_dims=(32, 32), context_dim=8).double()
    # Randomize s_head and t_head away from zero-init so coupling layers are nontrivial
    for m in flow.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight, std=0.1)
            torch.nn.init.normal_(m.bias, std=0.05)

    z = torch.randn(4, dim, dtype=torch.float64)
    ctx = torch.randn(4, 8, dtype=torch.float64)

    x, ldj_f = flow.forward_transform(z, context=ctx)
    z_rec, ldj_i = flow.inverse_transform(x, context=ctx)

    assert torch.allclose(z, z_rec, atol=1e-10)
    assert torch.allclose(ldj_f, -ldj_i, atol=1e-10)

    # Compare analytical log-det-Jacobian against full autograd Jacobian matrix
    jac = torch.autograd.functional.jacobian(
        lambda u: flow.forward_transform(u.unsqueeze(0), context=ctx[:1])[0].squeeze(0),
        z[0],
    )
    _, exact_ldj = torch.linalg.slogdet(jac)
    assert torch.allclose(ldj_f[0], exact_ldj, atol=1e-10)


def test_conditional_fftflow_end_to_end() -> None:
    torch.manual_seed(7)
    model = ConditionalFFTFlow(
        lookback=48,
        horizon=12,
        in_channels=5,
        context_dim=32,
        num_flow_layers=4,
        hidden_dims=(64, 64),
    )
    x_past = torch.randn(6, 48, 5)
    realized_vol = torch.full((6, 1), 0.002)
    r_future = torch.randn(6, 12) * 0.002
    prices = torch.full((6,), 90000.0)

    lp = model.log_prob(r_future, x_past, realized_vol)
    assert lp.shape == (6,)
    assert torch.isfinite(lp).all()

    preds = model.predict_prices(prices, x_past, realized_vol, num_samples=256)
    assert preds["median_price"].shape == (6, 12)
    assert torch.all(preds["q05"] <= preds["median_price"])
    assert torch.all(preds["median_price"] <= preds["q95"])


def test_rg_fftflow_and_fourier_flows_exact_jacobian() -> None:
    torch.manual_seed(99)
    rg = RGFFTFlow(lookback=48, horizon=24, in_channels=7, context_dim=16, ir_modes=4, ir_layers=3, uv_layers=2).double()
    ff = FourierFlowICLR2021(lookback=48, horizon=24, in_channels=7, context_dim=16, num_blocks=2, rnn_hidden=16).double()

    for model in (rg, ff):
        model.eval()
        for m in model.bijector.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, std=0.08)
                torch.nn.init.normal_(m.bias, std=0.03)

        z = torch.randn(2, 24, dtype=torch.float64)
        ctx = torch.randn(2, 16, dtype=torch.float64)
        u, ldj_f = model.bijector.forward(z, context=ctx)
        z_rec, ldj_i = model.bijector.inverse(u, context=ctx)

        assert torch.allclose(z, z_rec, atol=1e-10)
        assert torch.allclose(ldj_f, -ldj_i, atol=1e-10)

        jac = torch.autograd.functional.jacobian(
            lambda inp: model.bijector.forward(inp.unsqueeze(0), context=ctx[:1])[0].squeeze(0),
            z[0],
        )
        _, exact_ldj = torch.linalg.slogdet(jac)
        assert torch.allclose(ldj_f[0], exact_ldj, atol=1e-10)


if __name__ == "__main__":
    test_realfft_orthogonality_and_invertibility()
    test_fftflow_exact_jacobian_and_invertibility()
    test_conditional_fftflow_end_to_end()
    test_rg_fftflow_and_fourier_flows_exact_jacobian()
    print("All FFTFlow, RG-FFTFlow & FourierFlow mathematical & Jacobian checks PASSED!")
