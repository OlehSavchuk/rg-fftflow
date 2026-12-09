"""Trains and saves the production 3-seed Strategy S4 (`CrossSectionalAlphaNet`) US Equities checkpoint.

Produces `checkpoints/s4_equities_alpha_1d.pt` (~8 KB) trained across `2013-2026` (with strict 25-day
forward-target embargo before validation) for `s2_s4_stocks_bot.py` (Bots #5 & #6: S2 & S4 US Stocks).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from quant_lab.fetch_sota_equities import SP100_50
from quant_lab.sota_equities_engine import CrossSectionalAlphaNet, load_sota_50stock_and_macro


def train_production_s4_checkpoint(repo_root: Path, seeds: Tuple[int, ...] = (42, 43, 44)) -> Path:
    data_dir = repo_root / "data" / "sota_equities"
    panel = load_sota_50stock_and_macro(data_dir)
    x_nn = panel["x_stock"][:, :, [0, 1, 2, 3, 5]]  # type: ignore[index]
    y_res21 = panel["y_res21"]  # type: ignore[assignment]

    # Stop 25 trading days before the end so 21-day forward labels `y_res21` contain zero unclosed future leakage
    usable_e = len(x_nn) - 25
    va_len = 260
    tr_e = usable_e - 25 - va_len
    va_s, va_e = tr_e + 25, usable_e

    x_tr = torch.from_numpy(x_nn[:tr_e]); y_tr = torch.from_numpy(y_res21[:tr_e])
    x_va = torch.from_numpy(x_nn[va_s:va_e]); y_va = torch.from_numpy(y_res21[va_s:va_e])

    states: List[Dict[str, torch.Tensor]] = []
    val_ics: List[float] = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        net = CrossSectionalAlphaNet(in_dim=5, hidden=12, dropout=0.20)
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=5e-3)
        best_ic, best_st = -1e9, copy.deepcopy(net.state_dict())
        for ep in range(45):
            net.train(); opt.zero_grad()
            sc = net(x_tr)
            sc_c = sc - sc.mean(dim=-1, keepdim=True); yt_c = y_tr - y_tr.mean(dim=-1, keepdim=True)
            ic_d = (sc_c * yt_c).sum(-1) / torch.sqrt((sc_c.pow(2).sum(-1) + 1e-6) * (yt_c.pow(2).sum(-1) + 1e-6))
            top_r = (torch.softmax(sc * 3.0, dim=-1) * y_tr).sum(-1)
            loss = -(ic_d.mean() + 0.50 * top_r.mean())
            loss.backward(); opt.step()
            if ep >= 8 and (ep % 6 == 0 or ep == 44):
                net.eval()
                with torch.no_grad():
                    sv = net(x_va); sv_c = sv - sv.mean(-1, keepdim=True); yv_c = y_va - y_va.mean(-1, keepdim=True)
                    vic = float(((sv_c * yv_c).sum(-1) / torch.sqrt((sv_c.pow(2).sum(-1) + 1e-6) * (yv_c.pow(2).sum(-1) + 1e-6))).mean().item())
                if vic > best_ic:
                    best_ic, best_st = vic, copy.deepcopy(net.state_dict())
        states.append({k: v.cpu() for k, v in best_st.items()})
        val_ics.append(round(best_ic, 4))
    out_p = repo_root / "checkpoints" / "s4_equities_alpha_1d.pt"
    torch.save({"universe": list(SP100_50), "in_dim": 5, "hidden": 12, "dropout": 0.20, "seeds": list(seeds), "val_ic": val_ics, "state_dicts": states}, out_p)
    print(f"Saved S4 equities checkpoint ({out_p.stat().st_size/1024:.1f} KB, val_IC={val_ics}) -> {out_p}")
    return out_p


if __name__ == "__main__":
    train_production_s4_checkpoint(Path(__file__).resolve().parent)
