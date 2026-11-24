"""Standalone CLI to download and cache 5-minute BTC-USD historical candles."""

from pathlib import Path

from fftflow.btc_data import fetch_or_load_btc_5m


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    fetch_or_load_btc_5m(csv_path=root / "data" / "btc_usd_5m.csv", target_bars=30000)
