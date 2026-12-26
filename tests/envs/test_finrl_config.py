# SPDX-License-Identifier: BSD-3-Clause

"""Test the CSV configuration path without importing the optional FinRL stack."""

import json
import runpy
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")


def load_prices(tmp_path, monkeypatch, rows, stock_dim):
    prices = tmp_path / "prices.csv"
    prices.write_text("date,tic,close\n" + rows)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"data_path": str(prices), "stock_dim": stock_dim}))
    monkeypatch.setenv("FINRL_CONFIG_PATH", str(config))
    monkeypatch.setitem(
        sys.modules,
        "finrl.meta.env_stock_trading.env_stocktrading",
        SimpleNamespace(StockTradingEnv=object),
    )
    return runpy.run_module("finrl_env.server.app")["finrl_config"]["df"]


@pytest.mark.parametrize(
    "first,second",
    [
        ("2020-01-02", "2020-01-03"),
        ("2024-1-9", "2024-1-10"),
        ("12/29/2023", "01/02/2024"),
        ("29/12/2023", "02/01/2024"),
    ],
)
def test_stock_prices_share_a_day_index_and_keep_ticker_order(
    tmp_path, monkeypatch, first, second
):
    prices = load_prices(
        tmp_path,
        monkeypatch,
        f"{second},B,22\n{first},A,11\n{second},A,12\n{first},B,21\n",
        stock_dim=2,
    )
    # StockTradingEnv uses df.loc[day, :] for all stocks in the portfolio.
    assert list(prices.index) == [0, 0, 1, 1]
    assert prices.date.tolist() == [first, first, second, second]
    assert prices.loc[0, :].close.tolist() == [11, 21]
    assert prices.loc[1, :].close.tolist() == [12, 22]


def test_single_stock_day_lookup_still_returns_scalar_prices(tmp_path, monkeypatch):
    prices = load_prices(
        tmp_path, monkeypatch, "2024-1-9,NA,11\n2024-1-10,NA,12\n", stock_dim=1
    )
    assert prices.tic.tolist() == ["NA", "NA"]
    assert prices.loc[0, :].close == 11
    assert prices.loc[1, :].close == 12


def test_ticker_symbols_are_literal_but_prices_still_use_missing_values(
    tmp_path, monkeypatch
):
    prices = load_prices(
        tmp_path, monkeypatch, "2024-1-9,NA,NA\n2024-01-09,001,11\n", stock_dim=2
    )
    assert list(prices.index) == [0, 0]
    assert prices.tic.tolist() == ["001", "NA"]
    assert prices.close.isna().tolist() == [False, True]


@pytest.mark.parametrize(
    "second_day",
    [
        "2020-01-03,A,12\n",
        "2020-01-03,A,12\n2020-01-03,A,22\n",
        "2020-01-03,A,12\n2020-01-03,C,22\n",
    ],
)
def test_each_day_must_have_the_same_stocks(tmp_path, monkeypatch, second_day):
    with pytest.raises(ValueError, match="ticker"):
        load_prices(
            tmp_path,
            monkeypatch,
            "2020-01-02,A,11\n2020-01-02,B,21\n" + second_day,
            stock_dim=2,
        )


@pytest.mark.parametrize("ticker", ["", "   "])
def test_blank_ticker_cannot_replace_a_symbol(tmp_path, monkeypatch, ticker):
    with pytest.raises(ValueError, match="ticker"):
        load_prices(tmp_path, monkeypatch, f"2024-1-9,{ticker},11\n", stock_dim=1)


@pytest.mark.parametrize("date", ["01/02/2024", "2024-02-30"])
def test_multi_stock_dates_must_be_unambiguous(tmp_path, monkeypatch, date):
    with pytest.raises(ValueError, match="date"):
        load_prices(tmp_path, monkeypatch, f"{date},A,11\n{date},B,12\n", stock_dim=2)
