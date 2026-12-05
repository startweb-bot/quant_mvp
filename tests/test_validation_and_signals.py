from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pandas as pd

from quant_mvp.backtest.engine import CrossMarketBacktester
from quant_mvp.backtest.validation import run_parameter_plateau, run_walk_forward
from quant_mvp.config import SettingsConfig, UniverseConfig
from quant_mvp.data.models import PortfolioState
from quant_mvp.reporting.html_report import generate_backtest_report
from quant_mvp.signals.generator import generate_rebalance_signal
from quant_mvp.signals.notifier import (
    build_feishu_payload,
    build_telegram_payload,
    build_wecom_payload,
    dispatch_notifications,
)
from quant_mvp.strategies import build_strategy
from tests.conftest import build_synthetic_panel


def test_walk_forward_folds_are_strictly_non_overlapping(
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    # 6 business years (~1560 bdays) so 3y train + 1y test produces multiple folds
    panel = build_synthetic_panel(sample_universe, n_days=1560, start=date(2018, 1, 2), seed=19)
    small_grid = [
        {"trend_ma_window": 60, "top_k": 2},
        {"trend_ma_window": 120, "top_k": 3},
    ]
    wf = run_walk_forward(
        panel=panel,
        settings=sample_settings,
        universe=sample_universe,
        strategy_name="dual_momentum",
        candidate_params=small_grid,
    )
    assert len(wf.folds) >= 2
    for idx, fold in enumerate(wf.folds):
        assert pd.Timestamp(fold.train_end) < pd.Timestamp(fold.test_start)
        if idx > 0:
            prev = wf.folds[idx - 1]
            assert pd.Timestamp(prev.test_end) < pd.Timestamp(fold.test_start)
    assert wf.oos_nav.index.is_monotonic_increasing


def test_plateau_and_html_report_generation(
    tmp_path: Path,
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    panel = build_synthetic_panel(sample_universe, n_days=320, start=date(2022, 1, 3), seed=31)
    bt = CrossMarketBacktester(settings=sample_settings, universe=sample_universe)
    res_dm = bt.run(panel, build_strategy("dual_momentum", sample_settings))
    res_rp = bt.run(panel, build_strategy("trend_risk_parity", sample_settings))

    plateau = run_parameter_plateau(panel, sample_settings, sample_universe, "dual_momentum")
    assert plateau.sharpe_grid.shape == (5, 5)

    html_path, md_path = generate_backtest_report(
        results=[res_dm, res_rp],
        universe_by_symbol=sample_universe.by_symbol(),
        report_name="unit_test",
        output_dir=tmp_path,
        plateau=plateau,
    )
    assert html_path.exists() and html_path.stat().st_size > 10_000
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "dual_momentum" in md_text
    assert "Parameter Plateau Sharpe Grid" in md_text


def test_signal_generation_and_mocked_webhook_dispatch(
    tmp_path: Path,
    monkeypatch,
    sample_universe: UniverseConfig,
    sample_settings: SettingsConfig,
) -> None:
    panel = build_synthetic_panel(sample_universe, n_days=260, start=date(2024, 1, 2), seed=41)
    last_dt = panel.dates[-1].date()
    as_of = datetime(last_dt.year, last_dt.month, last_dt.day, 22, 0, tzinfo=UTC)

    state = PortfolioState(
        as_of_date=last_dt.isoformat(),
        base_currency="CNY",
        total_equity=500_000.0,
        weights={"2800.HK": 0.40},
    )
    payload, quality = generate_rebalance_signal(
        panel=panel,
        settings=sample_settings,
        universe=sample_universe,
        strategy_name="dual_momentum",
        state=state,
        as_of_utc=as_of,
        archive_dir=tmp_path,
    )
    assert quality.passed is True
    assert payload.quality_passed is True
    assert len(payload.actions) > 0
    assert abs(sum(a.target_weight for a in payload.actions) - 1.0) < 1e-4

    # Verify webhook payload builders
    feishu = build_feishu_payload("Test", payload.markdown_summary, secret="mysecret")
    assert feishu["msg_type"] == "interactive" and "sign" in feishu
    assert build_wecom_payload("hi")["msgtype"] == "markdown"
    assert build_telegram_payload("123", "hi")["chat_id"] == "123"

    # Mock HTTP dispatch
    captured: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(str(request.url))
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://open.feishu.cn/open-apis/bot/v2/hook/test")
    monkeypatch.setenv("FEISHU_WEBHOOK_SECRET", "sec")
    monkeypatch.delenv("WECOM_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("SMTP_HOST", raising=False)

    with httpx.Client(transport=httpx.MockTransport(handler)) as mock_client:
        res = dispatch_notifications(payload, dry_run=False, http_client=mock_client)
    assert res["feishu"] == "sent (200)"
    assert len(captured) == 1
