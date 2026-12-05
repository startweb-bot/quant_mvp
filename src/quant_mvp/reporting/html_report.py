from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_mvp.backtest.engine import BacktestResult
from quant_mvp.backtest.metrics import monthly_returns_matrix
from quant_mvp.backtest.validation import PlateauResult, WalkForwardResult
from quant_mvp.config import InstrumentConfig, project_root


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _fmt_num(val: float) -> str:
    return f"{val:.2f}"


def _grid_to_markdown(df: pd.DataFrame, corner: str) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join([corner, *cols]) + " |"
    sep = "| :--- | " + " | ".join(["---:"] * len(cols)) + " |"
    rows = []
    for idx, row in df.iterrows():
        cells = [f"{float(v):.2f}" if pd.notna(v) else "N/A" for v in row.values]
        rows.append("| " + " | ".join([str(idx), *cells]) + " |")
    return "\n".join([header, sep, *rows])


def generate_backtest_report(
    results: list[BacktestResult],
    universe_by_symbol: dict[str, InstrumentConfig],
    report_name: str = "backtest",
    output_dir: Path | None = None,
    plateau: PlateauResult | None = None,
    walk_forward: WalkForwardResult | None = None,
) -> tuple[Path, Path]:
    """Generate a self-contained Plotly interactive HTML report and paired Markdown summary."""
    if not results:
        raise ValueError("At least one BacktestResult is required to generate a report.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = output_dir or (project_root() / "reports" / f"{stamp}_{report_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    primary = results[0]
    html_parts: list[str] = []

    # 1. Equity Curve + Drawdown subplot
    fig_nav = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.68, 0.32],
        subplot_titles=(
            f"Normalized NAV ({primary.base_currency} Base)",
            "Underwater Drawdown (%)",
        ),
    )
    palette = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]
    for idx, res in enumerate(results):
        color = palette[idx % len(palette)]
        norm_nav = res.nav / float(res.nav.iloc[0])
        fig_nav.add_trace(
            go.Scatter(
                x=norm_nav.index,
                y=norm_nav.values,
                name=res.strategy_name,
                mode="lines",
                line={"width": 2.4 if idx == 0 else 1.6, "color": color},
            ),
            row=1,
            col=1,
        )
        fig_nav.add_trace(
            go.Scatter(
                x=res.drawdown.index,
                y=res.drawdown.values * 100.0,
                name=f"{res.strategy_name} DD",
                mode="lines",
                fill="tozeroy" if idx == 0 else None,
                line={"width": 1.5, "color": color},
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig_nav.update_layout(
        height=620,
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 1.0,
                "y": 1.12,
                "xanchor": "right",
                "buttons": [
                    {"label": "Linear", "method": "relayout", "args": [{"yaxis.type": "linear"}]},
                    {"label": "Log", "method": "relayout", "args": [{"yaxis.type": "log"}]},
                ],
            }
        ],
    )
    fig_nav.update_yaxes(title_text="Growth of 1.0", row=1, col=1)
    fig_nav.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    html_parts.append(fig_nav.to_html(full_html=False, include_plotlyjs=True))

    # 2. Rolling 1Y Sharpe + Market Allocation Area
    fig_roll = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            f"Rolling 252-Day Sharpe Ratio ({primary.strategy_name})",
            f"Dynamic Market Exposure ({primary.strategy_name})",
        ),
    )
    daily_ret = primary.nav.pct_change().dropna()
    roll_mean = daily_ret.rolling(252).mean() * 252.0
    roll_std = daily_ret.rolling(252).std() * np.sqrt(252.0)
    roll_sharpe = (roll_mean / roll_std.replace(0, np.nan)).dropna()
    if not roll_sharpe.empty:
        fig_roll.add_trace(
            go.Scatter(
                x=roll_sharpe.index,
                y=roll_sharpe.values,
                name="Rolling 1Y Sharpe",
                line={"color": "#2563eb", "width": 2},
            ),
            row=1,
            col=1,
        )
        fig_roll.add_hline(y=0, line_dash="dash", line_color="#94a3b8", row=1, col=1)

    market_weights = _aggregate_weights_by_market(primary.weights, universe_by_symbol)
    mkt_colors = {"US": "#2563eb", "CN": "#ef4444", "HK": "#f59e0b", "CASH": "#94a3b8", "OTHER": "#8b5cf6"}
    for col in market_weights.columns:
        fig_roll.add_trace(
            go.Scatter(
                x=market_weights.index,
                y=market_weights[col].values * 100.0,
                name=f"Market: {col}",
                stackgroup="one",
                mode="none",
                fillcolor=mkt_colors.get(col, "#64748b"),
            ),
            row=2,
            col=1,
        )
    fig_roll.update_layout(height=580, template="plotly_white", hovermode="x unified")
    fig_roll.update_yaxes(title_text="Sharpe", row=1, col=1)
    fig_roll.update_yaxes(title_text="Weight (%)", range=[0, 105], row=2, col=1)
    html_parts.append(fig_roll.to_html(full_html=False, include_plotlyjs=False))

    # 3. Monthly Returns Heatmap
    m_mat = monthly_returns_matrix(primary.nav)
    if not m_mat.empty:
        month_labels = [str(c) for c in m_mat.columns]
        z_vals = m_mat.values * 100.0
        text_vals = [[f"{v:.1f}%" if np.isfinite(v) else "" for v in row] for row in z_vals]
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=month_labels,
                y=[str(y) for y in m_mat.index],
                text=text_vals,
                texttemplate="%{text}",
                colorscale="RdYlGn",
                zmid=0.0,
                colorbar={"title": "Return (%)"},
            )
        )
        fig_heat.update_layout(
            title=f"Monthly Returns Heatmap (%) — {primary.strategy_name}",
            height=max(280, 42 * len(m_mat) + 120),
            template="plotly_white",
            yaxis={"autorange": "reversed"},
        )
        html_parts.append(fig_heat.to_html(full_html=False, include_plotlyjs=False))

    # 4. Optional Walk-Forward OOS Chart
    if walk_forward is not None:
        fig_wf = go.Figure()
        oos_norm = walk_forward.oos_nav / float(walk_forward.oos_nav.iloc[0])
        fig_wf.add_trace(
            go.Scatter(
                x=oos_norm.index,
                y=oos_norm.values,
                name=f"Walk-Forward OOS ({walk_forward.strategy_name})",
                line={"color": "#059669", "width": 2.4},
            )
        )
        aligned_primary = primary.nav.reindex(oos_norm.index).ffill()
        if not aligned_primary.empty and pd.notna(aligned_primary.iloc[0]):
            p_norm = aligned_primary / float(aligned_primary.iloc[0])
            fig_wf.add_trace(
                go.Scatter(
                    x=p_norm.index,
                    y=p_norm.values,
                    name=f"Static Default ({primary.strategy_name})",
                    line={"color": "#2563eb", "width": 1.6, "dash": "dash"},
                )
            )
        fig_wf.update_layout(
            title=(
                f"Walk-Forward Out-of-Sample NAV — "
                f"Avg IS Sharpe: {walk_forward.avg_is_sharpe:.2f} | "
                f"Avg OOS Sharpe: {walk_forward.avg_oos_sharpe:.2f} | "
                f"OOS/IS Efficiency: {walk_forward.efficiency_ratio:.2f}"
            ),
            height=420,
            template="plotly_white",
            hovermode="x unified",
        )
        html_parts.append(fig_wf.to_html(full_html=False, include_plotlyjs=False))

    # 5. Optional Parameter Plateau Heatmap
    if plateau is not None:
        z_p = plateau.sharpe_grid.values
        text_p = [[f"{v:.2f}" if np.isfinite(v) else "" for v in row] for row in z_p]
        fig_plat = go.Figure(
            data=go.Heatmap(
                z=z_p,
                x=[str(x) for x in plateau.x_values],
                y=[str(y) for y in plateau.y_values],
                text=text_p,
                texttemplate="%{text}",
                colorscale="Viridis",
                colorbar={"title": "Sharpe"},
            )
        )
        fig_plat.update_layout(
            title=f"Parameter Plateau (Sharpe Ratio) — {plateau.strategy_name}",
            xaxis_title=plateau.x_param,
            yaxis_title=plateau.y_param,
            height=380,
            template="plotly_white",
        )
        html_parts.append(fig_plat.to_html(full_html=False, include_plotlyjs=False))

    # Build HTML metrics table
    table_rows = []
    for res in results:
        m = res.metrics
        table_rows.append(
            f"<tr>"
            f"<td><b>{res.strategy_name}</b></td>"
            f"<td>{m.start_date} → {m.end_date}</td>"
            f"<td>{_fmt_pct(m.cagr)}</td>"
            f"<td>{_fmt_pct(m.total_return)}</td>"
            f"<td>{_fmt_pct(m.annual_volatility)}</td>"
            f"<td><b>{_fmt_num(m.sharpe)}</b></td>"
            f"<td>{_fmt_num(m.sortino)}</td>"
            f"<td>{_fmt_pct(m.max_drawdown)}</td>"
            f"<td>{_fmt_num(m.calmar)}</td>"
            f"<td>{_fmt_pct(m.annual_turnover)}</td>"
            f"<td>{_fmt_pct(m.total_cost_drag)}</td>"
            f"</tr>"
        )

    wf_table_html = ""
    if walk_forward is not None:
        wf_rows = [
            f"<tr><td>{f.fold_id}</td><td>{f.train_start} → {f.train_end}</td>"
            f"<td>{f.test_start} → {f.test_end}</td><td><code>{f.best_params}</code></td>"
            f"<td>{f.is_sharpe:.2f}</td><td><b>{f.oos_sharpe:.2f}</b></td>"
            f"<td>{_fmt_pct(f.oos_cagr)}</td><td>{_fmt_pct(f.oos_max_dd)}</td></tr>"
            for f in walk_forward.folds
        ]
        wf_table_html = (
            "<h2>Walk-Forward Out-of-Sample Folds</h2>"
            "<table><thead><tr><th>Fold</th><th>Train (IS)</th><th>Test (OOS)</th>"
            "<th>Selected Params</th><th>IS Sharpe</th><th>OOS Sharpe</th>"
            "<th>OOS CAGR</th><th>OOS MaxDD</th></tr></thead>"
            f"<tbody>{''.join(wf_rows)}</tbody></table>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>Quant MVP Report — {report_name}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px auto; max-width: 1240px; padding: 0 20px; color: #0f172a; background: #f8fafc; }}
  h1, h2 {{ color: #0f172a; }}
  .meta {{ color: #475569; margin-bottom: 18px; }}
  .card {{ background: #ffffff; border-radius: 10px; padding: 18px 22px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  code {{ background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
  <h1>Quant MVP Backtest &amp; Validation Report</h1>
  <div class="meta">Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | Base Currency: <b>{primary.base_currency}</b> | Execution: Strictly Causal (T-close UTC &rarr; T+1 Open)</div>
  <div class="card">
    <h2>Performance Comparison</h2>
    <table>
      <thead>
        <tr>
          <th>Strategy</th><th>Window</th><th>CAGR</th><th>Total Ret</th>
          <th>Ann Vol</th><th>Sharpe</th><th>Sortino</th><th>Max DD</th>
          <th>Calmar</th><th>Ann Turnover</th><th>Cost Drag</th>
        </tr>
      </thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
    {wf_table_html}
  </div>
  {''.join(f'<div class="card">{part}</div>' for part in html_parts)}
</body>
</html>
"""

    html_path = out_dir / "report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    md_path = out_dir / "summary.md"
    md_path.write_text(
        _build_markdown_summary(results, plateau=plateau, walk_forward=walk_forward),
        encoding="utf-8",
    )
    return html_path, md_path


def _aggregate_weights_by_market(
    weights_df: pd.DataFrame,
    universe_by_symbol: dict[str, InstrumentConfig],
) -> pd.DataFrame:
    groups: dict[str, pd.Series] = {}
    for col in weights_df.columns:
        if col == "_CASH":
            key = "CASH"
        else:
            inst = universe_by_symbol.get(col)
            key = "CASH" if (inst and inst.is_cash_proxy) else (inst.market if inst else "OTHER")
        if key not in groups:
            groups[key] = weights_df[col].copy()
        else:
            groups[key] = groups[key] + weights_df[col]
    ordered = [k for k in ["US", "CN", "HK", "CASH", "OTHER"] if k in groups]
    return pd.DataFrame({k: groups[k] for k in ordered}, index=weights_df.index)


def _build_markdown_summary(
    results: list[BacktestResult],
    plateau: PlateauResult | None = None,
    walk_forward: WalkForwardResult | None = None,
) -> str:
    primary = results[0]
    lines = [
        f"# Quant MVP Backtest Summary ({primary.base_currency} Base)",
        "",
        "| Strategy | Window | CAGR | Total Return | Ann Vol | Sharpe | Sortino | Max DD | Calmar | Ann Turnover | Cost Drag | Trades |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in results:
        m = res.metrics
        lines.append(
            f"| {res.strategy_name} | {m.start_date} → {m.end_date} | {_fmt_pct(m.cagr)} | "
            f"{_fmt_pct(m.total_return)} | {_fmt_pct(m.annual_volatility)} | {_fmt_num(m.sharpe)} | "
            f"{_fmt_num(m.sortino)} | {_fmt_pct(m.max_drawdown)} | {_fmt_num(m.calmar)} | "
            f"{_fmt_pct(m.annual_turnover)} | {_fmt_pct(m.total_cost_drag)} | {m.n_trades} |"
        )

    if not primary.market_contrib.empty:
        lines.extend(["", f"## Market Attribution ({primary.strategy_name})", ""])
        lines.append("| Market | Approx. Cumulative Contribution |")
        lines.append("| :--- | ---: |")
        for mkt, val in primary.market_contrib.items():
            lines.append(f"| {mkt} | {_fmt_pct(float(val))} |")
        lines.append(f"\n- Estimated FX Translation Contribution: **{_fmt_pct(primary.fx_return_contrib)}**")

    if walk_forward is not None:
        om = walk_forward.oos_metrics
        lines.extend(
            [
                "",
                f"## Walk-Forward Out-of-Sample Validation ({walk_forward.strategy_name})",
                "",
                f"- **Stitched OOS CAGR**: {_fmt_pct(om.cagr)} | **OOS Sharpe**: {om.sharpe:.2f} | **OOS MaxDD**: {_fmt_pct(om.max_drawdown)}",
                f"- **Avg IS Sharpe**: {walk_forward.avg_is_sharpe:.2f} | **Avg OOS Sharpe**: {walk_forward.avg_oos_sharpe:.2f} | **OOS/IS Efficiency**: {walk_forward.efficiency_ratio:.2f}",
                "",
                "| Fold | Train (IS) | Test (OOS) | Selected Params | IS Sharpe | OOS Sharpe | OOS CAGR | OOS MaxDD |",
                "| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for f in walk_forward.folds:
            lines.append(
                f"| {f.fold_id} | {f.train_start} → {f.train_end} | {f.test_start} → {f.test_end} | "
                f"`{f.best_params}` | {f.is_sharpe:.2f} | {f.oos_sharpe:.2f} | "
                f"{_fmt_pct(f.oos_cagr)} | {_fmt_pct(f.oos_max_dd)} |"
            )

    if plateau is not None:
        lines.extend(
            [
                "",
                f"## Parameter Plateau Sharpe Grid ({plateau.y_param} × {plateau.x_param})",
                "",
                _grid_to_markdown(plateau.sharpe_grid, f"{plateau.y_param} \\ {plateau.x_param}"),
            ]
        )

    if not primary.trades.empty:
        sample = primary.trades.tail(15).copy()
        sample["decision_date"] = pd.to_datetime(sample["decision_date"]).dt.strftime("%Y-%m-%d")
        sample["exec_date"] = pd.to_datetime(sample["exec_date"]).dt.strftime("%Y-%m-%d")
        lines.extend(["", f"## Recent Trades Sample ({primary.strategy_name})", ""])
        lines.append("| Decision Date | Exec Date (Open) | Symbol | Market | Side | Notional | Cost | Target W |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: |")
        for _, row in sample.iterrows():
            lines.append(
                f"| {row['decision_date']} | {row['exec_date']} | {row['symbol']} | {row['market']} | "
                f"{row['side']} | {row['notional_base']:,.0f} | {row['cost_base']:,.1f} | {row['target_weight'] * 100:.1f}% |"
            )

    return "\n".join(lines) + "\n"
