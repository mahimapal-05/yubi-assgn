"""Standalone interactive HTML tearsheet generator for valuations, KRDs, and demand elasticity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def generate_html_report(
    output_path: Path,
    valuations: list[dict[str, Any]],
    elasticities: list[dict[str, Any]],
    benchmarks: dict[str, Any],
) -> Path:
    """Render a self-contained HTML analytical dashboard with SVG demand & KRD visualizations."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "valuations": valuations,
            "elasticities": elasticities,
            "benchmarks": benchmarks,
        },
        default=str,
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Yubi High-Precision Bond Pricing &amp; Elasticity Tearsheet</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --border: #1f2937;
    --text: #e5e7eb; --muted: #9ca3af; --accent: #38bdf8; --good: #34d399; --warn: #fbbf24;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 6px; color: #f9fafb; }}
  .sub {{ color: var(--muted); font-size: 0.9rem; margin-bottom: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
  .kpi-label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi-val {{ font-size: 1.4rem; font-weight: 700; margin-top: 6px; color: var(--accent); }}
  h2 {{ font-size: 1.1rem; margin: 22px 0 10px; color: #f3f4f6; }}
  table {{ width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 0.86rem; }}
  th, td {{ padding: 10px 12px; text-align: right; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #161f33; color: var(--muted); font-weight: 600; }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; background: rgba(56, 189, 248, 0.15); color: var(--accent); }}
  .charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 18px; }}
  @media (max-width: 860px) {{ .charts {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Yubi High-Precision Bond Pricing &amp; Elasticity Engine</h1>
  <div class="sub">Deterministic Decimal + Vectorized NumPy Evaluation Report</div>

  <div class="grid" id="kpis"></div>

  <h2>Instrument Valuations &amp; Risk Analytics</h2>
  <table id="val-table">
    <thead>
      <tr>
        <th>ISIN</th><th>Type</th><th>Clean</th><th>Dirty</th><th>Accrued</th>
        <th>YTM (%)</th><th>YTW (%)</th><th>Mod Dur</th><th>Convexity</th><th>DV01</th><th>Z-Spread / OAS (bps)</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>

  <h2>Primary Book-Building &amp; Price Elasticity of Demand</h2>
  <table id="elas-table">
    <thead>
      <tr>
        <th>ISIN</th><th>Clearing Price</th><th>Clearing Yield (%)</th><th>Bid-to-Cover</th>
        <th>Point Elasticity</th><th>Yield Elasticity</th><th>Arc Elasticity</th>
        <th>Impact / 100</th><th>Proceeds</th><th>Rev-Max Price</th>
      </tr>
    </thead>
    <tbody></tbody>
  </table>

  <div class="charts">
    <div class="card">
      <div class="kpi-label">Key-Rate Duration Profile (First Benchmark Bond)</div>
      <svg id="krd-svg" viewBox="0 0 480 220" width="100%"></svg>
    </div>
    <div class="card">
      <div class="kpi-label">Batch Throughput vs Exact Scalar Baseline</div>
      <svg id="bench-svg" viewBox="0 0 480 220" width="100%"></svg>
    </div>
  </div>
</div>

<script>
const DATA = {payload};
const b = DATA.benchmarks;
const kpis = [
  ["Batch Pricing p50", b.batch_latency_p50_ms.toFixed(3) + " ms (" + b.environment.n_bonds + " bonds)"],
  ["Scenario Throughput", Math.round(b.scenario_throughput_evals_per_sec).toLocaleString() + " evals/s"],
  ["Decimal-Batch Max Diff", b.decimal_vs_batch_max_price_diff.toExponential(2)],
  ["YTM Round-Trip Error", b.decimal_ytm_roundtrip_err.toExponential(2)]
];
const kpiRoot = document.getElementById("kpis");
kpis.forEach(([lbl, val]) => {{
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `<div class="kpi-label">${{lbl}}</div><div class="kpi-val">${{val}}</div>`;
  kpiRoot.appendChild(el);
}});

const valBody = document.querySelector("#val-table tbody");
DATA.valuations.forEach(v => {{
  const tr = document.createElement("tr");
  const spreadTxt = v.oas_bps != null ? `${{Number(v.oas_bps).toFixed(1)}} (OAS)` : (v.z_spread_bps != null ? `${{Number(v.z_spread_bps).toFixed(1)}} (Z)` : "-");
  tr.innerHTML = `
    <td><span class="pill">${{v.isin}}</span></td>
    <td>${{v.bond_type || "FIXED"}}</td>
    <td>${{Number(v.clean_price).toFixed(4)}}</td>
    <td>${{Number(v.dirty_price).toFixed(4)}}</td>
    <td>${{Number(v.accrued_interest).toFixed(4)}}</td>
    <td>${{(Number(v.ytm)*100).toFixed(4)}}</td>
    <td>${{v.ytw != null ? (Number(v.ytw)*100).toFixed(4) : "-"}}</td>
    <td>${{Number(v.modified_duration).toFixed(4)}}</td>
    <td>${{Number(v.convexity).toFixed(3)}}</td>
    <td>${{Number(v.dv01).toFixed(5)}}</td>
    <td>${{spreadTxt}}</td>`;
  valBody.appendChild(tr);
}});

const elasBody = document.querySelector("#elas-table tbody");
DATA.elasticities.forEach(e => {{
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td><span class="pill">${{e.isin}}</span></td>
    <td>${{Number(e.clearing_price).toFixed(4)}}</td>
    <td>${{(Number(e.clearing_yield)*100).toFixed(4)}}</td>
    <td>${{Number(e.bid_to_cover).toFixed(2)}}x</td>
    <td>${{Number(e.point_price_elasticity).toFixed(3)}}</td>
    <td>${{Number(e.yield_elasticity).toFixed(3)}}</td>
    <td>${{Number(e.arc_elasticity_band).toFixed(3)}}</td>
    <td>${{Number(e.marginal_price_impact_per_100cr).toFixed(4)}}</td>
    <td>${{Number(e.issuer_proceeds).toFixed(2)}}</td>
    <td>${{Number(e.revenue_maximizing_price).toFixed(4)}}</td>`;
  elasBody.appendChild(tr);
}});

// Render KRD Bar Chart
const firstKrd = (DATA.valuations[0] && DATA.valuations[0].key_rate_durations) || {{}};
const krdKeys = Object.keys(firstKrd);
const krdSvg = document.getElementById("krd-svg");
if (krdKeys.length > 0) {{
  const vals = krdKeys.map(k => firstKrd[k]);
  const maxV = Math.max(0.1, ...vals.map(Math.abs));
  const bw = 400 / krdKeys.length;
  krdKeys.forEach((k, i) => {{
    const h = (Math.abs(vals[i]) / maxV) * 140;
    const x = 45 + i * bw;
    const y = 175 - h;
    krdSvg.innerHTML += `<rect x="${{x}}" y="${{y}}" width="${{bw * 0.65}}" height="${{h}}" rx="4" fill="#38bdf8" />`;
    krdSvg.innerHTML += `<text x="${{x + bw*0.32}}" y="196" fill="#9ca3af" font-size="11" text-anchor="middle">${{k}}</text>`;
    krdSvg.innerHTML += `<text x="${{x + bw*0.32}}" y="${{y - 5}}" fill="#e5e7eb" font-size="10" text-anchor="middle">${{vals[i].toFixed(2)}}</text>`;
  }});
}}

// Render Throughput Comparison Bars
const benchSvg = document.getElementById("bench-svg");
const items = [
  ["Exact Scalar", b.scalar_throughput_bonds_per_sec, "#fbbf24"],
  ["Batch Vector", b.batch_throughput_bonds_per_sec, "#34d399"],
  ["Scenario Grid", b.scenario_throughput_evals_per_sec, "#38bdf8"]
];
const maxLog = Math.log10(Math.max(...items.map(x => x[1]), 10));
items.forEach(([lbl, v, col], idx) => {{
  const w = (Math.log10(Math.max(v, 1)) / maxLog) * 280;
  const y = 32 + idx * 58;
  benchSvg.innerHTML += `<text x="10" y="${{y + 18}}" fill="#e5e7eb" font-size="12">${{lbl}}</text>`;
  benchSvg.innerHTML += `<rect x="115" y="${{y}}" width="${{w}}" height="26" rx="4" fill="${{col}}" />`;
  benchSvg.innerHTML += `<text x="${{122 + w}}" y="${{y + 18}}" fill="#9ca3af" font-size="11">${{Math.round(v).toLocaleString()}} /s</text>`;
}});
</script>
</body>
</html>"""
    output_path.write_text(html, encoding="utf-8")
    return output_path
