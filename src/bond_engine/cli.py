"""Command-line interface and one-command end-to-end evaluation runner."""

from __future__ import annotations

import argparse
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from .batch_pricer import BatchBondMatrix
from .benchmarks import run_benchmarks
from .calendar import get_calendar
from .curves import YieldCurve
from .daycount import year_fraction
from .elasticity import analyze_demand_elasticity
from .exact_pricer import price_from_curve_exact
from .lattice import ShortRateLattice, solve_oas_bps
from .models import BondTermSheet, ElasticitySpec, MarketCurveSpec
from .report import generate_html_report


def run_evaluation(
    data_path: Path,
    report_path: Path | None = None,
    bench_only: bool = False,
    n_bonds_bench: int = 500,
) -> dict[str, Any]:
    """Execute end-to-end deterministic bond valuation, elasticity analysis, and benchmarks."""
    probe = Console()
    console = Console(width=max(125, probe.width))
    console.rule("[bold cyan]Yubi High-Precision Deterministic Bond Pricing & Elasticity Engine")

    valuations: list[dict[str, Any]] = []
    elasticities: list[dict[str, Any]] = []

    if not bench_only:
        raw = json.loads(data_path.read_text(encoding="utf-8"))
        settlement = date.fromisoformat(raw["settlement_date"])
        curve = YieldCurve.from_spec(MarketCurveSpec.model_validate(raw["curve"]))

        bond_entries = raw["bonds"]
        term_sheets: list[BondTermSheet] = []
        z_spreads: list[Decimal] = []
        for entry in bond_entries:
            ts = BondTermSheet.model_validate(entry["term_sheet"])
            term_sheets.append(ts)
            z_spreads.append(Decimal(str(entry.get("z_spread_bps", 0.0))))

        # Batch KRD evaluation across the evaluation portfolio
        matrix = BatchBondMatrix.from_term_sheets(term_sheets, settlement, curve=curve)
        key_tenors, krds = matrix.key_rate_durations(
            curve, z_spread_bps=[float(z) for z in z_spreads]
        )

        val_table = Table(title=f"Deterministic Bond Valuations (Settle: {settlement})", show_lines=False)
        for col in [
            "ISIN", "Type", "Clean", "Dirty", "Accrued", "YTM%", "YTW%", "ModDur", "Conv", "DV01", "Z/OAS(bp)"
        ]:
            val_table.add_column(col, justify="right" if col not in ("ISIN", "Type") else "left")

        for idx, (ts, z_bp) in enumerate(zip(term_sheets, z_spreads)):
            res = price_from_curve_exact(ts, settlement, curve, z_spread_bps=z_bp)
            krd_map = {f"{t:g}Y": round(float(krds[idx, j]), 4) for j, t in enumerate(key_tenors)}
            res_dict = res.model_dump(mode="json")
            res_dict["bond_type"] = ts.bond_type.value
            res_dict["key_rate_durations"] = krd_map

            # If instrument has embedded options, run calibrated BDT lattice valuation + OAS
            spread_col = f"{float(z_bp):.1f} (Z)"
            if ts.embedded_options:
                cal = get_calendar(ts.calendar_name)
                mat_t = float(year_fraction(settlement, ts.maturity_date, ts.day_count, calendar=cal))
                lattice = ShortRateLattice(curve=curve, maturity_years=mat_t, steps_per_year=12)
                lat_px = lattice.price_bond(ts, settlement, oas_bps=float(z_bp), include_options=True)
                oas_bp = solve_oas_bps(ts, settlement, curve, lat_px["dirty_price"], steps_per_year=12)
                res_dict["option_adjusted_price"] = round(lat_px["clean_price"], 6)
                res_dict["oas_bps"] = round(oas_bp, 3)
                spread_col = f"{oas_bp:.1f} (OAS)"

            valuations.append(res_dict)
            val_table.add_row(
                ts.isin,
                ts.bond_type.value,
                f"{float(res.clean_price):.4f}",
                f"{float(res.dirty_price):.4f}",
                f"{float(res.accrued_interest):.4f}",
                f"{float(res.ytm) * 100:.4f}",
                f"{float(res.ytw) * 100:.4f}" if res.ytw is not None else "-",
                f"{float(res.modified_duration):.4f}",
                f"{float(res.convexity):.3f}",
                f"{float(res.dv01):.5f}",
                spread_col,
            )

        console.print(val_table)

        # Primary Book-Building & Price Elasticity of Demand
        ts_by_isin = {ts.isin: ts for ts in term_sheets}
        elas_table = Table(title="Price Elasticity of Demand & Auction Clearing", show_lines=False)
        for col in [
            "ISIN", "Clear Px", "Clear Yld%", "Cover", "E_price", "E_yield", "E_arc", "Impact/100", "Proceeds", "RevMax Px"
        ]:
            elas_table.add_column(col, justify="right" if col != "ISIN" else "left")

        for book_raw in raw.get("elasticity_books", []):
            spec = ElasticitySpec.model_validate(book_raw)
            e_res = analyze_demand_elasticity(spec, ts_by_isin[spec.isin], settlement)
            elasticities.append(e_res.model_dump(mode="json"))
            elas_table.add_row(
                e_res.isin,
                f"{e_res.clearing_price:.4f}",
                f"{e_res.clearing_yield * 100:.4f}",
                f"{e_res.bid_to_cover:.2f}x",
                f"{e_res.point_price_elasticity:.3f}",
                f"{e_res.yield_elasticity:.3f}",
                f"{e_res.arc_elasticity_band:.3f}",
                f"{e_res.marginal_price_impact_per_100cr:.4f}",
                f"{e_res.issuer_proceeds:.2f}",
                f"{e_res.revenue_maximizing_price:.4f}",
            )

        console.print(elas_table)

    # Benchmarks
    bench = run_benchmarks(n_bonds=n_bonds_bench)
    bench_table = Table(title=f"Performance & Numerical Parity Benchmarks ({n_bonds_bench} bonds)")
    bench_table.add_column("Metric", style="bold")
    bench_table.add_column("Value", justify="right", style="cyan")
    bench_table.add_row("Scalar Exact Decimal Throughput", f"{bench['scalar_throughput_bonds_per_sec']:,.1f} bonds/s")
    bench_table.add_row("Vectorized Matrix Compile Time", f"{bench['matrix_compile_ms']:.2f} ms")
    bench_table.add_row("Batch Pricing Latency (p50 / p95 / p99)", f"{bench['batch_latency_p50_ms']:.3f} / {bench['batch_latency_p95_ms']:.3f} / {bench['batch_latency_p99_ms']:.3f} ms")
    bench_table.add_row("Vectorized Batch Throughput", f"{bench['batch_throughput_bonds_per_sec']:,.0f} bonds/s")
    bench_table.add_row("Scenario Grid Throughput (500 x 200)", f"{bench['scenario_throughput_evals_per_sec']:,.0f} evals/s")
    bench_table.add_row("Batch YTM Solve (500 bonds)", f"{bench['batch_ytm_solve_ms']:.3f} ms")
    bench_table.add_row("Key-Rate Duration Suite (500 bonds x 7 tenors)", f"{bench['krd_500_bonds_ms']:.2f} ms")
    bench_table.add_row("Decimal vs Batch Max Price Diff", f"{bench['decimal_vs_batch_max_price_diff']:.3e}")
    bench_table.add_row("Decimal YTM Round-Trip Error", f"{bench['decimal_ytm_roundtrip_err']:.3e}")
    console.print(bench_table)

    if report_path is not None and not bench_only:
        out_html = generate_html_report(report_path, valuations, elasticities, bench)
        console.print(f"[green]Interactive tearsheet written to:[/green] {out_html}")

    return {"valuations": valuations, "elasticities": elasticities, "benchmarks": bench}


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing & Elasticity Engine")
    parser.add_argument("--data", type=Path, default=Path("data/sample_evaluation.json"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/tearsheet.html"))
    parser.add_argument("--bench-only", action="store_true")
    parser.add_argument("--bench-bonds", type=int, default=500)
    args = parser.parse_args()
    run_evaluation(
        data_path=args.data,
        report_path=args.report,
        bench_only=args.bench_only,
        n_bonds_bench=args.bench_bonds,
    )


if __name__ == "__main__":
    main()
