"""CLI portable para uma-predictor (`uma-predict` / `python -m uma_predictor`)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .engine import UMAPredictor, simulate_payroll_impact
from .law import OFFICIAL_UMA_HISTORY, get_official_history


def _format_money(val: float) -> str:
    return f"${val:,.2f}"


def _cmd_predict(args: argparse.Namespace) -> int:
    predictor = UMAPredictor()
    preds = predictor.predict_horizon(
        start_year=args.year,
        years=args.horizon,
        consensus_yoy_pct=args.consensus,
        include_impact=args.impact,
        as_of=args.as_of,
    )
    if args.json:
        payload = preds[0].to_dict() if len(preds) == 1 else [p.to_dict() for p in preds]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    for p in preds:
        print(f"=== UMA {p.target_year} ({p.mode.upper()}) — corte {p.as_of} ===")
        print(
            f"Vigencia: {p.effective_from} a {p.effective_until} | "
            f"Meses obs/pron en {p.reference_year}: {p.observed_months}/{p.forecast_months} | "
            f"Regimen: {p.regime.get('regime')} (p_choque={p.regime.get('shock_probability')})"
        )
        print(f"{'Escenario':<20} {'INPC YoY':>9} {'Diaria':>10} {'Mensual':>12} {'Anual':>13}")
        for key in ("conservador", "base", "estresado"):
            sc = p.scenarios[key]
            print(
                f"{sc.label:<20} {sc.yoy_pct:>8.2f}% {_format_money(sc.uma_daily):>10} "
                f"{_format_money(sc.uma_monthly):>12} {_format_money(sc.uma_annual):>13}"
            )
        if p.payroll_impact:
            print("\nImpacto en nomina (escenario Base):")
            for item in p.payroll_impact.items:
                print(
                    f"  - {item.concept:<44} {_format_money(item.prev_mxn):>12} -> "
                    f"{_format_money(item.next_mxn):>12} ({item.delta_mxn:+.2f} / {item.delta_pct:+.2f}%)"
                )
        print()
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    predictor = UMAPredictor()
    cutoffs = [int(x.strip()) for x in args.cutoffs.split(",") if x.strip()]
    years = [int(x.strip()) for x in args.years.split(",") if x.strip()] if args.years else None
    report = predictor.backtest(years=years, cutoff_months=cutoffs)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    print("=== Backtest Walk-Forward UMA (sin fuga temporal) ===")
    print(f"{'Corte':<12} {'N':>4} {'MAE ($)':>10} {'RMSE ($)':>10} {'MaxErr':>10} {'Sesgo':>10} {'Cob P10-P90':>12}")
    for m in report.by_cutoff:
        print(
            f"Mes {m.cutoff_month:<8} {m.n:>4} {m.mae_mxn:>10.3f} {m.rmse_mxn:>10.3f} "
            f"{m.max_abs_error_mxn:>10.2f} {m.bias_mxn:>+10.3f} {m.p10_p90_coverage_pct:>10.1f}%"
        )
    ov = report.overall
    print(
        f"{'GLOBAL':<12} {ov['n']:>4} {ov['mae_mxn']:>10.3f} {ov['rmse_mxn']:>10.3f} "
        f"{ov['max_abs_error_mxn']:>10.2f} {ov['bias_mxn']:>+10.3f} {ov['p10_p90_coverage_pct']:>10.1f}%"
    )
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    hist = get_official_history()
    if args.json:
        print(json.dumps([u.to_dict() for u in hist], ensure_ascii=False, indent=2))
        return 0
    print(f"{'Ano':<6} {'Diaria':>10} {'Mensual':>12} {'Anual':>13} {'INPC YoY':>10}")
    for u in hist:
        yoy_s = f"{u.yoy_pct:.2f}%" if u.yoy_pct is not None else "Base"
        print(
            f"{u.year:<6} {_format_money(u.daily):>10} {_format_money(u.monthly):>12} "
            f"{_format_money(u.annual):>13} {yoy_s:>10}"
        )
    return 0


def _cmd_impact(args: argparse.Namespace) -> int:
    prev_val = args.prev if args.prev is not None else OFFICIAL_UMA_HISTORY[max(OFFICIAL_UMA_HISTORY)].daily
    summary = simulate_payroll_impact(prev_val, args.next)
    if args.json:
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(f"=== Impacto cambio UMA: {_format_money(summary.prev_uma_daily)} -> {_format_money(summary.next_uma_daily)} ({summary.delta_pct:+.2f}%) ===")
    for item in summary.items:
        print(
            f"  - {item.concept:<44} {_format_money(item.prev_mxn):>12} -> "
            f"{_format_money(item.next_mxn):>12} ({item.delta_mxn:+.2f})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uma-predict", description="Motor portable de prediccion de UMA (Mexico).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Predecir UMA para uno o varios ejercicios.")
    p_pred.add_argument("--year", type=int, default=max(OFFICIAL_UMA_HISTORY) + 1)
    p_pred.add_argument("--horizon", type=int, default=1)
    p_pred.add_argument("--consensus", type=float, default=None, help="Expectativa anual de inflacion (%) ej. 3.8")
    p_pred.add_argument("--as-of", type=str, default=None, help="Corte historico YYYY-MM")
    p_pred.add_argument("--impact", action="store_true", help="Incluir simulacion de impacto en nomina")
    p_pred.add_argument("--json", action="store_true")
    p_pred.set_defaults(func=_cmd_predict)

    p_bt = sub.add_parser("backtest", help="Ejecutar validacion walk-forward historica.")
    p_bt.add_argument("--cutoffs", type=str, default="1,6,10,11")
    p_bt.add_argument("--years", type=str, default=None)
    p_bt.add_argument("--json", action="store_true")
    p_bt.set_defaults(func=_cmd_backtest)

    p_hist = sub.add_parser("history", help="Mostrar historico oficial INEGI de la UMA.")
    p_hist.add_argument("--json", action="store_true")
    p_hist.set_defaults(func=_cmd_history)

    p_imp = sub.add_parser("impact", help="Simular impacto en topes IMSS y Art. 93 LISR.")
    p_imp.add_argument("--prev", type=float, default=None)
    p_imp.add_argument("--next", type=float, required=True)
    p_imp.add_argument("--json", action="store_true")
    p_imp.set_defaults(func=_cmd_impact)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
