"""Minimal dependency-free, self-contained HTML report renderer."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def _value(value: Any) -> str:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "NA"
    except TypeError:
        pass
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_html(metrics: pd.DataFrame, alerts: list[dict[str, str]], output: str | Path, title: str = "CellCheck report") -> Path:
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = list(metrics.columns)
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_value(v))}</td>" for v in row) + "</tr>" for row in metrics.itertuples(index=False, name=None))
    alert_html = "".join(
        f'<li class="{html.escape(alert["level"])}"><b>{html.escape(alert["code"])}</b> — {html.escape(alert["message"])}</li>'
        for alert in alerts
    )
    # Embed machine-readable data safely by escaping HTML-significant characters.
    data = json.dumps(metrics.to_dict(orient="records"), ensure_ascii=False, default=str)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    doc = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font:15px/1.55 system-ui,sans-serif;max-width:1200px;margin:40px auto;padding:0 20px;color:#17212b;background:#f7f9fb}}
h1,h2{{color:#123b53}}.card{{background:white;border:1px solid #dce4e9;border-radius:10px;padding:20px;margin:18px 0;overflow:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:9px 11px;border-bottom:1px solid #e5eaee;text-align:left;white-space:nowrap}}th{{background:#edf3f6}}
.warning{{color:#8a3b12}}.info{{color:#345b71}}li{{margin:8px 0}}small{{color:#53636d}}
</style></head><body><h1>{html.escape(title)}</h1>
<p>Effect-level diagnostics against a matched control reference. Interpret alongside replicate-aware analysis and experimental design.</p>
<section class="card"><h2>Alerts</h2><ul>{alert_html}</ul></section>
<section class="card"><h2>Per-condition metrics</h2><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></section>
<section class="card"><h2>Interpretation</h2><p><code>relative_rmse_vs_control</code> compares the prediction's delta RMSE with a zero-effect predictor. Values below 1 beat that baseline.</p><small>Metrics summarize group means; cells are not independent biological replicates. CellCheck does not establish causal or biological validity.</small></section>
<script type="application/json" id="cellcheck-data">{data}</script></body></html>'''
    out.write_text(doc, encoding="utf-8")
    return out
