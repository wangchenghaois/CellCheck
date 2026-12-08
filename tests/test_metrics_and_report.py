import pandas as pd

from cellcheck.io import adapt_pair
from cellcheck.metrics import evaluate_pair
from cellcheck.reporting import render_html


def test_effect_metrics_and_baseline(toy_pair):
    true, pred = toy_pair
    pair = adapt_pair(true, pred)
    result = evaluate_pair(pair, top_k=3)
    assert result.loc[0, "pearson_delta"] > 0.99
    assert result.loc[0, "relative_rmse_vs_control"] < 1e-5
    assert result.loc[0, "top_effect_overlap"] == 1


def test_reports_escape_untrusted_strings(tmp_path):
    metrics = pd.DataFrame({"perturbation": ["<script>alert(1)</script>"], "rmse_delta": [0.1]})
    path = render_html(metrics, [{"level": "warning", "code": "XSS", "message": "<img src=x onerror=alert(1)>"}], tmp_path / "report.html")
    rendered = path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_demo_cli_end_to_end(tmp_path, monkeypatch):
    from cellcheck.cli import main
    monkeypatch.setattr("sys.argv", ["cellcheck", "demo", "--out-dir", str(tmp_path / "demo")])
    main()
    report = tmp_path / "demo" / "report.html"
    assert report.exists()
    assert (report.parent / "metrics.csv").exists()
    assert (report.parent / "summary.json").exists()


def test_run_cli_end_to_end(tmp_path, monkeypatch, toy_pair):
    from cellcheck.cli import main
    true, pred = toy_pair
    true_path, pred_path = tmp_path / "true.h5ad", tmp_path / "pred.h5ad"
    true.write_h5ad(true_path)
    pred.write_h5ad(pred_path)
    out = tmp_path / "run"
    monkeypatch.setattr("sys.argv", ["cellcheck", "run", "--true-data", str(true_path),
                                     "--pred-data", str(pred_path), "--output-dir", str(out)])
    main()
    assert (out / "report.html").exists()
    assert (out / "metrics.csv").exists()


def test_compare_cli_end_to_end(tmp_path, monkeypatch, toy_pair):
    from cellcheck.cli import main
    true, pred = toy_pair
    true_path, pred_path = tmp_path / "true.h5ad", tmp_path / "pred.h5ad"
    true.write_h5ad(true_path)
    pred.write_h5ad(pred_path)
    out = tmp_path / "compare"
    monkeypatch.setattr("sys.argv", ["cellcheck", "compare", "--true-data", str(true_path),
                                     "--model", f"ModelA={pred_path}", "--output-dir", str(out)])
    main()
    assert (out / "comparison.csv").exists()
    assert (out / "ModelA" / "report.html").exists()

