import ast
import json
from pathlib import Path
import trend_health as th

# 1. Validate config.json schema and 10-ticker universe
cfg_path = Path("config.json")
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

universe = cfg.get("watchlist_universe", {})
health_cfg = cfg.get("trend_health", {})
expected_tickers = [
    "SGOV", "JPST", "JAAA", "LQD", "IEI", "TIP", "IAU", "SCHD", "VTV", "VUG"
]

assert list(universe.keys()) == expected_tickers, f"Unexpected tickers: {list(universe.keys())}"
assert "stretch_atr_by_profile" in health_cfg, "Missing trend_health.stretch_atr_by_profile"

# 2. Verify trend_health.py metadata classification & helpers
for ticker, meta in universe.items():
    sleeve = th._classify_sleeve(meta)
    thresh = th._resolve_stretch_threshold(meta, health_cfg, 3.0)
    assert sleeve in {"cash", "commodity", "equity", "bond", "other"}, f"Bad sleeve for {ticker}"
    assert thresh > 0, f"Invalid ATR threshold for {ticker}"

# 3. Syntax- and AST-check app.py without executing Streamlit or fetching data
app_src = Path("app.py").read_text(encoding="utf-8")
tree = ast.parse(app_src, filename="app.py")

imported_modules = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        imported_modules.update(alias.name for alias in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
        imported_modules.add(node.module)

assert "trend_health" in imported_modules, "app.py is not importing trend_health"
assert "build_trend_health_df" in app_src, "app.py is not calling build_trend_health_df"

print(f"OK: {len(universe)} tickers verified, badges={list(th.HEALTH_BADGE_COLOR.keys()) if hasattr(th, 'HEALTH_BADGE_COLOR') else 'in app.py'}")
