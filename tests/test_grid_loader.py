# Write all 5 test modules so every edge case is verified locally in PyCharm or via pytest.

from pathlib import Path

import pandas as pd
import pytest

from src.sightline.demo_simulator import export_demo_series_as_grid_dir
from src.sightline.grid_loader import load_grid_bundle, resolve_series_files, stream_jsonl, validate_grid_root


def test_validate_grid_root_reports_missing(tmp_path: Path):
    ok, msg = validate_grid_root(tmp_path)
    assert not ok
    assert "val/series.csv" in msg


def test_session_deduplication_and_zst_roundtrip(tmp_path: Path):
    grid_dir = export_demo_series_as_grid_dir(tmp_path / "grid")
    # Append an older invalid session row and a newer valid session row for the same game
    games_path = grid_dir / "meta/games.csv"
    df = pd.read_csv(games_path)
    sample = df.iloc[0].copy()
    sample["session"] = 99
    sample["session_valid"] = True
    sample["map"] = "OverwrittenMap"
    invalid_future = df.iloc[0].copy()
    invalid_future["session"] = 100
    invalid_future["session_valid"] = False
    invalid_future["map"] = "InvalidMap"
    pd.concat([df, pd.DataFrame([sample, invalid_future])], ignore_index=True).to_csv(games_path, index=False)

    bundle = load_grid_bundle(grid_dir)
    assert not bundle.is_demo
    kept = bundle.games[bundle.games["game_id"] == str(sample["game_id"])]
    assert len(kept) == 1
    assert kept.iloc[0]["map"] == "OverwrittenMap"

    sid = str(bundle.series.iloc[0]["series_id"])
    ev_path, supp_path = resolve_series_files(bundle, sid)
    assert ev_path is not None and ev_path.exists()
    assert supp_path is not None and supp_path.exists()
    events = list(stream_jsonl(ev_path))
    assert len(events) > 0


def test_invalid_json_raises_contextual_error(tmp_path: Path):
    bad = tmp_path / "broken.jsonl"
    bad.write_text('{"ok": true}\n{bad json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        list(stream_jsonl(bad))