import json
from pathlib import Path

from src.sightline.demo_simulator import export_demo_series_as_grid_dir, make_demo_workspace
from src.sightline.dossier import (
    build_opponent_history,
    compare_teams,
    make_json_dossier,
    make_markdown_report,
    opponent_agent_pool,
    opponent_map_pool,
)
from src.sightline.grid_loader import load_grid_bundle, resolve_series_files, stream_jsonl
from src.sightline.state_reconstructor import reconstruct_series_telemetry
from src.sightline.telemetry_joiner import load_joined_casts


def test_end_to_end_demo_to_zst_pipeline_and_reports(tmp_path: Path):
    grid_dir = export_demo_series_as_grid_dir(tmp_path / "mini_grid")
    bundle = load_grid_bundle(grid_dir)
    opponent = "Valkyrie Five"
    history = build_opponent_history(bundle, opponent)
    maps = opponent_map_pool(bundle, opponent)
    agents = opponent_agent_pool(bundle, opponent)
    h2h = compare_teams(bundle, opponent, "Cloud9")

    assert not history.empty
    assert not maps.empty
    assert not agents.empty
    assert not h2h.empty

    sid = str(history.iloc[0]["series_id"])
    ev_path, supp_path = resolve_series_files(bundle, sid)
    tel = reconstruct_series_telemetry(stream_jsonl(ev_path), sid, bundle.rosters, bundle.games)
    casts_bundle = load_joined_casts(stream_jsonl(supp_path), sid, bundle.rosters, bundle.games, tel)

    assert tel.diagnostics.rounds_parsed > 0
    assert tel.diagnostics.purchases_undone >= 1  # Demo injects a !purchased-item event on round 2
    assert casts_bundle.diagnostics.supplement_join_rate == 100.0

    md = make_markdown_report(bundle, opponent, history, maps, agents, casts_bundle.casts, tel, "Watch mid Op round 4.")
    assert "Blueprint 1" in md and "Blueprint 2" in md and "Watch mid Op round 4." in md

    parsed_json = json.loads(make_json_dossier(bundle, opponent, history, maps, agents, casts_bundle.casts, tel))
    assert parsed_json["opponent"] == opponent
    assert "operator_profile" in parsed_json


def test_in_memory_demo_workspace_marks_is_demo_true():
    bundle, streams = make_demo_workspace()
    assert bundle.is_demo is True
    assert len(streams) == len(bundle.series)