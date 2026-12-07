import pandas as pd

from src.sightline.models import SeriesTelemetry, TelemetryDiagnostics
from src.sightline.telemetry_joiner import load_joined_casts
from src.sightline.utility_engine import build_aim_segments, detect_execute_clusters, summarize_casts


def test_join_aim_vectors_10m_cells_and_execute_clusters():
    telemetry = SeriesTelemetry(
        series_id="s1",
        rounds=pd.DataFrame(),
        purchases=pd.DataFrame(),
        kills=pd.DataFrame(),
        ability_index={
            "ev1": {"game_id": "g1", "map": "Bastion", "round_number": 3, "round_clock_s": 70.0, "round_phase": "Late Execute / Post-Plant (>65s)", "side": "Attack", "team_id": "t1", "team_name": "Valkyrie Five", "winner_team_id": "t1"},
            "ev2": {"game_id": "g1", "map": "Bastion", "round_number": 3, "round_clock_s": 72.5, "round_phase": "Late Execute / Post-Plant (>65s)", "side": "Attack", "team_id": "t1", "team_name": "Valkyrie Five", "winner_team_id": "t1"},
        },
        map_bounds={},
        diagnostics=TelemetryDiagnostics(),
    )
    rosters = pd.DataFrame([
        {"series_id": "s1", "game_id": "g1", "player_id": "p1", "player_name": "V1", "team_id": "t1", "team_name": "Valkyrie Five", "character_name": "Controller-Unit", "side": "attacking"},
        {"series_id": "s1", "game_id": "g1", "player_id": "p2", "player_name": "V2", "team_id": "t1", "team_name": "Valkyrie Five", "character_name": "Initiator-Unit", "side": "attacking"},
    ])
    supplements = [
        {"series_id": "s1", "game_id": "g1", "grid_event_id": "ev1", "in_grid": True, "player_id": "p1", "ability": "smoke-orb", "slot": "ABILITY_1", "interpolated": {"position": {"x": 2200, "y": 4300, "z": 10}, "view": {"x": 1.0, "y": 0.0, "z": 0.0}, "velocity": {"x": 0.0, "y": 0.0, "z": 0.0}}, "quality": "ok"},
        {"series_id": "s1", "game_id": "g1", "grid_event_id": "ev2", "in_grid": True, "player_id": "p2", "ability": "flash-burst", "slot": "ABILITY_2", "interpolated": {"position": {"x": 2400, "y": 4500, "z": 10}, "view": {"x": 0.0, "y": 1.0, "z": 0.0}, "velocity": {"x": 210.0, "y": 0.0, "z": 0.0}}, "quality": "ok"},
    ]

    bundle = load_joined_casts(iter(supplements), "s1", rosters, telemetry=telemetry)
    assert len(bundle.casts) == 2
    assert bundle.diagnostics.supplement_join_rate == 100.0

    summary = summarize_casts(bundle.casts)
    assert summary["count"] == 2
    assert summary["stationary_rate"] == 50.0
    assert summary["hotspots"].iloc[0]["cell_x"] == 2
    assert summary["hotspots"].iloc[0]["cell_y"] == 4

    rays = build_aim_segments(bundle.casts, ray_length_cm=500.0)
    assert len(rays) == 2
    assert rays.iloc[0]["aim_end_x"] == 2700.0

    clusters = detect_execute_clusters(bundle.casts, window_s=4.0)
    assert len(clusters) == 1
    assert clusters.iloc[0]["combo"] == "flash-burst + smoke-orb"
    assert clusters.iloc[0]["win_rate_pct"] == 100.0