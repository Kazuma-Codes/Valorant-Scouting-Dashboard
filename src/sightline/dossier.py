"""
Aggregating cross-series metadata, side-by-side Head-to-Head matchup comparison, and building clean Markdown + JSON coaching exports.
"""

from __future__ import annotations

from collections import Counter
import json
from typing import Any

import pandas as pd

from .models import DataBundle, SeriesTelemetry
from .operator_profiler import compute_operator_profile
from .utility_engine import detect_execute_clusters, summarize_casts


def opponent_names(bundle: DataBundle) -> list[str]:
    names: set[str] = set()
    for col in ("team1_name", "team2_name"):
        if col in bundle.games.columns:
            names.update(bundle.games[col].dropna().astype(str).tolist())
    return sorted(n for n in names if n and n.lower() != "nan")


def _opponent_won(row: pd.Series, opponent: str) -> bool | None:
    winner = str(row.get("winner_team_id", ""))
    if str(row.get("team1_name", "")) == opponent:
        return winner == str(row.get("team1_id", ""))
    if str(row.get("team2_name", "")) == opponent:
        return winner == str(row.get("team2_id", ""))
    return None


def build_opponent_history(bundle: DataBundle, opponent: str, limit: int = 30) -> pd.DataFrame:
    games = bundle.games.copy()
    mask = games["team1_name"].astype(str).eq(opponent) | games["team2_name"].astype(str).eq(opponent)
    games = games[mask].copy()
    if games.empty:
        return pd.DataFrame(columns=["series_id", "date", "event", "teams", "maps", "wins", "losses", "record", "result", "map_display"])

    games["opponent_won"] = games.apply(lambda row: _opponent_won(row, opponent), axis=1)
    meta_cols = [c for c in ["series_id", "event", "stage", "scheduled_start", "teams"] if c in bundle.series.columns]
    meta = bundle.series[meta_cols].drop_duplicates("series_id")
    games = games.merge(meta, on="series_id", how="left")

    out: list[dict[str, Any]] = []
    for sid, group in games.groupby("series_id", sort=False):
        wins = int(group["opponent_won"].fillna(False).sum())
        total = int(group["opponent_won"].notna().sum())
        first = group.iloc[0]
        map_names = [str(m) for m in group.get("map", pd.Series(dtype=str)).dropna().tolist()]
        date = first.get("scheduled_start") if pd.notna(first.get("scheduled_start")) else first.get("started_at")
        out.append({
            "series_id": str(sid),
            "date": date,
            "event": first.get("event", "Unknown event"),
            "stage": first.get("stage", ""),
            "teams": first.get("teams", f"{first.get('team1_name')} vs {first.get('team2_name')}"),
            "maps": len(group),
            "wins": wins,
            "losses": max(total - wins, 0),
            "record": f"{wins}-{max(total - wins, 0)}",
            "result": "W" if wins > total / 2 else ("L" if wins < total / 2 else "T"),
            "map_display": ", ".join(map_names),
        })
    result = pd.DataFrame(out)
    result["date"] = pd.to_datetime(result["date"], errors="coerce", utc=True)
    return result.sort_values("date", ascending=False, na_position="last").head(limit).reset_index(drop=True)


def opponent_map_pool(bundle: DataBundle, opponent: str) -> pd.DataFrame:
    games = bundle.games
    mask = games["team1_name"].astype(str).eq(opponent) | games["team2_name"].astype(str).eq(opponent)
    frame = games.loc[mask].copy()
    if frame.empty or "map" not in frame.columns:
        return pd.DataFrame(columns=["map", "games", "wins", "win_rate"])
    frame["won"] = frame.apply(lambda row: _opponent_won(row, opponent), axis=1)
    result = frame.groupby("map", dropna=False).agg(games=("map", "size"), wins=("won", "sum")).reset_index()
    result["win_rate"] = (result["wins"] / result["games"] * 100).round(1)
    return result.sort_values(["games", "win_rate"], ascending=[False, False]).reset_index(drop=True)


def opponent_agent_pool(bundle: DataBundle, opponent: str) -> pd.DataFrame:
    roster = bundle.rosters
    if roster.empty or not {"team_name", "character_name"}.issubset(roster.columns):
        return pd.DataFrame(columns=["agent", "picks", "players"])
    sub = roster[roster["team_name"].astype(str).eq(opponent)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["agent", "picks", "players"])
    return (
        sub.groupby("character_name")
        .agg(picks=("character_name", "size"), players=("player_name", "nunique"))
        .reset_index()
        .rename(columns={"character_name": "agent"})
        .sort_values("picks", ascending=False)
        .reset_index(drop=True)
    )


def top_players(bundle: DataBundle, opponent: str) -> pd.DataFrame:
    roster = bundle.rosters
    if roster.empty or not {"team_name", "player_name"}.issubset(roster.columns):
        return pd.DataFrame(columns=["player", "series_count", "games", "common_agents"])
    sub = roster[roster["team_name"].astype(str).eq(opponent)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["player", "series_count", "games", "common_agents"])
    return (
        sub.groupby("player_name")
        .agg(
            series_count=("series_id", "nunique"),
            games=("game_id", "nunique"),
            common_agents=("character_name", lambda s: ", ".join(a for a, _ in Counter(s.dropna().astype(str)).most_common(3))),
        )
        .reset_index()
        .rename(columns={"player_name": "player"})
        .sort_values("games", ascending=False)
        .reset_index(drop=True)
    )


def compare_teams(bundle: DataBundle, team_a: str, team_b: str) -> pd.DataFrame:
    """Side-by-side map pool win-rate comparison for pre-match veto prep."""
    pool_a = opponent_map_pool(bundle, team_a).rename(columns={"games": f"{team_a} Games", "win_rate": f"{team_a} Win %"})
    pool_b = opponent_map_pool(bundle, team_b).rename(columns={"games": f"{team_b} Games", "win_rate": f"{team_b} Win %"})
    merged = pd.merge(
        pool_a[["map", f"{team_a} Games", f"{team_a} Win %"]],
        pool_b[["map", f"{team_b} Games", f"{team_b} Win %"]],
        on="map",
        how="outer",
    ).fillna(0)
    return merged.sort_values("map").reset_index(drop=True)


def make_markdown_report(
    bundle: DataBundle,
    opponent: str,
    history: pd.DataFrame,
    maps: pd.DataFrame,
    agents: pd.DataFrame,
    casts: pd.DataFrame | None = None,
    telemetry: SeriesTelemetry | None = None,
    coach_notes: str = "",
) -> str:
    lines = [
        f"# SIGHTLINE — Pre-Match Scouting Dossier: {opponent}",
        "",
        "> Descriptive tactical intelligence generated from GRID match metadata and selected-series streams. Validate all hypotheses against VOD and patch context.",
    ]
    if bundle.is_demo:
        lines.insert(2, "> **DEMO SANDBOX ONLY:** Synthetic telemetry for illustration. Do not treat as real match results.")

    lines.extend(["", "## 1. Recent Series & Map Record"])
    if history.empty:
        lines.append("No indexed VALORANT series found.")
    else:
        wins = int(history["wins"].sum())
        losses = int(history["losses"].sum())
        lines.append(f"- Sample: {len(history)} series, {int(history['maps'].sum())} maps ({wins}W–{losses}L)")
        for row in history.head(8).itertuples():
            dt = row.date.date() if pd.notna(row.date) else "Date n/a"
            lines.append(f"- {dt} · {row.event} · {row.teams} · {row.record} ({row.map_display})")

    lines.extend(["", "## 2. Map Pool & Agent Deployment"])
    for row in maps.head(6).itertuples():
        lines.append(f"- Map **{row.map}**: {row.games} games, {row.wins} wins ({row.win_rate:.1f}%)")
    for row in agents.head(6).itertuples():
        lines.append(f"- Agent **{row.agent}**: {row.picks} appearances across {row.players} player(s)")

    if casts is not None and not casts.empty:
        util = summarize_casts(casts, opponent=opponent)
        clusters = detect_execute_clusters(casts, opponent=opponent)
        lines.extend([
            "",
            "## 3. Blueprint 1 — Utility Placement & Aim Sightlines",
            f"- Casts analyzed for {opponent}: {util['count']} (Stationary lineups: {util['stationary_rate']:.1f}%, Quality OK: {util['ok_quality_rate']:.1f}%)",
            "- Note: Spatial coordinates represent **cast origin + interpolated aim vector**, not unobserved landing spots.",
        ])
        for row in util["hotspots"].head(5).itertuples():
            lines.append(
                f"- Hotspot ({row.map} · {row.side}): center ({row.center_x:.0f}, {row.center_y:.0f}) cm — {row.casts} casts ({row.sample_confidence})"
            )
        for row in clusters.head(4).itertuples():
            lines.append(
                f"- Execute cluster ({row.map} · {row.side}): `{row.combo}` at ~{row.avg_clock_s:.0f}s ({row.occurrences}x)"
            )

    if telemetry is not None and not telemetry.rounds.empty:
        op_prof = compute_operator_profile(telemetry, opponent)
        lines.extend(["", "## 4. Blueprint 2 — Operator Tendency & Opening Duel Profile"])
        for note in op_prof["anti_op_insights"]:
            lines.append(f"- {note}")

    if coach_notes.strip():
        lines.extend(["", "## 5. Coach Annotations", coach_notes.strip()])

    lines.extend([
        "",
        "## 6. Data Provenance & Governance",
        "Official GRID `.zst` feeds remain external to this repository and are streamed line-by-line per selected series only.",
    ])
    return "\n".join(lines)


def make_json_dossier(
    bundle: DataBundle,
    opponent: str,
    history: pd.DataFrame,
    maps: pd.DataFrame,
    agents: pd.DataFrame,
    casts: pd.DataFrame | None = None,
    telemetry: SeriesTelemetry | None = None,
    coach_notes: str = "",
) -> str:
    payload: dict[str, Any] = {
        "opponent": opponent,
        "data_mode": "DEMO_SANDBOX" if bundle.is_demo else "OFFICIAL_GRID",
        "series_count": int(len(history)),
        "map_pool": maps.to_dict(orient="records"),
        "agent_pool": agents.to_dict(orient="records"),
        "coach_notes": coach_notes,
    }
    if casts is not None and not casts.empty:
        util = summarize_casts(casts, opponent=opponent)
        payload["utility_summary"] = {
            "count": util["count"],
            "stationary_rate": util["stationary_rate"],
            "hotspots": util["hotspots"].to_dict(orient="records"),
        }
    if telemetry is not None and not telemetry.rounds.empty:
        op_prof = compute_operator_profile(telemetry, opponent)
        payload["operator_profile"] = {
            "totals": op_prof["totals"],
            "anti_op_insights": op_prof["anti_op_insights"],
            "players": op_prof["player_stats"].to_dict(orient="records"),
        }
    return json.dumps(payload, indent=2, default=str)