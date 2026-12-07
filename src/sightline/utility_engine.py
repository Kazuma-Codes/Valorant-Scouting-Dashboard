from __future__ import annotations

import math
from typing import Any

import pandas as pd


def sample_confidence(n: int) -> str:
    if n < 5:
        return f"Low (n={n})"
    if n < 12:
        return f"Moderate (n={n})"
    return f"High (n={n})"


def summarize_casts(casts: pd.DataFrame, opponent: str | None = None) -> dict[str, Any]:
    """Compute ability counts, 10 m tactical hotspot cells, round-phase tempo, and quality stats."""
    empty_result = {
        "count": 0,
        "stationary_rate": 0.0,
        "ok_quality_rate": 0.0,
        "abilities": pd.DataFrame(),
        "hotspots": pd.DataFrame(),
        "phase_tempo": pd.DataFrame(),
        "quality": pd.DataFrame(),
    }
    if casts.empty:
        return empty_result

    working = casts.copy()
    if opponent:
        working = working[working["team_name"].astype(str).eq(opponent)].copy()
    if working.empty:
        return empty_result

    if "round_won" not in working.columns:
        working["round_won"] = None
    working["won_num"] = pd.to_numeric(working["round_won"].map(lambda v: 1.0 if v is True else (0.0 if v is False else None)), errors="coerce")

    abilities = (
        working.groupby(["ability", "slot"], dropna=False)
        .agg(
            casts=("ability", "size"),
            stationary_pct=("movement_state", lambda s: round(float((s == "Stationary lineup").mean() * 100), 1)),
            win_rate_pct=("won_num", lambda s: round(float(s.dropna().mean() * 100), 1) if s.notna().any() else None),
        )
        .reset_index()
        .sort_values("casts", ascending=False)
    )

    # 1,000 cm bins equal 10 m x 10 m tactical sectors in VALORANT world coordinates.
    working["cell_x"] = (pd.to_numeric(working["x"], errors="coerce") // 1000).astype("Int64")
    working["cell_y"] = (pd.to_numeric(working["y"], errors="coerce") // 1000).astype("Int64")
    if "map" not in working.columns:
        working["map"] = "Unknown map"
    if "side" not in working.columns:
        working["side"] = "Unknown"

    hotspots = (
        working.groupby(["map", "side", "cell_x", "cell_y"], dropna=True)
        .agg(
            casts=("x", "size"),
            unique_rounds=("round_number", lambda s: int(s.dropna().nunique()) if "round_number" in working else 0),
            center_x=("x", "mean"),
            center_y=("y", "mean"),
            mean_aim_dx=("aim_dx", "mean"),
            mean_aim_dy=("aim_dy", "mean"),
            win_rate_pct=("won_num", lambda s: round(float(s.dropna().mean() * 100), 1) if s.notna().any() else None),
        )
        .reset_index()
        .sort_values("casts", ascending=False)
    )
    hotspots["sample_confidence"] = hotspots["casts"].map(lambda n: sample_confidence(int(n)))

    phase_tempo = (
        working.groupby(["round_phase", "side"], dropna=False)
        .size()
        .reset_index(name="casts")
    )
    total_casts = len(working)
    phase_tempo["share_pct"] = (phase_tempo["casts"] / max(total_casts, 1) * 100.0).round(1)

    quality = working.groupby("quality", dropna=False).size().reset_index(name="casts").sort_values("casts", ascending=False)
    stationary_rate = round(float((working["movement_state"] == "Stationary lineup").mean() * 100), 1)
    ok_rate = round(float((working["quality"] == "ok").mean() * 100), 1)

    return {
        "count": total_casts,
        "stationary_rate": stationary_rate,
        "ok_quality_rate": ok_rate,
        "abilities": abilities.reset_index(drop=True),
        "hotspots": hotspots.head(12).reset_index(drop=True),
        "phase_tempo": phase_tempo.reset_index(drop=True),
        "quality": quality.reset_index(drop=True),
    }


def build_aim_segments(casts: pd.DataFrame, ray_length_cm: float = 950.0) -> pd.DataFrame:
    """Compute normalized 2D directional sightline endpoints from interpolated.view."""
    if casts.empty or not {"x", "y", "aim_dx", "aim_dy"}.issubset(casts.columns):
        return pd.DataFrame()

    valid = casts.dropna(subset=["x", "y", "aim_dx", "aim_dy"]).copy()
    if valid.empty:
        return pd.DataFrame()

    end_xs: list[float | None] = []
    end_ys: list[float | None] = []
    for row in valid.itertuples():
        norm = math.hypot(float(row.aim_dx), float(row.aim_dy))
        if norm <= 1e-6:
            end_xs.append(None)
            end_ys.append(None)
        else:
            end_xs.append(float(row.x) + (float(row.aim_dx) / norm) * ray_length_cm)
            end_ys.append(float(row.y) + (float(row.aim_dy) / norm) * ray_length_cm)

    valid["aim_end_x"] = end_xs
    valid["aim_end_y"] = end_ys
    return valid.dropna(subset=["aim_end_x", "aim_end_y"]).reset_index(drop=True)


def detect_execute_clusters(
    casts: pd.DataFrame,
    window_s: float = 4.0,
    min_abilities: int = 2,
    opponent: str | None = None,
) -> pd.DataFrame:
    """Detect co-occurring team utility packages cast within a tight execute time window."""
    cols = ["map", "side", "combo", "occurrences", "avg_clock_s", "win_rate_pct", "sample_confidence"]
    if casts.empty or "round_clock_s" not in casts.columns or "round_number" not in casts.columns:
        return pd.DataFrame(columns=cols)

    working = casts.dropna(subset=["round_clock_s", "round_number"]).copy()
    if opponent:
        working = working[working["team_name"].astype(str).eq(opponent)].copy()
    if working.empty:
        return pd.DataFrame(columns=cols)

    cluster_records: list[dict[str, Any]] = []
    for (game_id, rnd, team_name), grp in working.groupby(["game_id", "round_number", "team_name"]):
        ordered = grp.sort_values("round_clock_s").reset_index(drop=True)
        i = 0
        while i < len(ordered):
            t0 = float(ordered.loc[i, "round_clock_s"])
            j = i
            while j < len(ordered) and float(ordered.loc[j, "round_clock_s"]) - t0 <= window_s:
                j += 1
            slice_df = ordered.iloc[i:j]
            unique_abilities = sorted(set(slice_df["ability"].astype(str).tolist()))
            if len(unique_abilities) >= min_abilities:
                won_val = slice_df["round_won"].dropna()
                cluster_records.append({
                    "map": str(slice_df.iloc[0].get("map", "Unknown map")),
                    "side": str(slice_df.iloc[0].get("side", "Unknown")),
                    "combo": " + ".join(unique_abilities[:3]),
                    "clock_s": float(slice_df["round_clock_s"].mean()),
                    "won": 1.0 if (not won_val.empty and bool(won_val.iloc[0])) else (0.0 if not won_val.empty else None),
                })
                i = j
            else:
                i += 1

    if not cluster_records:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(cluster_records)
    grouped = (
        df.groupby(["map", "side", "combo"], dropna=False)
        .agg(
            occurrences=("combo", "size"),
            avg_clock_s=("clock_s", lambda s: round(float(s.mean()), 1)),
            win_rate_pct=("won", lambda s: round(float(s.dropna().mean() * 100), 1) if s.notna().any() else None),
        )
        .reset_index()
        .sort_values("occurrences", ascending=False)
    )
    grouped["sample_confidence"] = grouped["occurrences"].map(lambda n: sample_confidence(int(n)))
    return grouped.head(12).reset_index(drop=True)