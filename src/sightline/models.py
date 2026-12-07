"""from __future__ import annotations allows us to use type hints referring to types that haven't been defined yet by postponing their evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class DataBundle:

    root: Path | None
    series: pd.DataFrame
    games: pd.DataFrame
    rosters: pd.DataFrame
    is_demo: bool = False


@dataclass
class TelemetryDiagnostics:

    lines_streamed: int = 0
    snapshots_seen: int = 0
    deltas_applied: int = 0
    rounds_parsed: int = 0
    games_rolled_back: int = 0
    purchases_parsed: int = 0
    purchases_undone: int = 0
    kills_parsed: int = 0
    weapon_explicit_count: int = 0
    weapon_state_verified_count: int = 0
    weapon_ability_count: int = 0
    weapon_unverified_count: int = 0
    ability_events_indexed: int = 0
    supplement_total_rows: int = 0
    supplement_joined_count: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def supplement_join_rate(self) -> float:
        if self.supplement_total_rows <= 0:
            return 0.0
        return round(self.supplement_joined_count / self.supplement_total_rows * 100.0, 1)

    @property
    def weapon_verified_rate(self) -> float:
        if self.kills_parsed <= 0:
            return 0.0
        verified = (
            self.weapon_explicit_count
            + self.weapon_state_verified_count
            + self.weapon_ability_count
        )
        return round(verified / self.kills_parsed * 100.0, 1)


@dataclass
class SeriesTelemetry:

    series_id: str
    rounds: pd.DataFrame
    purchases: pd.DataFrame
    kills: pd.DataFrame
    ability_index: dict[str, dict[str, Any]]
    map_bounds: dict[str, dict[str, float]]
    diagnostics: TelemetryDiagnostics


@dataclass
class CastBundle:

    casts: pd.DataFrame
    note: str = ""
    diagnostics: TelemetryDiagnostics | None = None