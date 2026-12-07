# load the dataset and validate when needed and also allows reading of json without loading everytong into the memory at once

from __future__ import annotations
import json 
from pathlib import Path
from typing import Any,Iterator

import pandas as pd

from .models import DataBundle

REQUIRED_FILES = (
    Path("val/series.csv"),
    Path("meta/games.csv"),
    Path("meta/rosters.csv"),
)

ID_COLUMNS = (
    "series_id",
    "game_id",
    "team1_id",
    "team2_id",
    "winner_team_id",
    "team_id",
    "player_id",
)
# converts the "true" or any value to bool like true || str to bool
def truthy(value: Any) -> bool:
    # if val is already a bool return
    if isinstance (value,bool):
        return value 
    # else turn it to bool
    return str(value).strip().lower() in {"1","true","yes","y"}

# checks if the folder contaiting grid dataset has all the requred csv files
def validate_grid_root(root:str|Path) -> tuple[bool,str]:
    # Path(root) -> the root path
    # expanduser() -> replaces ~ with the user home directory
    # resolve() -> converts any .. or . with the proper directory  
    # eg Path("./datasets/grid").resolve() to /home/username/project/datasets/grid
    path = Path(root).expanduser().resolve()
    missing = [str(rel) for rel in REQUIRED_FILES if not (path  / rel).is_file()]
    if (missing):
        return False , "Missing requred grid files"+ ", ".join(missing)
    return True , f"grid file found or valid at {path}"

def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"required file not found : {path}")
    # turns the column that was defined above to string as incertain case the leading 0's can dissapear 
    dtype_map = {col  : "string" for col in ID_COLUMNS}
    return pd.read_csv(path,dtype=dtype_map,low_memory= False)

def _dedupe_valid_sessions(frame:pd.DataFrame, key_cols:list[str]) -> pd.DataFrame:
    # so that the original dataframe doesn't affect frame
    out = frame.copy()
    if "session_invalid" in out.columns:
        out = out[out["session_valid"].map(truthy)].copy()

    if "session" in out.columns:
        out["session"] = pd.to_numeric(out["session"],errors = "coerce").filena(0)
        keys = [col for col in key_cols if col in out.columns]
        if keys: 
            out  = out.sort_values("session").drop_duplicates(keys,keep="last")
    return out

def load_grid_bundle(root:str|Path) -> DataBundle:
    root_path = Path(root).expanduser().resolve()
    # return True , f"grid file found or valid at {path}"
    
    ok, message = validate_grid_root(root_path)

    if not ok :
        raise FileNotFoundError(message)

    series = _load_csv(root_path / "val/series.csv")
    games = _load_csv(root_path / "meta/games.csv")
    rosters = _load_csv(root_path / "meta/rosters.csv")
    # cheks if a title exist in game column
    if "title" in games.columns:
        # only checks for valorant not for any other games
        games = games[games["title"].astype(str).str.lower().eq("val")].copy()

    games = _dedupe_valid_sessions(games,["series_id","game_id"])
    rosters = _dedupe_valid_sessions(rosters,["series_id","game_id","team_id","player_id"])

    if "scheduled_start" in series:
        series["schedules_start"] = pd.to_datetime(series["schedules_start"],errors = "coerce",utc=True)

    if "started_at" in games.columns:
        games["started_at"] = pd.to_datetime(games["started_at"],errors = "coerce",utc = True)

    for frame in (series,games,rosters):
        for col in ID_COLUMNS:
            if col in frame.columns:
                frame[col] = frame[col].astype("string")

    return DataBundle(
        root = root_path,
        series=series.reset_index(drop= True),
        games = games.reset_index(drop = True),
        rosters= rosters.reset_index(drop = True),
        is_demo= False,
    )
# Iterator = returns result one at  a time
def stream_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream .jsonl or .jsonl.zst records line-by-line without materializing the corpus."""
    if path.suffix == ".zst":
        try:
            import zstandard as zstd
        except ImportError:
            try:
                from compression import zstd  # Python 3.14+ standard library
            except ImportError as exc:
                raise RuntimeError("Install `zstandard` (`pip install zstandard`) to stream .zst feeds.") from exc
        with zstd.open(str(path), "rt", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, start=1):
                if raw.strip():
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on line {line_no} of {path.name}") from exc
    else:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, start=1):
                if raw.strip():
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on line {line_no} of {path.name}") from exc
                    
def resolve_series_files(bundle: DataBundle, series_id: str) -> tuple[Path | None, Path | None]:
    """Locate the paired main event feed and ability supplement for one series."""
    if bundle.root is None:
        return None, None
    events_candidates: list[Path] = []
    supp_candidates: list[Path] = []
    row_match = bundle.series[bundle.series["series_id"].astype(str).eq(str(series_id))]
    if not row_match.empty:
        row = row_match.iloc[0]
        file_col = str(row.get("file", "") or "").strip()
        supp_col = str(row.get("ability_supplement", "") or "").strip()
        if file_col and file_col.lower() != "nan":
            events_candidates.append(bundle.root / file_col)
            events_candidates.append(bundle.root / "val" / file_col)
        if supp_col and supp_col.lower() != "nan":
            supp_candidates.append(bundle.root / supp_col)
            supp_candidates.append(bundle.root / "val-ability-supplements" / supp_col)
    events_candidates.extend([
        bundle.root / "val" / f"events_{series_id}_grid.jsonl.zst",
        bundle.root / "val" / f"events_{series_id}_grid.jsonl",
        bundle.root / "val" / f"{series_id}.jsonl.zst",
        bundle.root / "val" / f"{series_id}.jsonl",
    ])
    supp_candidates.extend([
        bundle.root / "val-ability-supplements" / f"{series_id}.jsonl.zst",
        bundle.root / "val-ability-supplements" / f"{series_id}.jsonl",
    ])
    events_path = next((p for p in events_candidates if p.is_file()), None)
    supp_path = next((p for p in supp_candidates if p.is_file()), None)
    return events_path, supp_path