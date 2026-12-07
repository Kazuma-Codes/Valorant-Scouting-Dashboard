from __future__ import annotations
from copy import deepcopy
from typing import Any,Iterator

import pandas as pd

from .models import SeriesTelemntry, TelemetryDiagnostics

OPERATOR_ALIASES = {"operator", "op", "tx-01", "awp"}

ITEM_CATEGORY_KEYWORDS = {
    "operator":("operator"),
    "rifle" : ("vandal","phantom","bulldog","guardian") ,
    "smg_shotgun" : ("marshall","outlaw"),
    "sidearm" : ("classic","shorty","frenzy","ghost","sheriff"),
    "heavy" : ("odin","ares"),
    "shield" : ("shield","armor","light armor","heavy armor","regen shield"),
}

APPROX_ITEM_COST = {
    "operator": 4700,
    "odin": 3200,
    "vandal": 2900,
    "phantom": 2900,
    "outlaw": 2400,
    "guardian": 2250,
    "bulldog": 2050,
    "judge": 1850,
    "ares": 1600,
    "spectre": 1600,
    "stinger": 1100,
    "marshal": 950,
    "bucky": 850,
    "sheriff": 800,
    "ghost": 500,
    "frenzy": 450,
    "shorty": 300,
    "heavy armor": 1000,
    "light armor": 400,
}

def merge_state(base: Any,delta:Any) -> Any:
    if not isinstance(delta,dict) or not isinstance(base,dict):
        if isinstance(delta,list) and isinstance(base,list):
            # checks whether both objects are lists and whether every item in both lists is a dictionary containing an id.
            if all(isinstance(x,dict)and "id" in x and x in base + delta):
                merged = {str(item["id"]) : deepcopy(item) for item in base}

                for patch in delta:
                    pid = str(patch["id"])
                    if pid in merged:
                        merged[pid] = merge_state(merged[pid],patch)
                    else:
                        merged[pid] = deepcopy(patch)
                return list(merged.values())
        return deepcopy(delta)

    result = deepcopy(base)

    for key,val in delta.items():
        if key in result and (isinstance(result[key],dict) or isinstance(result[key],list)):
            result[key] =   merge_state(result[key],val)

        else:
            result[key] = deepcopy(val)
    return result

def classify_round_phase (round_clock_s:float | None) -> str:

    if round_clock_s is None or pd.isna(round_clock_s):
        return "Unknown phase"

    if round_clock_s < 0:
        return "Pre-round"

    if round_clock_s <= 25.0:
        return "Early Default (0-25s)"

    if round_clock_s <= 65.0:
        return"Mid-round (25-65s)"

    return "Late Execute /Post plant (>65s) "
# gets the side i,e attacker or defender
def normalize_side(raw_side : Any) -> str:
    text = str(raw_side or "").strip().lower()
    if text in {"Attack","attacking","attacker","atk"}:return "Attack"
    if text in {"defend","defending","defender","def"}: return "Defense"
    return "Unknown"

def _categorize_item(item_name : str) -> str:
    lower =  item_name.strip().lower()
    for category,tokens in ITEM_CATEGORY_KEYWORDS.items(): 
        if any(tok in lower for tok in tokens): return category
    return "ability_or_other"

def _is_operator_name(name:str) -> bool:
    lower  = item_name.strip().lower()
    for category, tokens in ITEM_CATEGORY_KEYWORDS.items():
        if any (tok in lower for tok in tokens): return category
    return "ability_or_other"

def _is_operator_name(name : str) -> bool:
    lower= name.strip().lower()
    return any(alias== lower or alias in lower.split() for alias in OPERATOR_ALIASES ) or "operator" in lower 

def _safe_float (val: Any) -> float | None:
    try:
        return None if val is None else float(val)
    except(TypeError , ValueError): return None

# used to extract the exact position of the player in a 3d position(x,y,z) coordinates and convert it into a floaing point number
def _extract_pos(obj: dict[str,Any]| None) -> tuple [float | None, float|None, float| None] :
    if not isinstance(obj,dict): return None,None,None
    pos = obj.get("position") or obj.get("coordinates") or obj

    if not isinstance(pos,dict): return None, None,None 
    return _safe_float(pos.get("x")), _safe_float(pos.get("y")), _safe_float(pos.get("z"))

# checks the player stats to see what weapon the player is using i.e the active weapon

def _extract_active_weapon_from_state(player_state: dict[str, Any]) -> str | None:
    """Read explicitly named held-weapon fields only; never guess from inventory.items[].equipped."""
    for key in ("equippedWeapon", "activeWeapon", "currentWeapon"):
        val = player_state.get(key)
        if isinstance(val, dict) and val.get("name"):
            return str(val["name"])
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None

# determine which weapon was responsible for a kill 
"""
event: The kill event received from the GRID VALORANT feed.
actor_state: The player's available state information.
"""
def _extract_weapon_attributes(event : dict[str,Any],actor_state: dict[str,Any]) -> tuple[str,str]:
    for candidate in (
        # 	event.weapon -> Weapon directly attached to the event
        event.get("weapon"),

        # event.actor.weapon - > Weapon attached to the killer
        (event.get("actor") or {}).get("weapon"),

        # event.actor.state.equippedWeapon -> 	Killer's currently equipped weapon
        ((event.get("actor") or {}).get("state") or {}).get("equippedWeapon"),
        # weapon attached to the target data
        (event.get("target") or {}).get("weapon"),
    ):
        if isinstance(candidate,dict) and candidate.get("name") : return str(candidate["name"]),"explicit_event"

        if isinstance(candidate, str) and candidate.strip(): return candidate.strip() , "explicit_event"

    state_delta = (event.get("actor") or {}).get("stateDelta") or {}
    for scope in ("round", "game", "series"):
        scope_obj = state_delta.get(scope)
        if isinstance(scope_obj, dict) and "weaponKills" in scope_obj:
            wk = scope_obj["weaponKills"]
            if isinstance(wk, dict):
                positives = [(str(k), int(v)) for k, v in wk.items() if isinstance(v, (int, float)) and v > 0]

                if len(positives) == 1:
                    return positives[0][0] ,"explicit_event"
                if len(wk) == 0:
                    return "Ability / Utility", "ability_or_non_weapon"

    equipped  = _extract_active_weapon_from_state(actor_state)
    if equipped: return equipped , "verfied_state"
    return "Unverified weapon", "unverified"


# to extract and organize information from the seriesState or helps understand what is happening in the particular  game
def _index_game_context(series_state: dict[str, Any],target_game_id: str | None = None,) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]], dict[str, dict[str, float]]]:
    # retreives the games from the series or the json data else return null or empty
    games  = series_state.get("games") or []

    if not isinstance(games,list) or not games: return None,{},{}
    # stores the coordinate boundary  of the map 
    bounds_out : dict[str,dict[str,float]] = {}
    selected_game : dict[str,Any] | None = None
    """{
        "games": [
            {
                "id": "game-3",
                "mapName": "Haven"
            }
        ]
    }""" 
    # extracts this info

    """
    {
        "map": {
            "name": "Ascent",
            "bounds": {
                "min": {
                    "x": -5000,
                    "y": -4000
                },
                "max": {
                    "x": 5000,
                    "y": 4000
                }
            }
        }
    }
    """ 
    # extracts this value
    for g in games:
        if not isinstance(g,dict): continue
        map_info = g.get("map") or  {}
        map_name = str(map_info.get("name")or g.get("mapName") or "Unknown map")
        bounds  = map_info.get("bounds") or {}

        if isinstance(bounds,dict) and "min" in bounds and "max" in bounds:
            bmin, bmax = bounds.get("min") or {}, bounds.get("max") or {}
            x0,x1 = _safe_float(bmin.get("x")) , _safe_float(bmax.get("x"))
            y0,y1 = _safe_float(bmin.get("y")), _safe_float(bmax.get("y"))

            if None not in (x0,x1,y0,y1) :
                bounds_out[map_name] = {"min_x": x0, "max_x": x1,"min_y": y0, "max_y": y1}

        if target_game_id and str(g.get("id","")) == str(target_game_id):
            selected_game = g 
    if selected_game is None:   selected_game = games[-1] if isinstance(games[-1],dict) else None

    players_lookup: dict[str,dict[str,Any]] = {}
    if selected_game: 
        for team in selected_game.get("teams") or []:
            if not isinstance(team,dict): continue

            tid = str(team.get("id",""))
            tname = str(team.get("name")or tid)
            side = normalize_side(team.get("side"))

            for pl in team.get("players") or []: 
                if not isinstance(pl,dict): continue
                pid = str(pl.get("id",""))
                # extract the coordinate of the player
                x,y,z = _extract_pos(pl)

                players_lookup[pid] = {
                    "player_id" :pid,
                    "player_name": str(pl.get("name") or pid),
                    "team_id": tid,
                    "team_name":tname,
                    "side":side,
                    "x":x,
                    "y":y,
                    "z":z,
                    "loadout_value":_safe_float(pl.get("loadoutValue") or pl.get("netWorth") or pl.get("money")),
                    "raw":pl,
                }
    return selected_game, players_lookup,bounds_out


        