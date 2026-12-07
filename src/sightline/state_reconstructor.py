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

def _extract_active_weapon_from_state(payer_state:dict[str,Any]) -> str | None:
    # the active weapon that the user is using 
    """
    player_state = {
    "equippedWeapon": "Vandal"
    }
    """
    for key in ("equippedWeapon" , "activeWeapon","currentWeapon"):
        val = player_state.get(key)
        # if weapon info is stored as a dictionary or string
        if isinstance(val,dict) and val.get("name"): 
            return str(val["name"])
        if isinstance(val,str) and val.strip():
            return val.strip()

    for container_key in ("weapons","inventory","items"):
        items = player_state.get(container_key)
        if isinstance(items,list):
