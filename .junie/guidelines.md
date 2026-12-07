# SIGHTLINE — JetBrains / Junie Engineering Guidelines

- Never store or commit official Cloud9 GRID data (`.zst`, `.jsonl`, `meta/`, `val/`, `val-ability-supplements/`, or derived databases) inside this repository.
- Always keep synthetic Demo Simulator outputs clearly separated and labeled from Official GRID data.
- Stream `.jsonl.zst` files line-by-line; never unpack the entire match corpus to disk or memory.
- Clearly distinguish interpolated ability cast origin + aim direction (`interpolated.view`) from unobserved projectile landing locations.
- Only attribute a kill to the Operator when an explicit event weapon field or verified equipped-weapon state confirms it; mark ambiguous kills as `unverified`.
- Cite sample sizes (`n`) on tactical cells, execute clusters, and Operator statistics.
- Run `pytest -v` and `python -m compileall app.py src tests` after every code change.


