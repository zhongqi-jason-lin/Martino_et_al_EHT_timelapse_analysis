"""Build the decision list for review mode: ./review.sh <movie> [interval] --decisions <csv>.

The input lists come from in-house quality checks that are not part of this repository; any
tool that writes the columns below can feed it.

--worklist: one row per flagged cell, with columns track_id, t_from, t_to, issue and verdict.
  A row becomes an item only when its verdict is STILL_NEEDS_RESEED (the check still finds the
  problem in the current seeds); a fixed_verdict column (the verdict of a later recheck) is read
  instead of verdict when present. issue is SAME_ID_SEEDS_FAR_APART (two far-apart clicks of one
  id on one frame) or JUMP (a step longer than the motion cap); DOUBLE_CANDIDATE rows (a mask
  that may hold two cells) are skipped, since the review ranks those itself. When the cell has
  no click on t_from, the item is placed at new_z_px,new_y_px,new_x_px, else at
  off_z_px,off_y_px,off_x_px; a new_note or off_note column is shown with the item.
--proposals: seed rows t,z,y,x,track_id of ids proposed as a second cell. --detail: per anchor
  track_id, t and host (the cell whose mask holds it); optionally z,y,x (rows are matched by
  position first), kind (a value starting with SUPPRESSED marks an id that already exists),
  confidence, dz, sep_um and label_nz.
--manual: cell,t_from,t_to,z,y,x,reason,instruction and optionally proposed_id.

One row per item to decide, ordered by cell, then frame, and numbered 1..N, with the columns
item,kind,cell,proposed_id,t_from,t_to,z,y,x,instruction. Kinds: PROPOSAL (a new id proposed
inside a cell's blob; y keeps it, u deletes all its anchors), ANCHOR_EXISTING (one anchor of an
id; u removes that anchor), SAME_ID (two far-apart clicks of one id on a frame), JUMP (a track
step over the motion cap) and MANUAL (a hand-written item from --manual). Verdicts re-attach by
(kind, cell, proposed_id, t_from), so the list can be regenerated after a rebuild.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_from_seeds as B

OUT_COLUMNS = ["item", "kind", "cell", "proposed_id", "t_from", "t_to", "z", "y", "x", "instruction"]
KIND_ORDER = {"PROPOSAL": 0, "ANCHOR_EXISTING": 1, "SAME_ID": 2, "JUMP": 3, "MANUAL": 4}
MANUAL_COLUMNS = ("cell", "t_from", "t_to", "z", "y", "x", "reason", "instruction")
ISSUE_KIND = {"SAME_ID_SEEDS_FAR_APART": "SAME_ID", "JUMP": "JUMP"}
SKIP_ISSUES = {"DOUBLE_CANDIDATE"}
KEY = ["t", "z", "y", "x", "track_id"]


def read_seeds(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in ("t", "z", "y", "x", "track_id"):
        if c not in df.columns:
            raise ValueError(f"{Path(path).name}: missing column {c!r}")
        df[c] = df[c].round().astype(int)
    if "parent_id" in df.columns:
        df["parent_id"] = pd.to_numeric(df["parent_id"], errors="coerce").fillna(0).round().astype(int)
    else:
        df["parent_id"] = 0
    return df


def _um(a, b, xy_um: float, z_um: float) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.linalg.norm((a - b) * np.array([z_um, xy_um, xy_um])))


def _clip160(s: str) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= 160 else s[:157] + "..."


def worklist_items(wl: pd.DataFrame, seeds: pd.DataFrame, every: int = 1) -> list[dict]:
    """SAME_ID and JUMP items from the worklist rows still marked STILL_NEEDS_RESEED."""
    vcol = "fixed_verdict" if "fixed_verdict" in wl.columns else "verdict"
    out = []
    for i, r in wl.iterrows():
        if str(r[vcol]).strip() != "STILL_NEEDS_RESEED":
            continue
        issue = str(r["issue"]).strip()
        if issue in SKIP_ISSUES:
            continue
        if issue not in ISSUE_KIND:
            raise ValueError(f"worklist row {i + 2} (cell {r['track_id']} t{r['t_from']}): issue "
                             f"{issue!r} is not one of {sorted(ISSUE_KIND)}")
        kind = ISSUE_KIND[issue]
        cell, t0, t1 = int(r["track_id"]), int(r["t_from"]), int(r["t_to"])
        here = seeds[(seeds.track_id == cell) & (seeds.t == t0)]
        if len(here):
            z, y, x = (int(round(float(here[c].mean()))) for c in ("z", "y", "x"))
            src = "seed"
        else:
            z = y = x = -1
            for pfx in ("new_", "off_"):
                if all(f"{pfx}{c}_px" in wl.columns for c in ("z", "y", "x")) and \
                        all(int(r[f"{pfx}{c}_px"]) >= 0 for c in ("z", "y", "x")):
                    z, y, x = (int(r[f"{pfx}{c}_px"]) for c in ("z", "y", "x"))
                    src = f"{pfx}peak"
                    break
            if z < 0:
                raise ValueError(f"worklist row {i + 2}: cell {cell} has no seed at t{t0} and no "
                                 f"usable new_/off_ z/y/x")
        note = _clip160(r.get("new_note", "") if isinstance(r.get("new_note", ""), str)
                        and str(r.get("new_note", "")).strip() else r.get("off_note", ""))
        if kind == "SAME_ID":
            instr = (f"{note}; two cells: select the stray click (3), Fork to a new id, then y; "
                     f"one tall cell: y; u = leave it (no change)")
        else:
            instr = (f"{note}; re-click cell {cell} on its body at t{t0} (3, drag the point) or "
                     f"cut here (s) if the track hopped; y = right or fixed, u = no change")
        out.append(dict(kind=kind, cell=cell, proposed_id=0, t_from=t0, t_to=t1, z=z, y=y, x=x,
                        instruction=instr, _src=src))
    return out


def _md_line(md_text: str | None, pid: int) -> str:
    if not md_text:
        return ""
    m = re.search(rf"^.*\bid {pid}\b.*$", md_text, flags=re.M)
    if not m:
        return ""
    line = m.group(0).strip().strip("|-* ").replace("|", " · ")
    return _clip160(line)


def _detail_row(detail: pd.DataFrame | None, pid: int, t: int, z: int, y: int, x: int):
    """The detail row of one anchor: by coordinates (ids may be renumbered after the detail file
    was written), else by (id, frame), else the id's first row."""
    if detail is None or not len(detail):
        return None

    def col(c):                                   # a missing or blank cell never matches
        return pd.to_numeric(detail[c], errors="coerce")

    conds = []
    if all(c in detail.columns for c in ("t", "z", "y", "x")):
        conds.append((col("t") == t) & (col("z") == z) & (col("y") == y) & (col("x") == x))
    conds.append((col("track_id") == pid) & (col("t") == t))
    conds.append(col("track_id") == pid)
    for cond in conds:
        dd = detail[cond]
        if len(dd):
            return dd.iloc[0]
    return None


def _detail_extra(d, host: int) -> str:
    conf = str(d.get("confidence", "")).strip()
    return ((f"; {conf} confidence" if conf else "")
            + (f"; far-z side dz={int(d['dz'])}" if "dz" in d and pd.notna(d["dz"]) else "")
            + (f", {float(d['sep_um']):.1f} um from cell {host}'s seed" if "sep_um" in d
               and pd.notna(d["sep_um"]) else "")
            + (f"; blob spans {int(d['label_nz'])} planes" if "label_nz" in d
               and pd.notna(d["label_nz"]) else ""))


def proposal_items(prop: pd.DataFrame, seeds: pd.DataFrame, detail: pd.DataFrame | None = None,
                   base: pd.DataFrame | None = None, md_text: str | None = None,
                   every: int = 1, warn=print, *, xy_um: float, z_um: float) -> list[dict]:
    """PROPOSAL and ANCHOR_EXISTING items, one per anchor.

    The first anchor of a new id is the PROPOSAL and spans all its anchors' frames; every other
    anchor is an ANCHOR_EXISTING item on its own frame. The host cell comes from the detail row,
    or without one from the nearest other seed on the first anchor's frame.
    """
    prop = prop.copy()
    for c in ("t", "z", "y", "x", "track_id"):
        prop[c] = prop[c].round().astype(int)
    pk = prop[KEY].drop_duplicates()
    is_prop = seeds.merge(pk.assign(_p=1), on=KEY, how="left")["_p"].fillna(0).astype(bool).to_numpy()
    non_prop = seeds[~is_prop]
    base_given = base is not None
    base = non_prop if base is None else base
    missing = pk.merge(seeds[KEY].drop_duplicates().assign(_s=1), on=KEY, how="left")
    for r in missing[missing["_s"].isna()].itertuples(index=False):
        warn(f"[decisions] warning: proposal row id {r.track_id} t{r.t} ({r.z},{r.y},{r.x}) is not "
             f"in the seeds table; u on it removes nothing")
    out = []
    for pid, g in prop.groupby("track_id", sort=True):
        pid = int(pid)
        g = g.sort_values(["t", "z", "y", "x"])
        anchors = [(int(r.t), int(r.z), int(r.y), int(r.x)) for r in g.itertuples(index=False)]
        t0, t1 = anchors[0][0], anchors[-1][0]
        N = len(anchors)
        d0 = _detail_row(detail, pid, *anchors[0])
        if d0 is not None:
            id_kind = ("ANCHOR_EXISTING" if str(d0.get("kind", "UNSEEDED")).startswith("SUPPRESSED")
                       else "PROPOSAL")
            host = int(d0["host"])
            src = "detail"
            inferred = ""
        else:
            id_kind = "ANCHOR_EXISTING" if (non_prop.track_id == pid).any() else "PROPOSAL"
            z, y, x = anchors[0][1:]
            same_t = non_prop[(non_prop.t == t0) & (non_prop.track_id != pid)]
            if not len(same_t):
                same_t = non_prop[(abs(non_prop.t - t0) <= 2 * max(1, every)) & (non_prop.track_id != pid)]
            if not len(same_t):
                raise ValueError(f"proposal id {pid} t{t0}: no other seed within 2 frames to infer "
                                 f"its host cell; give --detail")
            dist = [_um((z, y, x), (rr.z, rr.y, rr.x), xy_um, z_um)
                    for rr in same_t.itertuples(index=False)]
            host = int(same_t.iloc[int(np.argmin(dist))].track_id)
            src = "inferred"
            inferred = f"; host inferred (nearest seed {min(dist):.1f} um away)"
            warn(f"[decisions] id {pid}: host cell {host} inferred (no detail row)")
        md = _md_line(md_text, pid)
        for k, (t, z, y, x) in enumerate(anchors):
            d = _detail_row(detail, pid, t, z, y, x)
            host_k = int(d["host"]) if (d is not None and "host" in d and pd.notna(d["host"])) else host
            extra = (_detail_extra(d, host_k) if d is not None else "") + inferred
            nth = f"{k + 1}/{N}" if N > 1 else ""
            if id_kind == "PROPOSAL" and k == 0:
                kind, tf, tt = "PROPOSAL", t0, t1
                span = f"t{t0}" + (f"-{t1}" if t1 != t0 else "")
                instr = (f"proposed second seed, id {pid}, inside cell {host_k}'s blob ({span}"
                         + (f", {N} anchors, this is anchor {nth} at t{t}" if N > 1 else "") + f"{extra}); "
                         f"y = accept if a second cell is here, u = reject if cell {host_k} is one cell"
                         + (f" (removes all {N} anchors of id {pid})"
                            if N > 1 else ""))
            else:
                kind, tf, tt = "ANCHOR_EXISTING", t, t
                # only clicks of an existing id (or an id named in --base) are protected
                clash = base[(base.track_id == pid) & (base.t == t)] \
                    if (id_kind == "ANCHOR_EXISTING" or base_given) else base.iloc[:0]
                if len(clash):
                    c = clash.iloc[0]
                    raise ValueError(f"ANCHOR_EXISTING id {pid} t{t}: id {pid} already has a click "
                                     f"at t{int(c.t)} ({int(c.z)},{int(c.y)},{int(c.x)}) that a "
                                     f"reject would delete; anchor another frame.")
                what = (f"anchor {nth + ' ' if nth else ''}(t{t}) of proposed id {pid}" if id_kind == "PROPOSAL"
                        else f"anchor {nth + ' ' if nth else ''}(t{t}) for existing id {pid}")
                instr = (f"{what} in cell {host_k}'s blob ({extra.lstrip('; ') or 'no detail row'}); "
                         f"y = accept if id {pid} is here at t{t}, u = reject, removes only this anchor")
            if md:
                instr += f" · {md}"
            out.append(dict(kind=kind, cell=host_k, proposed_id=pid, t_from=tf, t_to=tt, z=z, y=y, x=x,
                            instruction=" ".join(instr.split()), _src=src))
    return out


def manual_items(man: pd.DataFrame, every: int = 1) -> list[dict]:
    """MANUAL items, one per row of the --manual table; a bad row raises naming the row."""
    missing = [c for c in MANUAL_COLUMNS if c not in man.columns]
    if missing:
        raise ValueError(f"manual items: missing column(s) {missing}; expected "
                         f"{','.join(MANUAL_COLUMNS)} (+ optional proposed_id)")
    out = []
    for i, r in man.iterrows():
        where = f"manual row {i + 2}"
        try:
            cell, t0, t1 = int(r["cell"]), int(r["t_from"]), int(r["t_to"])
            z, y, x = int(r["z"]), int(r["y"]), int(r["x"])
            raw = r["proposed_id"] if "proposed_id" in man.columns else None
            pid = int(float(raw)) if (raw is not None and pd.notna(raw) and str(raw).strip() != "") else 0
        except (TypeError, ValueError) as e:
            raise ValueError(f"{where}: not an integer ({e})") from None
        if cell <= 0 or pid < 0:
            raise ValueError(f"{where}: cell must be > 0 and proposed_id >= 0 (got {cell}, {pid})")
        if t1 < t0 or min(z, y, x) < 0:
            raise ValueError(f"{where}: bad span/coordinates t{t0}-{t1} ({z},{y},{x})")
        instr = " ".join(str(r["instruction"]).split()) if pd.notna(r["instruction"]) else ""
        if not instr:
            raise ValueError(f"{where}: empty instruction")
        if not re.search(r"\bu\s*=", instr):
            instr += "; y = done, u = not a real issue (no seed change)"
        # 'a' gives every click a new id, so on a multi-frame item it belongs on the first frame
        # only; no hint when the instruction already covers it ("sticky", "already marked/clicked")
        if t1 > t0 and not re.search(r"\bsticky\b|already (marked|clicked)", instr, re.I):
            instr += ("; spans frames: press a only on the first frame you mark this cell, on "
                      "later frames focus its id with n/b, then 2 and click")
        out.append(dict(kind="MANUAL", cell=cell, proposed_id=pid, t_from=t0, t_to=t1, z=z, y=y, x=x,
                        instruction=instr, _src="manual"))
    return out


def verdict_key(it) -> tuple:
    """The key a verdict is stored under in review, as eht_annot.app.seed.decision_key."""
    return (str(it["kind"]), int(it["cell"]), int(it["proposed_id"]), int(it["t_from"]))


def build(items: list[dict], every: int = 1) -> pd.DataFrame:
    """Order by cell, frame and kind, number 1..N, check the frame grid and the verdict keys."""
    every = max(1, int(every))
    rows = sorted(items, key=lambda r: (int(r["cell"]), int(r["t_from"]), KIND_ORDER[r["kind"]],
                                        int(r["proposed_id"])))
    seen: dict[tuple, dict] = {}
    for r in rows:
        if int(r["t_from"]) % every or int(r["t_to"]) % every:
            raise ValueError(f"{r['kind']} cell {r['cell']} t{r['t_from']}-{r['t_to']}: not on the "
                             f"every-{every} grid")
        k = verdict_key(r)
        if k in seen:
            a = seen[k]
            raise ValueError(f"{r['kind']} cell {r['cell']} id {r['proposed_id']} t{r['t_from']}: two "
                             f"items share one verdict key, at ({a['z']},{a['y']},{a['x']}) and "
                             f"({r['z']},{r['y']},{r['x']}); merge them or give them different "
                             f"frames.")
        seen[k] = r
    df = pd.DataFrame([{k: r[k] for k in OUT_COLUMNS if k != "item"} for r in rows])
    df.insert(0, "item", np.arange(1, len(df) + 1))
    return df[OUT_COLUMNS]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worklist", required=True,
                    help="flagged cells from a quality check (track_id, t_from, t_to, issue, verdict "
                         "or fixed_verdict); rows marked STILL_NEEDS_RESEED become SAME_ID or JUMP "
                         "items (see above)")
    ap.add_argument("--seeds", required=True, help="current seeds.csv, proposals included")
    ap.add_argument("--proposals", help="seed rows of the proposed ids (t,z,y,x,track_id,parent_id)")
    ap.add_argument("--detail", help="proposal details: track_id, t, host, optionally z,y,x, kind, "
                                     "confidence, dz, sep_um, label_nz (default: "
                                     "proposals_detail.csv beside --proposals)")
    ap.add_argument("--manifest", help="with --proposals: the movie's reconstructed/<movie>/"
                                       "manifest_recon.json, for the voxel size")
    ap.add_argument("--xy-um", type=float, default=None,
                    help="xy voxel size in um, instead of the manifest's")
    ap.add_argument("--z-um", type=float, default=None,
                    help="z voxel size in um, instead of the manifest's")
    ap.add_argument("--md", help="notes file; its first line naming 'id <P>' is added to id P's items")
    ap.add_argument("--base", help="seeds.csv before the proposals; an anchor on a frame where its "
                                   "id already has a click is refused")
    ap.add_argument("--manual", help="hand-written items: cell,t_from,t_to,z,y,x,reason,instruction"
                                     "[,proposed_id]")
    ap.add_argument("--every", type=int, default=1,
                    help="checkpoint interval of the seeds (default %(default)s)")
    ap.add_argument("--out", required=True, help="output decisions CSV")
    a = ap.parse_args(argv)

    seeds = read_seeds(a.seeds)
    wl = pd.read_csv(a.worklist)
    items = worklist_items(wl, seeds, a.every)
    n_wl = len(items)
    if a.proposals:
        xy_um, z_um = B.resolve_voxel_size(a.xy_um, a.z_um, a.manifest)
        prop = read_seeds(a.proposals)
        detail_path = Path(a.detail) if a.detail else Path(a.proposals).with_name("proposals_detail.csv")
        detail = pd.read_csv(detail_path) if detail_path.exists() else None
        if detail is None:
            print(f"[decisions] no {detail_path.name}; host cells will be inferred")
        base = read_seeds(a.base) if a.base else None
        md = Path(a.md).read_text() if a.md else None
        items += proposal_items(prop, seeds, detail, base, md, a.every, xy_um=xy_um, z_um=z_um)
    n_prop = len(items) - n_wl
    if a.manual:
        items += manual_items(pd.read_csv(a.manual), a.every)
    n_man = len(items) - n_wl - n_prop
    df = build(items, a.every)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False, lineterminator="\n")
    kinds = df["kind"].value_counts().to_dict()
    print(f"[decisions] {len(df)} item(s) -> {a.out}  ({n_wl} from the worklist, "
          f"{n_prop} proposal anchor(s), {n_man} manual; {kinds})")
    for r in df.itertuples(index=False):
        print(f"[decisions]   {r.item:>3}  cell {r.cell:>2}  t{r.t_from}{'-' + str(r.t_to) if r.t_to != r.t_from else ''}"
              f"  {r.kind:<16} id {r.proposed_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
