"""Event-sourced annotation store: states and corrected masks are rebuilt by replaying the active
events over a read-only base label volume. Undo and redo are appended as events."""
from __future__ import annotations
from pathlib import Path
import tifffile

from eht_annot.store import schema
from eht_annot.store.events import EventLog
from eht_annot.store.masks import load_patch, save_patch, materialize_frame
from eht_annot.store.revisions import source_sha256


def resolve_active_events(all_events):
    """Return (active_events, undo_stack). A new commit clears the redo history."""
    op_ids = {e["operation_id"] for e in all_events
              if e.get("operation_type") not in ("undo", "redo")}
    reverted = set()
    undo_stack = []
    for e in all_events:
        t = e.get("operation_type")
        if t == "undo":
            tgt = e.get("revert_of")
            if tgt in op_ids and tgt not in reverted:
                reverted.add(tgt)
                undo_stack.append(tgt)
        elif t == "redo":
            if undo_stack:
                reverted.discard(undo_stack.pop())
        else:
            undo_stack.clear()
    active = [e for e in all_events
              if e.get("operation_type") not in ("undo", "redo")
              and e["operation_id"] not in reverted]
    return active, undo_stack


class AnnotationStore:
    def __init__(self, base_labels_path, store_dir):
        self.base_labels_path = Path(base_labels_path)
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.patch_dir = self.store_dir / "patches"
        self.patch_dir.mkdir(exist_ok=True)
        self.events = EventLog(self.store_dir / "annotation_events.jsonl")
        self._integrity_path = self.store_dir / "source_sha256.txt"
        self._base = None
        self._check_or_record_integrity()

    # ---- lifecycle ----
    @classmethod
    def open(cls, base_labels_path, store_dir):
        return cls(base_labels_path, store_dir)

    def _check_or_record_integrity(self):
        digest = source_sha256(self.base_labels_path)
        if self._integrity_path.exists():
            if self._integrity_path.read_text().strip() != digest:
                raise RuntimeError("the base labels differ from the ones this store was made for")
        else:
            self._integrity_path.write_text(digest)

    @property
    def base(self):
        if self._base is None:
            self._base = tifffile.memmap(self.base_labels_path, mode="r")
        return self._base

    # ---- active events ----
    def _resolved_active(self) -> list:
        """Active ops after undo/redo, without the reset filter."""
        active, _ = resolve_active_events(self.events.read_all())
        return active

    def _active_events(self) -> list:
        active = self._resolved_active()
        # reset_all hides earlier events on read; they stay in the log
        last_reset = max((i for i, e in enumerate(active)
                          if e.get("operation_type") == "reset_all"), default=-1)
        return active[last_reset + 1:]

    def _removed_branches(self):
        """Branches removed by an active 'remove_track' event."""
        return {e["branch_id"] for e in self._active_events()
                if e.get("operation_type") == "remove_track"}

    def _redo_available(self) -> bool:
        _, undo_stack = resolve_active_events(self.events.read_all())
        return bool(undo_stack)

    # ---- track merge ----
    def _merge_alias(self):
        """Return branch and lineage alias maps from active 'merge_track' events."""
        b, ln = {}, {}
        for e in self._active_events():
            if e.get("operation_type") == "merge_track":
                b[e["from_branch"]] = e["into_branch"]
                if e.get("from_lineage") is not None:
                    ln[e["from_lineage"]] = e.get("into_lineage")

        def resolve(m, x):
            seen = set()
            while x in m and x not in seen:
                seen.add(x); x = m[x]
            return x
        return ({k: resolve(b, k) for k in b}, {k: resolve(ln, k) for k in ln})

    # ---- derived read state ----
    def _state_rows(self) -> list:
        balias, lalias = self._merge_alias()
        removed = self._removed_branches()
        rows = {}
        for e in self._active_events():
            for r in e.get("state_rows", []):
                br = balias.get(r["branch_id"], r["branch_id"])
                if r["branch_id"] in removed or br in removed:
                    continue
                rr = dict(r)
                rr["branch_id"] = br
                rr["lineage_id"] = lalias.get(r["lineage_id"], r["lineage_id"])
                rows[(br, r["frame"])] = rr        # last active writer wins
        return list(rows.values())

    def _patches_for_frame(self, frame) -> list:
        pats = []
        for e in self._active_events():
            for pf in e.get("patch_files", []):
                p = load_patch(self.patch_dir / pf)
                if p.frame == frame:
                    pats.append(p)
        return pats

    def materialize(self, frame):
        return materialize_frame(self.base[frame], self._patches_for_frame(frame))

    # ---- write path ----
    def commit(self, operation: dict, patches=None, state_rows=None, edge_rows=None) -> int:
        ot = operation.get("operation_type")
        if ot not in schema.EVENT_TYPES or ot in ("undo", "redo"):
            raise ValueError(f"invalid operation_type {ot!r} for commit")
        oid = operation.get("operation_id")
        if oid in {e["operation_id"] for e in self.events.read_all()}:
            raise ValueError(f"duplicate operation_id {oid!r}")
        patches = patches or []
        rev = self.events.next_revision()
        patch_files = []
        for i, p in enumerate(patches):
            fn = f"rev{rev:05d}_f{p.frame:04d}_{i}.npz"
            save_patch(self.patch_dir / fn, p)
            patch_files.append(fn)
        ev = dict(operation)
        ev["patch_files"] = patch_files
        if state_rows:
            ev["state_rows"] = [
                schema.StateRow(**{**r, "revision": rev,
                                   "frame": int(r["frame"]),
                                   "object_label": int(r["object_label"])}).validate().as_record()
                for r in state_rows
            ]
        if edge_rows:
            ev["edge_rows"] = [schema.EdgeRow(**r).validate().as_record() for r in edge_rows]
        return self.events.append(ev)

    def undo(self) -> int:
        active = self._resolved_active()          # unfiltered, so a reset can be undone
        if not active:
            raise RuntimeError("nothing to undo")
        target = active[-1]
        return self.events.append({"operation_id": f"undo::rev{self.events.next_revision()}",
                                   "operation_type": "undo", "revert_of": target["operation_id"]})

    def redo(self) -> int:
        if not self._redo_available():
            raise RuntimeError("nothing to redo")
        return self.events.append({"operation_id": f"redo::rev{self.events.next_revision()}",
                                   "operation_type": "redo"})
