"""napari mask annotator: follow a cell over the corrected labels and fix its masks by painting.

The 'EHT' dock holds the buttons and the keys mirror them. Every edit is saved through the
AnnotationStore.
"""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from eht_annot.propagate import propagate_mask, overlap_label, interpolate_z_between_anchors
from eht_annot.app import transactions_ui as tx

KEYMAP = ("Keys: E enroll, Space accept track, L cell ends, [ ] scrub, - = step size, M merge, "
          "S split, X split in Z, Y split in XY, Enter done, D division, P draw, I interpolate Z, "
          "Shift-P grow, Shift-E erase, Shift-C claim, Shift-K skip, Tab next cell, Ctrl-Z undo, "
          "Esc cancel.")


class AnnotationViewer:
    def __init__(self, model, movie, manifest, labels, membrane, proposals_dir=None):
        import napari
        self.model = model
        self.store = model.store
        self.movie = movie
        self.labels = labels                     # TZYX base labels, read-only
        self.membrane = membrane                 # TZYX membrane
        self.xy_um = float(manifest["xy_um"])
        self.z_um = float(manifest["z_um"])
        self.scale4 = (1.0, self.z_um, self.xy_um, self.xy_um)
        self.scale3 = np.array([self.z_um, self.xy_um, self.xy_um])
        self.T = labels.shape[0]
        self.mode = "review"
        self.current_branch = None
        self.branch_state = {}                   # branch_id -> {"frame": int, "mask": ndarray}
        self._branch_code = {}                   # branch_id -> small int for the identity layer
        self._track = {}                         # current cell's predicted path: frame -> mask
        self._accepted = set()                   # reviewed branch_ids
        self._step_size = 5                      # frames per [ / ] step
        self._enroll_sel = {}                    # (frame, label) -> True, provisional selection
        self._tx = None
        # next new label id; patches can hold labels above the base max
        self._label_counter = int(np.asarray(labels).max())

        self.viewer = napari.Viewer(ndisplay=3, title=f"EHT: {movie}")
        self.viewer.add_image(np.asarray(membrane), name="membrane", colormap="gray",
                              scale=self.scale4, blending="additive")
        # segmentation layer shows the corrected labels (uint16 when they fit)
        _base = np.asarray(labels)
        _dtype = np.uint16 if int(_base.max() if _base.size else 0) < 60000 else _base.dtype
        self.base = self.viewer.add_labels(np.array(_base, dtype=_dtype), name="segmentation",
                                           scale=self.scale4, opacity=0.4)
        self.identity = self.viewer.add_labels(
            np.zeros(labels.shape, np.uint16), name="tracked cells", scale=self.scale4, opacity=0.75)
        # paint overlay for draw, merge and split
        self.draw = self.viewer.add_labels(
            np.zeros(labels.shape, np.uint8), name="paint", scale=self.scale4, opacity=0.6)

        # viewer-level callback fires whichever layer is active
        self.viewer.mouse_drag_callbacks.append(self._on_click)
        self.viewer.layers.selection.active = self.base

        # show saved edits before anything else
        self._materialize_at_startup()

        # proposals mode (--proposals)
        self.props, self.prop_i = None, 0
        if proposals_dir is not None:
            from eht_annot.app import proposals as _P
            base_sha = (self.store.store_dir / "source_sha256.txt").read_text().strip()
            self.props = _P.load_set(proposals_dir, expect_base_sha=base_sha)
            print(f"[proposals] {len(self.props)} item(s) from {proposals_dir}")

        self._bind_keys()
        self._build_panel()
        if self.props:
            self._prop_goto()


    # ---------- proposals mode (--proposals) ----------
    def _prop_current(self):
        if not self.props or not (0 <= self.prop_i < len(self.props)):
            return None
        return self.props[self.prop_i]

    def _prop_goto(self, _=None):
        """Show the current proposal: go to its frame and target cell, and describe it."""
        p = self._prop_current()
        if p is None:
            print("[proposals] no items left.")
            return
        z_mid = (p.bbox[0] + p.bbox[1]) // 2
        self._focus_on(p.to_id, p.frame, z_mid)
        print(f"[proposals] {self.prop_i + 1}/{len(self.props)}: {p.headline}")
        if p.reason:
            print(f'[proposals]   "{p.reason}"')
        if p.warning:
            print(f"[proposals]   {p.warning}")
        print("[proposals]   Shift-A accept, Shift-R reject")

    def _prop_advance(self):
        self.prop_i += 1
        if self.prop_i >= len(self.props):
            print(f"[proposals] that was the last of {len(self.props)} items.")
            return
        self._prop_goto()

    def _prop_accept(self, _=None):
        """Shift-A: apply this proposal as an undoable edit."""
        from eht_annot.app import proposals as _P
        from eht_annot.store.masks import apply_patch
        p = self._prop_current()
        if p is None:
            return
        cur = self.store.materialize(p.frame)
        if _P.is_stale(cur, p):
            print(f"[proposals] refused {p.item_id}: the region changed after the set was made.")
            self._prop_advance()
            return
        patch, n = _P.build_patch(cur, p)
        if patch is None:
            print(f"[proposals] refused {p.item_id}: no voxel in it belongs to {p.from_id}.")
            self._prop_advance()
            return
        new = cur.copy()
        apply_patch(new, patch)
        tx._commit_label_edit(self, p.frame, new, "join", f"proposal-{p.item_id}")
        self._refresh_seg([p.frame])
        self._refresh_panel()
        print(f"[proposals] accepted {p.item_id}: moved {n} voxels {p.from_id} -> {p.to_id} "
              f"on frame {p.frame} (Ctrl-Z undoes).")
        self._prop_advance()

    def _prop_reject(self, _=None):
        p = self._prop_current()
        if p is None:
            return
        print(f"[proposals] rejected {p.item_id}; no mask change.")
        self._prop_advance()

    # ---------- info / status ----------
    def info(self):
        print(KEYMAP)
        print(self._status_line())

    def _status_line(self):
        n = len(self.model.roster)
        done = ", all done" if (len(self._accepted) == n and n > 0) else ""
        return f"{self.movie}: {n} tracked cell(s), {len(self._accepted)} reviewed{done}"

    def _frame(self):
        return int(self.viewer.dims.current_step[0])

    def _goto(self, frame):
        step = list(self.viewer.dims.current_step)
        step[0] = int(np.clip(frame, 0, self.T - 1))
        self.viewer.dims.current_step = tuple(step)

    # ---------- picking (3D ray cast) ----------
    def _pick_label(self, layer, event):
        """Return the segmentation label under the click ray (0 if background)."""
        # get_value needs dims_displayed as a list, not a tuple
        val = layer.get_value(event.position, view_direction=event.view_direction,
                              dims_displayed=list(event.dims_displayed), world=True)
        return int(val) if val else 0

    def _pick_branch(self, event):
        """Return the tracked branch_id under the click ray, or None."""
        val = self.identity.get_value(event.position, view_direction=event.view_direction,
                                      dims_displayed=list(event.dims_displayed), world=True)
        code = int(val) if val else 0
        if not code:
            return None
        for bid, c in self._branch_code.items():
            if c == code:
                return bid
        return None

    def _code(self, branch_id):
        return self._branch_code.setdefault(branch_id, len(self._branch_code) + 1)

    def _paint_identity(self, frame, mask, branch_id):
        self.identity.data[frame][mask] = self._code(branch_id)
        self.identity.refresh()

    def _materialize_at_startup(self):
        """Apply saved edits to the segmentation layer; patches are read once and grouped by frame."""
        from eht_annot.store.annotation_store import load_patch, materialize_frame
        by_frame = {}
        n_patch = 0
        for e in self.store._active_events():
            for pf in e.get("patch_files", []):
                try:
                    p = load_patch(self.store.patch_dir / pf)
                except Exception as exc:            # skip unreadable patches
                    print(f"[load] skipped unreadable patch {pf} ({exc})")
                    continue
                by_frame.setdefault(int(p.frame), []).append(p)
                n_patch += 1
        for f, pats in by_frame.items():
            if 0 <= f < self.T:
                self.base.data[f] = materialize_frame(self.store.base[f], pats)
        self.base.refresh()
        n_ev = len(self.store._active_events())
        if n_patch:
            print(f"[load] {n_ev} saved edit(s): {n_patch} patch(es) on {len(by_frame)} frame(s).")
        else:
            print("[load] no saved edits in this store.")
        return len(by_frame)

    def _disarm_stray_brush(self):
        """Set every layer except the paint overlay to pan_zoom (napari's own P arms a brush)."""
        for lyr in list(self.viewer.layers):
            if lyr is self.draw:
                continue
            if getattr(lyr, "mode", None) not in (None, "pan_zoom"):
                lyr.mode = "pan_zoom"

    def _refresh_seg(self, frames=None):
        """Show the corrected labels for `frames` (all frames if None)."""
        for f in (range(self.T) if frames is None else frames):
            self.base.data[f] = self.store.materialize(f)
        self.base.refresh()

    # ---------- whole-track review ----------
    def _lost_frame(self, b):
        """First frame where cell b was marked lost, or None."""
        frames = [r["frame"] for r in self.store._state_rows()
                  if r["branch_id"] == b and r.get("fate") == "lost"]
        return min(frames) if frames else None

    def _track_current(self, from_frame=None):
        """Propagate the current cell over the corrected labels and paint its path."""
        b = self.current_branch
        if b is None or b not in self.branch_state:
            self._track = {}
            self._refresh_panel()
            return
        start = from_frame if from_frame is not None else self.branch_state[b]["frame"]
        end = self._lost_frame(b)
        mask = np.asarray(self.branch_state[b]["mask"], bool)
        self._track = {start: mask}
        empty_run = 0
        for f in range(start + 1, self.T):
            if end is not None and f > end:       # stop at the recorded end
                break
            mask = propagate_mask(self.store.materialize(f), mask)
            if mask.any():
                self._track[f] = mask
                empty_run = 0
            else:
                empty_run += 1
                if empty_run >= 2:               # lost for 2 frames in a row
                    break
        code = self._code(b)
        self.identity.data[self.identity.data == code] = 0    # clear stale paint for this cell
        for f, m in self._track.items():
            if m.any():
                self.identity.data[f][m] = code
        self.identity.refresh()
        self._goto(start)
        self._refresh_panel()

    def _step(self, delta):
        self._goto(self._frame() + int(delta) * self._step_size)
        self._refresh_panel()

    def _set_step(self, s):
        self._step_size = max(1, int(s))
        self._refresh_panel()

    def _commit_confirmed(self, b, frame, object_label):
        self.store.commit(
            {"operation_id": f"confirm-{b}-{frame}-r{self.store.events.next_revision()}",
             "operation_type": "confirm", "frame": int(frame), "branch_id": b},
            state_rows=[{"lineage_id": self.model.roster[b]["lineage_id"], "branch_id": b,
                         "frame": int(frame), "object_label": int(object_label),
                         "z": -1.0, "y": -1.0, "x": -1.0, "review_status": "confirmed",
                         "fate": "active", "decision_source": "human", "confidence": 1.0,
                         "revision": 0}])

    def _advance_to_next_cell(self):
        for b in self.model.roster:
            if b not in self._accepted:
                self.current_branch = b
                self._track_current()
                return
        self._track = {}
        self.current_branch = None
        self._refresh_panel()

    def _accept_track(self, viewer=None):
        """Confirm every frame of the current track, mark the cell reviewed, and advance."""
        if self.mode != "review":
            return
        b = self.current_branch
        if b is None or not self._track:
            return
        for f in sorted(self._track):
            lbl, _ = overlap_label(self.store.materialize(f), self._track[f])
            self._commit_confirmed(b, f, int(lbl))
        self._accepted.add(b)
        print(f"{b}: accepted whole track ({len(self._track)} frame(s)).")
        self._advance_to_next_cell()
        self._refresh_panel()

    def _lost_here(self, viewer=None):
        """End the cell at the current frame: confirm up to it, drop later frames, record 'lost'."""
        if self.mode != "review":
            return
        b = self.current_branch
        if b is None or not self._track:
            return
        x = self._frame()
        code = self._code(b)
        for f in sorted(self._track):
            if f <= x:
                lbl, _ = overlap_label(self.store.materialize(f), self._track[f])
                self._commit_confirmed(b, f, int(lbl))
            else:
                self.identity.data[f][self.identity.data[f] == code] = 0   # drop frames after the end
        self._track = {f: m for f, m in self._track.items() if f <= x}
        self.identity.refresh()
        self.store.commit(
            {"operation_id": f"lost-{b}-{x}-r{self.store.events.next_revision()}",
             "operation_type": "fate", "frame": int(x), "branch_id": b},
            state_rows=[{"lineage_id": self.model.roster[b]["lineage_id"], "branch_id": b,
                         "frame": int(x), "object_label": 0, "z": -1.0, "y": -1.0, "x": -1.0,
                         "review_status": "confirmed", "fate": "lost", "decision_source": "human",
                         "confidence": 1.0, "revision": 0}])
        self._accepted.add(b)
        print(f"{b}: cell ends at frame {x} (track truncated there).")
        self._advance_to_next_cell()
        self._refresh_panel()

    def _on_click(self, viewer, event):
        lbl = self._pick_label(self.base, event)
        frame = self._frame()
        if self.mode == "enroll":
            if lbl:
                self._enroll_here(lbl, frame)
            else:
                print("no cell under the click; click a cell body with the segmentation layer shown.")
        elif self.mode == "division":
            tx.on_click(self, lbl, frame)
        elif self.mode == "zcut":
            if lbl:
                self._zcut_click(int(lbl))
            else:
                print("Split in Z: click directly on the mask you want to cut.")
        elif self.mode == "review" and lbl:                # fix a drift here
            b = self.current_branch
            if b is not None:
                mask = self.store.materialize(frame) == lbl
                if mask.any():
                    self.branch_state[b] = {"frame": frame, "mask": mask}
                    self._track_current(from_frame=frame)
                    print(f"fixed {b} at frame {frame}")
        # merge, split and draw paint the overlay directly
        self._refresh_panel()

    # ---------- enroll ----------
    def _toggle_enroll(self, viewer=None):
        if self.mode == "enroll":                 # Done enrolling
            self.mode = "review"
            self._commit_enrollment()
        elif self.mode == "review":
            self.mode = "enroll"
        self._refresh_panel()

    def _enroll_here(self, label, frame):
        """Toggle a cell's provisional selection; nothing is committed until Done enrolling."""
        key = (int(frame), int(label))
        mask = self.store.materialize(frame) == label
        if key in self._enroll_sel:
            del self._enroll_sel[key]
            self.identity.data[frame][mask] = 0
            self.identity.refresh()
            print(f"deselected cell (label {label})  [{len(self._enroll_sel)} selected]")
        else:
            self._enroll_sel[key] = True
            self.identity.data[frame][mask] = (len(self._enroll_sel) % 20) + 1   # provisional colour
            self.identity.refresh()
            print(f"selected cell (label {label})  [{len(self._enroll_sel)} selected]")
        self._refresh_panel()

    def _next_branch_id(self, offset=0):
        """Next unused branch id, above the highest existing B-number (+offset)."""
        nums = [0]
        for bid in self.model.roster:
            suf = str(bid).rsplit("_B", 1)[-1]
            if suf.isdigit():
                nums.append(int(suf))
        return f"{self.movie}_B{max(nums) + 1 + offset:03d}"

    def _alloc_label(self):
        """Return a new label id, unique across the store."""
        self._label_counter += 1
        return self._label_counter

    def _enroll_from_mask(self, mask, frame, object_label):
        """Enroll a branch from a boolean mask (centroid from the mask); return its id."""
        mask = np.asarray(mask, bool)
        b = self._next_branch_id()
        cz, cy, cx = (np.argwhere(mask).mean(0) if mask.any() else np.zeros(3))
        self.model.enroll(b, b, frame, int(object_label), float(cz), float(cy), float(cx))
        self._paint_identity(frame, mask, b)
        self.branch_state[b] = {"frame": frame, "mask": mask}
        return b

    def enroll_cell(self, label, frame):
        """Enroll the cell with this label and select it; return its id."""
        mask = self.store.materialize(frame) == label
        b = self._enroll_from_mask(mask, frame, label)
        self.current_branch = b
        self._track_current()
        return b

    def _commit_enrollment(self):
        first = None
        for (frame, label) in list(self._enroll_sel):
            b = self.enroll_cell(label, frame)
            first = first or b
        self._enroll_sel = {}
        if first is not None:
            self.current_branch = first
            self._track_current()

    # ---------- merge two tracks of the same cell ----------
    def _merge_cells(self, a, b):
        """Merge track b into track a."""
        if not a or not b or a == b:
            return
        if a not in self.model.roster or b not in self.model.roster:
            return
        la = self.model.roster[a]["lineage_id"]
        lb = self.model.roster[b]["lineage_id"]
        self.store.commit({
            "operation_id": f"merge-{b}-into-{a}-r{self.store.events.next_revision()}",
            "operation_type": "merge_track", "from_branch": b, "into_branch": a,
            "from_lineage": lb, "into_lineage": la})
        self.identity.data[self.identity.data == self._code(b)] = self._code(a)
        self.identity.refresh()
        if b in self.branch_state and a not in self.branch_state:
            self.branch_state[a] = self.branch_state[b]
        self.branch_state.pop(b, None)
        self.model.roster.pop(b, None)
        self._accepted.discard(b)
        self.current_branch = a
        print(f"merged {b} into {a} (same cell)")
        self._refresh_panel()

    # ---------- draw a missing cell (paint) ----------
    def _draw_button_clicked(self):
        """Panel draw button: start drawing, or commit when already drawing."""
        if self.mode == "draw":
            self._on_enter()
        else:
            self._toggle_draw()

    def _reassert_paint(self):
        """Re-select the paint brush without clearing the overlay."""
        self.viewer.layers.selection.active = self.draw
        self.draw.mode = "paint"
        self.draw.selected_label = 1
        if not self.draw.brush_size:              # keep a user-set size
            self.draw.brush_size = 8

    def _toggle_draw(self, viewer=None):
        """P starts drawing; a second P keeps the brush. Enter commits, Esc discards."""
        if self.mode == "draw":
            self._reassert_paint()
            print("[draw] still drawing: I interpolates Z, Enter commits a new cell, Esc discards.")
            return
        if self.mode == "review":
            self._start_draw()
            return
        # napari's own P binding may have armed a brush on the segmentation layer
        self._disarm_stray_brush()
        print(f"[draw] press Esc to leave {self.mode} mode first, then P to draw.")

    def _enter_paint(self):
        """Clear the paint overlay and make it the active paint layer."""
        self.draw.data[...] = 0
        self.draw.refresh()
        self.viewer.layers.selection.active = self.draw
        self.draw.mode = "paint"
        self.draw.selected_label = 1
        self.draw.brush_size = 8

    def _exit_paint(self):
        self.draw.data[...] = 0
        self.draw.refresh()
        self.draw.mode = "pan_zoom"
        self.viewer.layers.selection.active = self.base
        self._disarm_stray_brush()

    def _start_draw(self, viewer=None):
        self.mode = "draw"
        self._enter_paint()
        self._refresh_panel()

    def _finish_draw(self, viewer=None):
        """Commit the painted voxels as a new label on this frame (enroll it to track it)."""
        frame = self._frame()
        painted = np.asarray(self.draw.data[frame]) == 1
        if painted.any():
            new_label = self._alloc_label()
            new_frame = self.store.materialize(frame).copy()
            new_frame[painted] = new_label
            tx._commit_label_edit(self, frame, new_frame, "join", "draw")
            self._refresh_seg([frame])
            print(f"drew a new mask (label {new_label}) at frame {frame}; enroll it to track it.")
        else:
            print("nothing painted; draw cancelled")
        self._exit_paint()
        self.mode = "review"
        self._refresh_panel()

    def _interpolate_z(self, viewer=None):
        """Fill Z gaps between painted slices in the overlay (draw mode; nothing is committed)."""
        if self.mode != "draw":
            return
        frame = self._frame()
        painted = np.asarray(self.draw.data[frame]) == 1
        anchors = [z for z in range(painted.shape[0]) if painted[z].any()]
        if len(anchors) < 2:
            print("Interpolate Z: paint the cell on at least 2 Z-slices first.")
            return
        filled = interpolate_z_between_anchors(painted)
        self.draw.data[frame][filled] = 1
        self.draw.refresh()
        n_new = int(filled.sum() - painted.sum())
        print(f"interpolated Z between z={anchors[0]} and z={anchors[-1]}: +{n_new} voxel(s).")
        self._refresh_panel()

    # ---------- split (paint the excess) ----------
    def _toggle_split(self, viewer=None):
        if self.mode == "split":
            self._finish_split()
        elif self.mode == "review":
            self._start_split()

    def _start_split(self, viewer=None):
        # works with no cell selected
        self.mode = "split"
        self._enter_paint()
        self._refresh_panel()

    def _finish_split(self, viewer=None):
        tx.apply_free_excess(self)
        self._exit_paint()
        self.mode = "review"
        self._refresh_panel()

    # ---------- split in Z (click the mask at the divider slice) ----------
    def _start_zcut(self, viewer=None):
        """Split in Z: at the divider slice, click the mask; that slice and above get a new label."""
        if self.mode != "review":
            return
        self.mode = "zcut"
        self._refresh_panel()

    def _zcut_click(self, label):
        divider = int(self.viewer.dims.current_step[1])    # Z slice in view
        tx.apply_z_cut(self, label, divider)
        self.mode = "review"
        self._refresh_panel()

    # ---------- split in XY through all Z ----------
    def _toggle_xysplit(self, viewer=None):
        if self.mode == "xysplit":
            self._finish_xysplit()
        elif self.mode == "review":
            self._start_xysplit()

    def _start_xysplit(self, viewer=None):
        self.mode = "xysplit"
        self._enter_paint()
        self._refresh_panel()

    def _finish_xysplit(self, viewer=None):
        tx.apply_xy_split_through_z(self)
        self._exit_paint()
        self.mode = "review"
        self._refresh_panel()

    # ---------- merge (paint masks to combine) ----------
    def _toggle_merge(self, viewer=None):
        if self.mode == "merge":
            self._finish_merge()
        elif self.mode == "review":
            self._start_merge()

    def _start_merge(self, viewer=None):
        # works with no cell selected
        self.mode = "merge"
        self._enter_paint()
        self._refresh_panel()

    def _finish_merge(self, viewer=None):
        tx.apply_merge_paint(self)
        self._exit_paint()
        self.mode = "review"
        self._refresh_panel()

    # ---------- transactions / nav / undo ----------
    def _start_tx(self, kind):
        if self.mode != "review":
            return
        {"division": tx.start_division}[kind](self)
        self._refresh_panel()

    def _on_enter(self, viewer=None):
        """Enter = 'Done' for the current tool mode."""
        if self.mode == "merge":
            self._finish_merge()
        elif self.mode == "split":
            self._finish_split()
        elif self.mode == "xysplit":
            self._finish_xysplit()
        elif self.mode == "draw":
            self._finish_draw()
        elif self.mode == "enroll":
            self._toggle_enroll()

    # ---------- reset ----------
    def _reset_cell(self, viewer=None):
        """Remove the current cell's track (undoable)."""
        b = self.current_branch
        if b is None or b not in self.model.roster:
            print("Reset cell: no current cell selected")
            return
        self.store.commit({"operation_id": f"reset-{b}-r{self.store.events.next_revision()}",
                           "operation_type": "remove_track", "branch_id": b})
        self.identity.data[self.identity.data == self._code(b)] = 0
        self.identity.refresh()
        self.branch_state.pop(b, None)
        self.model.roster.pop(b, None)
        self._accepted.discard(b)
        self._track = {}
        self.current_branch = None
        self._advance_to_next_cell()
        print(f"reset cell {b} (removed its track)")
        self._refresh_panel()

    def _reset_all(self, viewer=None):
        """Clear every tracked cell (undoable)."""
        self.store.commit({"operation_id": f"resetall-r{self.store.events.next_revision()}",
                           "operation_type": "reset_all"})
        self.identity.data[...] = 0
        self.identity.refresh()
        self.draw.data[...] = 0
        self.draw.refresh()
        self._refresh_seg()                        # back to the base labels
        self.branch_state.clear()
        self.model.roster.clear()
        self._branch_code.clear()
        self._accepted.clear()
        self._track = {}
        self._enroll_sel = {}
        self._tx = None
        self.current_branch = None
        self.mode = "review"
        print("reset all: cleared every tracked cell")
        self._refresh_panel()

    def _next_branch(self, step):
        ids = list(self.model.roster)
        if not ids:
            return
        i = ids.index(self.current_branch) if self.current_branch in ids else -step
        self.current_branch = ids[(i + step) % len(ids)]
        self._track_current()

    def _undo(self, viewer=None):
        try:
            self.store.undo()
        except RuntimeError as e:
            print(e)
        self._resync_after_history()
        self._refresh_panel()

    def _redo(self, viewer=None):
        try:
            self.store.redo()
        except RuntimeError as e:
            print(e)
        self._resync_after_history()
        self._refresh_panel()

    def _resync_after_history(self):
        """Refresh the segmentation and re-propagate the current cell after undo/redo."""
        self._refresh_seg()
        if self.current_branch is not None and self.current_branch in self.branch_state:
            self._track_current()

    def _cancel(self, viewer=None):
        """Esc: cancel the current tool and selection; committed edits are kept."""
        if self.mode == "division":
            tx.cancel(self)
        if self.mode in ("merge", "split", "xysplit", "draw"):
            self._exit_paint()
        # clear the provisional enroll selection
        for (frame, label) in list(self._enroll_sel):
            m = self.store.materialize(frame) == label
            self.identity.data[frame][m] = 0
        if self._enroll_sel:
            self.identity.refresh()
        self._enroll_sel = {}
        self._tx = None
        self.mode = "review"
        self._refresh_panel()

    # ---------- skipped cells ----------
    # skipped_cells.csv records cells whose masks could not be fixed, with a reason
    SKIP_COLUMNS = ("track_id", "reason", "ts", "branch_id", "source")

    def _skips_path(self):
        return Path(self.store.store_dir) / "skipped_cells.csv"

    def _labels_for_branch(self, b):
        """All integer label ids of branch b across frames."""
        return sorted({int(r["object_label"]) for r in self.store._state_rows()
                       if r["branch_id"] == b and int(r.get("object_label", 0)) > 0})

    def _focused_label(self, frame=None):
        """Label of the focused cell: the current branch's label here, else the last id jumped to."""
        frame = self._frame() if frame is None else frame
        b = self.current_branch
        if b is not None:
            here = [int(r["object_label"]) for r in self.store._state_rows()
                    if r["branch_id"] == b and int(r["frame"]) == int(frame)
                    and int(r.get("object_label", 0)) > 0]
            if here:
                return here[0]
            any_frame = self._labels_for_branch(b)
            if any_frame:
                return any_frame[0]
        return int(getattr(self, "_focus_label", 0) or 0)

    def _grow_current_label(self, viewer=None):
        """Shift-P: add the painted background voxels on this frame to the focused cell."""
        frame = self._frame()
        tid = self._focused_label(frame)
        if not tid:
            print("[grow] no cell focused: type its id, press go, paint, then Shift-P.")
            return
        painted = np.asarray(self.draw.data[frame]) == 1
        if not painted.any():
            print("[grow] nothing painted (P paints, I interpolates Z).")
            return
        cur = self.store.materialize(frame)
        grow = painted & (cur == 0)
        taken = int((painted & (cur > 0) & (cur != tid)).sum())
        if not grow.any():
            print(f"[grow] no painted background voxel ({taken} belong to another cell); "
                  f"Shift-P fills background only.")
            return
        new = cur.copy()
        new[grow] = np.uint32(tid)
        tx._commit_label_edit(self, frame, new, "join", self.current_branch or f"grow-{tid}")
        self._refresh_seg([frame])
        note = f"; {taken} voxel(s) of another cell left alone" if taken else ""
        print(f"[grow] cell {tid}: +{int(grow.sum())} voxel(s) on frame {frame}{note}")
        self._exit_paint()
        self.mode = "review"
        self._refresh_panel()

    def _erase_from_current_label(self, viewer=None):
        """Shift-E: remove the painted voxels from the focused cell, on this frame only."""
        frame = self._frame()
        tid = self._focused_label(frame)
        if not tid:
            print("[erase] no cell focused: type its id, press go, paint, then Shift-E.")
            return
        painted = np.asarray(self.draw.data[frame]) == 1
        if not painted.any():
            print("[erase] nothing painted (P paints the part to remove).")
            return
        cur = self.store.materialize(frame)
        erase = painted & (cur == tid)
        others = int((painted & (cur > 0) & (cur != tid)).sum())
        if not erase.any():
            print(f"[erase] no painted voxel belongs to cell {tid} ({others} belong to another cell).")
            return
        new = cur.copy()
        new[erase] = 0
        tx._commit_label_edit(self, frame, new, "split", self.current_branch or f"erase-{tid}")
        self._refresh_seg([frame])
        left = int((self.store.materialize(frame) == tid).sum())
        note = f"; {others} voxel(s) of another cell left alone" if others else ""
        print(f"[erase] cell {tid}: -{int(erase.sum())} voxel(s) on frame {frame}{note}")
        if not left:
            print(f"[erase] cell {tid} has no mask left on frame {frame} (Ctrl-Z undoes).")
        self._exit_paint()
        self.mode = "review"
        self._refresh_panel()

    def _claim_painted_for_current_label(self, viewer=None):
        """Shift-C: give the painted voxels on this frame to the focused cell, from any owner."""
        frame = self._frame()
        tid = self._focused_label(frame)
        if not tid:
            print("[claim] no cell focused: type its id, press go, paint, then Shift-C.")
            return
        painted = np.asarray(self.draw.data[frame]) == 1
        if not painted.any():
            print("[claim] nothing painted (P paints the part that belongs to this cell).")
            return
        cur = self.store.materialize(frame)
        claim = painted & (cur != tid)
        if not claim.any():
            print(f"[claim] every painted voxel already belongs to cell {tid}.")
            return
        srcs, counts = np.unique(cur[claim], return_counts=True)
        new = cur.copy()
        new[claim] = np.uint32(tid)
        tx._commit_label_edit(self, frame, new, "join", self.current_branch or f"claim-{tid}")
        self._refresh_seg([frame])
        print(f"[claim] cell {tid}: +{int(claim.sum())} voxel(s) on frame {frame}")
        for s, n in zip(srcs.tolist(), counts.tolist()):
            where = "background" if int(s) == 0 else f"label {int(s)}"
            print(f"[claim]   took {int(n)} from {where}"
                  + ("" if int(s) == 0 else " (on this frame only)"))
        self._exit_paint()
        self.mode = "review"
        self._refresh_panel()

    def _ask_reason(self, tids):
        try:
            from qtpy.QtWidgets import QInputDialog
            text, ok = QInputDialog.getText(
                None, "Skip this cell",
                f"Cell {', '.join(str(t) for t in tids)}: why could its mask not be fixed?")
            return text.strip() if ok else None
        except Exception:
            return "(no reason given)"

    def _mark_skipped(self, viewer=None):
        # the enrolled branch's labels, else the id last jumped to
        b = self.current_branch
        tids = self._labels_for_branch(b) if b is not None else []
        if not tids and getattr(self, "_focus_label", None):
            tids = [int(self._focus_label)]
        if not tids:
            print("[skip] no cell selected: type its id, press go, then Shift-K.")
            return
        reason = self._ask_reason(tids)
        if reason is None:
            print("[skip] cancelled.")
            return
        reason = reason or "(no reason given)"
        path, existed = self._skips_path(), self._skips_path().exists()
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if not existed:
                w.writerow(self.SKIP_COLUMNS)
            for tid in tids:
                w.writerow([tid, reason, datetime.now().isoformat(timespec="seconds"),
                            b or "", "annotator"])
        print(f"[skip] cell {', '.join(str(t) for t in tids)} recorded as skipped ({reason}) -> {path}")
        self._refresh_panel()

    def _goto_cell_id(self, tid):
        """Jump to the first frame holding label `tid` and focus it (and its branch, if enrolled)."""
        tid = int(tid)
        frames = range(int(self.base.data.shape[0]))
        hit = None
        for f in frames:
            m = self.store.materialize(f) == tid
            if m.any():
                hit = (f, m)
                break
        if hit is None:
            # unknown id: clear the focus so later edits cannot hit the previous cell
            self._focus_label = 0
            self.current_branch = None
            self._track = {}
            print(f"[goto] label {tid} is on no frame of this movie; no cell is focused.")
            self._refresh_panel()
            return
        f, m = hit
        self._focus_label = tid                      # what Shift-K falls back to
        rows = [r for r in self.store._state_rows() if int(r.get("object_label", 0)) == tid]
        # None if not enrolled, so nothing points at the previous cell
        self.current_branch = rows[0]["branch_id"] if rows else None
        # the cached track belongs to the previous cell
        self._track = {}
        self._goto(f)
        try:
            zs, ys, xs = np.nonzero(m)
            self.viewer.dims.current_step = (f, int(zs.mean()), int(ys.mean()), int(xs.mean()))
        except Exception:
            pass
        where = f"branch {self.current_branch}" if rows else "not enrolled"
        print(f"[goto] label {tid}: first on frame {f}; {where}")

    def _focus_on(self, tid, frame, z):
        """Show cell `tid` at (frame, z) and make it the focused cell."""
        tid = int(tid)
        self._focus_label = tid
        rows = [r for r in self.store._state_rows() if int(r.get("object_label", 0)) == tid]
        self.current_branch = rows[0]["branch_id"] if rows else None
        self._track = {}          # drop the previous cell's track
        self._goto(int(frame))
        try:
            m = self.store.materialize(int(frame)) == tid
            zs, ys, xs = np.nonzero(m)
            if len(ys):
                self.viewer.dims.current_step = (int(frame), int(z), int(ys.mean()), int(xs.mean()))
            else:
                self.viewer.dims.current_step = (int(frame), int(z),
                                                 *self.viewer.dims.current_step[2:4])
        except Exception:
            pass

    # ---------- side panel ----------
    def _confirm(self, msg):
        try:
            from qtpy.QtWidgets import QMessageBox
            return QMessageBox.question(None, "Confirm", msg) == QMessageBox.StandardButton.Yes
        except Exception:
            return True

    def _build_panel(self):
        try:
            from qtpy.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton
        except Exception:
            return          # no Qt (headless)
        w = QWidget()
        lay = QVBoxLayout(w)
        self._instr = QLabel()
        self._instr.setWordWrap(True)
        self._instr.setStyleSheet("font-size:14px; font-weight:600; margin-bottom:6px;")
        self._status_lbl = QLabel()
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setStyleSheet("color:#888; margin-bottom:8px;")
        lay.addWidget(self._instr)
        lay.addWidget(self._status_lbl)

        def button(text, fn):
            b = QPushButton(text)
            b.clicked.connect(lambda *_: fn())
            lay.addWidget(b)
            return b

        self._btn_enroll = button("Enroll cell (E)", self._toggle_enroll)
        self._btn_prev = button("Prev ([)", lambda: self._step(-1))
        self._btn_next = button("Next (])", lambda: self._step(+1))
        self._btn_step_dec = button("Step - (-)", lambda: self._set_step(self._step_size - 1))
        self._btn_step_inc = button("Step + (=)", lambda: self._set_step(self._step_size + 1))
        self._step_lbl = QLabel()
        self._step_lbl.setStyleSheet("color:#888; margin:2px 0 6px 0;")
        lay.addWidget(self._step_lbl)
        self._btn_accept = button("Accept track (Space)", self._accept_track)
        self._btn_lost = button("Cell ends here (L)", self._lost_here)
        self._btn_merge = button("Merge masks into this cell (M)", self._toggle_merge)
        self._btn_split = button("Split off the painted part (S)", self._toggle_split)
        self._btn_zcut = button("Split in Z (X)", self._start_zcut)
        self._btn_xysplit = button("Split in XY through Z (Y)", self._toggle_xysplit)
        self._btn_divide = button("Cell division (D)", lambda: self._start_tx("division"))
        # in draw mode the button commits; the P key does not
        self._btn_draw = button("Draw a missing cell (P)", self._draw_button_clicked)
        self._btn_interp = button("Interpolate Z (I)", self._interpolate_z)
        self._btn_cancel = button("Cancel (Esc)", self._cancel)
        self._btn_undo = button("Undo (Ctrl-Z)", self._undo)
        self._btn_grow = button("Grow this cell into the paint (Shift-P)",
                                self._grow_current_label)
        self._btn_erase = button("Erase the paint from this cell, this frame (Shift-E)",
                                 self._erase_from_current_label)
        self._btn_skip = button("Skip this cell (Shift-K)", self._mark_skipped)
        try:
            from qtpy.QtWidgets import QHBoxLayout, QSpinBox
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            self._cell_id = QSpinBox()
            self._cell_id.setRange(1, 1000000)
            go = QPushButton("go")
            go.setToolTip("jump to this cell id")
            go.clicked.connect(lambda *_: self._goto_cell_id(self._cell_id.value()))
            rl.addWidget(QLabel("cell"))
            rl.addWidget(self._cell_id)
            rl.addWidget(go)
            lay.addWidget(row)
        except Exception as e:
            print(f"[panel] id box unavailable ({e})")
        self._btn_reset_cell = button("Reset this cell",
                                      lambda: self._confirm("Remove the current cell's track?")
                                      and self._reset_cell())
        self._btn_reset_all = button("Reset all",
                                     lambda: self._confirm("Clear every tracked cell? (undoable)")
                                     and self._reset_all())
        lay.addStretch(1)
        self.viewer.window.add_dock_widget(w, area="right", name="EHT")
        self._refresh_panel()

    def _refresh_panel(self):
        if not hasattr(self, "_instr"):
            return
        n = len(self.model.roster)
        review = self.mode == "review"
        has_cell = self.current_branch is not None
        has_track = review and has_cell and bool(self._track)
        if self.mode == "enroll":
            k = len(self._enroll_sel)
            msg = f"Enroll: click cells to select or deselect them ({k} selected), then Done enrolling."
        elif self.mode == "merge":
            msg = ("Merge: paint over the masks to combine, then Done (Enter); applies to all frames "
                   "and folds into the selected cell if there is one.")
        elif self.mode == "split":
            msg = ("Split: paint the part to separate, then Done (Enter); it becomes its own mask "
                   "from this frame on.")
        elif self.mode == "xysplit":
            msg = ("Split in XY: paint one cell's footprint on any slice, then Done (Enter); the cut "
                   "applies through all slices, from this frame on.")
        elif self.mode == "zcut":
            msg = ("Split in Z: scroll to the dividing slice and click the mask; that slice and above "
                   "become a new mask from this frame on.")
        elif self.mode == "division":
            msg = "Division: click each of the two daughter cells."
        elif self.mode == "draw":
            msg = ("Draw: paint the cell on at least two slices, Interpolate Z (I) fills between, "
                   "then Done drawing (Enter) or Esc.")
        elif n == 0:
            msg = "Fix masks with Merge or Split, or click Enroll cell to pick cells to track."
        elif has_track:
            msg = ("Scrub the cell's path; Accept track if right, click the correct cell where it "
                   "drifts, Cell ends here where it ends.")
        else:
            msg = "All tracked cells reviewed."
        self._instr.setText(msg)
        self._status_lbl.setText(self._status_line())
        self._step_lbl.setText(f"Step size: {self._step_size} frame(s)")
        self._btn_enroll.setText("Done enrolling" if self.mode == "enroll" else "Enroll cell (E)")
        self._btn_enroll.setEnabled(self.mode in ("review", "enroll"))
        self._btn_prev.setEnabled(has_track)
        self._btn_next.setEnabled(has_track)
        self._btn_step_dec.setEnabled(review)
        self._btn_step_inc.setEnabled(review)
        self._btn_accept.setEnabled(has_track)
        self._btn_lost.setEnabled(has_track)
        # merge/split work without a selected cell; the button reads 'Done' while painting
        self._btn_merge.setVisible(review or self.mode == "merge")
        self._btn_merge.setText("Done: merge (Enter)" if self.mode == "merge"
                                else "Merge masks (M)")
        self._btn_split.setVisible(review or self.mode == "split")
        self._btn_split.setText("Done: split (Enter)" if self.mode == "split"
                                else "Split a mask (S)")
        self._btn_zcut.setVisible(review or self.mode == "zcut")
        self._btn_xysplit.setVisible(review or self.mode == "xysplit")
        self._btn_xysplit.setText("Done: split XY (Enter)" if self.mode == "xysplit"
                                  else "Split in XY through Z (Y)")
        self._btn_divide.setVisible(review and has_cell)
        self._btn_draw.setVisible(self.mode in ("review", "draw"))
        self._btn_draw.setText("Done drawing (Enter)" if self.mode == "draw"
                               else "Draw a missing cell (P)")
        self._btn_interp.setVisible(self.mode == "draw")
        self._btn_cancel.setVisible(self.mode != "review")
        self._btn_undo.setEnabled(review)
        self._btn_reset_cell.setEnabled(has_cell and review)
        self._btn_reset_all.setEnabled(n > 0 and review)

    # ---------- keybindings (mirror the panel buttons) ----------
    def _bind_layer_keys_everywhere(self):
        """Bind the layer-level keys on every existing layer."""
        for lyr in list(self.viewer.layers):
            self._bind_layer_keys_on(lyr)

    def _bind_layer_keys_on(self, lyr):
        for key, fn in getattr(self, "_layer_keys", {}).items():
            try:
                lyr.bind_key(key, fn, overwrite=True)
            except Exception:
                pass

    def _bind_layer_keys_on_new_layer(self, event=None):
        lyr = getattr(event, "value", None)
        if lyr is not None:
            self._bind_layer_keys_on(lyr)

    def _bind_keys(self):
        v = self.viewer
        v.bind_key("Space", self._accept_track, overwrite=True)
        v.bind_key("e", self._toggle_enroll, overwrite=True)
        v.bind_key("n", self._toggle_enroll, overwrite=True)     # alias of e
        v.bind_key("l", self._lost_here, overwrite=True)
        v.bind_key("]", lambda vw: self._step(+1), overwrite=True)
        v.bind_key("Right", lambda vw: self._step(+1), overwrite=True)
        v.bind_key("[", lambda vw: self._step(-1), overwrite=True)
        v.bind_key("Left", lambda vw: self._step(-1), overwrite=True)
        v.bind_key("=", lambda vw: self._set_step(self._step_size + 1), overwrite=True)
        v.bind_key("+", lambda vw: self._set_step(self._step_size + 1), overwrite=True)
        v.bind_key("-", lambda vw: self._set_step(self._step_size - 1), overwrite=True)
        v.bind_key("m", self._toggle_merge, overwrite=True)
        v.bind_key("s", self._toggle_split, overwrite=True)
        v.bind_key("x", self._start_zcut, overwrite=True)
        v.bind_key("y", self._toggle_xysplit, overwrite=True)
        v.bind_key("d", lambda vw: self._start_tx("division"), overwrite=True)
        v.bind_key("p", self._toggle_draw, overwrite=True)
        v.bind_key("i", self._interpolate_z, overwrite=True)
        v.bind_key("Return", self._on_enter, overwrite=True)
        v.bind_key("Enter", self._on_enter, overwrite=True)
        v.bind_key("Tab", lambda vw: self._next_branch(+1), overwrite=True)
        v.bind_key("Shift-Tab", lambda vw: self._next_branch(-1), overwrite=True)
        # napari's Labels layers bind Ctrl-Z / Ctrl-Shift-Z and Image layers bind X / Y, and the
        # active layer's keymap wins over the viewer's, so these keys are also bound on each layer.
        self._layer_keys = {"Control-Z": self._undo, "Control-Shift-Z": self._redo,
                            "x": self._start_zcut, "y": self._toggle_xysplit}
        for key, fn in self._layer_keys.items():
            v.bind_key(key, fn, overwrite=True)
        self._bind_layer_keys_everywhere()
        try:
            # and on layers added later
            v.layers.events.inserted.connect(self._bind_layer_keys_on_new_layer)
        except Exception as e:
            print(f"[keys] could not watch for new layers ({e}); keys stay bound on existing ones.")
        v.bind_key("Escape", self._cancel, overwrite=True)
        # Shift-K, not k: k means "reviewed" in the seed review tool (seed.py)
        v.bind_key("Shift-K", self._mark_skipped, overwrite=True)
        v.bind_key("Shift-A", self._prop_accept, overwrite=True)
        v.bind_key("Shift-R", self._prop_reject, overwrite=True)
        v.bind_key("Shift-P", self._grow_current_label, overwrite=True)
        v.bind_key("Shift-E", self._erase_from_current_label, overwrite=True)
        # Shift-C, not c: c is used in seed.py
        v.bind_key("Shift-C", self._claim_painted_for_current_label, overwrite=True)
