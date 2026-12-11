"""Mask annotator state without napari: the enrolled cells (roster) and their enrol events."""

REVIEW_CONFIRMED = "confirmed"


class AppModel:
    def __init__(self, store):
        self.store = store
        self.roster = {}          # branch_id -> {"lineage_id":.., "enrolled_frame":..}

    def _new_opid(self, tag):
        # unique: includes the next revision number
        return f"{tag}-r{self.store.events.next_revision()}"

    def enroll(self, branch_id, lineage_id, frame, object_label, z, y, x):
        self.roster[branch_id] = {"lineage_id": lineage_id, "enrolled_frame": frame}
        self.store.commit(
            {"operation_id": self._new_opid(f"enroll-{branch_id}"), "operation_type": "enroll",
             "frame": frame, "branch_id": branch_id, "lineage_id": lineage_id},
            state_rows=[{"lineage_id": lineage_id, "branch_id": branch_id, "frame": frame,
                         "object_label": object_label, "z": z, "y": y, "x": x,
                         "review_status": REVIEW_CONFIRMED, "fate": "active",
                         "decision_source": "human", "confidence": 1.0, "revision": 0}])
