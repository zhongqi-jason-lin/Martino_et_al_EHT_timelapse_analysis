"""Division edges: a division is two edge rows (parent -> each daughter) sharing one lineage_id."""


def division_edges(event_id, lineage_id, parent_branch_id, child_branch_ids,
                   division_frame, confirmed_by="human"):
    """Return one division edge row per child."""
    return [
        {
            "event_id": event_id,
            "event_type": "division",
            "lineage_id": lineage_id,
            "parent_branch_id": parent_branch_id,
            "child_branch_id": child_branch_id,
            "parent_last_frame": division_frame - 1,
            "child_first_frame": division_frame,
            "confirmed_by": confirmed_by,
            "note": "",
        }
        for child_branch_id in child_branch_ids
    ]
