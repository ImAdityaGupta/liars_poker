"""Read-only arithmetic from saved results; no tree allocation or GPU work."""
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def uniform_counts(k, depth):
    # Strictly increasing claims have exactly one history per subset.
    raises = sum(comb(k, j) for j in range(1, depth + 1))
    # Interior CALLs, plus forced CALL at boundary histories ending at top claim.
    calls = sum(comb(k, j) for j in range(1, depth)) + comb(k - 1, depth - 1)
    boundary = comb(k - 1, depth)
    return dict(depth=depth, public_nodes=raises + 1, raise_edges=raises,
                call_edges=calls, edges=raises + calls, frontier_nodes=boundary)


def main():
    snap = json.loads((ROOT / 'artifacts/large_solver_20261125/overnight_snapshot.json').read_text(encoding='utf-8-sig'))
    coverage = []
    for panel in snap['panels']:
        for seat, rows in enumerate(panel['records']):
            coverage.append(dict(updates=panel['updates'], prefix=panel['prefix'], seat=seat + 1,
                                 n=len(rows), beyond=sum(r['outside_opening'] for r in rows),
                                 outside_decisions=sum(r['outside_opening_decisions'] for r in rows),
                                 new_solves=sum(r['new_solves'] for r in rows)))
    counts = [uniform_counts(69, d) for d in (2, 4, 6)]
    assert counts[1]['edges'] == 1024235
    projections = []
    for edges in (3121385, 10000000, 100000000, counts[-1]['edges']):
        projections.append(dict(edges=edges,
            measured_layout_projection_gib=edges / 3121387 * 27.39,
            one_float_per_edge_hand_gib=edges * 246 * 4 / 2**30,
            update_seconds_linear_projection=edges / 3121385 * .17177,
            updates_4096_minutes_linear_projection=edges / 3121385 * .17177 * 4096 / 60))
    six = counts[-1]
    bytes_per_hand_vector = 246 * 4
    p1_anchors = comb(67, 5)
    p2_anchors = six['frontier_nodes']
    forced_nodes = sum(comb(68, j - 1) for j in range(1, 7))
    six_storage = dict(
        real_action_probabilities_gib=six['edges'] * bytes_per_hand_vector / 2**30,
        policy_without_forced_call_rows_gib=(six['edges'] - forced_nodes) * bytes_per_hand_vector / 2**30,
        p1_handoff_vectors=p1_anchors,
        p2_handoff_vectors=p2_anchors,
        p1_handoff_values_gib=p1_anchors * bytes_per_hand_vector / 2**30,
        p2_handoff_values_gib=p2_anchors * bytes_per_hand_vector / 2**30,
        dense_export_float_arrays_gib=(six['edges'] + p1_anchors + p2_anchors) * bytes_per_hand_vector / 2**30,
        persistent_regrets_and_averages_gib=(2 * six['edges'] + 4 * six['frontier_nodes']) * bytes_per_hand_vector / 2**30,
        current_saved_exports={key: dict(raw_array_gib=sum(a['bytes'] for a in v['arrays'].values()) / 2**30,
            compressed_array_gib=sum(a['compressed_bytes'] for a in v['arrays'].values()) / 2**30)
            for key, v in snap['openings'].items()})
    print(json.dumps(dict(snapshot_utc=snap['utc'], coverage=coverage, uniform=counts,
        same_layout_estimates_only=projections,
        uniform_six_storage=six_storage,
        matrix_entries=69 * 246**2, matrix_float32_mib=69 * 246**2 * 4 / 2**20), indent=2))


if __name__ == '__main__':
    main()
