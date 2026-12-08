# Pre clean-shared Modal runners

Superseded by the clean-shared path on volume `halo-native-runs`:

- `modal_clean_shared_pipeline.py` — shared train + u1/u2 GD leaves
- `modal_clean_shared_residual.py` — residual energy gate + residual-candidate four-way
- `modal_clean_shared_four_way.py` — preferred-rate leaf four-way

| Archived script | Replaced by |
|-----------------|-------------|
| `modal_residual_extract.py` | `modal_clean_shared_residual.py` |
| `modal_shared_u2_residual.py` | pipeline leaves + clean residual |
| `modal_gd_baseline.py` | leaf four-way + residual four-way on the clean trio |

Goldens for the old combined GD + residual-of-GD job stay under
`runs/wse/gd_baseline_modal/`. Kept for historical `modal run` / report links
only. Do not launch for new work.
