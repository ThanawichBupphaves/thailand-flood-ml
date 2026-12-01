# Sources of the README diagrams

These make the explanation pictures in the main README. They draw no data, only boxes and arrows, so they don't need anything from `data_small/` or `/data9`. The two maps in the README (`study_area_map.png` and `readme_r1_pieces.png`) come from real data and are made in notebook 07 instead.

| File | Makes | How to run (from this folder) |
|---|---|---|
| `data_flow.dot` | `readme_data_flow.png` | `dot -Tpng -Gdpi=200 data_flow.dot -o ../../figures/readme_data_flow.png` |
| `three_tests.dot` | `readme_three_tests.png` | `dot -Tpng -Gdpi=200 three_tests.dot -o ../../figures/readme_three_tests.png` |
| `validation.py` | `readme_validation.png` | `python validation.py`, then move the PNG to `figures/` |
| `test_grids.py` | `readme_test1.png`, `readme_test2.png`, `readme_test3.png` | `python test_grids.py`, then move the PNGs to `figures/` |

The `.dot` files need Graphviz. The Python scripts use the Inter font if it is installed and fall back to the default font otherwise.
