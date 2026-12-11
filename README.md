# EHT time-lapse analysis

Code for the zebrafish endothelial-to-hematopoietic transition (EHT) time-lapse analysis in Martino et al. It segments and tracks
cells in 3D movies, measures cell shape on each cell's centre plane and mean G3BP1 over the whole 3D cell, and makes the
statistics and figure panels.

![Workflow in two rows: the CZI movies are preprocessed, segmented and tracked; the tracks are checked by hand in napari and motile-tracker; each cell's shape and G3BP1 are measured and feed the per-cell tables and the figure panels. Each step's card names its folder and the file it makes.](docs/workflow.png)

## Steps

| Step | Scripts, in run order | Makes |
|---|---|---|
| **Preprocess**<br>`01_preprocessing/` | `convert_czi_to_tif.py`<br>`stabilize_timelapse.py`<br>`crop_stabilized.py` | `stabilized_cropped/<stem>.tif` |
| **Segment**<br>`02_segmentation/` | `run_cellpose_3d.py` | `<stem>_labels.tif` |
| **Track**<br>`03_tracking/` | `run_tracking.py`<br>`make_recon.py`<br>`clean_recon_substrate.py`<br>`bleach_correct_membrane.py` | `reconstructed/<movie>/` |
| **Annotate**<br>`04_annotation/` | `seed.sh` by hand in napari<br>`review.sh` by hand in napari<br>`build.sh`<br>`scripts/make_motile_csv.py`<br>`pass2.sh` by hand in motile-tracker<br>`scripts/apply_pass2_ids.py`<br>`build.sh <movie>_pass2` | `reconstructed/<movie>_pass2_seeded/` |
| **Measure**<br>`05_features/` | `measure_center_plane_features.py` | `features_<movie>.csv` |
| **Tables**<br>`06_tables/` | `make_per_cell_table.py`<br>`make_derived_tables.py` | `output/tables/` |
| **Figures**<br>`notebook/` | `EHT_morphology_G3BP1.ipynb` | `output/figures/` |

`movies.json` holds the per-movie settings: which movies are analysed (and why not), the frames dropped at the start
(`frames_dropped`, by `make_recon.py`) and after bleach correction (`frames_dropped_after_bleach`), the frame cap (`frame_cap`,
the last frame analysed, counted from 0 after the dropped frames) and the plot colour. Movies are 8-bit TZCYX TIFs (membrane
channel 0, G3BP1 channel 1) imaged every 6 min and analysed at a voxel size of 0.2071607 µm (xy) x 1 µm (z), the default of
`make_recon.py`, which records it for the later steps. Outputs go to `output/tables/` and `output/figures/`.

## Environments

`cellpose` (Python 3.10, cellpose 4.0.8, torch 2.10.0, statsmodels 0.14.6): steps 01-03, 05, 06 and the notebook. `eht_napari`
(napari 0.5.0): 04 except pass 2. `eht_motile` (napari 0.6.6, motile-tracker 5.0.0): pass 2. Commands to create them are at the
top of `requirements.txt`.

## Run

All commands from the repository root. `<movie>` is the movie's short name in `movies.json`, `<stem>` its cropped movie's file
name without `.tif`, and `<data>` the folder that holds `reconstructed/` and `stores/`. Steps 02-05 run once per analysed movie;
step 06 needs the feature tables of all of them.

```
# 01 preprocess (cellpose env): <czi_dir> -> <czi_dir>/../stabilized/ -> <czi_dir>/../stabilized_cropped/
python 01_preprocessing/convert_czi_to_tif.py <czi_dir>
python 01_preprocessing/stabilize_timelapse.py <czi_dir>
python 01_preprocessing/crop_stabilized.py <czi_dir>/../stabilized

# 02 segment
python 02_segmentation/run_cellpose_3d.py --input <stabilized_cropped>/<stem>.tif --model <cellpose_model> --output-dir <seg>

# 03 track
python 03_tracking/run_tracking.py --input <seg>/<stem>_labels.tif --output-dir <track>
python 03_tracking/make_recon.py <movie> --stabilized <stabilized_cropped>/<stem>.tif \
    --relabeled <track>/<stem>_relabeled.tif --out-dir <tmp>
python 03_tracking/clean_recon_substrate.py --src-recon <tmp>/<movie> --out-recon <data>/reconstructed/<movie>
python 03_tracking/bleach_correct_membrane.py --clean-recon <data>/reconstructed --source-dir <stabilized_cropped> --movies <movie>

# 04 annotate (eht_napari env; export EHT_DATA_ROOT=<data>)
04_annotation/seed.sh <movie>                 # click each cell every third frame
04_annotation/review.sh <movie>               # check and correct the proposed track ids
04_annotation/build.sh <movie>                # masks from the seeds -> reconstructed/<movie>_seeded/
python 04_annotation/scripts/make_motile_csv.py --tracks <data>/stores/<movie>/tracks.csv \
    --segmentation <data>/reconstructed/<movie>_seeded/<movie>_seeded_relabeled_recon.tif \
    --out <data>/stores/<movie>/motile_nodes_<movie>.csv
04_annotation/pass2.sh <movie>                # eht_motile env: review identities, export the tracks
python 04_annotation/scripts/apply_pass2_ids.py --exported <export.csv> --nodes <data>/stores/<movie> \
    --seeds <data>/stores/<movie>/seeds.csv --out <data>/stores/<movie>_pass2/seeds.csv
04_annotation/build.sh <movie>_pass2          # final masks -> reconstructed/<movie>_pass2_seeded/

# 05 measure (--relabeled: the final build, or the final masks that come with the data)
python 05_features/measure_center_plane_features.py --movie <data>/reconstructed/<movie>/<movie>_stabilized_cropped_recon.tif \
    --relabeled <data>/reconstructed/<movie>_pass2_seeded/<movie>_pass2_seeded_relabeled_recon.tif \
    --output notebook/data/morphology/manual_tracks/features_<movie>.csv

# 06 tables and figures
python 06_tables/make_per_cell_table.py
python 06_tables/make_derived_tables.py
cd notebook && jupyter nbconvert --to notebook --execute EHT_morphology_G3BP1.ipynb
```

## Notes

- In the final build (`build.sh <movie>_pass2`) each cell is kept between its first and last observation.
  `apply_pass2_ids.py` needs `--allow-deletions` when cells or nodes were removed in motile-tracker.
- Optional tools: `04_annotation/run.sh <movie>_seeded` opens the mask annotator (edits are kept in `stores/`; with
  `--proposals <dir>` it reviews proposed mask edits, format in `04_annotation/eht_annot/app/proposals.py`), and
  `04_annotation/review.sh <movie> --decisions <list.csv>` walks a list of cells to re-check (made by
  `04_annotation/scripts/make_decisions_csv.py`, columns in its `--help`).
- Segmentation runs a fine-tuned Cellpose-SAM model on each plane, stitched in Z (settings in
  `02_segmentation/cellpose_params.json`).
- To process each movie robustly, masks were corrected by hand in the mask annotator where automatic segmentation was
  unreliable, and the analysed frames per movie are set in `movies.json`; the final masks come with the data.
- Cellpose output varies slightly between GPUs; the Cellpose labels used in the analysis come with the data.
- Run on the analysed inputs in environments made from `requirements.txt`, these commands reproduce the analysed figures and
  statistics.

## Data

Movies, the Cellpose model weights, the Cellpose labels, the final masks and the feature tables are available from the authors
on request.

## Licence

MIT (see `LICENSE`).

## Citation

Martino et al. (in review).
