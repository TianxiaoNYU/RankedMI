# RankedMI

The `rankedmi` Python package and the analysis scripts for *Ranked Moran’s I profiles for comparing tissue organization without matched cell-type labels*, by Tianxiao Zhao and David Fenyö.

## The `rankedmi` package

A ranked profile sorts the spatial autocorrelation (Moran’s I) of every annotated population in a sample onto a common fractional-rank axis. Profiles of samples with different, unmatched annotations are compared with the exact 2-Wasserstein distance, in full, after centering (shape and spread) or after standardization (shape alone). The package depends only on NumPy and SciPy.

```bash
pip install .                       # from a clone of this repository
pip install ".[plot,anndata,test]"  # optional extras
```

```python
import rankedmi as rmi

p = rmi.profile(xy, labels, k=10, min_cells=10)       # one section: coordinates and native labels
p.values, p.populations                                 # decreasing Moran's I, with the population behind each rank
d = rmi.distance(p, q, mode='centered')                 # exact W2 between profiles with any numbers of populations
D = rmi.distance_matrix(profiles, mode='full')
c = rmi.concentration(p)                                # top-quarter mean minus middle-half mean
res = rmi.group_test(profiles, groups, mode='centered', permutations=999, strata=None)
res.statistic, res.pvalue, res.barycenter_distance

# AnnData (Scanpy/Squidpy conventions): one profile per sample
profiles = rmi.from_anndata(adata, label_key='cell_type', sample_key='sample')                      # 10-NN graph
profiles = rmi.from_anndata(adata, 'cell_type', 'sample', graph_key='spatial_connectivities')       # Squidpy graph
```

Other graphs are supported through `radius=` (fixed-radius graph) or `graph=` (any adjacency or weight matrix, row-standardized internally), and `statistic='geary'` ranks 1 − Geary’s C instead of Moran’s I. `group_test` permutes group labels, optionally within strata such as position bins, and compares the between-group dispersion of the Wasserstein barycenters (the averaged quantile functions).

Run the tests with `pytest tests` (they use the small constructed example in `data/illustration/`). `python benchmarks/runtime.py` times the package on synthetic sections; on one 2.1 GHz core (Python 3.13, NumPy 2.5) a profile took 0.03 s for 10,000 cells, 0.3 s for 100,000 cells and 4 s for 1,000,000 cells with 30 populations, and all 499,500 distances among 1,000 profiles took 0.04 s.

## Generate the figures and tables

Install the dependencies (the original analyses used Python 3.10 with the versions in `requirements.txt`; the analyses added in revision and all figures were also run with Python 3.13, NumPy 2.5, pandas 3.0, SciPy 1.18, Numba 0.68 and Matplotlib 3.11):

```bash
pip install -r requirements.txt
python scripts/build.py
```

This generates Figures 1–2 (PDF, SVG and PNG), Supplementary Figures S1–S6 (PDF and SVG), Supplementary Tables S1–S7 (CSV; Table S5 as three files, S5a–S5c, Table S6 as a summary and a per-replicate file, and Table S7 as a section file and a results file) and `text_values.json`, which records the values quoted in the main text that are not tabulated elsewhere, under `results/`. It uses the included compact derived data, the stored map sections and the constructed illustration; biological cell-level inputs and a TeX installation are not needed. The tables and `text_values.json` are identical with the versions in `requirements.txt` and with the Python 3.13 versions above; the published figures were drawn with the latter, and the former change only rendering details.

An alternative output location can be supplied with `--output /path/to/results`. Figures or tables can also be generated separately with `scripts/make_figures.py` and `scripts/make_tables.py`; their `--output` option names the figure or table directory itself.

Use `python scripts/make_figures.py --figures 1 2` to generate only the main figures.

- Figure 1: (a) construction of the ranked profile for section ABCA-1.088, with Moran's I of four classes; (b) the moment-matched section pair (ABCA-1.027, ABCA-1.088); (c) the six-dataset survey with count-preserving permutation references; (d) centered-profile W2 between SPATCH RNA sections and adjacent CODEX sections from three human tumors; (e) tumor against adjacent normal cores of the same patients in the six Xenium and CosMx sections of a tissue microarray; (f) W2 between tumor-type barycenters on the CosMx and Xenium sections of a second array.
- Figure 2: (a) the medoid section of each anterior–posterior group, each cell colored by the Moran's I of its class; (b) class-level profiles of all 147 ABCA-1 sections as columns at their atlas positions, with the four segmentation groups; (c) concentration of segregation (top-quarter minus middle-half mean of the profile) on the same axis in ABCA-1 and the second animal, ABCA-2; (d) complementary-half retrieval within each of the four annotation levels (median eligible populations per section in parentheses), with the 2.5th–97.5th percentile band of the 99 label permutations and chance; (e) each ABCA-2 section placed by its nearest ABCA-1 full profile.
- Supplementary Figure S1 is the constructed example with fixed positions, counts and graph; its random-label control uses seed 20261029. Supplementary Figure S2 shows the composition-matched section pair (ABCA-1.009, ABCA-1.023) and composition against profile distance for all section pairs; S3 the SPATCH profiles and same-tumor retrieval by descriptor; S4 the robustness analyses; S5 the annotation levels; S6 further tissue-microarray comparisons (tumor minus adjacent normal along the profile, per-patient agreement between sections, the share of profile dispersion between patients or tissue types, and Mantel correlations of between-type distances).
- Supplementary Table S1 lists every sample with its source and accession, S2 holds the cross-platform comparisons, S3 the mouse brain comparisons, S4 complementary-half retrieval within each annotation level, S5 the second mouse brain (matching, segmentation, regional groups), S6 the robustness analyses and S7 the tissue microarrays.

## Rerun the analyses

Cell-level inputs will be distributed separately through Zenodo, as one ZIP archive per folder with `input_manifest.json`. Download them into one directory and unzip every archive there (`unzip '*.zip'`, or `python -m zipfile -e <archive> .` for each archive), which gives `input_manifest.json`, `brain/`, `brain_ABCA2/`, `survey/`, `spatch/` and `tma_cells/`; then run the relevant analysis:

```bash
python scripts/run_analysis.py brain --data-dir /path/to/inputs --workers 3
python scripts/run_analysis.py axis --data-dir /path/to/inputs
python scripts/run_analysis.py survey --data-dir /path/to/inputs
python scripts/run_analysis.py external --data-dir /path/to/inputs
python scripts/run_analysis.py shared --data-dir /path/to/inputs --workers 3
python scripts/run_analysis.py abca2 --data-dir /path/to/inputs
python scripts/run_analysis.py robustness --data-dir /path/to/inputs --workers 2
python scripts/run_analysis.py tma --data-dir /path/to/tma_inputs
```

The tissue-microarray analysis reads the files of the original benchmark (Wang et al., *Nat. Commun.* 16:10215, 2025) rather than the Zenodo inputs above: `IST_benchmarking_H5AD.zip` from Zenodo record 10.5281/zenodo.16847476 and `Source_Data.zip` from record 10.5281/zenodo.16848917, placed together in one directory. It clusters each section on its own, caching the labels in `tma_cells/` under the output directory so that an interrupted run resumes, builds one profile per core and writes the comparisons to `tma/`; the files in `data/derived/tma/` are copies of that output. It additionally needs scikit-learn and openpyxl and was run with Python 3.10, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, h5py 3.16.0 and openpyxl 3.1.5, single-threaded as set by `run_analysis.py`. k-means solutions can depend on the BLAS library and thread count: run with two threads, one section (MERSCOPE breast 2024, 30 clusters) converged to a different solution. The labels of the published run are in `tma_cells/` of the Zenodo inputs: copying that folder into the output directory before running skips the clustering and reproduces `data/derived/tma/` exactly.

The input added in revision, `brain_ABCA2/`, is a compact metadata-only extract of the public Zhuang-ABCA-2 release; `scripts/prepare_inputs.py` documents its source and rebuilds it from the original files.

Fresh numerical results are written to `results/recomputed/`; use `--output` to choose another directory. These commands recalculate statistics from cell-level inputs. Figure and table generation uses the included publication results in `data/`.

| Command | Analysis |
|---|---|
| `brain` | All 147 ABCA-1 sections, four annotation levels, five complementary-half pairs, and 99 hierarchy-preserving label randomizations |
| `axis` | Class-level profiles, AP-contiguous segmentation, regional curves, and parameter sensitivities |
| `survey` | Six datasets, 60 sections, and 199 label permutations per section; `--sample 10-023` selects one sample |
| `external` | SPATCH RNA and CODEX profile comparisons, including exact-pair and same-tissue endpoints |
| `shared` | The supplementary 12-section conditional sensitivity with 999 shared-label randomizations |
| `abca2` | Class-level profiles of the 66 Zhuang-ABCA-2 sections, matching to ABCA-1, concentration of segregation and independent segmentation |
| `robustness` | Class-level ABCA-1 profiles recomputed after cell subsampling (75, 50, 25%), label noise (5, 10, 20%), with a fixed-radius graph and with Geary's C, three replicates per random perturbation |
| `tma` | 15 tissue-microarray sections clustered on their own at 12, 20 and 30 clusters, one profile per core, and group tests within and across sections (tumor against adjacent normal cores, patients, tissue types), with single-core matching for completeness |

To reconstruct the constructed illustration (Supplementary Figure S1) from its fixed seed:

```bash
python scripts/generate_illustration.py
```

The saved coordinates, labels and population values reproduce Supplementary Figure S1 directly. The optional construction command creates the one deliberately matched example; it is an illustration of the representation, not a validation experiment.

The tissue maps in Figures 1 and 2 and Supplementary Figure S2 use `data/derived/maps/`, which stores the coordinates and class labels of the seven sections drawn. The sections are chosen by fixed rules from the derived data: the medoid of each anterior–posterior group under squared centered W2 distance; the pair with the largest full-profile W2 among pairs whose means and SDs differ by less than 0.005; and the pair with the largest full-profile W2 among pairs in the lowest 5% of class-composition distance (`scripts/analysis/composition.py`). The rules and results are in `map_selection.json`. To rebuild these files from the cell-level inputs:

```bash
python scripts/extract_map_data.py --data-dir /path/to/inputs
```

## Files

- `src/rankedmi/`: the installable package; `tests/` and `benchmarks/` hold its tests and runtime script, and `pyproject.toml` its metadata.
- `scripts/`: entry points for figure generation, table generation, and analysis. The calculations behind the manuscript are in `scripts/analysis/` and run without installing the package. `scripts/package_inputs.py` packs the cell-level inputs into the Zenodo archives and checks every file against the manifest.
- `data/derived/`: compressed population statistics, profile curves, distances, retrieval results, and supporting comparisons; `abca2/`, `robustness/` and `tma/` hold the outputs of the analyses added in revision (`tma/` includes the core annotations taken from the benchmark's Source Data and the ranked profile of every core).
- `data/derived/maps/`: coordinates and class labels of the seven sections drawn as tissue maps, and the selection record.
- `data/illustration/`: the single generated point cloud, paired labels, and population values.
- `requirements.txt`: dependency versions used for the analyses.
- `CITATION.cff`: citation information; `LICENSE`: the MIT License.

Biological raw data, manuscript files, and generated outputs are excluded from the repository. Source studies, accessions, and sample identities are included in the generated Table S1. Figure 2 uses all 147 ABCA-1 sections; the survey and conditional sensitivity retain their stated 12-section scope. The brain analyses use the original micrometer coordinates for sampling and annotation comparisons and the original millimeter coordinates for regional profiles, preserving the source nearest-neighbor tie behavior. Rerunning the survey, SPATCH and tissue-microarray analyses from the Zenodo inputs reproduces every cell count, number of populations, P value and match reported in the paper. Where cell coordinates lie on a grid (CODEX, CosMx, Stereo-seq), equidistant neighbors can be ordered differently, so individual Moran's I values can differ from `data/derived/` by up to 2 × 10⁻³; values from MERFISH and Xenium sections agree to within 10⁻⁵.

## License

The code is released under the MIT License (`LICENSE`). The cell-level inputs on Zenodo are released under CC BY 4.0; please also cite the original source of each dataset (Supplementary Table S1).
