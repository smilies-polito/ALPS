# ALPS: A Landscape of Patch-seq Spiking dynamics

Dynamic regimes of intrinsic excitability within inhibitory neuron types.

Code, results and figures for the paper

> **Same Type, Different Excitability: Dynamic Electrophysiological Features and Transcriptomes
> Reveal Intrinsic Excitability Regimes within Inhibitory Neuron Types**
> L. Martini et al. (citation in `CITATION.cff`)

Patch-seq records the electrophysiological response and the transcriptome of the same neuron.
On 4,435 mouse visual-cortex interneurons (Allen Institute, Gouwens et al. 2020), ALPS
describes how each response evolves during a current step or ramp (return maps, Hjorth
parameters, a spike-by-spike phase plane, spike-train time courses), clusters these features into
dynamic regimes of intrinsic excitability, and compares neurons of the same inhibitory type
(Pvalb, Sst, Vip, Lamp5, Sncg) that sit in different regimes, gene by gene.

The repository reproduces every figure, table and number of the paper from the public data.

## Contents

```
alps/                   the pipeline (a Python package; one module per step)
  ephys/                  download, NWB -> .npz, ramp QC, sweep choice, dynamic features
  clustering/             PCA embedding, UMAP, Leiden regimes
  nss/                    first-spike (NSS) features, for the comparison with NSS
  rna/                    AnnData, scanpy workflow, DE between regimes inside each type, GO
  analysis/               the analyses of the Results section
  figures/                the paper's figures and Table 2
workflow/               one script per stage (00-09), run_all.sh, slurm/
environment/            requirements.txt (pinned), alps.def (Apptainer), full lock file
data/                   where the downloaded inputs go (README.md, SHA256SUMS; data not tracked)
output/                 written by the workflow; only the published regimes and the GO-derived
                        ion-channel gene list are tracked (they cannot be regenerated exactly)
figures/paper/          the paper's figures (fig1-fig8) and Table 2
docs/features.md        definitions of every dynamic feature
tests/run_tests.sh      quick checks without data
```

## Installation

Python 3.9 with the pinned packages:

```bash
python3.9 -m venv .venv && source .venv/bin/activate
pip install -r environment/requirements.txt
export PYTHON=$PWD/.venv/bin/python
bash tests/run_tests.sh                     # imports + synthetic checks of the feature code
```

or the container (Apptainer/Singularity):

```bash
apptainer build alps.sif environment/alps.def      # from inside environment/
export PYTHON="apptainer exec --bind $PWD alps.sif python3"
```

`environment/requirements-lock.txt` lists the complete environment of the original run, for
reference.

## Data

Nothing in `data/` is tracked. `workflow/00_download.sh` fetches all inputs (about 134 GB, mostly
the NWB files) and checks them against `data/SHA256SUMS`. Sources, layout and manual download
are described in [data/README.md](data/README.md):

| Input | Source |
|---|---|
| NWB recordings | DANDI:000020, version 0.210913.1639 |
| metadata, read counts | Allen Institute Patch-seq release on the NeMO archive |
| Gene Ontology, MGI annotations | geneontology.org; the results were obtained with GO release **2026-07-26** (see the disclaimer below) |

`ALPS_DATA` and `ALPS_OUTPUT` move the data and output folders; `ALPS_NPZ` moves the per-sweep
`.npz` crops (about 150 GB) to another disk.

## Running

Everything, in order, on one machine:

```bash
bash workflow/run_all.sh            # or: bash workflow/run_all.sh 04   (from stage 04 on)
```

On a SLURM cluster, each stage as a job that waits for the previous one:

```bash
PARTITION=<your partition> bash workflow/slurm/submit_all.sh     # FROM=04 to start later
```

`JOBS` sets the number of parallel workers (default: all cores).

| Stage | Script | What it does | Main outputs | Time* |
|---|---|---|---|---|
| 00 | `00_download.sh` | downloads NWB, Allen metadata and counts, GO | `data/` | network |
| 01 | `01_nwb_to_npz.sh` | per-sweep crops from the NWB files | `output/npz/` | a few hours |
| 02 | `02_ramp_qc.sh` | QC of the ramp sweeps (nothing is moved or deleted) | `output/ephys/ramp_qc.csv` | 2 min |
| 03 | `03_best_ramp.sh` | one ramp sweep per neuron (lowest current at the first spike) | `output/ephys/best_ramp_sweeps_per_neuron.csv` | 1 min |
| 04 | `04_features.sh` | sweep choice (rheobase, rheo+40) and the dynamic features | `output/dynamics/full/features_*.csv`, `selection.csv`, `spikes.csv` | 5 min |
| 04b | `04b_passive.sh` | passive properties from the hyperpolarising steps; access resistance (bridge balance) from the NWB lab notebook | `output/ephys/passive_properties.csv` | 4 min |
| 05 | `05_clustering.sh` | rank-Gauss, pruning, weighting, PCA, UMAP; Leiden at k = 3-7 | `output/dynamics/full/clusters/<signal>/` | 12 min |
| 06 | `06_nss.sh` | first-spike (NSS) features of the ramp | `output/nss/PatchSeq_EP_features_mouse.csv` | 5 min |
| 07 | `07_rna.sh` | AnnData, scanpy QC and clustering, DE between regimes inside each type | `output/rna/` | 10 min |
| 08 | `08_analysis.sh` | the analyses of the Results | `output/analysis/` | 30 min |
| 09 | `09_figures.sh` | figures and Table 2 | `figures/paper/` | 1 min |

\* wall time measured on the verification run (16-32 cores; stage 04 with 32). Stage 01 was not re-timed:
it reads ~133 GB of NWB files and is limited by disk speed.

## From the paper to the files

Files under `figures/paper/` are tracked; files under `output/` are written by the workflow (only the
published regimes and the ion-channel gene list are tracked).

| Paper | Produced by | File |
|---|---|---|
| Fig. 1, feature anatomy | `alps.figures.paper` (fig1) | `figures/paper/fig1_feature_anatomy.png` |
| Fig. 2, the five rheo+40 regimes | `alps.figures.paper` (fig2) | `figures/paper/fig2_regime_gallery.png` |
| Fig. 3, two Sst neurons alike in standard features | `alps.figures.paper` (fig3) | `figures/paper/fig3_same_type_pair.png` |
| Fig. 4, map of the dynamic features | `alps.figures.paper` (fig4) | `figures/paper/fig4_umap_regimes_types.png` |
| Fig. 5, one type, several regimes | `alps.figures.paper` (fig5) | `figures/paper/fig5_type_by_regime.png` |
| Fig. 6, DE inside each type | `alps.rna.within_type_de`, `alps.figures.paper` (fig6) | `figures/paper/fig6_de_within_type.png` |
| Fig. 7, ion-channel genes by regime and type | `alps.figures.paper` (fig7) | `figures/paper/fig7_channel_genes.png`, `output/analysis/channels/channel_genes_by_regime_ls_rheo40_tests.csv` |
| Fig. 8, the same contrast in two types | `alps.analysis.pairwise_de`, `alps.figures.paper` (fig8) | `figures/paper/fig8_cross_type.png` |
| Table 1, feature groups | `alps.ephys.build_tables` | `docs/features.md` (section 3.4); columns of `output/dynamics/full/features_*.csv` (prefixes F1, F2hj, F2sp, F3, F3vec) |
| Table 2, type x regime | `alps.figures.paper` (table2) | `figures/paper/table2_type_by_regime.csv` |
| Windows (Methods) | `alps.analysis.window_rationale` | `output/analysis/window_rationale.json` |
| Features defining the regimes (4.1) | `alps.analysis.feature_drivers` | `output/analysis/feature_drivers/` |
| Variance partition (4.2) | `alps.analysis.variance_partition` | `output/analysis/nested_variance.csv` |
| Reproducibility across stimuli (4.2) | `alps.analysis.reproducibility` | `output/analysis/reproducibility_cca.csv` |
| Overlap with NSS and recording era (4.2) | `alps.analysis.partition_overlap` | `output/analysis/partitions/` |
| NMI of regimes and t-types inside a type (4.3) | `alps.rna.within_type_de` | `output/rna/ephys_de/within_subclass/report.json` (`ttype_nmi`; rheo+40 k = 5 and rheobase k = 7) |
| DE counts between regimes (4.3) | `alps.analysis.pairwise_de` | `output/analysis/pairwise_de/de_summary.csv` |
| Channel-gene enrichment, Kv controls, era (4.3-4.4) | `alps.analysis.channel_enrichment` | `output/analysis/channels/` |
| GO by regime and type (4.3-4.4) | `alps.analysis.cross_type` | `output/analysis/cross_type/go_*.csv` |
| Agreement across types (4.4) | `alps.analysis.cross_type` | `output/analysis/cross_type/sign_agreement.csv`, `paper_numbers_cross_type.csv` |
| A-type and other K subunits at threshold (4.3-4.4) | `alps.analysis.cross_type` | `output/analysis/cross_type/potassium_subunits_rheobase.csv` |
| Passive properties and access resistance across regimes (4.2-4.3, Conclusions) | `alps.ephys.passive`, `alps.analysis.passive_regimes` | `output/analysis/passive/` (`passive_by_regime.csv`, `passive_tests.csv`, `passive_pairs.csv`, maps and box plots) |
| t-type distances, cross-check with Scala et al. (Conclusions) | `alps.analysis.scala` | `output/analysis/scala_check/rna_vs_ephys_distance.csv` |

## Reproducibility notes

- **Determinism.** Every random step has a fixed seed (0, or a seed derived from it per
  contrast). UMAP and Leiden also depend on the order of the neurons: stage 04 writes its
  tables in the order of the published run whatever the number of shards
  (`alps.ephys.build_tables.CANONICAL_SHARDS`).
- **Published regimes.** Stage 05 recomputes the embedding and the regimes into
  `output/dynamics/full/clusters/`. At rheobase it reproduces the published PCA, UMAP and
  regimes exactly; at rheo+40 and on the ramp the PCA (scikit-learn's randomized SVD) differs
  from the published one by about 0.1 % of each component's spread, which moves 36 of 4,380
  neurons to another rheo+40 regime (ARI 0.98 for k = 5, 0.99 for k = 7). The published PC
  scores and labels are shipped in `output/dynamics/full/clusters_published/`, and stages 07-09
  use them by default, so that every number and figure of the paper is reproduced exactly. Set
  `ALPS_REGIMES=computed` to run stages 07-09 on the regimes of your own stage 05.
- **Verified.** The repository was checked by re-running it against the original outputs:
  re-extracted `.npz` crops are identical, the ramp QC and the chosen sweeps are identical for
  all neurons, and the expression matrix rebuilt from the NeMO files is identical. See the
  OpenSpec change `paper-reproduction-repository` for the full record.
- **BLAS.** OpenBLAS 0.3.20 can select wrong kernels on Intel Sapphire Rapids CPUs; the
  analysis code stops with an error if it detects this. `export OPENBLAS_CORETYPE=Haswell`
  avoids it.
- **Gene Ontology (disclaimer).** All results were obtained with GO release 2026-07-26
  (`go-basic.obo` and `mgi.gaf.gz`, checksums in `data/SHA256SUMS`). The GO release archive does
  not keep this release, so `00_download.sh` fetches the current one. A different release can
  change the GO enrichment results and the ion-channel gene list slightly; the list used in the
  paper is tracked in `output/analysis/ion_channel_genes.csv`.
- **Outputs in the repository.** The workflow writes everything to `output/`; only two things
  are tracked, because they cannot be regenerated exactly: the published regimes
  (`output/dynamics/full/clusters_published/`: labels, PC scores, UMAP) and the ion-channel gene
  list built from GO release 2026-07-26 (`output/analysis/ion_channel_genes.csv`). The paper's
  figures and Table 2 are tracked in `figures/paper/`.

## License and citation

Code: MIT (see `LICENSE`). Data: see the licences of DANDI:000020, the Allen Institute
Patch-seq release and the Gene Ontology (CC BY 4.0). Please cite the paper (`CITATION.cff`) and,
for the data, Gouwens et al. (2020), *Cell* 183:935-953.
