"""
All locations used by the pipeline, in one place.

Two environment variables move the whole tree:

  ALPS_DATA    downloaded inputs (default: <repo>/data)
  ALPS_OUTPUT  everything the pipeline writes (default: <repo>/output)

ALPS_NPZ can point the per-sweep .npz crops (stage 01, ~150 GB) to another disk.
Paper figures are written to <repo>/figures/paper.

Expected input layout (see data/README.md):

  data/dandi/000020/0.210913.1639/sub-*/...icephys.nwb   DANDI:000020 (NWB)
  data/allen/20200625_patchseq_metadata_mouse.csv        Allen Patch-seq metadata
  data/allen/20200513_Mouse_PatchSeq_Release_count.v2.csv  Allen Patch-seq counts
  data/go/go-basic.obo, data/go/mgi.gaf.gz               Gene Ontology release
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ALPS_DATA", REPO / "data")).resolve()
OUTPUT = Path(os.environ.get("ALPS_OUTPUT", REPO / "output")).resolve()

# inputs
DANDI_DIR = DATA / "dandi"
DANDISET = "000020"
DANDISET_VERSION = "0.210913.1639"
METADATA_CSV = DATA / "allen" / "20200625_patchseq_metadata_mouse.csv"
COUNTS_CSV = DATA / "allen" / "20200513_Mouse_PatchSeq_Release_count.v2.csv"
GO_DIR = DATA / "go"

# stage outputs
NPZ_ROOT = Path(os.environ.get("ALPS_NPZ", OUTPUT / "npz")).resolve()   # 01 nwb_to_npz (<root>/mouse/<group>/<id>/)
NPZ_DIR = NPZ_ROOT / "mouse"
EPHYS_DIR = OUTPUT / "ephys"                 # 02-03 ramp QC and best ramp sweep
RAMP_QC_CSV = EPHYS_DIR / "ramp_qc.csv"
BEST_RAMP_CSV = EPHYS_DIR / "best_ramp_sweeps_per_neuron.csv"
DYN_DIR = OUTPUT / "dynamics"                # 04-05 dynamic features (<tag>/), clusters (<tag>/clusters)
NSS_DIR = OUTPUT / "nss"                     # 06 first-spike (NSS) features
RNA_DIR = OUTPUT / "rna"                     # 07 transcriptome
COUNTS_H5AD = RNA_DIR / "patchseq_mouse_counts_v2.h5ad"
ANALYSIS_DIR = OUTPUT / "analysis"           # 08 within-type analyses
FIG_DIR = OUTPUT / "figures"                 # diagnostic figures
PAPER_FIG_DIR = REPO / "figures" / "paper"   # 09 the paper's figures

TAG = os.environ.get("ALPS_TAG", "full")

# Regimes used by stages 07-09. "published": the PC scores and Leiden labels of the run that
# produced the paper, shipped in output/dynamics/full/clusters_published/ (stage 05 reproduces
# them up to the randomized SVD of the PCA: ~1 % of rheo+40 neurons change regime, ARI 0.98).
# "computed": the output of stage 05 in this checkout.
REGIMES = os.environ.get("ALPS_REGIMES", "published")
CLUSTERS_DIR = DYN_DIR / TAG / ("clusters_published" if REGIMES == "published" else "clusters")


def ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p
