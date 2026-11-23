# Input data

None of the input data is stored in this repository. `workflow/00_download.sh` downloads all of
it into this folder (or into `$ALPS_DATA` if set), with this layout:

```
data/
├── dandi/000020/0.210913.1639/sub-*/sub-*_ses-*_icephys.nwb   electrophysiology, ~133 GB
├── allen/20200625_patchseq_metadata_mouse.csv                 cell metadata, 1 MB
├── allen/20200513_Mouse_PatchSeq_Release_count.v2.csv         read counts, 445 MB
├── go/go-basic.obo                                            Gene Ontology, 32 MB
└── go/mgi.gaf.gz                                              mouse GO annotations, 14 MB
```

| File | Source | Notes |
|---|---|---|
| NWB files | [DANDI:000020](https://dandiarchive.org/dandiset/000020/0.210913.1639), version `0.210913.1639` (Gouwens et al. 2020) | Downloaded over the DANDI REST API by `python -m alps.ephys.download_dandi`; sizes are checked against the archive and a `download_manifest.tsv` is written. The `dandi` command-line client is not needed. |
| Metadata | Allen Institute, mouse visual cortex Patch-seq release, on the [NeMO archive](https://data.nemoarchive.org/other/AIBS/AIBS_patchseq/transcriptome/scell/SMARTseq/processed/analysis/20200611/) as `20200625_patchseq_metadata_mouse.csv.tar` | Provides the type (subclass) and t-type of each neuron (`corresponding_AIT2.3.1_alias`) and links transcriptome and recording (`transcriptomics_sample_id`, `ephys_session_id`). |
| Counts | Same NeMO folder, `20200513_Mouse_PatchSeq_Release_count.v2.csv.tar` | Gene x cell matrix of read counts (SMART-Seq v4). |
| Gene Ontology | [current.geneontology.org](https://current.geneontology.org): `ontology/go-basic.obo`, `annotations/mgi.gaf.gz` | **Disclaimer:** the results were obtained with release **2026-07-26**, which is no longer downloadable (the GO archive does not keep it). The current release is downloaded instead; it can change the GO enrichment and the ion-channel gene list slightly. The list used in the paper is shipped in `output/analysis/ion_channel_genes.csv`. |

To download by hand instead, place the files at the paths above (unpack the two `.tar` archives
from NeMO; each contains one folder with the CSV). Check them with

```bash
cd data && sha256sum -c SHA256SUMS
```

`SHA256SUMS` lists the files used for the paper. A mismatch on `go/` means a different GO release
(see above).

If the NWB files are already on another disk, point `data/dandi` at them with a symbolic link, or
set `ALPS_DATA` to a folder with the layout above.
