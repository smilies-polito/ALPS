#!/usr/bin/env bash
# Stage 00: downloads. NWB files of DANDI:000020 (~133 GB) over HTTP, and the Gene Ontology
# release used in the paper. The two Allen files must be downloaded by hand (data/README.md).
source "$(dirname "$0")/env.sh"
log "DANDI:000020 -> $ALPS_DATA/dandi"
$PYTHON -m alps.ephys.download_dandi --jobs "${DL_JOBS:-6}" ${DL_LIMIT:+--limit $DL_LIMIT}
# The paper used GO release 2026-07-26, which is not in the GO release archive; it is fetched
# from current.geneontology.org and checked against data/SHA256SUMS (a mismatch means a newer
# release: GO enrichment and the channel-gene list may then differ slightly).
log "Gene Ontology -> $ALPS_DATA/go"
mkdir -p "$ALPS_DATA/go"
GO=https://current.geneontology.org
[ -s "$ALPS_DATA/go/go-basic.obo" ] || curl -fL "$GO/ontology/go-basic.obo" -o "$ALPS_DATA/go/go-basic.obo"
[ -s "$ALPS_DATA/go/mgi.gaf.gz" ]   || curl -fL "$GO/annotations/mgi.gaf.gz" -o "$ALPS_DATA/go/mgi.gaf.gz"
# Allen Patch-seq transcriptomes (Gouwens et al. 2020), from the NeMO archive (tar archives)
NEMO=https://data.nemoarchive.org/other/AIBS/AIBS_patchseq/transcriptome/scell/SMARTseq/processed/analysis/20200611
mkdir -p "$ALPS_DATA/allen"
for f in 20200625_patchseq_metadata_mouse.csv 20200513_Mouse_PatchSeq_Release_count.v2.csv; do
  if [ ! -s "$ALPS_DATA/allen/$f" ]; then
    log "$f <- NeMO"
    curl -fL "$NEMO/$f.tar" -o "$ALPS_DATA/allen/$f.tar"
    tar -xf "$ALPS_DATA/allen/$f.tar" -C "$ALPS_DATA/allen"
    found=$(find "$ALPS_DATA/allen" -name "$f" -type f | head -1)
    [ "$found" = "$ALPS_DATA/allen/$f" ] || { mv "$found" "$ALPS_DATA/allen/$f"; rmdir "$(dirname "$found")" 2>/dev/null || true; }
    rm -f "$ALPS_DATA/allen/$f.tar"
  fi
done
(cd "$ALPS_DATA" && sha256sum -c "$REPO/data/SHA256SUMS" --ignore-missing) || log "WARNING: checksum mismatch (see data/README.md)"
