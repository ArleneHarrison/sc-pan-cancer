"""Download every external dataset, in parallel where safe.

URL choices verified to return 200 OK from this server's network:
  - tcga.xenahubs.net (older hub, NOT gdc.xenahubs.net which 403s on S3)
  - dcc.icgc.org direct API for ICGC
  - NCBI FTP for GEO
"""

from __future__ import annotations

import concurrent.futures as cf
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from src.utils import DATA, MODELS, is_done, mark_done, setup_logging

log = setup_logging("01_download")


def http_get(url: str, dst: Path, retries: int = 3) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        log.info("skip: %s (%d MB)", dst.name, dst.stat().st_size // 2**20)
        return True
    for attempt in range(1, retries + 1):
        log.info("[try %d] %s", attempt, dst.name)
        rc = os.system(f"wget -q --tries=2 --timeout=60 -L -c -O '{dst}' '{url}'")
        if rc == 0 and dst.exists() and dst.stat().st_size > 0:
            log.info("  ok -> %d MB", dst.stat().st_size // 2**20)
            return True
        log.warning("  failed (rc=%d)", rc)
        time.sleep(5 * attempt)
    return False


# ---------------------------------------------------------------------------
def dl_geneformer() -> None:
    if is_done("dl_geneformer"):
        log.info("skip: geneformer cached"); return
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(
            repo_id="ctheodoris/Geneformer",
            ignore_patterns=["*.ipynb", "examples/*", "fine_tuned_models/*"],
        )
        log.info("Geneformer at %s", path)
        mark_done("dl_geneformer")
    except Exception as e:
        log.warning("Geneformer download failed (%s) — pipeline will fall back to PCA+harmony", e)


# ---------- scRNA-seq ----------
GEO_SCRNA = {
    "GSE149614": [
        ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149614/suppl/GSE149614_HCC.scRNAseq.S71915.count.txt.gz",
         "counts.txt.gz"),
        ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149614/suppl/GSE149614_HCC.metadata.updated.txt.gz",
         "metadata.txt.gz"),
    ],
    # GSE166635 has an unusual structure; we skip in v1 and rely on GSE149614 alone.
}


# ---------- bulk cohorts (URL-verified May 2026) ----------
BULK_COHORTS = {
    "tcga_lihc": [
        # HiSeqV2 = log2(norm_count + 1), HGNC symbols (~20k genes), 423 samples
        ("https://tcga.xenahubs.net/download/TCGA.LIHC.sampleMap/HiSeqV2.gz", "expression.tsv.gz"),
        ("https://tcga.xenahubs.net/download/TCGA.LIHC.sampleMap/LIHC_clinicalMatrix", "clinical.tsv"),
        ("https://tcga.xenahubs.net/download/survival/LIHC_survival.txt", "survival.tsv"),
    ],
    "icgc_liri": [
        # ICGC Data Portal direct download (open access)
        ("https://dcc.icgc.org/api/v1/download?fn=/current/Projects/LIRI-JP/exp_seq.LIRI-JP.tsv.gz",
         "exp_seq.tsv.gz"),
        ("https://dcc.icgc.org/api/v1/download?fn=/current/Projects/LIRI-JP/donor.LIRI-JP.tsv.gz",
         "donor.tsv.gz"),
        ("https://dcc.icgc.org/api/v1/download?fn=/current/Projects/LIRI-JP/specimen.LIRI-JP.tsv.gz",
         "specimen.tsv.gz"),
    ],
    "gse14520": [
        ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE14nnn/GSE14520/matrix/GSE14520-GPL3921_series_matrix.txt.gz",
         "matrix_gpl3921.txt.gz"),
    ],
}


def dl_one_cohort(name: str, items: list[tuple[str, str]], base_dir: Path) -> bool:
    log.info("[%s] starting (%d files)", name, len(items))
    ok = all(http_get(u, base_dir / fn) for u, fn in items)
    log.info("[%s] %s", name, "OK" if ok else "PARTIAL")
    return ok


def dl_scrna_parallel() -> None:
    base = DATA / "scrna"
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(dl_one_cohort, name, items, base / name): name
                for name, items in GEO_SCRNA.items()
                if not is_done(f"dl_scrna_{name}")}
        for fut in cf.as_completed(futs):
            name = futs[fut]
            if fut.result():
                mark_done(f"dl_scrna_{name}")


def dl_bulk_parallel() -> None:
    base = DATA / "bulk"
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(dl_one_cohort, name, items, base / name): name
                for name, items in BULK_COHORTS.items()
                if not is_done(f"dl_bulk_{name}")}
        for fut in cf.as_completed(futs):
            name = futs[fut]
            if fut.result():
                mark_done(f"dl_bulk_{name}")


def main() -> int:
    log.info("=" * 70)
    log.info("Stage 01 — downloads (parallel)")
    log.info("=" * 70)
    # FM weights + datasets in parallel.
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        ex.submit(dl_geneformer)
        ex.submit(dl_scrna_parallel)
    dl_bulk_parallel()
    log.info("Stage 01 complete.")
    mark_done("01_download")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
