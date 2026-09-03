# Obscura Phase 5A dataset decision and hardening audit

## Provenance record

- Source: `docling-project/screenparse`, `default` configuration, `train` split.
- Source reference: [ScreenParse dataset card](https://huggingface.co/datasets/docling-project/screenparse).
- Access path: `https://datasets-server.huggingface.co/rows` plus signed image
  assets returned by the API; the large parquet corpus was not downloaded.
- Recorded card snapshot: `2026-09-02`.
- Acquisition timestamp recorded in the pilot report:
  `2026-09-02T14:26:09.135456+00:00`.
- Revision limitation: the acquisition request did not pin an immutable
  dataset commit. The exact reproducibility record is therefore the API
  configuration/split, offset, row count, acquisition script, and manifest
  timestamp—not a commit SHA. Future scale-up must pin a revision if the
  source service exposes one.
- License recorded: `CC-BY-4.0`. Project usage was reviewed against the card;
  this is not a claim of legal approval. Web screenshots can contain
  incidental third-party page content, so legal/content review remains
  required before redistribution or a larger training release.

The selected primary source is a bounded, domain-stratified development subset
of [ScreenParse v2](https://huggingface.co/datasets/docling-project/screenparse/blob/main/README.md).
The current dataset card reports 1,447,100 web screenshots, 25,575,213
annotations, 55 classes, variable viewport sizes, leaf-element boxes, and
CC-BY-4.0. The repository does not download the full corpus.

The first real-data target remains 10,000–50,000 screenshots after license,
provenance, source-domain, duplicate, and incidental-personal-data review.
The executed pilot is intentionally smaller: 253 unique downloaded images
from the first 300 API rows. It is large enough to prove acquisition,
validation, site-aware splitting, training, and export, but not large enough
to support a quality claim. The pilot is dominated by 1440×900 and 1920×1080
desktop web screenshots and contains 4,187 mapped objects.

WebUI is the secondary source; its domain-aware 70/10/20 split and web
semantics are valuable, but access/redistribution terms must be confirmed.
RICO is optional mobile data, not a desktop-web substitute. WebUI-COCO-876 is
an optional small CC-BY-4.0 desktop-web validation set.

## Current acquisition status

The pilot lives under `training/datasets/screenparse/dev/` and contains:

- `raw_manifest.json`: source labels/boxes and mapped objects; source text is omitted.
- `prepared_manifest.json`: validated Obscura taxonomy manifest.
- `dataset_report.json`: class, viewport, split, duplicate, and quality statistics.
- `LICENSE-RECORD.json`: source/license/provenance record for the bounded copy.
- `yolo/`: normalized YOLO training layout.

Recreate a bounded sample with:

```powershell
python -m training.scripts.acquire_screenparse --max-records 256
python -m training.ui_detector.prepare_dataset `
  --input training/datasets/screenparse/dev/raw_manifest.json `
  --output training/datasets/screenparse/dev/prepared_manifest.json `
  --classes training/taxonomy.json
python -m training.scripts.prepare_yolo `
  --manifest training/datasets/screenparse/dev/prepared_manifest.json `
  --output training/datasets/screenparse/dev/yolo
```

The acquisition uses the Hugging Face datasets-server `rows` endpoint and
signed image assets, not the large parquet shards. It keeps labels and boxes
for unsupported source classes in the audit trail with an explicit reason;
they are not silently discarded. It never stores the source `texts` field.

The ScreenParse card is CC-BY-4.0, but screenshots can contain incidental
third-party page content. Legal/content review is still required before a
larger training release or redistribution.

## Quality observations

The pilot's `dataset_report.json` recorded 305 out-of-bounds annotations and
three duplicate image hashes. The current preparation rejects invalid boxes
and deduplicates by SHA-256 before training. This report is evidence about the
bounded sample only; it should not be extrapolated to the full corpus.

## Hardening audit result

`dataset_audit.json` verifies all 253 retained image files and dimensions,
4,187 accepted training objects, valid Obscura labels, and no duplicate files
among retained images. The acquisition report accounts for the three duplicate
images removed before the retained manifest was written.

All 305 out-of-bounds source annotations have positive visible intersection,
but each extends past the recorded viewport. For this pilot the conservative
decision is:

| Decision | Count |
| --- | ---: |
| clipped | 0 |
| corrected | 0 |
| rejected from training | 305 |
| retained for audit/source trace | 305 |
| positive-intersection clipping candidates | 305 |

They are kept in `sourceObjects` with `ignoredReason: out_of_bounds` and are
not silently converted into synthetic clipped targets. A future acquisition
revision may adopt clipping only after checking the source annotation contract.

## Split and scaling decision

The pilot uses deterministic domain-aware assignment: a domain is assigned to
exactly one of train, validation, or test. The audit found no domain overlap:

| Split | Images | Domains | Objects |
| --- | ---: | ---: | ---: |
| train | 182 | 182 | 2,999 |
| validation | 35 | 35 | 579 |
| test | 36 | 36 | 609 |

The next development subset should remain bounded rather than downloading the
full corpus. The recommended first scale is approximately 10,000 screenshots,
increased toward 25,000–50,000 only if storage and training time remain
practical. Select rows by deterministic domain round-robin with a per-domain
cap, then validate/deduplicate before accepting them. Preserve a held-out
domain split and report screenshots/domains/objects/class counts by split.

The pilot shows one screenshot per domain, but object density is uneven: the
largest retained domain has 221 accepted objects. Scale-up should therefore
cap per-domain contribution and use class-aware selection after mapping, with
no fabricated labels. Real web screenshots remain the training core; synthetic
pages remain regression and privacy fixtures.
