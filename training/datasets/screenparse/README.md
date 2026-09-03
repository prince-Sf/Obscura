# ScreenParse development subset

This directory is populated by `training/scripts/acquire_screenparse.py`.
The acquisition script uses the Hugging Face datasets-server `first-rows`
API and downloads only the requested bounded sample of signed image assets.
It does not download the ScreenParse parquet corpus.

The generated manifests intentionally omit the dataset's `texts` field. Raw
page text is not needed for detector training labels and should not be copied
into project diagnostics or logs.

The current development pilot is the `default/train` split retrieved from the
rows API on 2026-09-02. The card/license record is CC-BY-4.0, but the request
did not pin an immutable dataset commit; this limitation is recorded in
`LICENSE-RECORD.json` and `dataset_report.json`. Selection is bounded and
domain round-robin, with SHA-256 deduplication and explicit invalid-box
accounting. Run `training/scripts/audit_dataset.py` to reproduce the local
quality report without downloading more data.
