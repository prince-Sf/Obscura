# Phase 5A UI dataset review

This review is about training a compact detector for browser screenshots, not
about downloading the largest available corpus. Phase 5A acquired only a
bounded ScreenParse pilot after checking public metadata and estimating
parquet storage. Before scaling, confirm the license chain for source pages,
filter incidental personal data, and budget local storage.

| Dataset | License / source | Scale and annotation | Platform/domain | Browser-detector assessment |
| --- | --- | --- | --- | --- |
| [ScreenParse v2](https://huggingface.co/datasets/docling-project/screenparse/blob/main/README.md) | CC-BY-4.0 on the dataset card | 1,447,100 screenshots, 25,575,213 annotations, 55 classes; JSON boxes `[x,y,w,h]`, labels, text, interactable and reading order | Rendered web pages; variable viewport resolutions; dense leaf-element annotations | **Primary candidate.** Best web coverage and semantic breadth. Sample by source/domain instead of pulling the full corpus. Quality filtering and text privacy review are still required. |
| [WebUI](https://uimodeling.github.io/) / [paper](https://arxiv.org/abs/2301.13280) | Dataset access/licensing must be confirmed from the project/source before redistribution | 400K rendered web pages; screenshot plus accessibility tree, layout and computed-style metadata; Web-7k, Web-70k, Web-350k and resampled variants | Web pages rendered at multiple simulated devices; domain split is documented | Strong secondary source because it pairs visuals with structural grounding. Automatically extracted labels can be noisy, and the public page does not make a redistributable license as clear as ScreenParse. |
| [WebUI-COCO-876](https://huggingface.co/datasets/jileklu/WebUI-COCO-876/blob/main/README.md) | CC BY 4.0 on the dataset card | 876 real webpage screenshots with COCO-style JSON boxes | Desktop webpage screenshots from curated high-traffic media/information sites | **Optional small real-web validation set.** Useful for visual-only testing and quick iteration, but too small and long-tail imbalanced for the primary training corpus. Review incidental personal content. |
| [RICO](https://www.interactionmining.org/archive/rico) | Source page contains a copyright/license notice; obtain and preserve the exact terms before redistribution | More than 66K Android screens and about 3M elements; screenshot plus augmented view hierarchy and interaction/layout metadata | Android/mobile only; hierarchy bounds are represented in a 1440×2560 window | Useful for mobile variation and component diversity, but not a proxy for desktop browser screenshots. Do not make it primary for SIH26171. |
| [RICO Semantics](https://github.com/google-research-datasets/rico_semantics) | CC BY-SA 4.0 | About 500K semantic annotations; normalized icon and label-association boxes, train/val/test splits | Android/mobile only | Good optional source for icons and semantics. Share-alike obligations and mobile domain gap need explicit review. |
| [Unified Rico + WebUI](https://zenodo.org/records/19195885) | Verify the Zenodo record and upstream licenses together | 105,130 images and 3,317,974 annotations in 12 YOLO classes; the downloadable archive is about 13.8 GB, with larger unpacked/storage figures reported by the record | Mixed mobile RICO + web WebUI | Practical as a later pre-converted experiment if storage is approved. It mixes domains and the 12-class mapping loses some source semantics. Do not auto-download it. |
| [AtomBlock-WebUI](https://modelscope.cn/datasets/hf/ZhihaoNan-AtomBlock-WebUI) | License must be verified before use | Roughly 9.7K synthetic web screenshots, YOLO format, 14 categories | Synthetic web pages with DOM/Playwright-derived boxes | Optional synthetic augmentation source after license review; not sufficient by itself for real-site generalization. |

## Recommendation

**Primary dataset:** a reviewed, domain-stratified subset of ScreenParse v2.
Its current dataset card gives both the scale and the web-specific labels that
the detector needs. The executed 253-image pilot is only a pipeline checkpoint;
the next data run should scale toward 10K–50K images only after image/label
quality and content review. The whole 1.4M-image corpus is not justified for
the first browser trade-off experiment.

**Secondary dataset:** WebUI’s Web-7k-Resampled or Web-7k variant, but only
after access and redistribution terms are confirmed. If that review cannot be
completed, use WebUI-COCO-876 as a small CC BY 4.0 visual validation set and
record its narrow domain coverage.

**Optional dataset:** RICO Semantics or the unified Rico + WebUI conversion for
mobile/icon diversity. Mobile annotations should be tagged as a separate
domain, not silently mixed with desktop-web validation.

## Domain gap and legal boundary

ScreenParse and WebUI are the most relevant because they contain rendered web
pages, forms, navigation, application layouts and varied viewport sizes. RICO
is valuable for component variety but represents Android screens, not browser
layout, desktop density or browser viewport behavior. Synthetic fixtures remain
the correct place for password visibility, privacy edge cases and exact
regression ground truth; they must not be the only evidence of generalization.

The project should preserve source attribution, avoid training on raw real
personal data, and confirm that both the dataset license and the license of
the underlying page assets permit the intended use. “Publicly viewable” is not
by itself a sufficient data-use decision.

## Acquisition evidence

ScreenParse metadata exposed 1,447,100 rows and 55 source classes. The
downloaded pilot requested 256 records, visited 300 rows, retained 253 unique
valid images, and produced 182/35/36 train/validation/test records by stable
source-domain hashing. It mapped 4,187 objects into the ten-class taxonomy;
unsupported labels and 305 out-of-bounds boxes were recorded in
`training/datasets/screenparse/dev/dataset_report.json`. Three duplicate image
hashes were removed. This is a quality report, not a claim that the source
annotations are perfect.

The acquisition script uses the offset-aware datasets-server `rows` endpoint
and signed asset URLs. It omits the source `texts` field from project
manifests, retaining only labels, boxes, and non-sensitive audit metadata.
