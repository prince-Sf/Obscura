# Obscura UI taxonomy v1

The first visual detector uses ten compact classes:

`button`, `text_input`, `checkbox`, `radio`, `select`, `link`, `image`,
`navigation`, `text`, and `container`.

This is deliberately smaller than ScreenParse’s 55-class vocabulary. A
browser agent benefits most from visually grounding actionable controls and
large regions. The model should not spend capacity reproducing every DOM
semantic when the content script already provides that information safely.

## Why these classes

- `button`, `text_input`, `checkbox`, `radio`, `select`, and `link` support
  screen grounding and are useful when the DOM is incomplete or the control is
  rendered in a canvas/image.
- `image` and `text` cover important visual regions that may not have useful
  semantic DOM nodes.
- `navigation` and `container` give coarse context for grouping and spatial
  matching without requiring a large layout ontology.

`heading` is mapped to `text` for the compact visual model; the DOM remains
the authoritative source for heading semantics. `password_field` is not a
visual class: pixels alone cannot reliably determine whether a field contains
a secret, and the existing DOM sensitivity classifier is stronger. A future
sensitive-visual detector can add region types such as face, QR code,
identity-document, signature or exposed-secret text without changing the
`VisualDetection` contract.

`icon`, `tab`, `modal`, `table`, `card`, and `scrollable_region` are useful
future labels, but they are deferred until real UI data shows that their
annotation value exceeds the cost of increasing model size and class
imbalance. They can be mapped to `container`/`text` during the first pass.

## DOM and vision roles

```text
DOM:       semantic role, accessible name, input type, sensitivity, exact control state
VISION:    visible geometry, canvas/image-rendered controls, visual grouping, screen grounding
FUSION:    retain both sources; compare spatially; do not overwrite DOM semantics
```

The detector therefore does not need to recognize `password_field` merely to
claim UI awareness. A visible password toggle remains a critical privacy test:
DOM semantics must never serialize its value, while the visual source can
eventually identify exposed sensitive regions in a later phase.

## ScreenParse mapping used by the pilot

| Source labels | Obscura class |
| --- | --- |
| Button, Utility Button | `button` |
| Text Input, Search Field, Search Bar | `text_input` |
| Checkbox | `checkbox` |
| Radiobox, Radio Button | `radio` |
| Select, Dropdown | `select` |
| Link | `link` |
| Image, Logo, Avatar, App Icon | `image` |
| Navigation Bar, Menu, Sidebar, Tab, Breadcrumb, Pagination | `navigation` |
| Heading, Text, Label, Badge | `text` |
| Card, Form, Modal, Dialog, List, Table, Toolbar | `container` |

Other source classes are retained in `sourceObjects` with
`ignoredReason: unsupported_source_class` and counted in the dataset report.
This includes classes such as rating indicators, progress bars, switches,
sliders, and file icons. The mapping is intentionally explicit and can be
changed in `training/ui_detector/dataset.py` without changing browser
contracts.

## Pilot distribution and hardening decision

The 253-image pilot contains 4,187 accepted mapped objects:

| Obscura class | Objects | Share |
| --- | ---: | ---: |
| button | 673 | 16.0736% |
| text_input | 48 | 1.1464% |
| checkbox | 18 | 0.4299% |
| radio | 12 | 0.2866% |
| select | 18 | 0.4299% |
| link | 1,203 | 28.7318% |
| image | 823 | 19.6561% |
| navigation | 171 | 4.0841% |
| text | 1,179 | 28.1586% |
| container | 42 | 1.0031% |

There are 36 distinct source classes in the retained source annotations. 22
source classes map into the ten Obscura classes, while 14 source classes are
unsupported in this taxonomy and 204 valid-coordinate annotations are
retained only for audit. The separate 305 out-of-bounds annotations are
accounted for by the dataset audit and are excluded from training.
The most severe imbalance is the combination of `link`, `text`, and `image`
(76.5465% of accepted objects) versus `radio`, `checkbox`, and `select`
(1.1464%).

The first real detector experiment keeps all ten labels in the manifest so
rare controls are not silently erased. Before training, the scale-up selector
should use class-aware quotas and report coverage. If rare classes remain too
sparse after a larger reviewed subset, they can be merged or deferred through
a documented experiment—not by fabricating examples. `password_field` stays
out of the visual taxonomy; password semantics remain primarily DOM/privacy
metadata at this phase.
