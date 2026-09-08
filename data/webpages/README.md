# Controlled web pages

These pages are local fixtures for extension loading and future privacy/evaluation work. All values are synthetic and must remain synthetic. They are served with `node scripts/serve-test-pages.mjs` from the repository root.

`login.html` includes a local show/hide password button so the DOM privacy test can collect the page after the password is visually revealed without exposing its synthetic value.

`obscura-demo.html` is the controlled internal-round fixture. Its values are
synthetic, important controls expose stable `data-obscura-id` attributes, and
the password eye button is implemented with a real accessible button. It is
the only page intended for the sanitized-image reasoning demonstration.
