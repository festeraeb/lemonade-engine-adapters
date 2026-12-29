# lemonade-engine-adapters

> **Tesla P100 on Debian 13:** this branch, `karik`, holds a Lemonade package with three engines for P100 cards.
> Downloads: [release karik-p100-1](https://github.com/festeraeb/lemonade-engine-adapters/releases/tag/karik-p100-1).
> Instructions, measured speeds and what is not tested yet: [p100/README.md](p100/README.md).

One JSON spec per engine, turned into a native backend for our Lemonade fork ([Iced Lemon Cake](https://github.com/festeraeb/lemonade-iced-lemcake),
Lemonade 2026.43.x backend API; regenerated against v2026.50.7 on 2026-12-07, see below). The engine
then lists in `lemonade backends`, registers with `/api/v1/pull`, loads, unloads and routes like
any built-in model. Part of NautiK9 Lemonade Stand.

> **Two ways in.** This repo builds engines *into* a Lemonade fork as native backends. To add engines to a
> **stock** Lemonade with no fork, use the one-click installer, [NautiK9 Lemonade Stand](https://github.com/festeraeb/lemonade-engines):
> it starts an OpenAI-compatible engine on localhost and registers it as a provider with `lemonade cloud install`.

| File | What |
|---|---|
| `src/`, `Cargo.toml` | **the tool**: Rust binary `make-adapter` (`cargo build --release`), same flags: `--check`, `--out <dir>`, or `--lemonade-src <fork>` (also adds the `LEMON_BACKENDS` line) |
| `make_adapter.py` | the original Python generator, kept until the operator retires it |
| `engines/*.json` | engine specs: `freetoken`, `lemonade-burn`, `polystrata` (spec checked, not yet loaded; see `POLYSTRATA.md`) |
| `engines/drafts/*.json` | unverified drafts for Bitter Lemons (`rea`, `movidius`); not built or tested |
| `backends.d/*.json`, `tools/to_backend_definition.py` | the same engines as hook-free backend definitions for lemonade-sdk/lemonade#3906, and the converter; see `BACKEND_DEFINITIONS.md` |
| `ADAPTER_PROMPT.md` | instructions for an agent to wrap a new engine, with the five gates |
| `tests/make_adapter.rs` | `cargo test` (port of the 7 Python tests) |
| `tests/test_make_adapter.py` | `python3 -I tests/test_make_adapter.py` (old) |

`make_adapter.py` is superseded by the Rust binary `make-adapter`. Parity check (2026-10-29): for
`engines/freetoken.json` and `engines/lemonade-burn.json`, `diff -r` of the `--out` trees from both tools
is empty (byte-identical), `--check` output and the validation error text match on broken specs, and
`--lemonade-src` on a copy of the fork's CMakeLists.txt gives identical results.

What a generated backend does on `load`: finds the engine binary in PATH (missing = error, never
faked), starts it from `args` (array; see `SPEC_FORMAT.md`) with `env` (placeholders `{model}` `{port}` `{device}`),
waits for the ready route and, if the spec says so, a JSON readiness value, then checks
`owned_by` in `/v1/models` and stops the engine if it does not match. `unload` stops it.

Engines that need their own logic keep a hand-written backend (Cake: the Rust bridge, cluster
ports, runtime fingerprint).

## Verified (2026-10-28, cesarops4om, RTX 2060)

FreeToken 0.2.1 through the fork's lemond on :13606: pull, load pinned to PCI index 4 (185 s),
chat 44-47 tok/s decode via `/api/v1/chat/completions`, unload frees the card and the port; a
missing checkpoint is refused at pull.

## Verified (2026-12-07, t440, Lemonade v2026.50.7)

`make-adapter --lemonade-src <v2026.50.7 checkout>` for `lemonade-burn`, `lemonade-burn-cuda` and `nautistrata` builds into
`lemond` and runs: pull, load, chat, unload (VRAM back to idle) through lemond for each. What changed against 2026.43.x:

- the descriptor gained `about` (author, publisher, licence per backend) between `support` and `supported_modes`: the generator
  now writes it (optional spec fields `about`, `author`, `license`, `project_url`); nothing else in the backend API had to change;
- optional spec field `bundle_layout: true`: the backend puts `<root>/lib` on `LD_LIBRARY_PATH` and `<root>/cuda-path` in `CUDA_PATH`
  for an engine installed as `<root>/bin/<engine>` (NVRTC and libdevice for lemonade-burn's CUDA path);
- `lemonade-burn-cuda` and `nautistrata` are now native-backend specs (no `{ctx}` / `{gpu_uuids}`, which only the adapter plane fills).

## Licence

Apache License 2.0, see `LICENSE`.
