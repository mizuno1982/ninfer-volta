# Test reports

This directory holds the measurement and verification reports produced for **ninfer-volta** — the
Volta-only (`sm_70`, Tesla V100) fork of NInfer-all. One report per question or per change batch,
so results stay comparable and nothing is lost between runs.

## What belongs here

- **Device bring-up reports** — the first runs on a Tesla V100 host: `ninfer-serve --version`,
  startup logs, device-profile calibration output, and the first end-to-end generation checks.
- **Port verification reports** — for each integrated technique (W16 hyper-connections,
  `volta_fast_decode`, long attention, fused allreduce epilogues, MTP prefix reuse): the opt-in flag,
  the independent FP32/FP64 or oracle comparison, and whether outputs match the default route.
- **Performance measurements** — prefill/decode tok/s, context limits, and NVLink TP2 behaviour on
  the 2×V100-SXM2-16GB reference host, with the conditions stated (card, driver, CUDA, model,
  quantization, batch, concurrency).
- **Regression checks** — before/after comparisons for any change that could alter output or speed.

## Naming and format

- Name files `YYYY-MM-DD-<topic>.md`, e.g. `2026-12-20-v100-bringup.md`,
  `2026-12-21-w16-tp2-oracle.md`.
- Every report states: hardware (card, count, NVLink), driver and CUDA toolkit versions, the exact
  command or config, the model artifact and quantization, and the result with its conditions.
- Separate **completed**, **incomplete**, and **unverified** work explicitly; never present an
  unmeasured aspect as if it were measured or unchanged.
- Report favourable **and** unfavourable findings, including regressions and exceptions.

## Reports

| Report | Date | Question |
|---|---|---|
| `2026-12-20-w16-tp2-port.md` | 2026-12-20 | What does porting the W16 hyper-connection profile involve, and what is missing besides the kernels |
| `2026-12-21-v100-ab-vs-production.md` | 2026-12-21 | Does the fork's serving image match the production image, or beat it |
| `2026-12-21-mtp-draft-window-ab.md` | 2026-12-21 | Does the reference's MTP4 draft window help the production artifact, and what is the measured optimum |
| `2026-12-22-muse-glimmer-v100-trial.md` | 2026-12-22 | Does Muse Glimmer 1.5 30B (NVFP4) work on the 2x V100-16GB host, at what throughput, and what does it cost |

The porting report is compile-only and says so; the other two carry measurements from the
2x Tesla V100-SXM2-16GB reference host. The Muse Glimmer report is the first full run of that
model family on this host and carries measurements from the same pair.

## Raw data

A report may ship its raw artifacts beside it in `data/<report-name>/`, one directory per report,
holding the collected responses, logs, resource snapshots and the scripts that produced them.
`2026-12-22-muse-glimmer-v100-trial.md` is the first report that does; its directory is
`data/2026-12-22-muse-glimmer-v100-trial/` and it explains how to regenerate the inputs.