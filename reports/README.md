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

## Status as of creation

No V100 measurements exist yet: the build host has no GPU, so all work so far is compile-only.
The numbers quoted in `README.md` are inherited upstream measurements on other cards and are
labelled as such. This directory will hold the first real V100 results.