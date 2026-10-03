# Reproduction scope

This repository implements the executable specification of **SPS
(Skills--Profiles--Strategies)**.

## Included

- implicit-feedback ingestion, deterministic splitting, target selection, and a
  synthetic fixture for tests;
- GMF, LightGCN, and XSimGCL-compatible recommenders with a common interface;
- a multi-phase adaptive shilling attacker used only to evaluate the defense,
  plus Random, Average, Bandwagon, Probe, AUSH-like, GOAT-like, CLeaR-like, and
  Hybrid profile generators;
- all twelve detector skills described in the paper;
- offline skill-profile calibration, regime-conditional reliability, decay,
  complementarity, cost-aware retrieval, and bounded window refitting;
- the six defender roles, five phase dispatch strategies, Skeptical Hold
  adaptation, evidence aggregation, trust updates, and FPR-capped decisions;
- FAP, RDMA, GraphRfi-like, DHAGCN-like, SemanticShield-like, LLM-MAD-like, and
  MultiView baselines behind one evaluation API;
- detection, ranking, adaptivity, latency, calibration, ablation, sensitivity,
  transfer, and lifecycle evaluations;
- scripts that create machine-readable results, publication figures, and LaTeX
  tables; and unit/smoke tests for the main invariants.

## Reproduction levels

`smoke` uses generated data and a deterministic planner. It validates software
and experiment wiring, not paper numbers. `benchmark` uses downloaded datasets,
five seeds, the full grids, and the configured model backend. Exact numerical
reproduction additionally requires the same processed splits, hardware, random
seeds, and (when selected) LLM checkpoint recorded in each run manifest.

## Deliberate boundaries

The repository does not redistribute third-party datasets or model weights.
LLM planning is optional because the dispatch rule is fully specified and has a
deterministic implementation. Literature baselines whose official code is not
redistributable are clean-room, interface-compatible implementations and are
identified as such in their metadata.

