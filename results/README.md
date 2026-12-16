# Raw results

JSON outputs of the Kaggle runs and of the bootstrap comparisons behind [`docs/report.md`](../docs/report.md).

- `train_846a/`: the main run (`kaggle/train_846a.py`): config, data manifest (Kaggle paths), trainer log
  (`log.jsonl`, `train.log`), GPU log, selection scores of every checkpoint on the 846A held-out sets
  (`select_results.json`), test scores of the selected checkpoint (`eval_final_results.json`), `summary.json`.
- `eval_baseline/`: base `stos` and Lift9 v8b on every set (`kaggle/eval_baseline.py`).
- `eval_checkpoints/`: secondary (WiSE-FT α = 0.5) and exploratory (every checkpoint) test scores
  (`kaggle/eval_checkpoints.py`).
- `bootstrap/`: `tools/compare_models.py` outputs, named `SET_B_vs_A.json` (`B_minus_A`, 95 % interval, one-sided
  p-value), for both the point and the band-max AUC. `ft` is the selected checkpoint (u750), `wise` the average.

Per-point logits are in the Kaggle run outputs, not here (too large).
