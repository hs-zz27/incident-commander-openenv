# Results — Figure Reference

The four figures in this directory are the training and evaluation evidence embedded in
section 4 of the project [`README.md`](../README.md) ("The Results: From Chaos to Coordination").

| Figure | What it shows |
|---|---|
| `training_evidence.png` | GRPO training reward across optimisation steps. Convergence is reached within roughly 200 GRPO steps on a single T4 GPU. |
| `SFT_loss_curve.png` | Supervised fine-tuning loss for the warm-start stage (`sft_warmstart.py`). The warm-start provides a strong initialisation and cuts GRPO training time by about 60%. |
| `eval_comparison.png` | The GRPO-trained policy with the orchestrator against every baseline — do-nothing, naive restart-all, and the hand-coded heuristic expert — across the easy, medium, hard and expert task tiers. |
| `score_breakdown.png` | The grader's five reward components resolved separately, showing where the trained policy earns its score (for example diagnostics 0.15/0.15 and dependency-ordered recovery 0.20/0.20). |

## Reproducing them

Evaluation numbers come from the evaluation harnesses:

```bash
python run_baselines.py        # baseline agent benchmarks
python evaluate_trained.py     # trained LoRA adapter vs all baselines
```

Plotting utilities live at the repository root:

```bash
python plot_training.py        # training and loss curves, score breakdown
python plot_baselines.py       # baseline comparison charts
```

Note that these scripts write their own output filenames into this directory; the figures
checked in here were selected and renamed from those runs for use in the README and report.
