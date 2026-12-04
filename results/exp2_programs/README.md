# Experiment 2: the proposal's program task

Task: `--task programs`.
Each prompt has 1-4 demonstration programs and a query program.
A program assigns 1-6 variables, runs 1-8 body statements (re-assignments, the real operations `KEEP`/`SET`/`ADD`/`DIFF`, and the made-up command), then asks for one variable's final value.
The made-up command has a fresh meaning in every prompt, chosen from those four operations.
Programs are generated without knowing the meaning (all four meanings are simulated at once), so nothing but the answers depends on the meaning, and every demonstration identifies it.

Models: width 128, 4 layers, 4 heads of dim 32, about 0.88M parameters (the attention mixer is about 2.5% smaller than the GDN mixer).
Six architectures, three seeds each, 20,000 steps of batch 256, identical training data for every architecture with the same seed.
Evaluation uses 2,000 prompt pairs per condition, identical across runs.
Conditions vary one axis at a time around the hardest trained setting (6 variables, 8 statements, 1 demonstration).

Files: `results.md` (every condition, plus the key-question table), the figures below, and `runs/` (config, training log and final evaluation of every run).

## Answers to the proposal's questions

| model | learned from examples | stated directly (control) | learned − pure GDN | stated − pure GDN |
|---|---|---|---|---|
| pure GDN | 0.952 ± 0.007 | 0.983 ± 0.012 | - | - |
| attn @ layer 0 | 0.945 ± 0.036 | 0.983 ± 0.006 | −0.007 ± 0.030 | −0.000 ± 0.007 |
| attn @ layer 1 | 0.953 ± 0.017 | 0.983 ± 0.015 | +0.001 ± 0.013 | −0.000 ± 0.021 |
| attn @ layer 2 | 0.942 ± 0.012 | 0.983 ± 0.001 | −0.010 ± 0.014 | +0.000 ± 0.013 |
| attn @ layer 3 | 0.949 ± 0.038 | 0.985 ± 0.010 | −0.003 ± 0.033 | +0.002 ± 0.022 |
| pure attention (reference) | 0.319 ± 0.659 | 0.421 ± 0.940 | - | - |

Mean paired accuracy over all conditions with at least one demonstration; ± is a 95% interval over 3 seeds.
Differences are computed per seed (same seed = same training data).

1. **Does attention improve accuracy when the command must be learned?**
   No, not at this scale.
   Every hybrid is within 0.01 of pure GDN, and every interval includes zero.
   This holds at every number of demonstrations, including the hardest one-example case (pure GDN 0.957, best hybrid 0.959, see `paired_vs_D.png`).
2. **Does placement matter?**
   Not measurably here (`placement.png`).
   Attention at layer 1 is nominally best and layer 2 nominally worst, but the spread (0.942-0.953) is inside the seed-to-seed noise.
   Placement mattered for learning speed in experiment 1, where attention at layer 0 learned much more slowly.
3. **Does the advantage shrink when the meaning is stated directly?**
   There is no advantage to shrink.
   With the command stated, every GDN-containing model scores 0.98-0.99, and the hybrid-minus-GDN differences are 0.000 ± 0.02.

## Other observations

- **Paired accuracy is 0 with no demonstrations** for every model, as it must be.
  One demonstration brings the GDN-containing models to about 0.95, and two to about 0.99, the same level as the control.
  So learning the rule costs a few points with one example and nothing with two.
- **The hardest programs are long update chains on one variable:** with 1 variable and 8 statements, paired accuracy is about 0.78 for every GDN-containing model.
  Spreading the same 8 statements over more variables makes programs easier (0.96 with 6 variables).
- **Pure attention learns these programs very slowly and unreliably.**
  It is perfect on tiny programs but collapses once a program has two or more variables.
  It fails the same way when the command is stated directly, so the problem is executing programs (tracking several variables through a chain of updates), not learning the rule.
  It is not incapable: one seed reached 0.77 on the control by the end, while the other two stayed near 0.1.
  The GDN's recurrent state update is built for this kind of state tracking, which is why every model with GDN layers learns it easily.

## Limitations

- Small models (about 0.9M parameters) and three seeds.
- With the GDN models near the ceiling, small differences between them are hard to detect.
  Experiment 3 halves the width to shrink the GDN's memory and test whether attention helps when memory is tight.
