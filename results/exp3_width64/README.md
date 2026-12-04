# Experiment 3: the program task with a smaller recurrent memory

Same task, data, training and evaluation as experiment 2, with the model width halved: width 64, 4 layers, 4 heads of dim 16, about 0.23M parameters.
This shrinks each GDN layer's recurrent state 4x (4 heads × 16 × 16 instead of 4 × 32 × 32), while attention can still look back at every earlier token.
Prior work on recall in efficient models (Arora et al., Zoology) predicts that attention helps most when a recurrent memory is small relative to what must be stored, so this is the setting most likely to show a benefit.

To keep the cost down, it compares only pure GDN with the best hybrid from experiment 2 (attention at layer 1), over three seeds.

## Result

| model | learned from examples | stated directly (control) | learned − pure GDN | stated − pure GDN |
|---|---|---|---|---|
| pure GDN | 0.928 ± 0.026 | 0.976 ± 0.003 | - | - |
| attn @ layer 1 | 0.914 ± 0.019 | 0.966 ± 0.019 | −0.014 ± 0.022 | −0.010 ± 0.018 |

Mean paired accuracy over all conditions with at least one demonstration; ± is a 95% interval over 3 seeds.

- Shrinking the memory lowered every score by about 0.01-0.03, but the attention layer still did not help.
  The hybrid is nominally slightly worse, and the interval includes zero.
- The pattern across conditions matches experiment 2: 0 with no demonstrations, about 0.91-0.92 with one demonstration on the hardest programs, about 0.97-0.98 with two or more, and long single-variable update chains as the hardest case (about 0.70).
