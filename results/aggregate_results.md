# Aggregate results

Validation mIoU at the last training step (val = 24 shoots). Two values = two seeds. Test = held-out test set (78).
Head test results are post hoc supplementary (not part of the frozen test protocol).

| Model | Val mIoU | Test mIoU |
|---|---|---|
| K0 (high-res U-Net, native inference) | 0.8242 | 0.8240 |
| FT + K2 (retrain final 1x1 only, 132 params) | 0.8628 | 0.8664 (post hoc) |
| Train-fitted recalibration on K0 | 0.8457 | - |
| Full fine-tune, 600 steps (7.76M params) | 0.8618 / 0.8621 | 0.8656 / 0.8658 |
| Full fine-tune, 2400 steps | 0.8694 / 0.8679 | 0.8730 / 0.8714 |
| FT + A3 head | 0.8820 / 0.8844 | 0.8855 / 0.8876 (post hoc) |
| FT + K3-in (matched control) | 0.8785 / 0.8782 | 0.8819 / 0.8815 (post hoc) |
| A3 head on frozen K0 (39,271 params; seed 1 only, step 3000) | 0.8679 | - (val only) |
| K3-in head on frozen K0 (39,428 params; seed 1 only, step 3000) | 0.8662 | - (val only) |


See the README "Evaluation limitations" section before interpreting these numbers.
