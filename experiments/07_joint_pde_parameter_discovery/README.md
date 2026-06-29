# Experiment 07 — Joint PDE Parameter Discovery

First controlled experiment for `--eval_mode joint_forward`.

MVP scope:

```text
heat-like PDE + observed u(t,x)
→ recover α, β, λ, g, and h(x)=γf(x)
```

Do not add PyTorch/neuraloperator in this experiment. Compare against:

- `residual`
- `forward` with metadata/oracle scalars
- `joint_forward` with recovered scalars and `source_mode=source_only`
