# Conformal Prediction for Zero-Shot Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.24693"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.24693-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.24693](https://arxiv.org/abs/2505.24693) |
|:---|:---|

## Summary

The paper studies conformal prediction for zero-shot vision-language models. Its central observation is that vanilla CLIP probabilities can be poorly calibrated on a new target domain, producing unnecessarily large conformal prediction sets. Conf-OT uses calibration-label class marginals and optimal transport scaling over calibration plus query logits to adapt the zero-shot probabilities without training the model.

## Run it

```bash
pip install sciworld
sw research 2505.24693 --mode innovate --agent claude-code
sw evaluate 2505.24693
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

