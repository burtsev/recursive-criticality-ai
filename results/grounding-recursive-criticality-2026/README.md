# How Close Is AI Research to Self-Amplification?

## Grounding Recursive Criticality in 2026 Evidence

Mikhail Burtsev, London Institute for Mathematical Sciences, 2026. Working paper, version 2.

This identification study follows [*Recursive Criticality of AI Self-Improvement*](https://arxiv.org/abs/2609.00137v1). It examines how tightly evidence from METR and frontier AI laboratories constrains the recursive reproduction number, and what further measurements could distinguish wider deployment of existing models from feedback driven by more capable successors.

This paper was prepared with Claude Opus 5.5 and GPT-6.2 Sol.

## Manuscript and reproducibility

- [Manuscript (PDF)](paper.pdf) and [LaTeX source](paper.tex)
- [Reproduction script](build.py) and generated values in [JSON](numbers.json) and [LaTeX](numbers.tex)
- [Generated figures](fig/)

From this directory, install NumPy and Matplotlib and regenerate the figures and numerical values:

```bash
python -m pip install numpy matplotlib
python build.py
```

Compile the manuscript with a TeX Live installation that includes the standard LaTeX packages and TikZ:

```bash
latexmk -pdf paper.tex
```
