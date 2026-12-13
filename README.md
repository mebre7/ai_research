# AI Research

An evolving workspace for learning and experimenting with the mathematics and tools behind artificial intelligence.

## Getting started

This project requires Python 3.11 or later. With [uv](https://docs.astral.sh/uv/) installed, clone the repository and install its dependencies:

```bash
git clone <repository-url>
cd ai_research
uv sync
```

## Contents

- `1_Mathematics/1_simple_math_functionsn.ipynb` — an introductory notebook on plotting a linear function.
- `src/ai_research/` — the Python package; its current command-line entry point prints a greeting.

Open the notebook in Jupyter or VS Code to follow the example. Run the package entry point with:

```bash
uv run ai-research
```

## Dependencies

The project uses NumPy, pandas, Matplotlib, and PyTorch.