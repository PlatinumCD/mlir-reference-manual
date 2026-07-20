# MLIR Reference Manual

![MLIR Reference Manual banner](assets/images/mlir-reference-manual-banner.png)

[**MLIR Reference Manual**](https://www.cameronfdurbin.com/mlir-reference-manual/)

A beginner-focused Quarto book about MLIR dialects, operations,
transformations, conversions, and their roles in compiler pipelines.

The book starts with MLIR foundations, then moves through upstream MLIR
dialects and third-party MLIR ecosystems such as ONNX-MLIR, torch-mlir,
StableHLO, IREE, CIRCT, IMEX, and DaCe.

## Repository Structure

```text
.
├── _quarto.yml
├── index.qmd
├── chapters/
│   └── terminology/
├── assets/images/
├── styles.css
├── README.md
└── .github/workflows/pages.yml
```

`_quarto.yml` defines the book metadata, chapter order, and HTML output
settings. `index.qmd` is the opening About page. All book chapters live in
`chapters/`, with the terminology concept pages grouped under
`chapters/terminology/`.

## Book Structure

The book is organized into these sections:

1. About, introduction, and MLIR foundations
2. MLIR Terminology and Core Concepts
3. Core IR Structure
4. Basic Computation
5. Tensor, Shape, and Memory
6. Structured Computation and Optimization
7. ML and Model-Level IR
8. Parallelism, Accelerators, and Distributed Compute
9. Rewrite, Transform, and Metaprogramming
10. Target and Lowering Dialects
11. GPU Vendor and Hardware Dialects
12. CPU and Architecture-Specific Dialects
13. Third-Party MLIR Ecosystem
14. Frontend and Model Dialects
15. IREE Compiler and Runtime Dialects
16. Hardware and Circuit Dialects
17. Array, Data-Centric, and HPC Extensions

## Local Preview

Install Quarto, then run:

```bash
quarto preview
```

Quarto will print the local preview URL.

## Render

To build the static site locally:

```bash
quarto render
```

The generated site is written to `_book/`. Generated Quarto output is ignored
by git.

## Publishing

The workflow in `.github/workflows/pages.yml` publishes the site whenever
changes are pushed to `master`.
