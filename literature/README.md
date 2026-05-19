# Literature

Background papers and reference implementations that `doppl` builds on or benchmarks against.

## Primary reference

**Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A., Chen, H. (2025).**
*Database Report: Twin-2K-500: A Data Set for Building Digital Twins of over 2,000 People Based on Their Answers to over 500 Questions.*
*Marketing Science*, 44(6), 1446–1455. [DOI:10.1287/mksc.2025.0262](https://doi.org/10.1287/mksc.2025.0262)

- PDF: [`toubia-et-al-2025-twin-2k-500.pdf`](./toubia-et-al-2025-twin-2k-500.pdf)
- Summary of paper + their simulation code: [`twin-2k-500-summary.md`](./twin-2k-500-summary.md)
- Verbatim copy of their reference implementation: [`twin-2k-500-code/`](./twin-2k-500-code/)
  - Upstream: <https://github.com/tianyipeng-lab/Digital-Twin-Simulation>
  - Dataset: <https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500>

This is the dataset and methodology `doppl` benchmarks against. The paper's key result — digital twins reach **88% of test–retest accuracy** (71.72% absolute vs. 81.72% retest) — is the bar we measure ourselves against.
