# Simultaneous Signed Assignments in a Four-Valued Modal Logic: Reduction, Countermodel Size, and Complexity

Reproducible LaTeX manuscript and finite verification code for the preprint:

> **Simultaneous Signed Assignments in a Four-Valued Modal Logic: Reduction, Countermodel Size, and Complexity**  
> Thomas Santori (dac. consulting, Paris, France)  
> ORCID: [0009-0002-8132-7242](https://orcid.org/0009-0002-8132-7242)  
> Repository: `https://github.com/dac-consulting-ai/pfde16-paper` (release `v1.0.0`)

## Scope

The manuscript studies a four-valued dynamic modal logic (`P-FVEL`) over arbitrary (and equivalently serial) Kripke-Belnap frames with a self-dual $\forall/\forall$ unanimity box and simultaneous signed assignments $\pi=(\sigma^+,\sigma^-)$ preserving worlds and relations:

- **Signed reduction, normal form, and completeness (Theorem 1):** Total signed translations $r_+, r_-$ into the static fragment $\mathcal{L}_0$, one-action normal form $[\pi_\varphi]p$ without fresh atoms, translation into classical multimodal $K$ over doubled signed atoms, and an environment-passing shared DAG translation of size $O(L)$ yielding a $2^{O(L)}$ filtration bound.
- **Static fragment (Proposition 1):** Linear-size tree countermodels of at most $1 + \#_K(\varphi)$ worlds (at most $2 + \#_K(\varphi)$ on serial frames) and `coNP`-complete consequence.
- **Tight exponential countermodel size (Theorem 2 & Proposition 2):** Matching $2^{\Theta(L)}$ worst-case minimum countermodel size already with two atoms, one agent, and two fixed actions over serial frames ($2^{n+1}-1$ worlds), plus a positive-only four-atom, two-agent, three-action family.
- **PSPACE-completeness (Theorem 3):** Deterministic $O(L^2)$-space Ladner-style recursion directly over the $O(L)$ DAG node indices, and a TQBF reduction with one premise, two atoms, and one agent over arbitrary or serial frames.
- **Finite-frame monotone iteration (Proposition 3):** Tight $2m|W|$ bottom-start convergence bound, $0$-step stabilization from all-$\mathbf{B}$ on arbitrary frames and from all-$\mathbf{N}$ on serial frames, and a frame characterization of unanimity accumulation.

## Repository Layout

- `paper/main.tex` — Complete LaTeX manuscript (self-contained, standard TeX Live / Overleaf packages).
- `paper/overleaf_bundle.zip` — Deterministic Overleaf/arXiv upload archive containing `main.tex`.
- `paper/arxiv_abstract.txt` — Plain-text arXiv abstract ($\le 1{,}920$ characters, synchronized with `paper/main.tex`).
- `paper/LICENSE.md` — Creative Commons Attribution 4.0 International (CC BY 4.0) license for the manuscript text.
- `src/pfvel_verifier.py` — Pure Python 3.10+ (standard library only) finite verification suite covering Sections 3–7.
- `run_all.py` — Reproducible entry point (`--verify` confirms byte-identical canonical JSON output).
- `results/all_results.json` — Recorded canonical output for release `v1.0.0` (`schema_version: 1.0.0`).
- `CITATION.cff`, `.zenodo.json` — Citation and archiving metadata.
- `LICENSE` — MIT License for the source code.

## Reproducing All Checks

Requires **Python 3.10+** (standard library only, no third-party dependencies):

```bash
python -B run_all.py
python -B run_all.py --verify
PYTHONHASHSEED=811 python -B -O run_all.py --verify
```

All runtime checks remain active even under `python -O`. The executable suite tests finite models, exhaustive small-frame spaces (including all `2,101,312` unreduced configurations below $2^n$ for $n\in\{1,2\}$), DAG sharing, mutation regressions, and `1,200` random QBF instances (`0` disagreements); these finite checks serve as regression tests for the implementation and do not replace the mathematical proofs.

## Compiling the Manuscript

Upload `paper/overleaf_bundle.zip` to Overleaf or compile `paper/main.tex` locally with `pdflatex` or `tectonic`.

## Licenses

- Source code (`src/`, `run_all.py`): **MIT License** (`LICENSE`).
- Manuscript (`paper/main.tex`, `paper/arxiv_abstract.txt`): **CC BY 4.0** (`paper/LICENSE.md`).
