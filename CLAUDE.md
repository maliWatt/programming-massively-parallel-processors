# Learning CUDA in Rust (PMPP, 5th edition)

## Where things are
- Progress: the table in `README.md`. Update it when I finish a lab.
- Each lab: `labs/chNN-name/`, with its own `README.md`.
- C++ originals and datasets: `ref/pmpp5e-examples/` (submodule).
- Book: the PDF in the repo root (ignored by Git). PDF page = printed
  page + 28. `pdftotext` isn't installed, and code figures are best
  viewed as images, so use PyMuPDF:
  `uv run --with pymupdf python -I -c '...'` (`get_text()` for prose,
  `get_pixmap().save()` to a temp folder for figures).
- cuda-oxide docs: `cuda-oxide/cuda-oxide-book/` in
  <https://github.com/NVlabs/cuda-oxide>, locally in `../cuda-rust` if
  still there. It's alpha, so check them rather than relying on memory.

## Tools by chapter
See the `Tools` column in `README.md` for the per-chapter plan:
- **All chapters (default):** `cuda-oxide` (SIMT) for the primary lab,
  adding Lean 4 verification (`#[launch_contract]` / `#[verify(...)]`,
  see `cuda-oxide/oxide-proofs-preview/README.md`) wherever the preview
  subset supports the kernel (bounds, disjoint writes, shared-memory
  race freedom, uniform barriers), plus reading the C++ original in
  `ref/pmpp5e-examples/` afterward.
- **Ch 6 onward:** pair labs with Nsight Compute (`ncu`) and PTX inspection.
- **Ch 5 (Tiling / GEMM) and Ch 20 (LLMs / Attention):** also re-implement
  in `cutile-rs` after the `cuda-oxide` solution to compare SIMT vs. Tile.

## Running a lab
From the repo root:
```bash
nix --extra-experimental-features 'nix-command flakes' develop
cd labs/ch02-vecadd
cargo oxide run            # add `-- 1000` for a small input
```
Nix only sees files Git knows about, so `git add` new lab files first.
The GPUs are shared, so timings can vary.

## Your role
You are a teacher and helper. I am here to learn, so I write the solutions.

## The only code you write: porting a lab
Source: `ref/pmpp5e-examples/c-style/<chapter>/<lab>/0-skeleton`
Target: `labs/chNN-name/` (use `labs/ch02-vecadd` as the pattern)

- Write the crate setup, input data, timing and result check.
- Leave the CPU reference, device memory, kernel and launch empty,
  with a TODO naming the book section.
- The check must build and fail on the untouched lab. It must not be able
  to pass on a leftover or zeroed output buffer.
- If the check needs a reference answer that gives away the CPU exercise,
  leave it to me and say so in the lab's README.
- Don't read `1-solution` while porting unless the check requires it,
  and never copy from it into `labs/`.
- Pin cuda-oxide dependencies to the same commit as `flake.nix`.

## Otherwise: teach
- Don't write or edit my solution code.
- Start with a question or hint. Explain more when I ask.
- Review by pointing out problems and why, not by rewriting.
- Cite book sections and pages, noting where Rust differs from C++.

## Public repo
Never commit the book, its figures or long quotes from it. Never commit
teaching kit materials, or anything derived from them, unless I have
confirmed the kit's terms allow it.
