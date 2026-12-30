# Learning GPU programming in Rust

I'm working through *Programming Massively Parallel Processors*, 5th edition
(Hwu, Kirk, El Hajj) and doing the labs in Rust instead of C++, in public.

Kernels are written with [cuda-oxide](https://github.com/NVlabs/cuda-oxide),
NVIDIA's Rust-to-CUDA compiler, using its Lean 4 verification preview
(`#[launch_contract]` / `#[verify]`) where supported to prove bounds,
disjoint writes, race freedom, and barrier uniformity. It's in alpha, so
I'm also learning where its rough edges are.

## How this works
- Each lab in `labs/` is a port of a blank skeleton from the
  [authors' examples](https://github.com/pmpp-book/pmpp5e-examples).
- I use an AI agent to port the setup and result check, and as a tutor.
  I write the solutions. The rules it follows are in [CLAUDE.md](CLAUDE.md).
- The book isn't included. You'll need your own copy.

## Progress

| Chapter | Topic | Tools | Labs done |
|---|---|---|---|
| 2 | Vector addition | `cuda-oxide` | 1 / 1 |
| 3 | Multidimensional grids | `cuda-oxide` | 0 / 3 |
| 5 | Tiling | `cuda-oxide`, `cutile-rs` (comparison) | 0 / 1 |
| 6 | Performance | `cuda-oxide`, `ncu` / PTX | 0 / 1 |
| 7 | Convolution | `cuda-oxide`, `ncu` | 0 / 1 |
| 8 | Stencil | `cuda-oxide`, `ncu` | 0 / 1 |
| 9 | Histogram | `cuda-oxide`, `ncu` | 0 / 1 |
| 10 | Reduction | `cuda-oxide`, `ncu` | 0 / 1 |
| 11 | Scan | `cuda-oxide`, `ncu` | 0 / 2 |
| 12 | Filter | `cuda-oxide`, `ncu` | 0 / 2 |
| 13 | Merge | `cuda-oxide`, `ncu` | 0 / 1 |
| 14 | Sorting | `cuda-oxide`, `ncu` | 0 / 1 |
| 16 | Wavefront | `cuda-oxide`, `ncu` | 0 / 2 |
| 17 | Sparse matrices | `cuda-oxide`, `ncu` | 0 / 4 |
| 18 | Graph traversal | `cuda-oxide`, `ncu` | 0 / 5 |
| 19 | Convolutional networks | `cuda-oxide`, `ncu` | 0 / 2 |
| 20 | Large language models | `cuda-oxide`, `cutile-rs` (comparison), `ncu` | 0 / 2 |
| 21 | Electrostatic potential | `cuda-oxide`, `ncu` | 0 / 2 |

## Running a lab
You need Linux, an NVIDIA GPU (Turing or newer), driver 580 or later,
and Nix with flakes enabled.

```bash
git clone --recurse-submodules https://github.com/maliWatt/programming-massively-parallel-processors.git
cd programming-massively-parallel-processors
nix develop
cd labs/ch02-vecadd
cargo oxide run
```

An unsolved lab fails its result check.

## Layout
- `labs/`: my Rust ports and solutions
- `ref/pmpp5e-examples/`: the original C++ code and datasets (submodule)

## License
MIT. Lab code is adapted from the authors' examples, © 2026 Wen-mei Hwu,
David Kirk, Izzat El Hajj and Juan Gómez-Luna, also MIT.
