# Learning GPU programming in Rust

I'm working through *Programming Massively Parallel Processors*, 5th edition
(Hwu, Kirk, El Hajj) and doing the labs in Rust instead of C++, in public.

Kernels are written with [cuda-oxide](https://github.com/NVlabs/cuda-oxide),
NVIDIA's Rust-to-CUDA compiler. It's in alpha, so I'm also learning where
its rough edges are.

## How this works
- Each lab in `labs/` is a port of a blank skeleton from the
  [authors' examples](https://github.com/pmpp-book/pmpp5e-examples).
- I use an AI agent to port the setup and result check, and as a tutor.
  I write the solutions. The rules it follows are in [CLAUDE.md](CLAUDE.md).
- The book isn't included. You'll need your own copy.

## Progress

| Chapter | Topic | Labs done |
|---|---|---|
| 2 | Vector addition | 0 / 1 |
| 3 | Multidimensional grids | 0 / 3 |
| 5 | Tiling | 0 / 1 |
| 6 | Performance | 0 / 1 |
| 7 | Convolution | 0 / 1 |
| 8 | Stencil | 0 / 1 |
| 9 | Histogram | 0 / 1 |
| 10 | Reduction | 0 / 1 |
| 11 | Scan | 0 / 2 |
| 12 | Filter | 0 / 2 |
| 13 | Merge | 0 / 1 |
| 14 | Sorting | 0 / 1 |
| 16 | Wavefront | 0 / 2 |
| 17 | Sparse matrices | 0 / 4 |
| 18 | Graph traversal | 0 / 5 |
| 19 | Convolutional networks | 0 / 2 |
| 20 | Large language models | 0 / 2 |
| 21 | Electrostatic potential | 0 / 2 |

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
