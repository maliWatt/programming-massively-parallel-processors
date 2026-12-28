# Lab 1: vector addition

Book: *Programming Massively Parallel Processors*, 5th ed., §2.3–2.6.
Original: [C++ skeleton](https://github.com/pmpp-book/pmpp5e-examples/tree/a55f02d/c-style/chapter02-cuda-intro/vecadd/0-skeleton)

Fill in the TODOs in `src/main.rs`: the CPU loop, device memory, kernel and launch.

```bash
cargo oxide run            # 2^25 elements
cargo oxide run -- 1000    # exercises a partly filled last block
```

It passes when both the CPU and GPU lines say `PASS`.
