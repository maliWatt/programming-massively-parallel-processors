{
  description = "PMPP labs in Rust";

  # Pinned to the same cuda-oxide commit as the labs' Cargo.toml files.
  inputs.cuda-oxide.url = "github:NVIDIA/cuda-rust/92b68869333f8dc16146657942d95db292932b78?dir=cuda-oxide";

  outputs =
    { cuda-oxide, ... }:
    {
      devShells.x86_64-linux.default = cuda-oxide.devShells.x86_64-linux.default;
    };
}
