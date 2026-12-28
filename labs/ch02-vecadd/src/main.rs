// Lab 1: vector addition. PMPP 5th ed., sections 2.3-2.6.
// Adapted from c-style/chapter02-cuda-intro/vecadd/0-skeleton.

use std::error::Error;
use std::time::Instant;

// TODO (§2.5): write the kernel module.

/// z[i] = x[i] + y[i] on the CPU.
fn vecadd_cpu(_x: &[f32], _y: &[f32], _z: &mut [f32]) {
    // TODO (§2.3)
}

/// z[i] = x[i] + y[i] on the GPU.
fn vecadd_gpu(_x: &[f32], _y: &[f32], _z: &mut [f32]) -> Result<(), Box<dyn Error>> {
    // TODO (§2.4): allocate device memory and copy the inputs over.
    // TODO (§2.6): launch the kernel with enough blocks to cover all elements.
    // TODO (§2.4): copy the result back.
    Ok(())
}

// Everything below is setup and checking.

/// Values in 1.0..1001.0, so a zero left in the output is always wrong.
fn input(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            1.0 + (s >> 16) as f32 % 1000.0
        })
        .collect()
}

fn check(name: &str, x: &[f32], y: &[f32], z: &[f32]) -> bool {
    match (0..x.len()).find(|&i| z[i] != x[i] + y[i]) {
        None => {
            println!("{name}: PASS");
            true
        }
        Some(i) => {
            println!("{name}: FAIL at {i} (expected {}, got {})", x[i] + y[i], z[i]);
            false
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let n: usize = match std::env::args().nth(1) {
        Some(arg) => arg.parse()?,
        None => 1 << 25,
    };
    let x = input(n, 1);
    let y = input(n, 2);
    let mut z_cpu = vec![0.0; n];
    let mut z_gpu = vec![0.0; n];

    let start = Instant::now();
    vecadd_cpu(&x, &y, &mut z_cpu);
    println!("CPU time: {:?}", start.elapsed());

    let start = Instant::now();
    vecadd_gpu(&x, &y, &mut z_gpu)?;
    println!("GPU time: {:?}", start.elapsed());

    let cpu_ok = check("CPU", &x, &y, &z_cpu);
    let gpu_ok = check("GPU", &x, &y, &z_gpu);
    if !(cpu_ok && gpu_ok) {
        std::process::exit(1);
    }
    Ok(())
}
