// Lab 1: vector addition. PMPP 5th ed., sections 2.3-2.6.
// Adapted from c-style/chapter02-cuda-intro/vecadd/0-skeleton.

use std::error::Error;
use std::time::Instant;
use itertools::izip;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread, launch_contract, verify};

#[cuda_module]
mod kernels {
    use super::*;

    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= out.len(), y.len() >= out.len()),
    )]
    #[verify(no_oob_idx(x, y, out), disjoint_writes(out), writes_all_elems(out))]
    #[kernel]
    pub fn vecadd(x: &[f32], y: &[f32], mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
             *slot = x[i] + y[i];
        }
    }
}

fn vecadd_cpu(h_x: &[f32], h_y: &[f32], h_z: &mut [f32]) {
    for (z, x, y) in izip!(h_z, h_x, h_y) {
        *z = x + y;
    }
}

fn vecadd_gpu(x_h: &[f32], y_h: &[f32], z_h: &mut [f32]) -> Result<(), Box<dyn Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let x_d = DeviceBuffer::from_host(&stream, x_h)?;
    let y_d = DeviceBuffer::from_host(&stream, y_h)?;
    let mut z_d = DeviceBuffer::zeroed(&stream, z_h.len())?;
    // SAFETY: the embedded artifact was built from this cuda_module, so the
    // verified kernel and its contract match what gets loaded.
    let module = unsafe { kernels::load(&ctx)? };
    let config = LaunchConfig1D::new(z_h.len().div_ceil(256).try_into().unwrap(), 256, 0);
    let launch = module.prepare_vecadd(config)?;
    module.vecadd(&stream, &launch, &x_d, &y_d, &mut z_d)?;
    z_d.copy_to_host(&stream, z_h)?;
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
