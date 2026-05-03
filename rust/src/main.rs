#![allow(unused)] // Disable unused linting while developing
#![allow(non_snake_case)] // Allow non snake case names for now
use clap::Parser;
use std::fs;
use std::io::{BufReader, BufWriter, Write, Read};
use itertools::Itertools;
use byteorder::{ReadBytesExt, WriteBytesExt, LittleEndian};
use std::f32;
use cubecl::prelude::*;

// block width must be wider than number of taps
// TODO: Better to replace with #[comptime] so not constant globals
const MAX_BLOCK_WIDTH:  usize = 1024;
const MAX_N_TAPS:       usize = 100;
const MAX_SHARED_WIDTH: usize = MAX_N_TAPS + MAX_BLOCK_WIDTH - 1;

//#[cube]
//#[cube(launch)]
#[cube(launch_unchecked)]
pub fn real_fir(taps: &Array<f32>, input: &Array<f32>, output: &mut Array<f32>) {
    // ABSOLUTE_POS is equivalent to CUBE_POS * CUBE_DIM + UNIT_POS
    // NOTE: The positions can be changed to _<3d_axis> (CUBE_DIM_X, etc.) for higher order
    if input.len() == 0 || output.len() == 0 {
        // Unable to run with empty inputs
        terminate!();
    }
    if taps.len() > MAX_N_TAPS {
        // We have exceeded the provisioned size limits
        terminate!();
    }

    // Shared memory
    let shared_width = input.len() + taps.len() - 1;
    let mut inputShared = SharedMemory::<f32>::new(MAX_SHARED_WIDTH);
    let mut sharedTaps = SharedMemory::<f32>::new(MAX_N_TAPS);
    sync_cube(); // Why is this needed here for CPU kernel?

    // Load input data into the shared block memory tile
    //// Copy in the aligned data
    if (ABSOLUTE_POS_X as usize) < input.len() {
        inputShared[UNIT_POS_X as usize] = input[ABSOLUTE_POS_X as usize];
    }

    //// Copy in next tap number of elements
    if (UNIT_POS_X as usize) < taps.len() {
        let global_base = (ABSOLUTE_POS_X + CUBE_DIM_X) as usize;
        let local_base = (UNIT_POS_X + CUBE_DIM_X) as usize;
        // This loop is for low thread systems, where blocksize may be less
        // than the number of taps
        let load_count = taps.len().div_ceil(CUBE_DIM_X as usize);
        //#[unroll]
        for i in 0..load_count {
            let global_idx = global_base + i * (CUBE_DIM_X as usize);
            let local_idx = local_base + i * (CUBE_DIM_X as usize);
            if global_idx < shared_width {
                // Load tail data (one cube beyond)
                inputShared[local_idx] = input[global_idx];
            }
        }
    }

    // Copy taps into shared memory
    if (UNIT_POS_X as usize) < taps.len() {
        let base = UNIT_POS_X as usize;
        // This loop is for low thread systems, where blocksize may be less
        // than the number of taps
        let load_count = taps.len().div_ceil(CUBE_DIM_X as usize);
        //#[unroll]
        for i in 0..load_count {
            let idx = base + i * (CUBE_DIM_X as usize);
            if idx < taps.len() {
                sharedTaps[idx] = taps[idx];
            }
        }
    }

    sync_cube();

    if (ABSOLUTE_POS_X as usize) < input.len() {
        //float2 acc = make_float2(0.f,0.f) // CUDA make a complex number
        // Currently we only support real numbers
        let mut acc: f32 = 0.0;
        // The original source used a look forward implementation
        // instead of looking backwards
        //#[unroll]
        for j in 0..taps.len() {
            //acc.x += inputShared[UNIT_POS_X+j].x*sharedTaps[j];
            //acc.y += inputShared[UNIT_POS_X+j].x*sharedTaps[j];
            acc += inputShared[UNIT_POS_X as usize +j]*sharedTaps[j];
        }
        output[ABSOLUTE_POS_X as usize] = acc;
    }
}

fn launch<R: Runtime>(device: &R::Device, input: &[f32]) -> Vec<f32> {
    let client = R::client(device);
    // create IO handles
    let taps_handle = client.create_from_slice(f32::as_bytes(&TAPS));
    let input_handle = client.create_from_slice(f32::as_bytes(&input));
    let output_handle = client.empty(input.len() * core::mem::size_of::<f32>());

    // Let CubeCL pick the optimal dimensions for num_elements units
    let cube_target = CubeDim::new::<R>(&client, input.len());
    let backend_max_cubes = R::max_cube_count();
    println!("The backend has a max of {:?} cubes per call", backend_max_cubes);
    let max_workload_cubes = backend_max_cubes.0; // Not sure if we can exploit 3d to do more
    let cube_dim = if cube_target.num_elems() > MAX_BLOCK_WIDTH as u32 {MAX_BLOCK_WIDTH as u32} else {cube_target.num_elems()};
    let mut cube_count = input.len().div_ceil(cube_dim as usize);
    // Batch for backends that don't support as many elements per call (wgpu)
    let num_batches = cube_count.div_ceil(max_workload_cubes as usize);
    println!("CubeCL thinks that {:?} is the optimal dimension", cube_target);
    println!("We are going to use {} 1-D cubes of size {}", cube_count, cube_dim);
    if (num_batches as usize) > 1 {
        println!("We will need to use {} batches to process these elements", num_batches);
        println!("NOTE: We don't currently support batching, as such we will truncate");
        println!("NOTE: We are truncating the total cubes from {} to {}", cube_count, max_workload_cubes);
        cube_count = max_workload_cubes as usize;
    }
    let compute_dim = CubeDim::new_1d(cube_dim);
    let compute_count = CubeCount::Static(cube_count as u32, 1, 1);
    println!("We are using compute_dim = {:?} and compute_count = {:?}", compute_dim, compute_count);
    unsafe {
        real_fir::launch_unchecked::<R>(
            &client,
            compute_count,
            compute_dim,
            ArrayArg::from_raw_parts(taps_handle, TAPS.len()),
            ArrayArg::from_raw_parts(input_handle, input.len()),
            ArrayArg::from_raw_parts(output_handle.clone(), input.len()),
        );
    }
    // get results
    let bytes = client.read_one(output_handle).unwrap();
    let result = f32::from_bytes(&bytes);
    return result.to_vec();
}

//Low pass filter (fc = 0.20)
#[rustfmt::skip]
const TAPS: [f32; 63] = [
   4.8345302E-04,  -6.4293204E-19,  -5.7762280E-04,  -1.0944333E-03,  -1.3166539E-03,
  -9.9289565E-04,   1.2681327E-18,   1.4906743E-03,   2.9399308E-03,   3.5607048E-03,
   2.6466098E-03,  -2.6340092E-18,  -3.7491232E-03,  -7.1519293E-03,  -8.3864776E-03,
  -6.0498642E-03,   4.3973074E-18,   8.1579935E-03,   1.5279549E-02,   1.7675909E-02,
   1.2646703E-02,  -6.1148988E-18,  -1.7101232E-02,  -3.2468808E-02,  -3.8497399E-02,
  -2.8648707E-02,   7.3551408E-18,   4.5088548E-02,   9.8908245E-02,   1.5013254E-01,
   1.8689591E-01,   2.0025675E-01,   1.8689591E-01,   1.5013254E-01,   9.8908245E-02,
   4.5088548E-02,   7.3551408E-18,  -2.8648707E-02,  -3.8497399E-02,  -3.2468808E-02,
  -1.7101232E-02,  -6.1148988E-18,   1.2646703E-02,   1.7675909E-02,   1.5279549E-02,
   8.1579935E-03,   4.3973074E-18,  -6.0498642E-03,  -8.3864776E-03,  -7.1519293E-03,
  -3.7491232E-03,  -2.6340092E-18,   2.6466098E-03,   3.5607048E-03,   2.9399308E-03,
   1.4906743E-03,   1.2681327E-18,  -9.9289565E-04,  -1.3166539E-03,  -1.0944333E-03,
  -5.7762280E-04,  -6.4293204E-19,   4.8345302E-04,
];

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    /// Specify the executor(s) to use, can be repeated for multiple executors
    #[arg(
        short, long,
        value_parser = clap::builder::PossibleValuesParser::new(
            ["cpu", "cuda", "cuda-ptx-wmma", "hip", "hip-rocwmma", "wgpu", "wgpu-msl", "wgpu-spirv"]
        ),
        default_value = "cpu"
    )]
    executors: Vec<String>,

    /// Specify the input file to load the complex f32 data from
    #[arg(short, long)]
    inputfile: String,

    /// Specify the output directory, we will then create a unique file for each executor inside
    #[arg(short, long, default_value = "results")]
    outputfolder: String,
}

fn main() {
    let args = Args::parse();

    println!(
        "Using the following executors: {}",
        args.executors.iter().format(", ")
    );
    println!("Loading the input signal from: {}", args.inputfile);
    println!("Output results will be saved inside the folder: {}", args.outputfolder);
    fs::create_dir_all(&args.outputfolder).unwrap();

    // get the length of the input file
    let f = fs::File::open(args.inputfile).unwrap();
    let metadata = f.metadata().unwrap();
    // Our source data is complex f32
    let num_elements = metadata.len() / 8;
    println!("The file contains {} bytes, for a total of {} complex f32 numbers", metadata.len(), num_elements);

    // Now read in the file number by number (yes, a stream would probably perform better)
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    reader.read_to_end(&mut bytes).unwrap();
    if bytes.len() % 8 != 0 {
        panic!("We expect to read complex f32 data, where each number is 8 bytes");
    }
    let mut in_buffer = Vec::new();
    for complex in bytes.chunks_exact(8) {
        // Read in the real and imaginary portion
        let (first, second) = complex.split_at(4);
        let re = f32::from_le_bytes(first.try_into().unwrap());
        let _im = f32::from_le_bytes(second.try_into().unwrap());
        // Currently we only handle real numbers
        in_buffer.push(re);
    }
    println!("I read {} data points", in_buffer.len());

    for e in args.executors.iter() {
        println!("Executing: {}", e);
        // Flush any output before we proceed
        std::io::stdout().flush().unwrap();
        // benchmark start
        let t = std::time::Instant::now();
        // execute
        let output = match e.as_str() {
            #[cfg(feature = "cpu")]
            "cpu" => launch::<cubecl::cpu::CpuRuntime>(&Default::default(), &in_buffer),
            #[cfg(all(feature = "cuda", not(feature = "hip")))]
            "cuda" => launch::<cubecl::cuda::CudaRuntime>(&Default::default(), &in_buffer),
            #[cfg(all(feature = "hip", not(feature = "cuda")))]
            "hip" => launch::<cubecl::hip::HipRuntime>(&Default::default(), &in_buffer),
            #[cfg(any(feature = "wgpu", feature="wgpu-spirv"))]
            "wgpu" | "wgpu-spirv" => launch::<cubecl::wgpu::WgpuRuntime>(&Default::default(), &in_buffer),
            _ => panic!("unsupported runtime {}", e),
        };

        // benchmark stop (not sure if this should go before or after get results)
        let runtime = t.elapsed();
        println!("Executor: {}\t\ttook {:?} to process\t\t{} samples", e, runtime, num_elements);
        // write output file
        let output_path = format!("{}/{}.cap", &args.outputfolder, e);
        println!("Saving the results for executor {} to {}", e, output_path);
        let mut file = fs::File::create(output_path).unwrap();
        let mut writer = BufWriter::with_capacity(1 << 20, file);
        for element in &output {
            // store our real number result as an imaginary number
            // this is to maintain compatibility with the existing tooling
            let re = element;
            let im = 0f32; // We'll always have zero since we're real only
            writer.write_f32::<LittleEndian>(*re).unwrap();
            writer.write_f32::<LittleEndian>(im).unwrap();
        }
        // Flush all IO here
        std::io::stdout().flush().unwrap();
    }
}
