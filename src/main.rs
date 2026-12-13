//! OpenAI-compatible server for one local model, built on llama.cpp.

mod api;
mod engine;
mod output;
mod template;

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;

use anyhow::{Context as _, Result};
use clap::Parser;

#[derive(Parser)]
#[command(about = "OpenAI-compatible server for a local GGUF model")]
struct Args {
    /// GGUF model file (the first one, if it is split)
    #[arg(
        long,
        env = "LOCAL_SERVER_MODEL",
        default_value = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/llm/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        )
    )]
    model: PathBuf,
    /// Name reported to clients
    #[arg(long, default_value = "qwen4-35b")]
    name: String,
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Context size in tokens
    #[arg(long, default_value_t = 131072)]
    ctx: u32,
    /// Layers whose expert weights stay in RAM; raised automatically if the GPU is full
    #[arg(long, default_value_t = 26)]
    cpu_moe: u32,
    /// CPU threads
    #[arg(long, default_value_t = 12)]
    threads: i32,
    /// Tokens the built-in MTP predictor guesses per step (0 turns it off)
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(0..=8))]
    mtp: u32,
    /// Precision of the attention cache; q8 takes half the GPU memory of f16
    #[arg(long, default_value = "q8", value_parser = ["q8", "f16"])]
    kv: String,
    /// Characters kept of the model's thinking in earlier messages, to save context
    #[arg(long, default_value_t = 1000)]
    old_thinking: usize,
    /// Image projector [default: mmproj-F16.gguf next to the model, if it is there]
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// Do not load the image projector
    #[arg(long, conflicts_with = "mmproj")]
    no_vision: bool,
    /// Run the image projector on the GPU: faster, but takes about 1 GiB from the model
    #[arg(long)]
    mmproj_gpu: bool,
    /// Show llama.cpp's own log
    #[arg(long)]
    verbose: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    // Without this call llama.cpp logs straight to stderr.
    if !args.verbose {
        llama_cpp_2::send_logs_to_tracing(
            llama_cpp_2::LogOptions::default().with_logs_enabled(false),
        );
    }
    anyhow::ensure!(
        args.model.is_file(),
        "no model file at {}",
        args.model.display()
    );

    // Take the port first, so a busy one fails before the slow model load.
    let address = SocketAddr::new(args.host, args.port);
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .with_context(|| format!("cannot listen on {address}"))?;

    let mmproj = if args.no_vision {
        None
    } else {
        args.mmproj.or_else(|| {
            Some(args.model.with_file_name("mmproj-F16.gguf")).filter(|path| path.is_file())
        })
    };
    let options = api::Options {
        old_thinking: args.old_thinking,
        vision: mmproj.is_some(),
    };
    let config = engine::Config {
        kv_q8: args.kv == "q8",
        mmproj,
        mmproj_gpu: args.mmproj_gpu,
        model: args.model,
        ctx: args.ctx,
        cpu_moe: args.cpu_moe,
        threads: args.threads,
        mtp: args.mtp,
    };
    let (jobs, info) = engine::start(config).await?;
    let template = template::Template::new(&info.chat_template)?;
    let app = api::router(api::App::new(jobs, template, args.name, args.ctx, options));

    eprintln!(
        "Ready on http://{address}/v1  (context {}, {} layers of experts in RAM, MTP {})",
        args.ctx, info.cpu_moe, args.mtp
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            // A second Ctrl+C quits even if an answer is still streaming.
            tokio::spawn(async {
                let _ = tokio::signal::ctrl_c().await;
                std::process::exit(130);
            });
        })
        .await?;
    Ok(())
}
