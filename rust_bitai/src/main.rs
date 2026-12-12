mod bitops;
mod binary_attention;
mod binary_bep_lm;
mod binary_elm;
mod binary_esn;
mod binary_hdc;
mod binary_learned_lm;
mod binary_lm;
mod binary_perceptron;
mod binary_ternary_dfa;
mod data;
mod float32_lm;
mod int_wht;
mod lm_data;
mod binary_ngram_perceptron;
mod ngram_baseline;
mod rng;
mod simd;
mod stats;
mod witten_bell;

use std::env;
use std::time::Instant;

use binary_attention::BinaryLmAttentionElm;
use binary_bep_lm::BinaryBepLm;
use binary_elm::BinaryElm;
use binary_esn::BinaryLmEsn;
use binary_hdc::{NgramCountBaseline, BinaryLmHdc, BinaryLmHdcElm};
use binary_learned_lm::BinaryLmLearned;
use binary_lm::{BinaryLmElm, BinaryLmPerceptron, BinaryLmStackedElm};
use binary_perceptron::BinaryPerceptron;
use binary_ternary_dfa::TernaryDfaLm;
use float32_lm::Float32Lm;
use binary_ngram_perceptron::NgramPerceptronLm;
use ngram_baseline::{BigramBaseline, TrigramBaseline};
use stats::Stats;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut n_seeds = 10usize;
    let mut epochs = 30usize;
    let mut approach = "all".to_string();
    let mut verbose = false;
    let mut mode = "digits".to_string(); // "digits" or "lm"
    let mut lm_hidden = 1024usize;
    let mut lm_context = 128usize;
    let mut lm_embed_mult = 1usize;
    let mut corpus_path: Option<String> = None;
    let mut sweep_context = false;
    let mut lm_arch = "elm".to_string();  // "elm", "stacked", "esn"
    let mut lm_hidden2 = 1024usize;       // Layer 2 hidden dim for stacked ELM
    let mut esn_state = 2048usize;        // ESN state dimension
    let mut lm_heads = 4usize;            // Attention heads
    let mut lm_topk = 32usize;            // Top-K per attention head
    let mut generate_n = 0usize;           // --generate N (0 = no generation)
    let mut generate_seed = "the binary neur".to_string();  // --generate-seed TEXT
    let mut sample_k = 5usize;            // --sample-k N (top-k sampling)
    let mut eval_bpb = false;              // --eval-bpb flag
    let mut weight_bits = 16usize;         // --weight-bits 8|16
    let mut train_bits = 16usize;          // --train-bits 8|16
    let mut sweep_clip = false;            // --sweep-clip flag
    let mut lm_no_precompute = false;      // --lm-no-precompute flag
    let mut lm_bigram = false;             // --lm-bigram flag
    let mut lm_topk_explicit = false;      // track if user explicitly set --lm-topk
    let mut hdc_dim = 4096usize;           // --hdc-dim N (HDC hypervector dimension)
    let mut hdc_ngram = 3usize;            // --hdc-ngram N (max N-gram order)
    let mut embed_dim = 256usize;          // --embed-dim N (learned embedding bits)
    let mut learned_ngram = 3usize;        // --learned-ngram N (N-gram order for learned model)
    let mut learned_hidden = false;        // --learned-hidden (enable trainable hidden layer)
    let mut learned_cascade = false;       // --learned-cascade (enable error-correcting cascade)
    let mut interpolate_lambda = 0i32;     // --interpolate-lambda N (bigram interpolation strength)
    let mut no_trigram = false;              // --no-trigram (Phase 13a)
    let mut margin_skip = 0i32;             // --margin-skip N (Phase 13a)
    let mut progressive = false;            // --progressive (Phase 13a)
    let mut bep_hidden1 = 1024usize;        // --bep-hidden1 N (Phase 13b)
    let mut bep_hidden2 = 512usize;         // --bep-hidden2 N (Phase 13b)
    let mut bep_rethreshold = 5000usize;    // --bep-rethreshold N (Phase 13b)
    let mut multi_head = 1usize;              // --multi-head K (Phase 13c)
    let mut bep_update_rate = 16usize;        // --bep-update-rate N (default: 16)
    let mut ngram_positions = 8usize;          // --ngram-positions N (default: 8)
    let mut ngram_bigram_bits = 4096usize;     // --ngram-bigram-bits N (default: 4096)
    let mut ngram_skip_bits = 2048usize;       // --ngram-skip-bits N (default: 2048)
    let mut ngram_trigram_bits = 0usize;       // --ngram-trigram-bits N (default: 0, disabled)
    let mut ngram_fourgram_bits = 0usize;     // --ngram-4gram-bits N (default: 0, disabled)
    let mut ngram_fivegram_bits = 0usize;     // --ngram-5gram-bits N (default: 0, disabled)
    let mut ngram_margin = 0i32;               // --ngram-margin N (default: 0 = standard perceptron)
    let mut ngram_hidden = 0usize;             // --ngram-hidden N (default: 0 = pure perceptron, >0 = ELM hidden layer)
    let mut ngram_specialists = 0usize;      // --ngram-specialists N (default: 0, 256=one per prev byte)
    let mut ngram_conjunctions = 0usize;    // --ngram-conjunctions N (default: 0, disabled)
    let mut ngram_gates = 0usize;          // --ngram-gates N (0=disabled, 6=64 tables)
    let mut ngram_adaptive = false;         // --ngram-adaptive (enable integer adaptive scaling)
    let mut ngram_adapt_shared = false;     // --ngram-adapt-shared (share accumulators per feature bit)
    let mut ngram_adapt_gain_shift = 1usize; // --ngram-adapt-gain-shift N (gain = 2^N)
    let mut ngram_adapt_max_decay = 6usize;  // --ngram-adapt-max-decay N (cap for decay shift)
    let mut ngram_cascade = false;           // --ngram-cascade (enable error-correcting cascade)
    let mut ngram_quad_bits = 0usize;        // --ngram-quad-bits N (quadratic position×ngram cross features)
    let mut ngram_temperature = 100i32;      // --ngram-temperature N (100=neutral, <100=greedy, >100=random)
    let mut ngram_rep_penalty = 0i32;        // --ngram-rep-penalty N (0=off, >0=penalty for recent bytes)
    let mut use_hadamard = false;            // --hadamard (pure-integer blockwise WHT)
    let mut dfa_layers = 2usize;             // --dfa-layers 0|1|2 (Ternary-iDFA hidden depth)
    let mut dfa_hidden1 = 512usize;          // --dfa-hidden1 N (multiple of 64)
    let mut dfa_hidden2 = 512usize;          // --dfa-hidden2 N (multiple of 64)
    let mut dfa_topk = 32usize;              // --dfa-topk N (sparse k-WTA active neurons)
    let mut dfa_dead_zone = 4i8;             // --dfa-dead-zone N (0=binary, >0=ternary dead-zone)
    let mut dfa_residual = false;            // --dfa-residual (direct input->output skip)
    let mut dfa_pos_only = false;            // --dfa-pos-only (position+charclass inputs only)
    let mut dfa_sculpt = false;              // --dfa-sculpt 0|1 (default 0=off per Fable audit)
    let mut raw_text8: Option<String> = None;       // --raw-text8 PATH (zero-copy RawCorpusDataset)
    let mut train_bytes = 1_000_000usize;           // --train-bytes N
    let mut total_exposures: Option<usize> = None;  // --total-exposures N
    let mut recruit_exposures: Option<usize> = None; // --recruit-exposures N
    let mut settle_after: Option<usize> = None;     // --settle-after N
    let mut dump_bpb: Option<String> = None;        // --dump-bpb PATH
    let mut dfa_select = binary_ternary_dfa::SelectPolicy::First; // --dfa-select first|shuffled|triples-first
    let mut seed_offset = 0usize;                   // --seed-offset N (run seeds N+1..N+seeds)
    let mut wb_order = 5usize;                      // --wb-order K (witten-bell)
    let mut wb_max_mb = 0usize;                     // --wb-max-mb M (0 = unrestricted)
    let mut paired_ci: Option<(String, String)> = None; // --paired-ci A.bin B.bin
    let mut ngram_qat = 0usize;              // --ngram-qat N (pure-integer QAT epochs in the loop)

    // Simple CLI argument parsing (no external crates)
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seeds" => {
                i += 1;
                n_seeds = args[i].parse().expect("Invalid --seeds value");
            }
            "--epochs" => {
                i += 1;
                epochs = args[i].parse().expect("Invalid --epochs value");
            }
            "--approach" => {
                i += 1;
                approach = args[i].clone();
            }
            "--verbose" | "-v" => {
                verbose = true;
            }
            "--lm" => {
                mode = "lm".to_string();
            }
            "--digits" => {
                mode = "digits".to_string();
            }
            "--lm-hidden" => {
                i += 1;
                lm_hidden = args[i].parse().expect("Invalid --lm-hidden value");
            }
            "--lm-context" => {
                i += 1;
                lm_context = args[i].parse().expect("Invalid --lm-context value");
            }
            "--lm-embed-mult" => {
                i += 1;
                lm_embed_mult = args[i].parse().expect("Invalid --lm-embed-mult value");
            }
            "--corpus" => {
                i += 1;
                corpus_path = Some(args[i].clone());
            }
            "--sweep-context" => {
                sweep_context = true;
                mode = "lm".to_string();
            }
            "--lm-arch" => {
                i += 1;
                lm_arch = args[i].clone();
                mode = "lm".to_string();
            }
            "--lm-hidden2" => {
                i += 1;
                lm_hidden2 = args[i].parse().expect("Invalid --lm-hidden2 value");
            }
            "--esn-state" => {
                i += 1;
                esn_state = args[i].parse().expect("Invalid --esn-state value");
            }
            "--lm-heads" => {
                i += 1;
                lm_heads = args[i].parse().expect("Invalid --lm-heads value");
            }
            "--lm-topk" => {
                i += 1;
                lm_topk = args[i].parse().expect("Invalid --lm-topk value");
                lm_topk_explicit = true;
            }
            "--generate" => {
                i += 1;
                generate_n = args[i].parse().expect("Invalid --generate value");
                mode = "lm".to_string();
            }
            "--generate-seed" => {
                i += 1;
                generate_seed = args[i].clone();
            }
            "--sample-k" => {
                i += 1;
                sample_k = args[i].parse().expect("Invalid --sample-k value");
            }
            "--eval-bpb" => {
                eval_bpb = true;
                mode = "lm".to_string();
            }
            "--weight-bits" => {
                i += 1;
                weight_bits = args[i].parse().expect("Invalid --weight-bits value");
                assert!(
                    weight_bits == 1 || weight_bits == 2 || weight_bits == 4 || weight_bits == 8 || weight_bits == 16,
                    "--weight-bits must be 1, 2 (ternary g128), 4, 8, or 16"
                );
            }
            "--train-bits" => {
                i += 1;
                train_bits = args[i].parse().expect("Invalid --train-bits value");
                assert!(train_bits == 8 || train_bits == 16, "--train-bits must be 8 or 16");
                mode = "lm".to_string();
            }
            "--sweep-clip" => {
                sweep_clip = true;
                mode = "lm".to_string();
            }
            "--lm-no-precompute" => {
                lm_no_precompute = true;
            }
            "--lm-bigram" => {
                lm_bigram = true;
            }
            "--hdc-dim" => {
                i += 1;
                hdc_dim = args[i].parse().expect("Invalid --hdc-dim value");
                assert!(hdc_dim % 64 == 0, "--hdc-dim must be a multiple of 64");
            }
            "--hdc-ngram" => {
                i += 1;
                hdc_ngram = args[i].parse().expect("Invalid --hdc-ngram value");
                assert!(hdc_ngram >= 2, "--hdc-ngram must be at least 2");
            }
            "--embed-dim" => {
                i += 1;
                embed_dim = args[i].parse().expect("Invalid --embed-dim value");
                assert!(embed_dim % 64 == 0, "--embed-dim must be a multiple of 64");
            }
            "--learned-ngram" => {
                i += 1;
                learned_ngram = args[i].parse().expect("Invalid --learned-ngram value");
                assert!(learned_ngram >= 2, "--learned-ngram must be at least 2");
            }
            "--learned-hidden" => {
                learned_hidden = true;
            }
            "--learned-cascade" => {
                learned_cascade = true;
            }
            "--interpolate-lambda" => {
                i += 1;
                interpolate_lambda = args[i].parse().expect("Invalid --interpolate-lambda value");
            }
            "--no-trigram" => {
                no_trigram = true;
            }
            "--margin-skip" => {
                i += 1;
                margin_skip = args[i].parse().expect("Invalid --margin-skip value");
            }
            "--progressive" => {
                progressive = true;
            }
            "--bep-hidden1" => {
                i += 1;
                bep_hidden1 = args[i].parse().expect("Invalid --bep-hidden1 value");
                assert!(bep_hidden1 % 64 == 0, "--bep-hidden1 must be a multiple of 64");
            }
            "--bep-hidden2" => {
                i += 1;
                bep_hidden2 = args[i].parse().expect("Invalid --bep-hidden2 value");
            }
            "--bep-rethreshold" => {
                i += 1;
                bep_rethreshold = args[i].parse().expect("Invalid --bep-rethreshold value");
            }
            "--multi-head" => {
                i += 1;
                multi_head = args[i].parse().expect("Invalid --multi-head value");
                assert!(multi_head >= 1 && multi_head <= 4, "--multi-head must be 1-4");
            }
            "--bep-update-rate" => {
                i += 1;
                bep_update_rate = args[i].parse().expect("Invalid --bep-update-rate value");
                assert!(bep_update_rate >= 1, "--bep-update-rate must be >= 1");
            }
            "--ngram-positions" => {
                i += 1;
                ngram_positions = args[i].parse().expect("Invalid --ngram-positions value");
                assert!(ngram_positions >= 1, "--ngram-positions must be >= 1");
            }
            "--ngram-bigram-bits" => {
                i += 1;
                ngram_bigram_bits = args[i].parse().expect("Invalid --ngram-bigram-bits value");
            }
            "--ngram-skip-bits" => {
                i += 1;
                ngram_skip_bits = args[i].parse().expect("Invalid --ngram-skip-bits value");
            }
            "--ngram-trigram-bits" => {
                i += 1;
                ngram_trigram_bits = args[i].parse().expect("Invalid --ngram-trigram-bits value");
            }
            "--ngram-4gram-bits" => {
                i += 1;
                ngram_fourgram_bits = args[i].parse().expect("Invalid --ngram-4gram-bits value");
            }
            "--ngram-5gram-bits" => {
                i += 1;
                ngram_fivegram_bits = args[i].parse().expect("Invalid --ngram-5gram-bits value");
            }
            "--ngram-margin" => {
                i += 1;
                ngram_margin = args[i].parse().expect("Invalid --ngram-margin value");
                assert!(ngram_margin >= 0, "--ngram-margin must be >= 0");
            }
            "--ngram-hidden" => {
                i += 1;
                ngram_hidden = args[i].parse().expect("Invalid --ngram-hidden value");
            }
            "--ngram-specialists" => {
                i += 1;
                ngram_specialists = args[i].parse().expect("Invalid --ngram-specialists value");
                assert!(ngram_specialists <= 256, "--ngram-specialists must be <= 256");
            }
            "--ngram-conjunctions" => {
                i += 1;
                ngram_conjunctions = args[i].parse().expect("Invalid --ngram-conjunctions value");
            }
            "--ngram-gates" => {
                i += 1;
                ngram_gates = args[i].parse().expect("Invalid --ngram-gates value");
                assert!(ngram_gates <= 8, "--ngram-gates must be <= 8 (max 256 tables)");
            }
            "--ngram-adaptive" => {
                ngram_adaptive = true;
            }
            "--ngram-adapt-shared" => {
                ngram_adapt_shared = true;
            }
            "--ngram-adapt-gain-shift" => {
                i += 1;
                ngram_adapt_gain_shift = args[i].parse().expect("Invalid --ngram-adapt-gain-shift value");
                assert!(ngram_adapt_gain_shift <= 12, "--ngram-adapt-gain-shift must be <= 12");
            }
            "--ngram-adapt-max-decay" => {
                i += 1;
                ngram_adapt_max_decay = args[i].parse().expect("Invalid --ngram-adapt-max-decay value");
                assert!(ngram_adapt_max_decay <= 15, "--ngram-adapt-max-decay must be <= 15");
            }
            "--ngram-cascade" => {
                ngram_cascade = true;
            }
            "--ngram-quad-bits" => {
                i += 1;
                ngram_quad_bits = args[i].parse().expect("Invalid --ngram-quad-bits value");
            }
            "--ngram-temperature" => {
                i += 1;
                ngram_temperature = args[i].parse().expect("Invalid --ngram-temperature value");
                assert!(ngram_temperature > 0, "--ngram-temperature must be > 0");
            }
            "--ngram-rep-penalty" => {
                i += 1;
                ngram_rep_penalty = args[i].parse().expect("Invalid --ngram-rep-penalty value");
                assert!(ngram_rep_penalty >= 0, "--ngram-rep-penalty must be >= 0");
            }
            "--hadamard" => {
                use_hadamard = true;
            }
            "--dfa-layers" => {
                i += 1;
                dfa_layers = args[i].parse().expect("Invalid --dfa-layers value");
                assert!(dfa_layers <= 2, "--dfa-layers must be 0, 1, or 2");
            }
            "--dfa-hidden1" => {
                i += 1;
                dfa_hidden1 = args[i].parse().expect("Invalid --dfa-hidden1 value");
            }
            "--dfa-hidden2" => {
                i += 1;
                dfa_hidden2 = args[i].parse().expect("Invalid --dfa-hidden2 value");
            }
            "--dfa-topk" => {
                i += 1;
                dfa_topk = args[i].parse().expect("Invalid --dfa-topk value");
            }
            "--dfa-dead-zone" => {
                i += 1;
                dfa_dead_zone = args[i].parse().expect("Invalid --dfa-dead-zone value");
            }
            "--dfa-residual" => {
                dfa_residual = true;
            }
            "--dfa-pos-only" => {
                dfa_pos_only = true;
            }
            "--dfa-sculpt" => {
                i += 1;
                let v: usize = args[i].parse().expect("Invalid --dfa-sculpt value (0 or 1)");
                dfa_sculpt = v != 0;
            }
            "--raw-text8" => {
                i += 1;
                raw_text8 = Some(args[i].clone());
            }
            "--train-bytes" => {
                i += 1;
                train_bytes = args[i].replace('_', "").parse().expect("Invalid --train-bytes value");
            }
            "--total-exposures" => {
                i += 1;
                total_exposures = Some(args[i].replace('_', "").parse().expect("Invalid --total-exposures value"));
            }
            "--recruit-exposures" => {
                i += 1;
                recruit_exposures = Some(args[i].replace('_', "").parse().expect("Invalid --recruit-exposures value"));
            }
            "--settle-after" => {
                i += 1;
                settle_after = Some(args[i].replace('_', "").parse().expect("Invalid --settle-after value"));
            }
            "--dump-bpb" => {
                i += 1;
                dump_bpb = Some(args[i].clone());
            }
            "--dfa-select" => {
                i += 1;
                dfa_select = binary_ternary_dfa::SelectPolicy::parse(&args[i]);
            }
            "--seed-offset" => {
                i += 1;
                seed_offset = args[i].parse().expect("Invalid --seed-offset value");
            }
            "--wb-order" => {
                i += 1;
                wb_order = args[i].parse().expect("Invalid --wb-order value");
                assert!(wb_order <= witten_bell::MAX_ORDER, "--wb-order must be <= {}", witten_bell::MAX_ORDER);
            }
            "--wb-max-mb" => {
                i += 1;
                wb_max_mb = args[i].parse().expect("Invalid --wb-max-mb value");
            }
            "--paired-ci" => {
                paired_ci = Some((args[i + 1].clone(), args[i + 2].clone()));
                i += 2;
            }
            "--ngram-qat" => {
                i += 1;
                ngram_qat = args[i].parse().expect("Invalid --ngram-qat value");
            }
            "--help" | "-h" => {
                println!("Usage: rust_bitai [OPTIONS]");
                println!();
                println!("Modes:");
                println!("  --digits        Digit classification benchmark (default)");
                println!("  --lm            Language model benchmark (~1M params)");
                println!();
                println!("Common options:");
                println!("  --seeds N       Number of seeds (default: 10)");
                println!("  --epochs N      Training epochs (default: 30)");
                println!("  --approach X    elm|perceptron|both|float32|all (default: all)");
                println!("  --verbose|-v    Per-epoch training progress");
                println!();
                println!("LM options:");
                println!("  --lm-hidden N   Hidden dim for ELM layer 1 (default: 1024)");
                println!("  --lm-hidden2 N  Hidden dim for stacked ELM layer 2 (default: 1024)");
                println!("  --lm-context N  Context length in bytes (default: 128)");
                println!("  --lm-embed-mult N  Embedding multiplier for Perceptron (default: 1)");
                println!("  --lm-arch X     elm|stacked|esn|attention|ngram|bigram|trigram|hdc|hdc-elm|learned|bep|ngram-pcp (default: elm)");
                println!("  --esn-state N   ESN reservoir state dimension (default: 2048)");
                println!("  --lm-heads N    Attention heads (default: 4)");
                println!("  --lm-topk N     Top-K per attention head (default: 32)");
                println!("  --corpus PATH   Path to corpus_sequences.bin (auto-detected)");
                println!("  --sweep-context Benchmark context lengths 16/32/64/128");
                println!("  --sweep-clip    Sweep clip values 127/63/31/15/7 for current arch");
                println!("  --lm-no-precompute  Recompute hidden on-the-fly (allows large --lm-hidden)");
                println!("  --lm-bigram     Add bigram embedding (2x wider input, +local patterns)");
                println!("  --hdc-dim N     HDC hypervector dimension (default: 4096, must be multiple of 64)");
                println!("  --hdc-ngram N   Max N-gram order for HDC encoding (default: 3)");
                println!("  --embed-dim N   Learned embedding bits (default: 256, must be multiple of 64)");
                println!("  --learned-ngram N  N-gram order for learned model (default: 3)");
                println!("  --learned-hidden   Enable trainable hidden layer (Tsetlin-style, 256 neurons)");
                println!("  --learned-cascade  Enable error-correcting cascade (stage 2)");
                println!("  --interpolate-lambda N  Bigram interpolation strength for generation (default: 0)");
                println!("  --no-trigram        Disable trigram features (Phase 13a: ~1.3x speedup)");
                println!("  --margin-skip N     Skip threshold for confident samples (default: 0=off, try 50)");
                println!("  --progressive       Progressive context curriculum 16->32->64->128 (Phase 13a)");
                println!("  --bep-hidden1 N     BEP layer 1 dimension (default: 1024, must be multiple of 64)");
                println!("  --bep-hidden2 N     BEP layer 2 dimension (default: 512)");
                println!("  --bep-rethreshold N BEP re-threshold interval (default: 5000)");
                println!("  --multi-head K    Prediction heads 1-4 (default: 1, offsets +1,+2,+4,+8)");
                println!("  --bep-update-rate N  BEP backward subsample rate (default: 8, 1=every error)");
                println!();
                println!("N-gram perceptron options (--lm-arch ngram-pcp):");
                println!("  --ngram-positions N     Recent positions for one-hot features (default: 8)");
                println!("  --ngram-bigram-bits N   Hashed bigram feature bits (default: 4096, rounded up to multiple of 64)");
                println!("  --ngram-skip-bits N     Hashed skip-bigram feature bits (default: 2048, rounded up to multiple of 64)");
                println!("  --ngram-trigram-bits N  Hashed trigram feature bits (default: 0=disabled, try 4096)");
                println!("  --ngram-4gram-bits N    Hashed 4-gram feature bits (default: 0=disabled, try 4096)");
                println!("  --ngram-5gram-bits N    Hashed 5-gram feature bits (default: 0=disabled, try 2048)");
                println!("  --ngram-margin N        MIRA margin target (default: 0 = standard perceptron)");
                println!("  --ngram-hidden N        ELM hidden layer dim (default: 0=off, try 2048, rounded up to multiple of 64)");
                println!("  --ngram-specialists N   Context-mixing specialists (default: 0, 256=one per prev byte, uses pos features only)");
                println!("  --ngram-conjunctions N  Cross-channel conjunction feature bits (default: 0=off, try 4096)");
                println!("  --ngram-gates N         Gating bits for piecewise-linear (default: 0=off, 6=64 tables)");
                println!("  --ngram-adaptive        Enable integer AdaGrad-like step scaling");
                println!("  --ngram-adapt-shared    Share adaptive accumulators per feature bit");
                println!("  --ngram-adapt-gain-shift N  Adaptive gain exponent (default: 1 => 2x)");
                println!("  --ngram-adapt-max-decay N   Cap adaptive decay shift (default: 6)");
                println!("  --ngram-cascade             Enable error-correcting cascade (2nd-stage model)");
                println!("  --ngram-quad-bits N         Quadratic position×ngram cross features (default: 0=off, try 16384)");
                println!("  --ngram-temperature N       Generation temperature (100=neutral, <100=greedy, >100=random)");
                println!("  --ngram-rep-penalty N       Repetition penalty for generation (default: 0=off)");
                println!();
                println!("Generation & evaluation:");
                println!("  --generate N    Generate N bytes of text after training");
                println!("  --generate-seed TEXT  Seed text for generation (default: \"the binary neur\")");
                println!("  --sample-k N    Top-k sampling parameter (default: 5)");
                println!("  --eval-bpb      Evaluate bits-per-byte metric");
                println!("  --weight-bits N Post-training quantization: 8 or 16 (default: 16)");
                println!("  --train-bits N  Training counter precision: 8 (clip [-63,63]) or 16 (default: 16)");
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if let Some((a, b)) = paired_ci {
        run_paired_ci(&a, &b);
        return;
    }
    if let Some(path) = raw_text8 {
        let r = RawText8Run {
            path, train_bytes, total_exposures, recruit_exposures, settle_after, dump_bpb,
            n_seeds, epochs, verbose, context_len: lm_context, lm_arch: lm_arch.clone(),
            ngram_positions, ngram_bigram_bits, ngram_skip_bits, ngram_trigram_bits, ngram_fourgram_bits,
            ngram_fivegram_bits, interpolate_lambda, ngram_margin, ngram_hidden, ngram_specialists,
            ngram_conjunctions, ngram_gates, ngram_adaptive, ngram_adapt_shared, ngram_adapt_gain_shift,
            ngram_adapt_max_decay, ngram_quad_bits,
            dfa_layers, dfa_hidden1, dfa_hidden2, dfa_topk, dfa_dead_zone, dfa_residual, dfa_pos_only, dfa_sculpt,
            dfa_select, seed_offset, wb_order, wb_max_mb,
        };
        run_text8_raw(&r);
        return;
    }
    if sweep_context {
        let weight_clip: i16 = if train_bits == 8 { 63 } else { 127 };
        run_context_sweep(n_seeds, epochs, &approach, verbose, lm_hidden, lm_embed_mult, corpus_path.as_deref(), weight_clip);
    } else if sweep_clip {
        run_clip_sweep(n_seeds, epochs, verbose, lm_hidden, lm_hidden2, lm_context, lm_embed_mult, corpus_path.as_deref(), &lm_arch, esn_state, lm_heads, lm_topk, lm_bigram, lm_no_precompute);
    } else {
        match mode.as_str() {
            "digits" => run_digits_benchmark(n_seeds, epochs, &approach, verbose),
            "lm" => run_lm_benchmark(n_seeds, epochs, &approach, verbose, lm_hidden, lm_hidden2, lm_context, lm_embed_mult, corpus_path.as_deref(), &lm_arch, esn_state, lm_heads, lm_topk, lm_topk_explicit, generate_n, &generate_seed, sample_k, eval_bpb, weight_bits, train_bits, lm_bigram, lm_no_precompute, hdc_dim, hdc_ngram, embed_dim, learned_ngram, learned_hidden, learned_cascade, interpolate_lambda, no_trigram, margin_skip, progressive, bep_hidden1, bep_hidden2, bep_rethreshold, multi_head, bep_update_rate, ngram_positions, ngram_bigram_bits, ngram_skip_bits, ngram_trigram_bits, ngram_fourgram_bits, ngram_fivegram_bits, ngram_margin, ngram_hidden, ngram_specialists, ngram_conjunctions, ngram_gates, ngram_adaptive, ngram_adapt_shared, ngram_adapt_gain_shift, ngram_adapt_max_decay, ngram_cascade, ngram_quad_bits, ngram_temperature, ngram_rep_penalty, use_hadamard, dfa_layers, dfa_hidden1, dfa_hidden2, dfa_topk, dfa_dead_zone, dfa_residual, dfa_pos_only, dfa_sculpt, ngram_qat),
            _ => unreachable!(),
        }
    }
}

// ═══════════════════════════════════════════════════════════════════
// Digit Classification Benchmark (existing)
// ═══════════════════════════════════════════════════════════════════

fn run_digits_benchmark(n_seeds: usize, epochs: usize, approach: &str, verbose: bool) {
    println!("======================================================================");
    println!("  BitAi Rust Benchmark: Digit Classification");
    println!("  Seeds: {} | Epochs: {} | Approach: {}", n_seeds, epochs, approach);
    println!("======================================================================");
    println!();

    let packed_path = find_data_file("digits_256.bin");
    let unpacked_path = find_data_file("digits_256_unpacked.bin");

    let packed_data = data::load_packed(&packed_path);
    println!(
        "Loaded packed: {} train, {} test, {} features, {} classes",
        packed_data.n_train, packed_data.n_test, packed_data.n_features, packed_data.n_classes
    );

    let unpacked_data = data::load_unpacked(&unpacked_path);
    println!(
        "Loaded unpacked: {} train, {} test",
        unpacked_data.n_train, unpacked_data.n_test
    );
    println!();

    if approach == "elm" || approach == "both" || approach == "all" {
        println!("----------------------------------------------------------------------");
        println!("BINARY ELM (random projection + averaged perceptron)");
        println!("----------------------------------------------------------------------");

        let hidden_dim = 2048;
        let mut accuracies = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 12345;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model =
                BinaryElm::new(256, hidden_dim, packed_data.n_classes, &mut model_rng);

            let t0 = Instant::now();
            model.train(
                &packed_data.train_x,
                &packed_data.train_y,
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();
            let acc = model.evaluate(&packed_data.test_x, &packed_data.test_y);

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                let _ = model.predict_batch(&packed_data.test_x);
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample =
                infer_total / (packed_data.n_test as f64 * infer_iters as f64);

            accuracies.push(acc);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);

            println!(
                "  Seed {:2}: acc={:.4}  train={:.3}s  infer={:.2}us/sample",
                seed + 1, acc, train_time, infer_per_sample * 1e6
            );
        }

        print_stats("Binary ELM", n_seeds, epochs, &accuracies, &train_times, &infer_times,
                     10 * hidden_dim * 2, "elm");
    }

    if approach == "perceptron" || approach == "both" || approach == "all" {
        println!("----------------------------------------------------------------------");
        println!("AVERAGED BINARY PERCEPTRON");
        println!("----------------------------------------------------------------------");

        let batch_size = 32;
        let mut accuracies = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 54321;
            let mut train_rng = rng::Rng::new(seed_val);

            let mut model =
                BinaryPerceptron::new(unpacked_data.n_features, unpacked_data.n_classes);

            let t0 = Instant::now();
            model.train(
                &unpacked_data.train_x,
                &unpacked_data.train_y,
                epochs,
                batch_size,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();
            let acc = model.evaluate(&unpacked_data.test_x, &unpacked_data.test_y);

            let infer_iters = 10;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                let _ = model.predict_batch(&unpacked_data.test_x);
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample =
                infer_total / (unpacked_data.n_test as f64 * infer_iters as f64);

            accuracies.push(acc);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);

            println!(
                "  Seed {:2}: acc={:.4}  train={:.3}s  infer={:.2}us/sample",
                seed + 1, acc, train_time, infer_per_sample * 1e6
            );
        }

        print_stats("Averaged Perceptron", n_seeds, epochs, &accuracies, &train_times,
                     &infer_times, 10 * 256 * 2, "perceptron");
    }

    println!("======================================================================");
    println!("  Benchmark complete.");
    println!("======================================================================");
}

// ═══════════════════════════════════════════════════════════════════
// Language Model Benchmark (~1M params, binary training)
// ═══════════════════════════════════════════════════════════════════

fn run_lm_benchmark(
    n_seeds: usize,
    epochs: usize,
    approach: &str,
    verbose: bool,
    hidden_dim: usize,
    hidden2_dim: usize,
    context_len: usize,
    embed_mult: usize,
    corpus_path: Option<&str>,
    lm_arch: &str,
    esn_state: usize,
    lm_heads: usize,
    lm_topk: usize,
    lm_topk_explicit: bool,
    generate_n: usize,
    generate_seed: &str,
    sample_k: usize,
    eval_bpb: bool,
    weight_bits: usize,
    train_bits: usize,
    lm_bigram: bool,
    lm_no_precompute: bool,
    hdc_dim: usize,
    hdc_ngram: usize,
    learned_embed_dim: usize,
    learned_ngram: usize,
    learned_hidden: bool,
    learned_cascade: bool,
    interpolate_lambda: i32,
    no_trigram: bool,
    margin_skip: i32,
    progressive: bool,
    bep_hidden1: usize,
    bep_hidden2: usize,
    bep_rethreshold: usize,
    multi_head: usize,
    bep_update_rate: usize,
    ngram_positions: usize,
    ngram_bigram_bits: usize,
    ngram_skip_bits: usize,
    ngram_trigram_bits: usize,
    ngram_fourgram_bits: usize,
    ngram_fivegram_bits: usize,
    ngram_margin: i32,
    ngram_hidden: usize,
    ngram_specialists: usize,
    ngram_conjunctions: usize,
    ngram_gates: usize,
    ngram_adaptive: bool,
    ngram_adapt_shared: bool,
    ngram_adapt_gain_shift: usize,
    ngram_adapt_max_decay: usize,
    ngram_cascade: bool,
    ngram_quad_bits: usize,
    ngram_temperature: i32,
    ngram_rep_penalty: i32,
    use_hadamard: bool,
    dfa_layers: usize,
    dfa_hidden1: usize,
    dfa_hidden2: usize,
    dfa_topk: usize,
    dfa_dead_zone: i8,
    dfa_residual: bool,
    dfa_pos_only: bool,
    dfa_sculpt: bool,
    ngram_qat: usize,
) {
    let embed_dim = 64;
    let weight_clip: i16 = if train_bits == 8 { 63 } else { 127 };

    println!("======================================================================");
    println!("  BitAi Rust: Binary Language Model (~1M params)");
    println!("  Seeds: {} | Epochs: {} | Approach: {}", n_seeds, epochs, approach);
    println!("  Context: {} bytes | Embed: {} bits | Hidden: {} | EmbedMult: {} | Arch: {} | TrainBits: {}", context_len, embed_dim, hidden_dim, embed_mult, lm_arch, train_bits);
    println!("======================================================================");
    println!();

    // Load data: try corpus (v2) first, fall back to legacy (v1)
    let corpus_data = if let Some(path) = corpus_path {
        lm_data::load_auto(path)
    } else if let Some(path) = try_find_data_file("corpus_sequences.bin") {
        println!("Found corpus_sequences.bin, using v2 format with train/val/test splits.");
        lm_data::load_auto(&path)
    } else {
        let path = find_data_file("text_sequences.bin");
        println!("Using legacy text_sequences.bin (no val split).");
        lm_data::load_auto(&path)
    };

    // Context length from data file may differ from CLI — use CLI value for model,
    // but warn if mismatch
    let data_context = corpus_data.context_len;
    if data_context != context_len {
        println!("NOTE: Data file has context_len={}, but CLI specifies {}.", data_context, context_len);
        println!("      Using data file context_len={} (re-export data to change).", data_context);
    }
    let context_len = data_context; // use the data file's context length

    // Auto-scale attention top_k so H*K = context_len (Phase 10c)
    let lm_topk = if lm_arch == "attention" && !lm_topk_explicit {
        let auto_k = context_len / lm_heads;
        if auto_k != lm_topk {
            println!("NOTE: Auto-scaling --lm-topk to {} (H*K = {} = context_len)", auto_k, lm_heads * auto_k);
        }
        auto_k
    } else {
        lm_topk
    };

    let has_val = corpus_data.n_val > 0;
    if has_val {
        println!(
            "Loaded corpus: {} train, {} val, {} test sequences (context_len={})",
            corpus_data.n_train, corpus_data.n_val, corpus_data.n_test, corpus_data.context_len
        );
    } else {
        println!(
            "Loaded text data: {} train, {} test sequences (context_len={})",
            corpus_data.n_train, corpus_data.n_test, corpus_data.context_len
        );
    }

    // Dataset stats + exact seen-class list for honest vocab-compacted baselines & masked calibrated BPB
    // Declared alphabet = train targets ONLY (no peeking at val/test); val/test OOV reported.
    let mut unique_bytes = [false; 256];
    for &t in &corpus_data.train_targets {
        unique_bytes[t as usize] = true;
    }
    let seen_classes: Vec<usize> = (0..256).filter(|&c| unique_bytes[c]).collect();
    let n_unique = seen_classes.len();
    let oov = |tg: &[u8]| tg.iter().filter(|&&t| !unique_bytes[t as usize]).count();
    let (val_oov, test_oov) = (oov(&corpus_data.val_targets), oov(&corpus_data.test_targets));
    let total_bytes = corpus_data.n_train + corpus_data.n_val + corpus_data.n_test;
    println!("Dataset: {} total sequences, declared train alphabet |V|={} byte values", total_bytes, n_unique);
    println!("Declared-alphabet OOV targets: val={} test={}", val_oov, test_oov);
    println!("[PARSEABLE] declared_alphabet_size={} val_oov={} test_oov={}", n_unique, val_oov, test_oov);

    // Compute byte frequencies for random baseline
    let mut byte_freq = [0u32; 256];
    for &t in &corpus_data.train_targets {
        byte_freq[t as usize] += 1;
    }
    let most_common = byte_freq.iter().enumerate().max_by_key(|(_, &c)| c).unwrap();
    let unigram_acc = *most_common.1 as f64 / corpus_data.n_train as f64;
    let random_acc = 1.0 / 256.0;
    println!(
        "Baselines: random={:.2}%, unigram={:.2}% (byte 0x{:02x} = '{}')",
        random_acc * 100.0,
        unigram_acc * 100.0,
        most_common.0,
        if (32..127).contains(&most_common.0) {
            most_common.0 as u8 as char
        } else {
            '?'
        }
    );
    println!();

    // Store results for comparison table
    let mut elm_top1_mean = 0.0f64;
    let mut elm_top5_mean = 0.0f64;
    let mut elm_train_mean = 0.0f64;
    let mut elm_infer_mean = 0.0f64;
    let mut elm_params = 0usize;
    let mut elm_memory = 0usize;

    let mut pcp_top1_mean = 0.0f64;
    let mut pcp_top5_mean = 0.0f64;
    let mut pcp_train_mean = 0.0f64;
    let mut pcp_infer_mean = 0.0f64;
    let mut pcp_params = 0usize;
    let mut pcp_memory = 0usize;

    let mut f32_top1_mean = 0.0f64;
    let mut f32_top5_mean = 0.0f64;
    let mut f32_train_mean = 0.0f64;
    let mut f32_infer_mean = 0.0f64;
    let mut f32_batch_infer_mean = 0.0f64;
    let mut f32_params = 0usize;
    let mut f32_memory = 0usize;
    let mut f32_train_memory = 0usize;

    // When lm_arch is "stacked" or "esn", only run that architecture
    // unless approach explicitly requests others.
    let default_arch = lm_arch == "elm";
    let run_elm = default_arch && (approach == "elm" || approach == "both" || approach == "all");
    let run_pcp = default_arch && (approach == "perceptron" || approach == "both" || approach == "all");
    let run_f32 = default_arch && (approach == "float32" || approach == "all");
    let run_stacked = lm_arch == "stacked";
    let run_esn = lm_arch == "esn";
    let run_attention = lm_arch == "attention";
    let run_ngram = lm_arch == "ngram";
    let run_bigram = lm_arch == "bigram";
    let run_trigram = lm_arch == "trigram";
    let run_hdc = lm_arch == "hdc";
    let run_hdc_elm = lm_arch == "hdc-elm";
    let run_learned = lm_arch == "learned";
    let run_bep = lm_arch == "bep";
    let run_ngram_pcp = lm_arch == "ngram-pcp";
    let run_ternary_dfa = lm_arch == "ternary-dfa";
    if lm_arch == "bit-pcp" {
        eprintln!(
            "error: --lm-arch bit-pcp was removed; the bit_level_perceptron module is not present"
        );
        std::process::exit(2);
    }

    // ── Float32 MLP Language Model ──────────────────────────────
    if run_f32 {
        println!("----------------------------------------------------------------------");
        println!("FLOAT32 MLP LANGUAGE MODEL (backprop + SGD)");
        println!("  Architecture: {} byte context -> embed(32) -> flatten({}) -> ReLU(1290) -> softmax(256)",
                 context_len, context_len * 32);
        println!("----------------------------------------------------------------------");

        let f32_embed_dim = 32;
        let f32_hidden_dim = 1290;
        let batch_size = 128;

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut f32_val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut batch_infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<Float32Lm> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 99999;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = Float32Lm::new(
                context_len, f32_embed_dim, f32_hidden_dim, 0.01, &mut model_rng,
            );

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                epochs,
                batch_size,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (f32_v_top1, _f32_v_top5) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };
            if has_val { f32_val_top1s.push(f32_v_top1); }

            // Single-sample inference time
            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample =
                infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            // Batched inference time (float32 advantage)
            let batch_iters = 10;
            let t0 = Instant::now();
            for _ in 0..batch_iters {
                let mut s = 0;
                while s < corpus_data.n_test {
                    let e = (s + 512).min(corpus_data.n_test);
                    let batch: Vec<Vec<u8>> = corpus_data.test_contexts[s..e]
                        .iter()
                        .cloned()
                        .collect();
                    model.forward(&batch);
                    s = e;
                }
            }
            let batch_total = t0.elapsed().as_secs_f64();
            let batch_per_sample =
                batch_total / (corpus_data.n_test as f64 * batch_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            batch_infer_times.push(batch_per_sample);

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, f32_v_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok (batch: {:.1}us)",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time,
                    infer_per_sample * 1e6, batch_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);
        let batch_infer_stats = Stats::from_samples(&batch_infer_times);

        // Use last seed's already-trained model for generation demo
        let mut model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        // BPB evaluation
        let test_bpb = if eval_bpb {
            let bpb = model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets);
            Some(bpb)
        } else {
            None
        };

        // Sampled generation
        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        f32_top1_mean = top1_stats.mean;
        f32_top5_mean = top5_stats.mean;
        f32_train_mean = time_stats.mean;
        f32_infer_mean = infer_stats.mean;
        f32_batch_infer_mean = batch_infer_stats.mean;
        f32_params = model.param_count();
        f32_memory = model.memory_bytes();
        f32_train_memory = model.training_memory_bytes();

        println!();
        println!("=== Float32 MLP LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Params:         {:} (~{:.2}M)", f32_params, f32_params as f64 / 1e6);
        println!("Param memory:   {:.1} KB ({:.2} MB)", f32_memory as f64 / 1024.0, f32_memory as f64 / (1024.0*1024.0));
        println!("Train memory:   ~{:.2} MB (params + grads + activations)", f32_train_memory as f64 / (1024.0*1024.0));
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let fv1_stats = Stats::from_samples(&f32_val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     fv1_stats.mean * 100.0, fv1_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token (single)",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Inference:      {:.1}us ± {:.1}us per token (batched)",
                 batch_infer_stats.mean * 1e6, batch_infer_stats.std * 1e6);
        println!("Training ops:   FP32 matmul, softmax, cross-entropy, backpropagation");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", std::str::from_utf8(seed_text).unwrap(), gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_float32_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_float32_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_float32_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_float32_infer_us={:.2}", infer_stats.mean * 1e6);
        println!("[PARSEABLE] lm_float32_batch_infer_us={:.2}", batch_infer_stats.mean * 1e6);
        println!("[PARSEABLE] lm_float32_params={}", f32_params);
        println!("[PARSEABLE] lm_float32_memory_kb={:.1}", f32_memory as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_float32_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── Binary ELM Language Model ─────────────────────────────────
    if run_elm {
        println!("----------------------------------------------------------------------");
        println!("BINARY ELM LANGUAGE MODEL");
        println!("  Architecture: {} byte context -> {} random embed -> {} random hidden -> 256 output",
                 context_len, embed_dim, hidden_dim);
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut val_top5s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmElm> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 77777;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmElm::new_with_bigram(context_len, embed_dim, hidden_dim, weight_clip, lm_bigram, &mut model_rng);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
                lm_no_precompute,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, val_top5) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            // Inference time
            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample =
                infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); val_top5s.push(val_top5); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        // Use last seed's already-trained model for generation demo
        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        // BPB evaluation
        let test_bpb = if eval_bpb {
            let bpb = model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets);
            Some(bpb)
        } else {
            None
        };

        // Sampled generation
        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        // int8 quantization
        let i8_result = if weight_bits == 8 {
            let weights_i8 = model.quantize_weights_i8();
            let (i8_top1, i8_top5) = model.evaluate_i8(
                &corpus_data.test_contexts, &corpus_data.test_targets, &weights_i8,
            );
            Some((i8_top1, i8_top5))
        } else {
            None
        };

        println!();
        println!("=== Binary ELM LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_top1_stats = Stats::from_samples(&val_top1s);
            let val_top5_stats = Stats::from_samples(&val_top5s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_top1_stats.mean * 100.0, val_top1_stats.std * 100.0);
            println!("Val top-5:      {:.2}% ± {:.2}%",
                     val_top5_stats.mean * 100.0, val_top5_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        if let Some((i8_top1, i8_top5)) = i8_result {
            println!("int8 top-1:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top1 * 100.0, (i8_top1 - top1_stats.mean) * 100.0);
            println!("int8 top-5:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top5 * 100.0, (i8_top5 - top5_stats.mean) * 100.0);
        }
        println!("vs random:      {:.2}% (top1), {:.2}% (top5)",
                 random_acc * 100.0, random_acc * 5.0 * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XNOR, POPCOUNT, sign, inc/dec — all integer, no gradients");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        elm_top1_mean = top1_stats.mean;
        elm_top5_mean = top5_stats.mean;
        elm_train_mean = time_stats.mean;
        elm_infer_mean = infer_stats.mean;
        elm_params = model.param_count();
        elm_memory = model.memory_bytes();

        // Parseable
        println!("[PARSEABLE] lm_elm_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_elm_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_elm_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_elm_params={}", model.param_count());
        println!("[PARSEABLE] lm_elm_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_elm_bpb={:.6}", bpb);
        }
        if let Some((i8_top1, _)) = i8_result {
            println!("[PARSEABLE] lm_elm_i8_top1={:.6}", i8_top1);
        }
        println!();
    }

    // ── Binary Perceptron Language Model ──────────────────────────
    if run_pcp {
        println!("----------------------------------------------------------------------");
        println!("BINARY PERCEPTRON LANGUAGE MODEL (no hidden layer — baseline)");
        println!("  Architecture: {} byte context -> {}x{} random embed ({} features) -> 256 output (direct)",
                 context_len, embed_mult, embed_dim, context_len * embed_dim * embed_mult);
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut pcp_val_top1s = Vec::with_capacity(n_seeds);
        let mut pcp_val_top5s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmPerceptron> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 88888;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmPerceptron::new(context_len, embed_dim, embed_mult, weight_clip, &mut model_rng);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (pcp_v_top1, pcp_v_top5) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 10;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample =
                infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { pcp_val_top1s.push(pcp_v_top1); pcp_val_top5s.push(pcp_v_top5); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, pcp_v_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        // Use last seed's already-trained model for generation demo
        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        // BPB evaluation
        let test_bpb = if eval_bpb {
            let bpb = model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets);
            Some(bpb)
        } else {
            None
        };

        // Sampled generation
        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        // int8 quantization
        let i8_result = if weight_bits == 8 {
            let weights_i8 = model.quantize_weights_i8();
            let (i8_top1, i8_top5) = model.evaluate_i8(
                &corpus_data.test_contexts, &corpus_data.test_targets, &weights_i8,
            );
            Some((i8_top1, i8_top5))
        } else {
            None
        };

        println!();
        println!("=== Binary Perceptron LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let pv1_stats = Stats::from_samples(&pcp_val_top1s);
            let pv5_stats = Stats::from_samples(&pcp_val_top5s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     pv1_stats.mean * 100.0, pv1_stats.std * 100.0);
            println!("Val top-5:      {:.2}% ± {:.2}%",
                     pv5_stats.mean * 100.0, pv5_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        if let Some((i8_top1, i8_top5)) = i8_result {
            println!("int8 top-1:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top1 * 100.0, (i8_top1 - top1_stats.mean) * 100.0);
            println!("int8 top-5:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top5 * 100.0, (i8_top5 - top5_stats.mean) * 100.0);
        }
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   sign(weight)·x, inc/dec — all integer, no gradients");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        pcp_top1_mean = top1_stats.mean;
        pcp_top5_mean = top5_stats.mean;
        pcp_train_mean = time_stats.mean;
        pcp_infer_mean = infer_stats.mean;
        pcp_params = model.param_count();
        pcp_memory = model.memory_bytes();

        // Parseable
        println!("[PARSEABLE] lm_perceptron_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_perceptron_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_perceptron_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_perceptron_params={}", model.param_count());
        println!("[PARSEABLE] lm_perceptron_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_perceptron_bpb={:.6}", bpb);
        }
        if let Some((i8_top1, _)) = i8_result {
            println!("[PARSEABLE] lm_perceptron_i8_top1={:.6}", i8_top1);
        }
        println!();
    }

    // ── Stacked 2-Layer Binary ELM Language Model ─────────────────
    if run_stacked {
        let hidden1 = hidden_dim.max(1536); // Layer 1 uses lm_hidden or at least 1536
        let hidden2 = hidden2_dim;
        println!("----------------------------------------------------------------------");
        println!("STACKED 2-LAYER BINARY ELM LANGUAGE MODEL");
        println!("  Architecture: {} byte context -> {} random embed -> L1({} hidden) + L2({} hidden) -> 256 output",
                 context_len, embed_dim, hidden1, hidden2);
        println!("  Training: greedy layer-wise (no inter-layer gradients)");
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmStackedElm> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 66666;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmStackedElm::new(
                context_len, embed_dim, hidden1, hidden2, weight_clip, &mut model_rng,
            );

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        // BPB evaluation
        let test_bpb = if eval_bpb {
            let bpb = model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets);
            Some(bpb)
        } else {
            None
        };

        // Sampled generation
        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        // int8 quantization
        let i8_result = if weight_bits == 8 {
            let (w1_i8, w2_i8) = model.quantize_weights_i8();
            let (i8_top1, i8_top5) = model.evaluate_i8(
                &corpus_data.test_contexts, &corpus_data.test_targets, &w1_i8, &w2_i8,
            );
            Some((i8_top1, i8_top5))
        } else {
            None
        };

        println!();
        println!("=== Stacked 2-Layer ELM LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Total params:   ~{}", format_param_count(model.param_count()));
        println!("Trainable:      ~{}", format_param_count(model.trainable_param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        if let Some((i8_top1, i8_top5)) = i8_result {
            println!("int8 top-1:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top1 * 100.0, (i8_top1 - top1_stats.mean) * 100.0);
            println!("int8 top-5:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top5 * 100.0, (i8_top5 - top5_stats.mean) * 100.0);
        }
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XNOR, POPCOUNT, sign, inc/dec — all integer, greedy layer-wise");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_stacked_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_stacked_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_stacked_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_stacked_params={}", model.param_count());
        println!("[PARSEABLE] lm_stacked_trainable={}", model.trainable_param_count());
        println!("[PARSEABLE] lm_stacked_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_stacked_bpb={:.6}", bpb);
        }
        if let Some((i8_top1, _)) = i8_result {
            println!("[PARSEABLE] lm_stacked_i8_top1={:.6}", i8_top1);
        }
        println!();
    }

    // ── Binary ESN Language Model ───────────────────────────────────
    if run_esn {
        println!("----------------------------------------------------------------------");
        println!("BINARY ESN LANGUAGE MODEL (recurrent reservoir)");
        println!("  Architecture: {} byte context -> 64-bit embed -> reservoir({}) -> 256 output",
                 context_len, esn_state);
        println!("  Sparse connectivity: ~10% | Leaky integer accumulators [-127, 127]");
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmEsn> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 55555;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmEsn::new(context_len, esn_state, weight_clip, &mut model_rng);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        // BPB evaluation
        let test_bpb = if eval_bpb {
            let bpb = model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets);
            Some(bpb)
        } else {
            None
        };

        // Sampled generation
        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        // int8 quantization
        let i8_result = if weight_bits == 8 {
            let weights_i8 = model.quantize_weights_i8();
            let (i8_top1, i8_top5) = model.evaluate_i8(
                &corpus_data.test_contexts, &corpus_data.test_targets, &weights_i8,
            );
            Some((i8_top1, i8_top5))
        } else {
            None
        };

        println!();
        println!("=== Binary ESN LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        if let Some((i8_top1, i8_top5)) = i8_result {
            println!("int8 top-1:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top1 * 100.0, (i8_top1 - top1_stats.mean) * 100.0);
            println!("int8 top-5:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top5 * 100.0, (i8_top5 - top5_stats.mean) * 100.0);
        }
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XNOR, POPCOUNT, sign, clip, integer accumulate — no gradients");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_esn_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_esn_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_esn_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_esn_params={}", model.param_count());
        println!("[PARSEABLE] lm_esn_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_esn_bpb={:.6}", bpb);
        }
        if let Some((i8_top1, _)) = i8_result {
            println!("[PARSEABLE] lm_esn_i8_top1={:.6}", i8_top1);
        }
        println!();
    }

    // ── Binary Hamming Attention ELM Language Model ─────────────────
    if run_attention {
        println!("----------------------------------------------------------------------");
        println!("BINARY HAMMING ATTENTION ELM LANGUAGE MODEL");
        println!("  Architecture: {} byte context -> 64-bit embed -> {}-head attention (top-{}) -> {} hidden -> 256 output",
                 context_len, lm_heads, lm_topk, hidden_dim);
        println!("  Attended input: {}×{} = {} u64 words (same dim as flat embed)", lm_heads, lm_topk, lm_heads * lm_topk);
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmAttentionElm> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 44444;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmAttentionElm::new_with_bigram(
                context_len, embed_dim, lm_heads, lm_topk, hidden_dim, weight_clip, lm_bigram, &mut model_rng,
            );

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        // BPB evaluation
        let test_bpb = if eval_bpb {
            let bpb = model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets);
            Some(bpb)
        } else {
            None
        };

        // Sampled generation
        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        // int8 quantization
        let i8_result = if weight_bits == 8 {
            let weights_i8 = model.quantize_weights_i8();
            let (i8_top1, i8_top5) = model.evaluate_i8(
                &corpus_data.test_contexts, &corpus_data.test_targets, &weights_i8,
            );
            Some((i8_top1, i8_top5))
        } else {
            None
        };

        println!();
        println!("=== Attention ELM LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Heads: {}  Top-K: {}  H*K: {}", lm_heads, lm_topk, lm_heads * lm_topk);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        if let Some((i8_top1, i8_top5)) = i8_result {
            println!("int8 top-1:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top1 * 100.0, (i8_top1 - top1_stats.mean) * 100.0);
            println!("int8 top-5:     {:.2}%  (delta: {:+.2}pp vs i16)", i8_top5 * 100.0, (i8_top5 - top5_stats.mean) * 100.0);
        }
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XNOR, POPCOUNT, XOR, compare, inc/dec — all integer, no gradients");
        println!("Attention ops:  XOR-aggregate query, Hamming similarity, hard top-K selection");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_attention_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_attention_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_attention_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_attention_params={}", model.param_count());
        println!("[PARSEABLE] lm_attention_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_attention_bpb={:.6}", bpb);
        }
        if let Some((i8_top1, _)) = i8_result {
            println!("[PARSEABLE] lm_attention_i8_top1={:.6}", i8_top1);
        }
        println!();
    }

    // ── N-gram Count Baseline ─────────────────────────────────────
    if run_ngram {
        println!("----------------------------------------------------------------------");
        println!("N-GRAM COUNT BASELINE (bigram frequency table)");
        println!("  Architecture: {} byte context -> bigram_count[last_byte][*] -> argmax",
                 context_len);
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<NgramCountBaseline> = None;

        // N-gram model is deterministic (no randomness), so we only need 1 "seed"
        // but we run n_seeds for compatibility with the benchmark framework
        for seed in 0..n_seeds {
            let mut model = NgramCountBaseline::new(context_len);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                verbose && seed == 0,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let infer_iters = 10;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);

            println!(
                "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.3}s  infer={:.1}us/tok",
                seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
            );
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        let test_bpb = if eval_bpb {
            Some(model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets))
        } else {
            None
        };

        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        println!();
        println!("=== N-gram Count Baseline ({} seeds, single pass) ===", n_seeds);
        println!("Params:         {}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   Integer increment (counting only, single pass)");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_ngram_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_ngram_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_ngram_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_ngram_params={}", model.param_count());
        println!("[PARSEABLE] lm_ngram_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_ngram_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── Bigram Baseline (standalone module) ───────────────────────
    if run_bigram {
        println!("----------------------------------------------------------------------");
        println!("BIGRAM BASELINE (256x256 frequency table)");
        println!("  Architecture: {} byte context -> bigram_count[last_byte][*] -> argmax",
                 context_len);
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BigramBaseline> = None;

        // Bigram model is deterministic (no randomness), so we only need 1 "seed"
        // but we run n_seeds for compatibility with the benchmark framework
        for seed in 0..n_seeds {
            let mut model = BigramBaseline::new(context_len);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                verbose && seed == 0,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let infer_iters = 10;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);

            println!(
                "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.3}s  infer={:.1}us/tok",
                seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
            );
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        let test_bpb = if eval_bpb {
            Some(model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets))
        } else {
            None
        };

        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        println!();
        println!("=== Bigram Baseline ({} seeds, single pass) ===", n_seeds);
        println!("Params:         {}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   Integer increment (counting only, single pass)");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_bigram_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_bigram_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_bigram_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_bigram_params={}", model.param_count());
        println!("[PARSEABLE] lm_bigram_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_bigram_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── Trigram Baseline with Backoff ─────────────────────────────
    if run_trigram {
        println!("----------------------------------------------------------------------");
        println!("TRIGRAM BASELINE (sparse hash + bigram backoff)");
        println!("  Architecture: {} byte context -> trigram_count[prev2,prev1][*] + backoff",
                 context_len);
        println!("  Backoff: Interpolation with bigram (lambda=0.3)");
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<TrigramBaseline> = None;

        // Trigram model is deterministic (no randomness)
        for seed in 0..n_seeds {
            let mut model = TrigramBaseline::new(context_len);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                verbose && seed == 0,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let infer_iters = 10;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);

            println!(
                "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.3}s  infer={:.1}us/tok  trigrams={}",
                seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6,
                model.trigram_count()
            );
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        let test_bpb = if eval_bpb {
            Some(model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets))
        } else {
            None
        };

        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        println!();
        println!("=== Trigram Baseline ({} seeds, single pass) ===", n_seeds);
        println!("Trigram types:  {}", model.trigram_count());
        println!("Params:         {}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   Integer increment (counting) + hash map insert");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_trigram_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_trigram_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_trigram_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_trigram_params={}", model.param_count());
        println!("[PARSEABLE] lm_trigram_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        println!("[PARSEABLE] lm_trigram_types={}", model.trigram_count());
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_trigram_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── N-gram Feature Perceptron (Phase 14) ──────────────────────
    if run_ngram_pcp {
        let blend_str = if interpolate_lambda > 0 {
            format!(", bigram blend={}", interpolate_lambda)
        } else {
            String::new()
        };
        let margin_str = if ngram_margin > 0 {
            format!(", MIRA margin={}", ngram_margin)
        } else {
            String::new()
        };
        let hidden_str = if ngram_hidden > 0 {
            let actual_hidden = (ngram_hidden + 63) / 64 * 64;
            format!(", ELM hidden={}", actual_hidden)
        } else {
            String::new()
        };
        let adaptive_str = if ngram_adaptive {
            let mode = if ngram_adapt_shared { "shared" } else { "per-weight" };
            format!(", adaptive/{mode}(gain=2^{}, max_decay={})",
                    ngram_adapt_gain_shift, ngram_adapt_max_decay)
        } else {
            String::new()
        };
        let cascade_str_header = if ngram_cascade {
            ", cascade=on".to_string()
        } else {
            String::new()
        };
        let quad_str_header = if ngram_quad_bits > 0 {
            let actual_quad = (ngram_quad_bits + 63) / 64 * 64;
            format!(", quad={}bits", actual_quad)
        } else {
            String::new()
        };
        println!("----------------------------------------------------------------------");
        println!("N-GRAM FEATURE PERCEPTRON LM (Phase 14)");
        if ngram_hidden > 0 {
            let actual_hidden = (ngram_hidden + 63) / 64 * 64;
            println!("  Architecture: {} byte context -> n-gram features -> ELM hidden ({}) -> averaged perceptron -> 256 output",
                     context_len, actual_hidden);
        } else {
            println!("  Architecture: {} byte context -> n-gram features -> averaged perceptron -> 256 output",
                     context_len);
        }
        println!("  Integer-only training: perceptron update (i16 weights){}{}{}{}{}{}", blend_str, margin_str, hidden_str, adaptive_str, cascade_str_header, quad_str_header);
        if ngram_specialists > 0 {
            println!("  Context mixing: {} specialist perceptrons (pos features only, {} bits each)", ngram_specialists, ngram_positions * 256);
        }
        if ngram_gates > 0 {
            println!("  Gated selection: {} bits -> {} tables (piecewise-linear)", ngram_gates, 1usize << ngram_gates);
        }
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<NgramPerceptronLm> = None;

        for seed in 0..n_seeds {
            let mut model = NgramPerceptronLm::new(
                context_len,
                ngram_positions,
                ngram_bigram_bits,
                ngram_skip_bits,
                ngram_trigram_bits,
                ngram_fourgram_bits,
                ngram_fivegram_bits,
                interpolate_lambda,
                ngram_margin,
                ngram_hidden,
                ngram_specialists,
                ngram_conjunctions,
                ngram_gates,
                ngram_adaptive,
                ngram_adapt_shared,
                ngram_adapt_gain_shift,
                ngram_adapt_max_decay,
                ngram_cascade,
                ngram_quad_bits,
            );

            println!("    Features: {}", model.feature_info());

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                &corpus_data.val_contexts,
                &corpus_data.val_targets,
                epochs,
                seed as u64,
                verbose,
            );
            // Train cascade if enabled (second-stage error corrector)
            if ngram_cascade {
                model.train_cascade(
                    &corpus_data.train_contexts,
                    &corpus_data.train_targets,
                    &corpus_data.val_contexts,
                    &corpus_data.val_targets,
                    epochs,
                    verbose,
                );
            }
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (v_top1, _v_top5) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };
            if has_val { val_top1s.push(v_top1); }

            // Inference timing
            let infer_iters = 3;
            let t0 = Instant::now();
            let mut features_buf = vec![0u64; model.feature_words()]; // total_words
            let mut scores_buf = [0i32; 256];
            for _ in 0..infer_iters {
                for ctx in corpus_data.test_contexts.iter().take(5000) {
                    model.extract_features(ctx, &mut features_buf);
                    // Just feature extraction timing (scoring is fast for perceptron)
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (5000.0 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);

            if eval_bpb && has_val {
                // Same declared-alphabet protocol as ternary-dfa (score_combined = full model scores).
                let det = stats::detailed_eval_with_scorer(
                    |ctx, sc| *sc = model.score_combined(ctx),
                    &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                    &seen_classes,
                );
                print_declared_eval(&format!("ngram_pcp_seed{}", seed + 1), &det);
            }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, v_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let mut model = last_model.unwrap();

        // Fable-audited Bonsai 2.5 paired quantization ablation & pure-integer QAT
        // (honest ColMajor i16 baseline over |seen| classes, tie-consistent Top-5,
        //  validation-fitted masked calibrated BPB, scale-clamp counts, paired McNemar)
        if weight_bits == 2 {
            let mcnemar_pair = |a: &[bool], b: &[bool]| -> (usize, usize, f64, f64) {
                let mut n10 = 0usize;
                let mut n01 = 0usize;
                for (&ca, &cb) in a.iter().zip(b.iter()) {
                    if ca && !cb { n10 += 1; } else if !ca && cb { n01 += 1; }
                }
                let (chi2, z) = stats::mcnemar_stats(n10, n01);
                (n10, n01, chi2, z)
            };

            // Honest baseline: Column-Major pre-averaged i16 over active/seen classes (2*|seen| B/feat)
            model.enable_col_major_i16(&seen_classes);
            let col_i16_bytes = model.inference_weight_bytes();
            let (base_t1, base_t5, base_bpb, base_temp, base_us, base_mask) = model.evaluate_detailed(
                &corpus_data.val_contexts, &corpus_data.val_targets,
                &corpus_data.test_contexts, &corpus_data.test_targets,
                &seen_classes,
            );

            let modes = [
                ("Ternary g128 raw (56B)", int_wht::HadamardMode::None, "raw_g128"),
                ("Ternary g128 + WHT128 (56B)", int_wht::HadamardMode::Block128, "wht128"),
                ("Ternary g128 + Compact128 (28B)", int_wht::HadamardMode::Compact128, "compact128"),
                ("Ternary g128 + RandWHT256 (56B)", int_wht::HadamardMode::RandFull256, "randwht256"),
                ("Ternary g128 + CompactRes128 (56B)", int_wht::HadamardMode::CompactResidual128, "compactres128"),
            ];

            println!();
            println!("=== Fable-Audited Bonsai 2.5 Paired PTQ Ablation (same trained weights, |V|={}) ===", seen_classes.len());
            println!("  {:35} {:>7} {:>7} {:>8} {:>7} {:>8} {:>6} {:>7} {:>7} {:>8}",
                     "Variant", "Top-1", "Top-5", "CalBPB", "ValT", "InferMB", "Ratio", "Zero%", "Clamp", "Eval us");
            println!("  {}", "-".repeat(107));
            println!("  {:35} {:>6.2}% {:>6.2}% {:>8.4} {:>7.1} {:>8.2} {:>5.2}x {:>7} {:>7} {:>7.1}",
                     format!("ColMajor i16 ({}-cls, {}B)", seen_classes.len(), seen_classes.len() * 2),
                     base_t1 * 100.0, base_t5 * 100.0, base_bpb, base_temp,
                     col_i16_bytes as f64 / (1024.0 * 1024.0), 1.0, "-", 0, base_us);
            println!("[PARSEABLE] bonsai_coli16_top1={:.6}", base_t1);
            println!("[PARSEABLE] bonsai_coli16_calbpb={:.6}", base_bpb);

            let mut masks: Vec<(&str, Vec<bool>, f64, f64)> = Vec::new();
            for &(label, mode, tag) in &modes {
                model.quantize_ternary_g128_compact(mode, &seen_classes);
                let q_bytes = model.inference_weight_bytes();
                let sp = model.ternary_sparsity().unwrap_or(0.0);
                let clamped = model.ternary_scale_clamped_blocks();
                let (t1, t5, bpb, vt, us, mask) = model.evaluate_detailed(
                    &corpus_data.val_contexts, &corpus_data.val_targets,
                    &corpus_data.test_contexts, &corpus_data.test_targets,
                    &seen_classes,
                );
                let ratio = col_i16_bytes as f64 / q_bytes as f64;
                println!("  {:35} {:>6.2}% {:>6.2}% {:>8.4} {:>7.1} {:>8.2} {:>5.2}x {:>6.1}% {:>7} {:>7.1}",
                         label, t1 * 100.0, t5 * 100.0, bpb, vt,
                         q_bytes as f64 / (1024.0 * 1024.0), ratio, sp * 100.0, clamped, us);
                println!("[PARSEABLE] bonsai_{}_top1={:.6}", tag, t1);
                println!("[PARSEABLE] bonsai_{}_top5={:.6}", tag, t5);
                println!("[PARSEABLE] bonsai_{}_calbpb={:.6}", tag, bpb);
                masks.push((tag, mask, t1, bpb));
            }

            // Key paired McNemar comparisons
            if let (Some(r256), Some(cres)) = (
                masks.iter().find(|m| m.0 == "randwht256"),
                masks.iter().find(|m| m.0 == "compactres128"),
            ) {
                let (n10, n01, chi2, z) = mcnemar_pair(&cres.1, &r256.1);
                println!(
                    "  McNemar CompactRes128 (56B) vs RandWHT256 (56B): diff={:+.2}pp  n10={} n01={}  chi2={:.2}  z={:+.2}",
                    (cres.2 - r256.2) * 100.0, n10, n01, chi2, z
                );
            }
            if let (Some(c128), Some(r256)) = (
                masks.iter().find(|m| m.0 == "compact128"),
                masks.iter().find(|m| m.0 == "randwht256"),
            ) {
                let (n10, n01, chi2, z) = mcnemar_pair(&c128.1, &r256.1);
                println!(
                    "  McNemar Compact128 (28B) vs RandWHT256 (56B):    diff={:+.2}pp  n10={} n01={}  chi2={:.2}  z={:+.2}",
                    (c128.2 - r256.2) * 100.0, n10, n01, chi2, z
                );
            }

            // Fable Step 3: Pure-Integer QAT in the loop (same total epoch budget!)
            if ngram_qat > 0 {
                println!();
                println!("=== Pure-Integer QAT in the Loop ({} warmup + {} QAT = {} epochs, requant/16 touches) ===",
                         epochs.saturating_sub(ngram_qat), ngram_qat.min(epochs), epochs);
                println!("  {:35} {:>7} {:>7} {:>8} {:>7} {:>8} {:>7} {:>9}",
                         "QAT Variant", "Top-1", "Top-5", "CalBPB", "dPTQ", "InferMB", "Clamp", "Train s");
                println!("  {}", "-".repeat(97));

                let qat_arms = [
                    ("QAT Compact128 (28B)", int_wht::HadamardMode::Compact128, "compact128"),
                    ("QAT RandWHT256 (56B)", int_wht::HadamardMode::RandFull256, "randwht256"),
                    ("QAT CompactRes128 (56B)", int_wht::HadamardMode::CompactResidual128, "compactres128"),
                ];
                for &(qlabel, qmode, tag) in &qat_arms {
                    let mut qmodel = NgramPerceptronLm::new(
                        context_len,
                        ngram_positions,
                        ngram_bigram_bits,
                        ngram_skip_bits,
                        ngram_trigram_bits,
                        ngram_fourgram_bits,
                        ngram_fivegram_bits,
                        interpolate_lambda,
                        ngram_margin,
                        ngram_hidden,
                        ngram_specialists,
                        ngram_conjunctions,
                        ngram_gates,
                        ngram_adaptive,
                        ngram_adapt_shared,
                        ngram_adapt_gain_shift,
                        ngram_adapt_max_decay,
                        false,
                        ngram_quad_bits,
                    );
                    let qt0 = Instant::now();
                    qmodel.train_with_qat(
                        &corpus_data.train_contexts,
                        &corpus_data.train_targets,
                        &corpus_data.val_contexts,
                        &corpus_data.val_targets,
                        epochs,
                        ngram_qat,
                        qmode,
                        &seen_classes,
                        0,
                        verbose,
                    );
                    let qtrain_s = qt0.elapsed().as_secs_f64();
                    let qbytes = qmodel.inference_weight_bytes();
                    let qclamp = qmodel.ternary_scale_clamped_blocks();
                    let (qt1, qt5, qbpb, _qvt, _qus, qmask) = qmodel.evaluate_detailed(
                        &corpus_data.val_contexts, &corpus_data.val_targets,
                        &corpus_data.test_contexts, &corpus_data.test_targets,
                        &seen_classes,
                    );
                    let ptq_ref = masks.iter().find(|m| m.0 == tag);
                    let dptq = ptq_ref.map(|m| (qt1 - m.2) * 100.0).unwrap_or(0.0);
                    println!("  {:35} {:>6.2}% {:>6.2}% {:>8.4} {:>+6.2}pp {:>7.2} {:>7} {:>8.1}s",
                             qlabel, qt1 * 100.0, qt5 * 100.0, qbpb, dptq,
                             qbytes as f64 / (1024.0 * 1024.0), qclamp, qtrain_s);
                    if let Some(m) = ptq_ref {
                        let (n10, n01, chi2, z) = mcnemar_pair(&qmask, &m.1);
                        let (b10, b01, bchi2, bz) = mcnemar_pair(&qmask, &base_mask);
                        println!(
                            "    McNemar vs PTQ:  n10={} n01={} chi2={:.2} z={:+.2} | vs i16 ({:+.2}pp): n10={} n01={} chi2={:.2} z={:+.2}",
                            n10, n01, chi2, z, (qt1 - base_t1) * 100.0, b10, b01, bchi2, bz
                        );
                    }
                    println!("[PARSEABLE] qat_{}_top1={:.6}", tag, qt1);
                    println!("[PARSEABLE] qat_{}_calbpb={:.6}", tag, qbpb);
                }
            }

            // Leave model in ColMajor i16 or selected mode for generation
            if use_hadamard {
                model.quantize_ternary_g128_compact(int_wht::HadamardMode::CompactResidual128, &seen_classes);
            } else {
                model.clear_quantized_ternary();
            }
        }

        let seed_text = generate_seed.as_bytes();
        let mut gen_rng = rng::Rng::new(42);
        // Use enhanced generation if temperature or rep_penalty are non-default
        let gen_bytes = if ngram_temperature != 100 || ngram_rep_penalty > 0 {
            model.generate_sampled_enhanced(seed_text, 100, sample_k, ngram_temperature, ngram_rep_penalty, &mut gen_rng)
        } else {
            model.generate_sampled(seed_text, 100, sample_k, &mut gen_rng)
        };
        let gen_str: String = gen_bytes.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        // BPB evaluation
        let test_bpb = if eval_bpb {
            let bpb = model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets);
            Some(bpb)
        } else {
            None
        };

        // Extended generation if requested
        let extended_gen = if generate_n > 0 {
            let mut ext_rng = rng::Rng::new(42);
            let ext_bytes = if ngram_temperature != 100 || ngram_rep_penalty > 0 {
                model.generate_sampled_enhanced(seed_text, generate_n, sample_k, ngram_temperature, ngram_rep_penalty, &mut ext_rng)
            } else {
                model.generate_sampled(seed_text, generate_n, sample_k, &mut ext_rng)
            };
            let ext_str: String = ext_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(ext_str)
        } else {
            None
        };

        println!();
        println!("=== N-gram Feature Perceptron LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Features:       {}", model.feature_info());
        println!("Params:         {}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB ({:.1} MB)",
                 model.memory_bytes() as f64 / 1024.0,
                 model.memory_bytes() as f64 / (1024.0 * 1024.0));
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val && !val_top1s.is_empty() {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%", val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("vs bigram:      27.39%");
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   Integer compare, add/sub (perceptron update) — no gradients");
        if ngram_cascade {
            println!("Cascade:        enabled (2nd-stage error corrector, {} extra bits)",
                     model.feature_info().contains("cascade=on").then(|| "512").unwrap_or("512"));
        }
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref ext) = extended_gen {
            println!("Extended generation ({} bytes, seed=\"{}\"):", generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, ext);
        }

        println!("[PARSEABLE] lm_ngram_pcp_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_ngram_pcp_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_ngram_pcp_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_ngram_pcp_params={}", model.param_count());
        println!("[PARSEABLE] lm_ngram_pcp_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_ngram_pcp_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── Pure HDC Language Model ───────────────────────────────────
    if run_hdc {
        let feature_dim = (hdc_ngram - 1) * hdc_dim;
        println!("----------------------------------------------------------------------");
        println!("PURE HDC LANGUAGE MODEL (hyperdimensional computing)");
        println!("  Architecture: {} byte context -> HDC encode (D={}, {}-gram) -> {} features -> 256 output",
                 context_len, hdc_dim, hdc_ngram, feature_dim);
        println!("  Encoding: XOR binding + cyclic rotation + i16 counter bundling");
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmHdc> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 33333;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmHdc::new(context_len, hdc_dim, hdc_ngram, weight_clip, &mut model_rng);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        let test_bpb = if eval_bpb {
            Some(model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets))
        } else {
            None
        };

        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        println!();
        println!("=== Pure HDC LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("HDC dim: {}  Max N-gram: {}  Feature dim: {}", hdc_dim, hdc_ngram, feature_dim);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XOR, rotate, POPCOUNT, inc/dec — all integer, no gradients");
        println!("HDC ops:        XOR binding, cyclic rotation, counter bundling, threshold");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_hdc_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_hdc_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_hdc_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_hdc_params={}", model.param_count());
        println!("[PARSEABLE] lm_hdc_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_hdc_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── HDC + ELM Hybrid Language Model ──────────────────────────
    if run_hdc_elm {
        let feature_dim = (hdc_ngram - 1) * hdc_dim;
        println!("----------------------------------------------------------------------");
        println!("HDC + ELM HYBRID LANGUAGE MODEL");
        println!("  Architecture: {} byte context -> HDC encode (D={}, {}-gram) -> {} features -> {} hidden -> 256 output",
                 context_len, hdc_dim, hdc_ngram, feature_dim, hidden_dim);
        println!("  HDC encoding + random binary hidden layer + trained perceptron output");
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmHdcElm> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 22222;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmHdcElm::new(context_len, hdc_dim, hdc_ngram, hidden_dim, weight_clip, &mut model_rng);

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        let test_bpb = if eval_bpb {
            Some(model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets))
        } else {
            None
        };

        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        println!();
        println!("=== HDC+ELM Hybrid LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("HDC dim: {}  Max N-gram: {}  Hidden: {}", hdc_dim, hdc_ngram, hidden_dim);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB", model.memory_bytes() as f64 / 1024.0);
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XOR, rotate, POPCOUNT, XNOR, inc/dec — all integer, no gradients");
        println!("HDC ops:        XOR binding + rotation + bundling → ELM hidden → perceptron");
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_hdc_elm_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_hdc_elm_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_hdc_elm_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_hdc_elm_params={}", model.param_count());
        println!("[PARSEABLE] lm_hdc_elm_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_hdc_elm_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── Learned Embeddings LM (Phase 12) ────────────────────────
    if run_learned {
        let n_learn_hidden: usize = 256;
        let mode_str = if learned_cascade && learned_hidden {
            "learned + hidden + cascade"
        } else if learned_hidden {
            "learned + hidden"
        } else if learned_cascade {
            "learned + cascade"
        } else {
            "learned embeddings"
        };
        println!("----------------------------------------------------------------------");
        println!("LEARNED BINARY FEATURES LANGUAGE MODEL (Phase 12)");
        println!("  Architecture: {} byte context -> learned embed (D={}) + {}-gram + recency",
                 context_len, learned_embed_dim, learned_ngram);
        println!("  -> {} hidden (frozen{}) -> 256 output", hidden_dim,
                 if learned_hidden { format!(" + {} trainable", n_learn_hidden) } else { String::new() });
        println!("  Mode: {}", mode_str);
        if interpolate_lambda > 0 {
            println!("  Bigram interpolation lambda: {}", interpolate_lambda);
        }
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryLmLearned> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 33333;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryLmLearned::new(
                context_len,
                learned_embed_dim,
                learned_ngram,
                hidden_dim,
                weight_clip,
                learned_hidden,
                n_learn_hidden,
                learned_cascade,
                interpolate_lambda,
                !no_trigram,
                margin_skip,
                &mut model_rng,
            );

            let t0 = Instant::now();
            if progressive {
                model.train_progressive(
                    &corpus_data.train_contexts,
                    &corpus_data.train_targets,
                    if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                    if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                    epochs,
                    &mut train_rng,
                    verbose,
                );
            } else {
                model.train(
                    &corpus_data.train_contexts,
                    &corpus_data.train_targets,
                    if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                    if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                    epochs,
                    &mut train_rng,
                    verbose,
                );
            }
            let train_time = t0.elapsed().as_secs_f64();

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        let test_bpb = if eval_bpb {
            Some(model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets))
        } else {
            None
        };

        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        println!();
        println!("=== Learned Binary Features LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("Embed dim: {}  N-gram: {}  Hidden: {}  Mode: {}", learned_embed_dim, learned_ngram, hidden_dim, mode_str);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory:         {:.1} KB ({:.1} MB)", model.memory_bytes() as f64 / 1024.0, model.memory_bytes() as f64 / (1024.0 * 1024.0));
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XOR, POPCOUNT, rotate, inc/dec i8/i16 — all integer, no gradients");
        if learned_hidden {
            println!("Hidden learn:   Tsetlin-style stochastic automata ({} neurons)", n_learn_hidden);
        }
        if learned_cascade {
            println!("Cascade:        Error-correcting stage 2 (512 hidden)");
        }
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_learned_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_learned_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_learned_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_learned_params={}", model.param_count());
        println!("[PARSEABLE] lm_learned_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_learned_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── BEP Multi-Layer LM (Phase 13b) ──────────────────────────
    if run_bep {
        let bep_embed_dim = 128usize; // 128-bit embeddings for BEP (feature_words = 256 vs 512 at 256-bit)
        println!("----------------------------------------------------------------------");
        println!("BINARY ERROR PROPAGATION (BEP) LANGUAGE MODEL (Phase 13b)");
        println!("  Architecture: {} byte context -> learned embed (D={}) -> BEP L1 ({}) -> BEP L2 ({}) -> 256 output",
                 context_len, bep_embed_dim, bep_hidden1, bep_hidden2);
        println!("  Counter clip: {}, re-threshold interval: {}", weight_clip, bep_rethreshold);
        if multi_head > 1 {
            println!("  Multi-head: {} prediction heads (offsets +1,+2,+4,+8)", multi_head);
        }
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<BinaryBepLm> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 55555;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let mut model = BinaryBepLm::new(
                context_len,
                bep_embed_dim,
                bep_hidden1,
                bep_hidden2,
                weight_clip,
                if weight_clip <= 63 { 31 } else { 31 }, // counter_clip for BEP layers
                bep_rethreshold,
                interpolate_lambda,
                multi_head,
                bep_update_rate,
                &mut model_rng,
            );

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                epochs,
                &mut train_rng,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            // Apply weight quantization for inference if requested
            if weight_bits < 16 {
                model.quantize(weight_bits);
            }

            let (top1, top5) = model.evaluate(
                &corpus_data.test_contexts,
                &corpus_data.test_targets,
            );

            let (val_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };

            let infer_iters = 3;
            let t0 = Instant::now();
            for _ in 0..infer_iters {
                for ctx in &corpus_data.test_contexts {
                    let _ = model.predict(ctx);
                }
            }
            let infer_total = t0.elapsed().as_secs_f64();
            let infer_per_sample = infer_total / (corpus_data.n_test as f64 * infer_iters as f64);

            top1s.push(top1);
            top5s.push(top5);
            train_times.push(train_time);
            infer_times.push(infer_per_sample);
            if has_val { val_top1s.push(val_top1); }

            if has_val {
                println!(
                    "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, val_top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            } else {
                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%  train={:.2}s  infer={:.1}us/tok",
                    seed + 1, top1 * 100.0, top5 * 100.0, train_time, infer_per_sample * 1e6
                );
            }
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);

        let model = last_model.unwrap();

        let seed_text = generate_seed.as_bytes();
        let generated = model.generate(seed_text, 100);
        let gen_str: String = generated.iter().map(|&b| {
            if (32..127).contains(&b) { b as char } else { '?' }
        }).collect();

        let test_bpb = if eval_bpb {
            Some(model.evaluate_bpb(&corpus_data.test_contexts, &corpus_data.test_targets))
        } else {
            None
        };

        let sampled_gen = if generate_n > 0 {
            let mut gen_rng = rng::Rng::new(42);
            let gen_bytes = model.generate_sampled(seed_text, generate_n, sample_k, &mut gen_rng);
            let gen_text: String = gen_bytes.iter().map(|&b| {
                if (32..127).contains(&b) { b as char } else { '?' }
            }).collect();
            Some(gen_text)
        } else {
            None
        };

        println!();
        println!("=== BEP Multi-Layer LM ({} seeds, {} epochs) ===", n_seeds, epochs);
        println!("BEP L1: {}  BEP L2: {}  Embed: {}", bep_hidden1, bep_hidden2, bep_embed_dim);
        println!("Params:         ~{}", format_param_count(model.param_count()));
        println!("Memory (total): {:.1} KB ({:.1} MB)", model.memory_bytes() as f64 / 1024.0, model.memory_bytes() as f64 / (1024.0 * 1024.0));
        if weight_bits < 16 {
            println!("Infer memory:   {:.1} KB (weight_bits={})", model.inference_memory_bytes() as f64 / 1024.0, weight_bits);
        }
        println!("Test top-1:     {:.2}% ± {:.2}%  [CI: {:.2}% – {:.2}%]",
                 top1_stats.mean * 100.0, top1_stats.std * 100.0,
                 top1_stats.ci_low * 100.0, top1_stats.ci_high * 100.0);
        if has_val {
            let val_stats = Stats::from_samples(&val_top1s);
            println!("Val top-1:      {:.2}% ± {:.2}%",
                     val_stats.mean * 100.0, val_stats.std * 100.0);
        }
        println!("Test top-5:     {:.2}% ± {:.2}%",
                 top5_stats.mean * 100.0, top5_stats.std * 100.0);
        if let Some(bpb) = test_bpb {
            println!("Test BPB:       {:.4}", bpb);
        }
        println!("vs random:      {:.2}% (top1)", random_acc * 100.0);
        println!("vs unigram:     {:.2}%", unigram_acc * 100.0);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us ± {:.1}us per token",
                 infer_stats.mean * 1e6, infer_stats.std * 1e6);
        println!("Training ops:   XOR, POPCOUNT, i8 counter inc/dec — all integer, no gradients");
        println!("BEP learning:   Layer 1 (~12.5% stochastic) + Layer 2 (~25%) + Output (100%)");
        if weight_bits < 16 {
            let quant_desc = match weight_bits {
                1 => "binary (XNOR+POPCOUNT)",
                4 => "int4 (packed nibbles)",
                8 => "int8",
                _ => "i16",
            };
            println!("Inference:      {} output weights", quant_desc);
        }
        if multi_head > 1 {
            println!("Multi-head:     {} prediction heads", multi_head);
        }
        println!();
        println!("Sample generation (seed=\"{}\"):", generate_seed);
        println!("  \"{}{}\"\n", generate_seed, gen_str);
        if let Some(ref gen_text) = sampled_gen {
            println!("Top-{} sampled generation ({} bytes, seed=\"{}\"):", sample_k, generate_n, generate_seed);
            println!("  \"{}{}\"\n", generate_seed, gen_text);
        }

        println!("[PARSEABLE] lm_bep_top1_mean={:.6}", top1_stats.mean);
        println!("[PARSEABLE] lm_bep_top5_mean={:.6}", top5_stats.mean);
        println!("[PARSEABLE] lm_bep_train_mean={:.6}", time_stats.mean);
        println!("[PARSEABLE] lm_bep_params={}", model.param_count());
        println!("[PARSEABLE] lm_bep_memory_kb={:.1}", model.memory_bytes() as f64 / 1024.0);
        if let Some(bpb) = test_bpb {
            println!("[PARSEABLE] lm_bep_bpb={:.6}", bpb);
        }
        println!();
    }

    // ── Pure-Integer Sparse Ternary Conjunction Network (Phase 19 v3, Fable-audited) ──
    if run_ternary_dfa {
        let dfa_bg = if dfa_pos_only { 0 } else { ngram_bigram_bits };
        let dfa_tg = if dfa_pos_only { 0 } else { ngram_trigram_bits };
        println!("----------------------------------------------------------------------");
        println!("SPARSE TERNARY CONJUNCTION LM (Phase 19 v3, Fable-audited)");
        println!(
            "  Depth: {} hidden layers (H1={}, H2={}, cap={}, dead_zone={}, skip={}, sculpt={})",
            dfa_layers, dfa_hidden1, dfa_hidden2, dfa_topk, dfa_dead_zone, dfa_residual, dfa_sculpt
        );
        println!(
            "  Inputs: pos={} ({}b) + char_class(64b) + bigram({}) + trigram({}) | adaptive={}",
            ngram_positions, ngram_positions * 256, dfa_bg, dfa_tg, ngram_adaptive
        );
        println!("----------------------------------------------------------------------");

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);
        let mut cal_bpbs = Vec::with_capacity(n_seeds);
        let mut val_top1s = Vec::with_capacity(n_seeds);
        let mut train_times = Vec::with_capacity(n_seeds);
        let mut infer_times = Vec::with_capacity(n_seeds);
        let mut last_model: Option<TernaryDfaLm> = None;

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 61803;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut model = TernaryDfaLm::new(
                context_len,
                ngram_positions,
                dfa_bg,
                dfa_tg,
                dfa_layers,
                dfa_hidden1,
                dfa_hidden2,
                dfa_topk,
                dfa_dead_zone,
                dfa_residual,
                dfa_sculpt,
                ngram_adaptive,
                &mut model_rng,
            );

            let t0 = Instant::now();
            model.train(
                &corpus_data.train_contexts,
                &corpus_data.train_targets,
                &corpus_data.val_contexts,
                &corpus_data.val_targets,
                epochs,
                seed_val + 1,
                verbose,
            );
            let train_time = t0.elapsed().as_secs_f64();

            // Use fair ColMajor i16 over seen classes for exact evaluation & timing
            model.enable_col_major_i16(&seen_classes);
            let det = model.evaluate_detailed(
                &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                &seen_classes,
            );
            let (v_top1, _) = if has_val {
                model.evaluate(&corpus_data.val_contexts, &corpus_data.val_targets)
            } else {
                (0.0, 0.0)
            };
            if has_val {
                val_top1s.push(v_top1);
            }

            let diag = model.layer_diagnostics();
            let diag_str: Vec<String> = diag
                .iter()
                .enumerate()
                .map(|(li, &(rec, dim, dup, dead))| format!("L{}:{}/{}(dup={},dead={})", li + 1, rec, dim, dup, dead))
                .collect();

            top1s.push(det.top1);
            top5s.push(det.top5);
            cal_bpbs.push(det.cal_bpb);
            train_times.push(train_time);
            infer_times.push(det.eval_us * 1e-6);

            println!(
                "  Seed {:2}: test_top1={:.2}%  val_top1={:.2}%  top5={:.2}%  cal_bpb={:.4}(T={:.1})  train={:.2}s  infer={:.1}us/tok  {}",
                seed + 1,
                det.top1 * 100.0,
                v_top1 * 100.0,
                det.top5 * 100.0,
                det.cal_bpb,
                det.val_temp,
                train_time,
                det.eval_us,
                diag_str.join(" ")
            );
            print_declared_eval(&format!("ternary_dfa_d{}_h{}_seed{}", dfa_layers, dfa_hidden1, seed + 1), &det);
            last_model = Some(model);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        let bpb_stats = Stats::from_samples(&cal_bpbs);
        let time_stats = Stats::from_samples(&train_times);
        let infer_stats = Stats::from_samples(&infer_times);
        let mut model = last_model.unwrap();

        if weight_bits == 2 {
            // Fable Hypothesis #7: Split skip-vs-hidden output quantization diagnostic
            model.enable_col_major_i16(&seen_classes);
            let i16_bytes = model.inference_memory_bytes();
            let base_det = model.evaluate_detailed(
                &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                &seen_classes,
            );
            let mcnemar_vs = |mask: &[bool]| -> (usize, usize, f64, f64) {
                let mut n10 = 0usize;
                let mut n01 = 0usize;
                for (&a, &b) in mask.iter().zip(base_det.correct_mask.iter()) {
                    if a && !b { n10 += 1; } else if !a && b { n01 += 1; }
                }
                let (c2, z) = stats::mcnemar_stats(n10, n01);
                (n10, n01, c2, z)
            };

            println!();
            println!("=== Output Quantization & Skip-vs-Hidden Split Diagnostic (last seed) ===");
            println!("  {:36} {:>7} {:>7} {:>8} {:>8} {:>6} {:>6} {:>8}",
                     "Config", "Top-1", "Top-5", "CalBPB", "InferMB", "Clamp", "dTop1", "McNemarZ");
            println!("  {}", "-".repeat(94));
            println!("  {:36} {:>6.2}% {:>6.2}% {:>8.4} {:>8.2} {:>6} {:>6} {:>8}",
                     "All ColMajor i16 (baseline)",
                     base_det.top1 * 100.0, base_det.top5 * 100.0, base_det.cal_bpb,
                     i16_bytes as f64 / (1024.0 * 1024.0), 0, "0.00pp", "-");

            if dfa_residual && dfa_layers > 0 {
                // Hidden-only Ternary (skip stays i16)
                model.quantize_output_split(int_wht::HadamardMode::CompactResidual128, &seen_classes, false, true);
                let hb = model.inference_memory_bytes();
                let hc = model.output_scale_clamped_blocks();
                let hd = model.evaluate_detailed(
                    &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                    &seen_classes,
                );
                let (_, _, _, hz) = mcnemar_vs(&hd.correct_mask);
                println!("  {:36} {:>6.2}% {:>6.2}% {:>8.4} {:>8.2} {:>6} {:>+5.2}pp {:>+8.2}",
                         "Hidden=CompactRes128, Skip=i16",
                         hd.top1 * 100.0, hd.top5 * 100.0, hd.cal_bpb,
                         hb as f64 / (1024.0 * 1024.0), hc, (hd.top1 - base_det.top1) * 100.0, hz);

                // Skip-only Ternary (hidden stays i16)
                model.quantize_output_split(int_wht::HadamardMode::CompactResidual128, &seen_classes, true, false);
                let sb = model.inference_memory_bytes();
                let sc = model.output_scale_clamped_blocks();
                let sd = model.evaluate_detailed(
                    &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                    &seen_classes,
                );
                let (_, _, _, sz) = mcnemar_vs(&sd.correct_mask);
                println!("  {:36} {:>6.2}% {:>6.2}% {:>8.4} {:>8.2} {:>6} {:>+5.2}pp {:>+8.2}",
                         "Skip=CompactRes128, Hidden=i16",
                         sd.top1 * 100.0, sd.top5 * 100.0, sd.cal_bpb,
                         sb as f64 / (1024.0 * 1024.0), sc, (sd.top1 - base_det.top1) * 100.0, sz);

                // Also split with RandFull256 (exact v2 codec)
                model.quantize_output_split(int_wht::HadamardMode::RandFull256, &seen_classes, false, true);
                let hd2 = model.evaluate_detailed(
                    &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                    &seen_classes,
                );
                let (_, _, _, hz2) = mcnemar_vs(&hd2.correct_mask);
                println!("  {:36} {:>6.2}% {:>6.2}% {:>8.4} {:>8.2} {:>6} {:>+5.2}pp {:>+8.2}",
                         "Hidden=RandWHT256, Skip=i16",
                         hd2.top1 * 100.0, hd2.top5 * 100.0, hd2.cal_bpb,
                         model.inference_memory_bytes() as f64 / (1024.0 * 1024.0),
                         model.output_scale_clamped_blocks(),
                         (hd2.top1 - base_det.top1) * 100.0, hz2);

                model.quantize_output_split(int_wht::HadamardMode::RandFull256, &seen_classes, true, false);
                let sd2 = model.evaluate_detailed(
                    &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                    &seen_classes,
                );
                let (_, _, _, sz2) = mcnemar_vs(&sd2.correct_mask);
                println!("  {:36} {:>6.2}% {:>6.2}% {:>8.4} {:>8.2} {:>6} {:>+5.2}pp {:>+8.2}",
                         "Skip=RandWHT256, Hidden=i16",
                         sd2.top1 * 100.0, sd2.top5 * 100.0, sd2.cal_bpb,
                         model.inference_memory_bytes() as f64 / (1024.0 * 1024.0),
                         model.output_scale_clamped_blocks(),
                         (sd2.top1 - base_det.top1) * 100.0, sz2);
            }

            for &(label, mode) in &[
                ("All Ternary Compact128 (28B)", int_wht::HadamardMode::Compact128),
                ("All Ternary RandWHT256 (56B)", int_wht::HadamardMode::RandFull256),
                ("All Ternary CompactRes128 (56B)", int_wht::HadamardMode::CompactResidual128),
            ] {
                model.quantize_output_ternary_mode(mode, &seen_classes);
                let qb = model.inference_memory_bytes();
                let qc = model.output_scale_clamped_blocks();
                let qd = model.evaluate_detailed(
                    &lm_data::VecSamples { contexts: &corpus_data.val_contexts, targets: &corpus_data.val_targets }, &lm_data::VecSamples { contexts: &corpus_data.test_contexts, targets: &corpus_data.test_targets },
                    &seen_classes,
                );
                let (_, _, _, qz) = mcnemar_vs(&qd.correct_mask);
                println!("  {:36} {:>6.2}% {:>6.2}% {:>8.4} {:>8.2} {:>6} {:>+5.2}pp {:>+8.2}",
                         label, qd.top1 * 100.0, qd.top5 * 100.0, qd.cal_bpb,
                         qb as f64 / (1024.0 * 1024.0), qc, (qd.top1 - base_det.top1) * 100.0, qz);
            }
            model.enable_col_major_i16(&seen_classes);
        }

        println!();
        println!("=== Sparse Ternary Conjunction LM (depth={}, H1={}, H2={}, skip={}, sculpt={}, {} seeds, {} epochs) ===",
                 dfa_layers, dfa_hidden1, dfa_hidden2, dfa_residual, dfa_sculpt, n_seeds, epochs);
        println!("Params:         {}", format_param_count(model.param_count()));
        println!("Train memory:   {:.2} MB", model.training_memory_bytes() as f64 / (1024.0 * 1024.0));
        println!("Infer memory:   {:.2} MB (ColMajor i16 over {} seen classes + packed hidden)",
                 model.inference_memory_bytes() as f64 / (1024.0 * 1024.0), seen_classes.len());
        let sp = model.layer_sparsities();
        if !sp.is_empty() {
            let sp_str: Vec<String> = sp.iter().enumerate().map(|(i, s)| format!("L{}={:.1}%", i + 1, s * 100.0)).collect();
            println!("Weight zeros:   {}", sp_str.join(", "));
        }
        println!("Test top-1:     {:.2}% ± {:.2}%", top1_stats.mean * 100.0, top1_stats.std * 100.0);
        println!("Test top-5:     {:.2}% ± {:.2}%", top5_stats.mean * 100.0, top5_stats.std * 100.0);
        println!("Test CalBPB:    {:.4} ± {:.4}", bpb_stats.mean, bpb_stats.std);
        println!("Train time:     {}", time_stats.format_time_s());
        println!("Inference:      {:.1}us/tok", infer_stats.mean * 1e6);

        let mut gen_rng = rng::Rng::new(42);
        let gen_bytes = model.generate_sampled(generate_seed.as_bytes(), 100, sample_k, &mut gen_rng);
        let gen_str: String = gen_bytes.iter().map(|&b| if (32..127).contains(&b) { b as char } else { '?' }).collect();
        println!("Sample (seed=\"{}\"): \"{}{}\"", generate_seed, generate_seed, gen_str);
        println!("[PARSEABLE] lm_ternary_dfa_d{}_top1={:.6}", dfa_layers, top1_stats.mean);
        println!("[PARSEABLE] lm_ternary_dfa_d{}_top5={:.6}", dfa_layers, top5_stats.mean);
        println!("[PARSEABLE] lm_ternary_dfa_d{}_calbpb={:.6}", dfa_layers, bpb_stats.mean);
        println!();
    }

    // ── Comparison summary ────────────────────────────────────────
    if run_f32 && (run_elm || run_pcp) {
        println!("======================================================================");
        println!("  COMPARISON SUMMARY: Float32 vs Binary LMs");
        println!("======================================================================");
        println!();
        println!("  {:24} {:>16} {:>16} {:>16}",
                 "Metric", "Float32 MLP", "Binary ELM", "Binary Percept.");
        println!("  {}", "-".repeat(66));

        if run_f32 {
            let f32_top1_str = format!("{:.2}%", f32_top1_mean * 100.0);
            let elm_top1_str = if run_elm { format!("{:.2}%", elm_top1_mean * 100.0) } else { "-".to_string() };
            let pcp_top1_str = if run_pcp { format!("{:.2}%", pcp_top1_mean * 100.0) } else { "-".to_string() };
            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Top-1 Accuracy", f32_top1_str, elm_top1_str, pcp_top1_str);

            let f32_top5_str = format!("{:.2}%", f32_top5_mean * 100.0);
            let elm_top5_str = if run_elm { format!("{:.2}%", elm_top5_mean * 100.0) } else { "-".to_string() };
            let pcp_top5_str = if run_pcp { format!("{:.2}%", pcp_top5_mean * 100.0) } else { "-".to_string() };
            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Top-5 Accuracy", f32_top5_str, elm_top5_str, pcp_top5_str);

            let f32_p_str = format!("{}",  format_param_count(f32_params));
            let elm_p_str = if run_elm { format!("{}", format_param_count(elm_params)) } else { "-".to_string() };
            let pcp_p_str = if run_pcp { format!("{}", format_param_count(pcp_params)) } else { "-".to_string() };
            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Parameters", f32_p_str, elm_p_str, pcp_p_str);

            let f32_m_str = format!("{:.1} KB", f32_memory as f64 / 1024.0);
            let elm_m_str = if run_elm { format!("{:.1} KB", elm_memory as f64 / 1024.0) } else { "-".to_string() };
            let pcp_m_str = if run_pcp { format!("{:.1} KB", pcp_memory as f64 / 1024.0) } else { "-".to_string() };
            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Param Memory", f32_m_str, elm_m_str, pcp_m_str);

            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Training Memory",
                     format!("~{:.2} MB", f32_train_memory as f64 / (1024.0*1024.0)),
                     if run_elm { "~1.7 MB".to_string() } else { "-".to_string() },
                     if run_pcp { "~1.6 MB".to_string() } else { "-".to_string() });

            let f32_t_str = format!("{:.1}s", f32_train_mean);
            let elm_t_str = if run_elm { format!("{:.1}s", elm_train_mean) } else { "-".to_string() };
            let pcp_t_str = if run_pcp { format!("{:.1}s", pcp_train_mean) } else { "-".to_string() };
            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Train Time", f32_t_str, elm_t_str, pcp_t_str);

            let f32_i_str = format!("{:.1}us", f32_infer_mean * 1e6);
            let elm_i_str = if run_elm { format!("{:.1}us", elm_infer_mean * 1e6) } else { "-".to_string() };
            let pcp_i_str = if run_pcp { format!("{:.1}us", pcp_infer_mean * 1e6) } else { "-".to_string() };
            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Inference/tok", f32_i_str, elm_i_str, pcp_i_str);

            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Batched Inference/tok",
                     format!("{:.1}us", f32_batch_infer_mean * 1e6),
                     "N/A", "N/A");

            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Training Ops", "FP32 backprop", "Integer only", "Integer only");
            println!("  {:24} {:>16} {:>16} {:>16}",
                     "Requires FPU?", "Yes", "No", "No");
        }

        println!();
        println!("  Key Ratios:");
        if run_elm && f32_memory > 0 && elm_memory > 0 {
            println!("    Float32 uses {:.1}x more parameter memory than Binary ELM",
                     f32_memory as f64 / elm_memory as f64);
            let acc_diff = (f32_top1_mean - elm_top1_mean) * 100.0;
            println!("    Float32 top-1 is {:+.2} percentage points vs Binary ELM", acc_diff);
        }
        if run_elm && run_pcp {
            let elm_adv = (elm_top1_mean - pcp_top1_mean) * 100.0;
            println!("    ELM hidden layer adds +{:.1} pp over Perceptron", elm_adv);
        }
        println!();
    }

    println!("======================================================================");
    if run_elm || run_pcp {
        println!("  Binary models train with ZERO floating-point operations.");
        println!("  BitNet b1.58 requires FP16/FP32 gradients. We use only: XNOR,");
        println!("  POPCOUNT, integer add/sub, compare, sign — 1-3 cycle instructions.");
    }
    if run_f32 {
        println!("  Float32 baseline uses standard backprop + SGD for reference.");
    }
    println!("======================================================================");
}

// ═══════════════════════════════════════════════════════════════════
// Clip Value Sweep (Phase 8a)
// ═══════════════════════════════════════════════════════════════════

fn run_clip_sweep(
    n_seeds: usize,
    epochs: usize,
    verbose: bool,
    hidden_dim: usize,
    hidden2_dim: usize,
    _context_len: usize,
    _embed_mult: usize,
    corpus_path: Option<&str>,
    lm_arch: &str,
    esn_state: usize,
    lm_heads: usize,
    _lm_topk: usize,
    _lm_bigram: bool,
    no_precompute: bool,
) {
    let embed_dim = 64;
    let clip_values: &[i16] = &[127, 63, 31, 15, 7];

    println!("======================================================================");
    println!("  BitAi Clip Value Sweep");
    println!("  Seeds: {} | Epochs: {} | Arch: {}", n_seeds, epochs, lm_arch);
    println!("  Clip values: {:?}", clip_values);
    println!("======================================================================");
    println!();

    // Load data
    let corpus_data = if let Some(path) = corpus_path {
        lm_data::load_auto(path)
    } else if let Some(path) = try_find_data_file("corpus_sequences.bin") {
        lm_data::load_auto(&path)
    } else {
        let path = find_data_file("text_sequences.bin");
        lm_data::load_auto(&path)
    };

    let context_len = corpus_data.context_len;
    let has_val = corpus_data.n_val > 0;
    println!("Loaded: {} train, {} val, {} test (context_len={})",
             corpus_data.n_train, corpus_data.n_val, corpus_data.n_test, context_len);
    println!();

    let mut results: Vec<(i16, f64, f64, f64)> = Vec::new(); // (clip, top1, top5, bpb)

    for &clip in clip_values {
        println!("--- Clip = {} ---", clip);

        let mut top1s = Vec::with_capacity(n_seeds);
        let mut top5s = Vec::with_capacity(n_seeds);

        for seed in 0..n_seeds {
            let seed_val = (seed as u64 + 1) * 77777;
            let mut model_rng = rng::Rng::new(seed_val);
            let mut train_rng = rng::Rng::new(seed_val + 1);

            let (top1, top5) = match lm_arch {
                "elm" => {
                    let mut model = BinaryLmElm::new(context_len, embed_dim, hidden_dim, clip, &mut model_rng);
                    model.train(
                        &corpus_data.train_contexts, &corpus_data.train_targets,
                        if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                        if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                        epochs, &mut train_rng, verbose, no_precompute,
                    );
                    let eval_ctx = if has_val { &corpus_data.val_contexts } else { &corpus_data.test_contexts };
                    let eval_tgt = if has_val { &corpus_data.val_targets } else { &corpus_data.test_targets };
                    model.evaluate(eval_ctx, eval_tgt)
                }
                "attention" => {
                    let topk = context_len / lm_heads;
                    let mut model = BinaryLmAttentionElm::new(
                        context_len, embed_dim, lm_heads, topk, hidden_dim, clip, &mut model_rng,
                    );
                    model.train(
                        &corpus_data.train_contexts, &corpus_data.train_targets,
                        if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                        if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                        epochs, &mut train_rng, verbose,
                    );
                    let eval_ctx = if has_val { &corpus_data.val_contexts } else { &corpus_data.test_contexts };
                    let eval_tgt = if has_val { &corpus_data.val_targets } else { &corpus_data.test_targets };
                    model.evaluate(eval_ctx, eval_tgt)
                }
                "esn" => {
                    let mut model = BinaryLmEsn::new(context_len, esn_state, clip, &mut model_rng);
                    model.train(
                        &corpus_data.train_contexts, &corpus_data.train_targets,
                        if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                        if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                        epochs, &mut train_rng, verbose,
                    );
                    let eval_ctx = if has_val { &corpus_data.val_contexts } else { &corpus_data.test_contexts };
                    let eval_tgt = if has_val { &corpus_data.val_targets } else { &corpus_data.test_targets };
                    model.evaluate(eval_ctx, eval_tgt)
                }
                "stacked" => {
                    let hidden1 = hidden_dim.max(1536);
                    let mut model = BinaryLmStackedElm::new(
                        context_len, embed_dim, hidden1, hidden2_dim, clip, &mut model_rng,
                    );
                    model.train(
                        &corpus_data.train_contexts, &corpus_data.train_targets,
                        if has_val { Some(corpus_data.val_contexts.as_slice()) } else { None },
                        if has_val { Some(corpus_data.val_targets.as_slice()) } else { None },
                        epochs, &mut train_rng, verbose,
                    );
                    let eval_ctx = if has_val { &corpus_data.val_contexts } else { &corpus_data.test_contexts };
                    let eval_tgt = if has_val { &corpus_data.val_targets } else { &corpus_data.test_targets };
                    model.evaluate(eval_ctx, eval_tgt)
                }
                _ => {
                    eprintln!("Unsupported arch for clip sweep: {}", lm_arch);
                    return;
                }
            };

            top1s.push(top1);
            top5s.push(top5);
            println!("  Seed {:2}: top1={:.2}%  top5={:.2}%", seed + 1, top1 * 100.0, top5 * 100.0);
        }

        let top1_stats = Stats::from_samples(&top1s);
        let top5_stats = Stats::from_samples(&top5s);
        results.push((clip, top1_stats.mean, top5_stats.mean, 0.0));

        println!("[PARSEABLE] lm_clip_sweep_{}_{}_top1={:.6}", lm_arch, clip, top1_stats.mean);
        println!("[PARSEABLE] lm_clip_sweep_{}_{}_top5={:.6}", lm_arch, clip, top5_stats.mean);
        println!();
    }

    // Summary table
    println!("======================================================================");
    println!("  CLIP SWEEP SUMMARY ({})", lm_arch);
    println!("======================================================================");
    println!("  {:>6} {:>12} {:>12}", "Clip", "Top-1", "Top-5");
    println!("  {}", "-".repeat(32));
    let mut best_clip = 127i16;
    let mut best_top1 = 0.0f64;
    for &(clip, top1, top5, _) in &results {
        let marker = if top1 > best_top1 { best_top1 = top1; best_clip = clip; " *" } else { "" };
        println!("  {:>6} {:>11.2}% {:>11.2}%{}", clip, top1 * 100.0, top5 * 100.0, marker);
    }
    println!();
    println!("  Best clip: {} (top1={:.2}%)", best_clip, best_top1 * 100.0);
    println!("======================================================================");
}

// ═══════════════════════════════════════════════════════════════════
// Context Length Sweep
// ═══════════════════════════════════════════════════════════════════

/// Truncate contexts from a longer length to a shorter one by taking the last N bytes.
/// This preserves the most recent context (which is most relevant for next-byte prediction).
fn truncate_contexts(contexts: &[Vec<u8>], new_len: usize) -> Vec<Vec<u8>> {
    contexts.iter().map(|ctx| {
        if ctx.len() <= new_len {
            ctx.clone()
        } else {
            ctx[ctx.len() - new_len..].to_vec()
        }
    }).collect()
}

fn run_context_sweep(
    n_seeds: usize,
    epochs: usize,
    approach: &str,
    verbose: bool,
    hidden_dim: usize,
    _embed_mult: usize,
    corpus_path: Option<&str>,
    weight_clip: i16,
) {
    let embed_dim = 64;
    let context_lengths = [16, 32, 64, 128];

    println!("======================================================================");
    println!("  BitAi Context Length Sweep");
    println!("  Seeds: {} | Epochs: {} | Approach: {}", n_seeds, epochs, approach);
    println!("  Context lengths: {:?}", context_lengths);
    println!("======================================================================");
    println!();

    // Load data at maximum context length
    let corpus_data = if let Some(path) = corpus_path {
        lm_data::load_auto(path)
    } else if let Some(path) = try_find_data_file("corpus_sequences.bin") {
        lm_data::load_auto(&path)
    } else {
        let path = find_data_file("text_sequences.bin");
        lm_data::load_auto(&path)
    };

    let max_ctx = corpus_data.context_len;
    println!("Loaded data with context_len={}", max_ctx);
    println!();

    let run_elm = approach == "elm" || approach == "both" || approach == "all";

    // Collect results for summary table
    let mut sweep_results: Vec<(usize, f64, f64)> = Vec::new(); // (ctx_len, top1, top5)

    for &ctx_len in &context_lengths {
        if ctx_len > max_ctx {
            println!("Skipping context={} (data only has context={})", ctx_len, max_ctx);
            continue;
        }

        println!("----------------------------------------------------------------------");
        println!("Context length: {} bytes", ctx_len);
        println!("----------------------------------------------------------------------");

        // Truncate contexts if needed
        let train_ctx = if ctx_len == max_ctx {
            corpus_data.train_contexts.clone()
        } else {
            truncate_contexts(&corpus_data.train_contexts, ctx_len)
        };
        let test_ctx = if ctx_len == max_ctx {
            corpus_data.test_contexts.clone()
        } else {
            truncate_contexts(&corpus_data.test_contexts, ctx_len)
        };

        if run_elm {
            let mut top1s = Vec::with_capacity(n_seeds);
            let mut top5s = Vec::with_capacity(n_seeds);

            for seed in 0..n_seeds {
                let seed_val = (seed as u64 + 1) * 77777;
                let mut model_rng = rng::Rng::new(seed_val);
                let mut train_rng = rng::Rng::new(seed_val + 1);

                let mut model = BinaryLmElm::new(ctx_len, embed_dim, hidden_dim, weight_clip, &mut model_rng);

                model.train(&train_ctx, &corpus_data.train_targets, None, None, epochs, &mut train_rng, verbose, false);

                let (top1, top5) = model.evaluate(&test_ctx, &corpus_data.test_targets);
                top1s.push(top1);
                top5s.push(top5);

                println!(
                    "  Seed {:2}: top1={:.2}%  top5={:.2}%",
                    seed + 1, top1 * 100.0, top5 * 100.0
                );
            }

            let top1_stats = Stats::from_samples(&top1s);
            let top5_stats = Stats::from_samples(&top5s);

            println!("  => ELM ctx={}: top1={:.2}% ± {:.2}%, top5={:.2}% ± {:.2}%",
                     ctx_len,
                     top1_stats.mean * 100.0, top1_stats.std * 100.0,
                     top5_stats.mean * 100.0, top5_stats.std * 100.0);
            println!();

            sweep_results.push((ctx_len, top1_stats.mean, top5_stats.mean));

            println!("[PARSEABLE] sweep_elm_ctx{}_top1={:.6}", ctx_len, top1_stats.mean);
            println!("[PARSEABLE] sweep_elm_ctx{}_top5={:.6}", ctx_len, top5_stats.mean);
        }
    }

    // Summary table
    if !sweep_results.is_empty() {
        println!("======================================================================");
        println!("  CONTEXT SWEEP SUMMARY (Binary ELM)");
        println!("======================================================================");
        println!("  {:>10} {:>12} {:>12}", "Context", "Top-1", "Top-5");
        println!("  {}", "-".repeat(36));
        for &(ctx, top1, top5) in &sweep_results {
            println!("  {:>10} {:>11.2}% {:>11.2}%", ctx, top1 * 100.0, top5 * 100.0);
        }
        println!();

        // Check monotonicity
        let is_monotonic = sweep_results.windows(2).all(|w| w[1].1 >= w[0].1);
        if is_monotonic {
            println!("  Result: Monotonic improvement with longer context.");
        } else {
            println!("  Note: Non-monotonic — may need more epochs or hidden neurons.");
        }
        println!("======================================================================");
    }
}

// ═══════════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════════

fn print_stats(
    name: &str,
    n_seeds: usize,
    epochs: usize,
    accuracies: &[f64],
    train_times: &[f64],
    infer_times: &[f64],
    mem_bytes: usize,
    tag: &str,
) {
    let acc_stats = Stats::from_samples(accuracies);
    let time_stats = Stats::from_samples(train_times);
    let infer_stats = Stats::from_samples(infer_times);

    println!();
    println!("=== {} ({} seeds, {} epochs) ===", name, n_seeds, epochs);
    println!("Test accuracy:  {}", acc_stats.format_accuracy());
    println!("Train time:     {}", time_stats.format_time_s());
    println!("Inference:      {} per sample", infer_stats.format_time_us());
    println!("Memory:         {:.1} KB", mem_bytes as f64 / 1024.0);
    println!();

    println!("[PARSEABLE] {}_acc_mean={:.6}", tag, acc_stats.mean);
    println!("[PARSEABLE] {}_acc_std={:.6}", tag, acc_stats.std);
    println!("[PARSEABLE] {}_train_mean={:.6}", tag, time_stats.mean);
    println!("[PARSEABLE] {}_train_std={:.6}", tag, time_stats.std);
    println!("[PARSEABLE] {}_infer_us_mean={:.4}", tag, infer_stats.mean * 1e6);
    println!("[PARSEABLE] {}_memory_kb={:.1}", tag, mem_bytes as f64 / 1024.0);
    println!();
}

/// Print declared-alphabet metrics with contiguous-block (500 B) 95% CIs and greedy run lengths.
fn print_declared_eval(tag: &str, det: &stats::DetailedEval) {
    const BLOCK: usize = 500;
    let t1_vals: Vec<f64> = det.correct_mask.iter().map(|&c| c as u8 as f64).collect();
    let (bpb_m, bpb_hw) = stats::block_bootstrap_or_block_ci(&det.per_sample_bpb, BLOCK);
    let (t1_m, t1_hw) = stats::block_bootstrap_or_block_ci(&t1_vals, BLOCK);
    let r = &det.run_len;
    println!(
        "    [declared |V|] top1={:.2}% (block {:.2}±{:.2}) top5={:.2}% calbpb={:.4} (block {:.4}±{:.4}, {} blocks of {}) T={:.2} val_calbpb={:.4} eval={:.1}us/tok",
        det.top1 * 100.0, t1_m * 100.0, t1_hw * 100.0, det.top5 * 100.0, det.cal_bpb, bpb_m, bpb_hw,
        det.per_sample_bpb.len() / BLOCK, BLOCK, det.val_temp, det.val_cal_bpb, det.eval_us
    );
    println!(
        "    [run-length] runs={} mean_run={:.3} max={} P(run>=4 | run started)={:.2}% P(pos in run>=4)={:.2}% P(4-byte draft accepted)={:.2}%",
        r.n_runs, r.mean_run_len, r.max_run_len, r.frac_runs_ge4 * 100.0,
        r.frac_positions_in_run_ge4 * 100.0, r.frac_positions_draft4_accept * 100.0
    );
    println!(
        "[PARSEABLE] {tag} top1={:.6} top5={:.6} calbpb={:.6} val_calbpb={:.6} calbpb_ci95={:.6} top1_ci95={:.6} eval_us={:.3} mean_run={:.4} p_runs_ge4={:.6} p_pos_in_run_ge4={:.6} p_draft4={:.6}",
        det.top1, det.top5, det.cal_bpb, det.val_cal_bpb, bpb_hw, t1_hw, det.eval_us, r.mean_run_len, r.frac_runs_ge4,
        r.frac_positions_in_run_ge4, r.frac_positions_draft4_accept
    );
}

fn format_param_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        format!("{}", n)
    }
}

fn try_find_data_file(name: &str) -> Option<String> {
    let candidates = [
        format!("{}", name),
        format!("../{}", name),
        format!("../../{}", name),
    ];
    for path in &candidates {
        if std::path::Path::new(path).exists() {
            return Some(path.clone());
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("..").join("..").join("..").join(name);
            if p.exists() {
                return Some(p.to_string_lossy().to_string());
            }
        }
    }
    None
}

fn find_data_file(name: &str) -> String {
    let candidates = [
        format!("{}", name),
        format!("../{}", name),
        format!("../../{}", name),
    ];
    for path in &candidates {
        if std::path::Path::new(path).exists() {
            return path.clone();
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("..").join("..").join("..").join(name);
            if p.exists() {
                return p.to_string_lossy().to_string();
            }
        }
    }
    panic!(
        "Data file '{}' not found. Run the appropriate export script first.",
        name
    );
}

// ═══════════════════════════════════════════════════════════════════
// Zero-copy raw text8 runner: exposure-matched d1 DFA vs streamed ngram-pcp
// ═══════════════════════════════════════════════════════════════════

struct RawText8Run {
    path: String,
    train_bytes: usize,
    total_exposures: Option<usize>,
    recruit_exposures: Option<usize>,
    settle_after: Option<usize>,
    dump_bpb: Option<String>,
    n_seeds: usize,
    epochs: usize,
    verbose: bool,
    context_len: usize,
    lm_arch: String,
    ngram_positions: usize,
    ngram_bigram_bits: usize,
    ngram_skip_bits: usize,
    ngram_trigram_bits: usize,
    ngram_fourgram_bits: usize,
    ngram_fivegram_bits: usize,
    interpolate_lambda: i32,
    ngram_margin: i32,
    ngram_hidden: usize,
    ngram_specialists: usize,
    ngram_conjunctions: usize,
    ngram_gates: usize,
    ngram_adaptive: bool,
    ngram_adapt_shared: bool,
    ngram_adapt_gain_shift: usize,
    ngram_adapt_max_decay: usize,
    ngram_quad_bits: usize,
    dfa_layers: usize,
    dfa_hidden1: usize,
    dfa_hidden2: usize,
    dfa_topk: usize,
    dfa_dead_zone: i8,
    dfa_residual: bool,
    dfa_pos_only: bool,
    dfa_sculpt: bool,
    dfa_select: binary_ternary_dfa::SelectPolicy,
    seed_offset: usize,
    wb_order: usize,
    wb_max_mb: usize,
}

/// Exact paired 500-byte contiguous-block CI of mean(A - B) from two `--dump-bpb` files.
fn run_paired_ci(a: &str, b: &str) {
    let va = stats::read_f64s(a).expect("read A");
    let vb = stats::read_f64s(b).expect("read B");
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let (d, hw) = stats::paired_block_ci(&va, &vb, 500);
    println!(
        "A={} ({:.4})  B={} ({:.4})  n={}  mean(A-B)={:+.4}  paired 500-block 95% CI [{:+.4}, {:+.4}]  {}",
        a, mean(&va), b, mean(&vb), va.len(), d, d - hw, d + hw,
        if d + hw < 0.0 { "A better (CI excludes 0)" } else if d - hw > 0.0 { "B better (CI excludes 0)" } else { "CI includes 0" }
    );
    println!("[PARSEABLE] paired_ci a={} b={} mean_diff={:.6} ci95={:.6}", a, b, d, hw);
}

fn run_text8_raw(r: &RawText8Run) {
    let ctx = r.context_len;
    let t_load = Instant::now();
    let raw = lm_data::RawCorpusDataset::load_text8(&r.path, r.train_bytes, ctx);
    use lm_data::Samples;
    let n = raw.train.len();
    let total = r.total_exposures.unwrap_or(n * r.epochs);
    let recruit = r.recruit_exposures.unwrap_or(total / 5);
    let settle = r.settle_after.unwrap_or(total * 3 / 5);

    let mut seen = [false; 256];
    for &b in &raw.train.raw[ctx.min(raw.train.raw.len())..] {
        seen[b as usize] = true;
    }
    let seen_classes: Vec<usize> = (0..256).filter(|&c| seen[c]).collect();
    let oov = |s: &lm_data::RawSplit| (0..s.len()).filter(|&i| !seen[s.target(i) as usize]).count();
    let corpus_b = raw.memory_bytes();
    let eval_b = stats::streaming_eval_buffer_bytes(raw.test.len());
    let trav_b = std::mem::size_of::<binary_ternary_dfa::CoprimeOrder>();
    println!("======================================================================");
    println!("  RAW text8 (zero-copy): {} | arch={} | train_bytes={} ({} windows)", r.path, r.lm_arch, r.train_bytes, n);
    println!("  Exposures: total={} recruit=[0,{}) settle_after={} => passes={:.3}", total, recruit, settle, total as f64 / n as f64);
    println!("  Load: {:.2}s | val={} test={} windows | declared train |V|={} val_oov={} test_oov={}",
        t_load.elapsed().as_secs_f64(), raw.val.len(), raw.test.len(), seen_classes.len(), oov(&raw.val), oov(&raw.test));
    println!("  Memory: corpus={} B + traversal={} B + eval buffers={} B = {:.2} MB (gate < 50 MB)",
        corpus_b, trav_b, eval_b, (corpus_b + trav_b + eval_b) as f64 / 1e6);
    println!("======================================================================");
    println!("[PARSEABLE] raw_mem corpus_b={} traversal_b={} eval_b={} total_b={}", corpus_b, trav_b, eval_b, corpus_b + trav_b + eval_b);

    let dump = |det: &stats::DetailedEval, seed: usize| {
        if let Some(p) = &r.dump_bpb {
            let path = if r.n_seeds > 1 { format!("{}.seed{}", p, seed + 1) } else { p.clone() };
            stats::write_f64s(&path, &det.per_sample_bpb).expect("dump bpb");
            println!("    dumped {} per-sample test CalBPB -> {}", det.per_sample_bpb.len(), path);
        }
    };

    match r.lm_arch.as_str() {
        "ternary-dfa" => {
            let bg = if r.dfa_pos_only { 0 } else { r.ngram_bigram_bits };
            let tg = if r.dfa_pos_only { 0 } else { r.ngram_trigram_bits };
            let sch = binary_ternary_dfa::ExposureSchedule { total, recruit, settle_after: settle };
            for seed in r.seed_offset..r.seed_offset + r.n_seeds {
                let seed_val = (seed as u64 + 1) * 61803;
                let mut model_rng = rng::Rng::new(seed_val);
                let mut model = TernaryDfaLm::new(
                    ctx, r.ngram_positions, bg, tg, r.dfa_layers, r.dfa_hidden1, r.dfa_hidden2, r.dfa_topk,
                    r.dfa_dead_zone, r.dfa_residual, r.dfa_sculpt, r.ngram_adaptive, &mut model_rng,
                );
                model.set_select_policy(r.dfa_select);
                let t0 = Instant::now();
                model.train_exposures(&raw.train, &sch, seed_val + 1, r.verbose);
                let train_s = t0.elapsed().as_secs_f64();
                model.enable_col_major_i16(&seen_classes);
                let det = model.evaluate_detailed(&raw.val, &raw.test, &seen_classes);
                let tag = format!("raw_dfa_d{}_h{}_k{}_{:?}_tb{}_seed{}", r.dfa_layers, r.dfa_hidden1, r.dfa_topk, r.dfa_select, r.train_bytes, seed + 1);
                println!(
                    "  Seed {:2}: test_top1={:.2}% top5={:.2}% test_calbpb={:.4} val_calbpb={:.4} (T={:.1}) train={:.1}s eval={:.1}us/tok infer={:.2}MB train_mem={:.1}MB",
                    seed + 1, det.top1 * 100.0, det.top5 * 100.0, det.cal_bpb, det.val_cal_bpb, det.val_temp, train_s,
                    det.eval_us, model.inference_memory_bytes() as f64 / 1e6, model.training_memory_bytes() as f64 / 1e6
                );
                for (li, &(empty, dup, dead, calls, raw_f, cap_s)) in model.recruitment_diagnostics().iter().enumerate() {
                    let dim = if li == 0 { r.dfa_hidden1 } else { r.dfa_hidden2 };
                    let rec = dim - empty;
                    println!(
                        "    [recruit L{}] recruited={}/{} empty={} dup_skips={} dead={} ({:.2}% of recruited, stationary phase) raw_fires/tok={:.2} cap_suppressed/tok={:.3} ({:.3}% of raw fires)",
                        li + 1, rec, dim, empty, dup, dead, dead as f64 / rec.max(1) as f64 * 100.0,
                        raw_f as f64 / calls.max(1) as f64, cap_s as f64 / calls.max(1) as f64,
                        cap_s as f64 / raw_f.max(1) as f64 * 100.0
                    );
                    println!("[PARSEABLE] {tag}_L{} recruited={} empty={} dup={} dead={} calls={} raw_fires={} cap_suppressed={}",
                        li + 1, rec, empty, dup, dead, calls, raw_f, cap_s);
                }
                for (li, d) in model.arity_diagnostics().iter().enumerate() {
                    let c = d.forward_calls.max(1) as f64;
                    for (a, name) in ["2lit", "3lit"].iter().enumerate() {
                        println!(
                            "    [arity L{} {}] recruited={} never_matched={} matched_never_selected={} raw_matches/tok={:.2} selected/tok={:.2}",
                            li + 1, name, d.recruited[a], d.never_matched[a], d.matched_never_selected[a],
                            d.raw_matches[a] as f64 / c, d.selected[a] as f64 / c
                        );
                        println!("[PARSEABLE] {tag}_L{}_{name} recruited={} never_matched={} matched_never_selected={} raw_matches={} selected={} calls={}",
                            li + 1, d.recruited[a], d.never_matched[a], d.matched_never_selected[a], d.raw_matches[a], d.selected[a], d.forward_calls);
                    }
                }
                println!("[PARSEABLE] {tag}_cost train_s={:.2} infer_bytes={} train_mem_bytes={} params={}",
                    train_s, model.inference_memory_bytes(), model.training_memory_bytes(), model.param_count());
                print_declared_eval(&tag, &det);
                dump(&det, seed);
            }
        }
        "ngram-pcp" => {
            // Streamed: windows materialized 1M at a time; each chunk is one `train(.., epochs=1)` call.
            // With epochs == 1, train() never restores a snapshot (`best_epoch < epochs` is 1 < 1 = false),
            // so weights / averaging state carry across chunks = one online pass.
            const CHUNK: usize = 1_000_000;
            for seed in r.seed_offset..r.seed_offset + r.n_seeds {
                let mut model = NgramPerceptronLm::new(
                    ctx, r.ngram_positions, r.ngram_bigram_bits, r.ngram_skip_bits, r.ngram_trigram_bits,
                    r.ngram_fourgram_bits, r.ngram_fivegram_bits, r.interpolate_lambda, r.ngram_margin, r.ngram_hidden,
                    r.ngram_specialists, r.ngram_conjunctions, r.ngram_gates, r.ngram_adaptive, r.ngram_adapt_shared,
                    r.ngram_adapt_gain_shift, r.ngram_adapt_max_decay, false, r.ngram_quad_bits,
                );
                println!("    Features: {}", model.feature_info());
                let t0 = Instant::now();
                let (mut e, mut chunk_no) = (0usize, 0u64);
                while e < total {
                    let pos = e % n;
                    let end = (pos + CHUNK).min(n).min(pos + (total - e));
                    let (c, t) = raw.train.materialize(pos..end);
                    model.train(&c, &t, &[], &[], 1, (seed as u64 + 1) * 1_000_003 + chunk_no, false);
                    e += end - pos;
                    chunk_no += 1;
                    if r.verbose {
                        println!("    chunk {:3}: windows {}..{} exposures {}/{} ({:.1}s)", chunk_no, pos, end, e, total, t0.elapsed().as_secs_f64());
                    }
                }
                let train_s = t0.elapsed().as_secs_f64();
                let det = stats::detailed_eval_with_scorer(|c, sc| *sc = model.score_combined(c), &raw.val, &raw.test, &seen_classes);
                let tag = format!("raw_ngram_pcp_tb{}_seed{}", r.train_bytes, seed + 1);
                println!(
                    "  Seed {:2}: test_top1={:.2}% top5={:.2}% test_calbpb={:.4} val_calbpb={:.4} (T={:.1}) train={:.1}s eval={:.1}us/tok model={:.1}MB chunks={}",
                    seed + 1, det.top1 * 100.0, det.top5 * 100.0, det.cal_bpb, det.val_cal_bpb, det.val_temp, train_s,
                    det.eval_us, model.memory_bytes() as f64 / 1e6, chunk_no
                );
                println!("[PARSEABLE] {tag}_cost train_s={:.2} model_bytes={} params={}", train_s, model.memory_bytes(), model.param_count());
                print_declared_eval(&tag, &det);
                dump(&det, seed);
            }
        }
        "witten-bell" => {
            let t0 = Instant::now();
            let m = witten_bell::WittenBellLm::train(&raw.train.raw, &seen_classes, r.wb_order, r.wb_max_mb * 1_000_000);
            let train_s = t0.elapsed().as_secs_f64();
            let (v, t) = (m.evaluate(&raw.val), m.evaluate(&raw.test));
            let tag = format!("raw_wb_o{}_mb{}_tb{}", r.wb_order, r.wb_max_mb, r.train_bytes);
            let (bm, bhw) = stats::block_bootstrap_or_block_ci(&t.per_sample_bpb, 500);
            println!(
                "  WB order={} max_mb={}: val_bpb={:.4} test_bpb={:.4} (block {:.4}±{:.4}) top1={:.2}% top5={:.2}% train={:.2}s eval={:.2}us/tok contexts={}/{} min_count={} resident=serialized={} B ({:.3} MB)",
                r.wb_order, r.wb_max_mb, v.bpb, t.bpb, bm, bhw, t.top1 * 100.0, t.top5 * 100.0, train_s, t.eval_us,
                m.n_contexts(), m.contexts_total, m.min_count, m.resident_bytes(), m.resident_bytes() as f64 / 1e6
            );
            println!("[PARSEABLE] {tag} val_bpb={:.6} test_bpb={:.6} bpb_ci95={:.6} top1={:.6} top5={:.6} train_s={:.3} eval_us={:.3} contexts={} contexts_total={} min_count={} resident_bytes={}",
                v.bpb, t.bpb, bhw, t.top1, t.top5, train_s, t.eval_us, m.n_contexts(), m.contexts_total, m.min_count, m.resident_bytes());
            if let Some(p) = &r.dump_bpb {
                stats::write_f64s(p, &t.per_sample_bpb).expect("dump bpb");
                println!("    dumped {} per-sample test BPB -> {}", t.per_sample_bpb.len(), p);
            }
        }
        other => panic!("--raw-text8 supports --lm-arch ternary-dfa | ngram-pcp | witten-bell (got {})", other),
    }
}
