# ML experiment protocol — gray64-v1 / metrics-v1

## Scope and provenance

Use MedMNIST Python package 3.0.2, `PneumoniaMNIST(split=..., size=64, download=True)`, official train/val/test partitions. Download from the official library source and preserve the source archive SHA-256, library's published checksum, dataset URL, access date and license in dataset-manifest.json. Expected standard counts: train 4,708; validation 524; test 624; assert the actual archive counts and halt on disagreement. MedMNIST+ supplies native 64-pixel images; do not upscale the 28-pixel variant and call it the same experiment. The benchmark is originally for classification; here its images serve as educational pseudo-clean targets. They are not physically noiseless scans or clinical ground truth. [Dataset scope and sizes](https://medmnist.com/), [official implementation](https://github.com/MedMNIST/MedMNIST).

Partition before noise creation; preserve official membership and source index in every example ID. Detect exact duplicates across partitions and report them; resolve any discovered leakage before evaluation, documenting changes without pretending to establish patient independence when patient identifiers are unavailable. Classification labels are unused. No test-driven architecture tuning.

## Pixel contract

MVP imports 8-bit L/RGB PNG or JPEG; reject alpha/palette/CMYK/16-bit/animated/multiframe inputs, nontrivial EXIF orientation and unsupported profiles. Image-service validates and re-encodes to a metadata-free PNG at source dimensions without intentionally resizing or converting to grayscale. Models operate on L images 64×64, tensor float32 `[N,1,64,64]`, values [0,1]. Batch online N=1; training default N=64.

`gray64-v1`: Pillow decode sanitized PNG → convert('L') → resize((64,64), Resampling.BILINEAR) only if needed → uint8 array → float32 divide by 255. No per-image min/max scaling, histogram equalization, mean/std normalization, or noise removal before the network. Square resize may change aspect ratio; UI warns before submission and always labels model-resolution outputs. References undergo the identical transform. Dataset images already L/64 pass unchanged. Pixel equivalence fixtures cover Java sanitize → Pillow decode; refuse unsupported color metadata instead of silently introducing another color pipeline.

Training noise: for each clean uint8 target x8, x=x8/255; epsilon sampled Normal(0,sigma/255); y_float=clip(x+epsilon,0,1); y8=floor(255*y_float+0.5); y=y8/255. The target x is unchanged. Quantization intentionally matches uploaded PNG inputs. DnCNN target residual is y-x, including clipping/quantization effects, not the original unbounded epsilon. Model outputs are clamped [0,1], quantized with the same half-up rule, PNG L mode; metrics always use these exported uint8 outputs divided by 255. Separately record unquantized training loss without mixing it into the exported-image metric table.

## DnCNN-lite v1

Nine Conv2d layers, all kernel=3, stride=1, padding=1. Layer 1: 1→32 channels, bias=true, ReLU. Layers 2–8: 32→32, bias=false, BatchNorm2d(32, eps=1e-5, momentum=0.1), ReLU. Layer 9: 32→1, bias=true, no activation. Spatial shape remains 64×64. Output estimates residual r; restoration `clamp(y-r,0,1)`. Train MSE(r,y-x) with mean over NCHW. This is a reduced-depth/width adaptation, not a claim to reproduce the original full architecture. [Original DnCNN](https://github.com/cszn/DnCNN).

Expected trainable parameters from this exact design: 65,569 (first 320; seven middle blocks each 9,280 including BN affine; last 289). Compute and assert actual count in code; BN running buffers are not trainable parameters.

## U-Net-lite v1

Custom PyTorch encoder-decoder; no pretrained encoder, no segmentation_models.pytorch dependency. Every double-convolution block has two 3×3/padding1/bias=true convolutions followed by ReLU; no batch normalization. Encoder: block 1→16 at 64×64, MaxPool2d(2); block 16→32 at 32×32, pool; block 32→64 at 16×16, pool. Bottleneck block 64→128 at 8×8. Decoder: bilinear interpolate(scale_factor=2, align_corners=false), concatenate encoder skip, double-convolution: (128+64)→64 at16, (64+32)→32 at32, (32+16)→16 at64. Final 1×1 16→1 with sigmoid. Output clean image `[N,1,64,64]`; loss MSE(pred,x), mean NCHW. No segmentation masks or classification head. Count actual trainable parameters and record in manifest; test all concatenation/output shapes. Both networks train from scratch.

## Training plan

Seed runs 17, 29, 43. Seed Python random, NumPy and torch; deterministic algorithms on; cuDNN benchmark off; record CUDA/device/library versions. DataLoader workers=0 baseline, seeded generator for shuffle. Derive per-example noise seed from SHA-256 of `datasetVersion|split|sourceIndex|epoch|sigma|runSeed`, interpreted first 8 bytes big-endian for NumPy PCG64; validation/test epoch field fixed 0. Never use Python's randomized hash(). Both models receive the same noise/sampling schedule within a run.

Train on sigma={15,25} (uint8 units), alternate sigma by deterministic sample/epoch assignment so both levels occur evenly. Validate on fixed pairs for both trained sigmas. Test at sigma={15,25,50}; 50 is unseen during training and validation. Do not add unseen-level test results to tuning feedback. Save the exact noisy test PNGs and hashes once, reuse for both models.

Adam learning rate=1e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=0; batch=64, epochs<=100, gradient clipping global norm=1.0. ReduceLROnPlateau validation MSE, factor=0.5, patience=5, min_lr=1e-6. Early stopping patience=15, min_delta=1e-6. Choose lowest validation restoration MSE (for DnCNN evaluate y-r) before quantization; tie chooses earlier epoch. Train full precision baseline. If memory requires smaller batch, change both models equally, record config and do not silently compare different protocols. No augmentation baseline. Optional tuning compares lr={1e-3,3e-4} using validation only, equal trial budget per architecture; publish all attempted configurations.

## Metrics

Compute grayscale float64 normalized arrays from canonical uint8 PNGs. N=4096 pixels. MSE=mean((reference-prediction)^2). PSNR=10*log10(1/MSE) for positive MSE. At zero: psnrDb=null, psnrInfinite=true. SSIM uses scikit-image structural_similarity with data_range=1.0, win_size=7, gaussian_weights=false, use_sample_covariance=false, K1=0.01, K2=0.03, channel_axis=None. Use the scalar SSIM returned by the library, not an unqualified average of its full map. [Metric API](https://scikit-image.org/docs/0.25.x/api/skimage.metrics.html).

Compute noisy-versus-reference baseline and each restored-versus-reference metric, using identical canonical reference and noisy input. Absolute-error PNG is half-up quantization of abs(ref-pred)×255, fixed scale 0..1. Never normalize each error map independently. Flutter applies a documented display palette with fixed [0,1] legend or shows grayscale; numeric metrics use original normalized arrays, not the quantized error PNG. Map is absolute error, not uncertainty or lesion localization.

Report per image, per sigma, per model and per seed; dataset summary mean/std and median across images, and separate run variability. For PSNR infinities, record count, mean of finite subset explicitly labelled, and avoid misleading JSON Infinity. Report MSE and SSIM across all images. Preserve paired image IDs for comparing model differences. No invented table cells: pending experiments contain null/pending, not zero scores.

## Timing and artifacts

Forward latency is model forward only, monotonic perf_counter, eval/inference_mode, batch1. CPU baseline, torch threads=1. Warm up 10 times then 100 timed forwards on fixed inputs; GPU synchronizes before/after each measurement. Report median/p95, device, CPU/GPU, memory, software, threads and power context. Online processingMs includes decode/preprocess/forward/postprocess; inferenceMs excludes network/storage/queue time. Public job timestamps allow end-to-end duration; do not compare it directly to forward-only benchmark.

Training checkpoint: state_dict, optimizer/scheduler states, epoch, best_val_loss, config and RNG states in trusted local training artifact. Export inference bundle with `weights.pt` (state_dict only), `manifest.json`, `config.json`, `model-card.md`, `evaluation.json`, curves CSV/PNG and per-image results CSV. Manifest requires schemaVersion, modelId, immutable modelVersion, architectureId, checkpointSha256, preprocessingVersion, metricConfigVersion, inputShape, parameterCount, dataset manifest hash, split/noise hashes, seeds, training sigmas, git revision, exact dependency versions and approval flag. No mutable latest alias in a prediction record.

Promotion requires manifest/hash/shape checks, CPU finite output smoke, real held-out report and no test leakage. Registries contain only approved artifacts. Missing model yields availability=false/503; an untrained/random artifact must never masquerade as a trained model. The serving process has no optimizer, training endpoint, internet model download or dataset volume. Restart to load a newly approved immutable bundle; keep previous bundles for reproducibility.
