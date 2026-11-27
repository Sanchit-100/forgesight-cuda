# ForgeSight

**CUDA-powered inspection of scratches and pits on textured surfaces.**

ForgeSight processes hundreds of images in bounded-memory GPU batches and
produces anomaly masks, before/after previews, an offline HTML dashboard, and
machine-readable results. Its application idea is a reproducible surface-quality
inspection workbench, not a claim to invent a new filtering algorithm.

The repository is a complete **CUDA at Scale Independent Project** submission:
original CUDA kernels, C++17 CLI, dataset generator, independent CPU reference,
tests, build/run scripts, and execution-evidence packaging. No Python, OpenCV,
NPP, internet access, or downloaded dataset is needed to build or run it.

## Algorithm

For each grayscale image:

1. `HorizontalMeanKernel` computes a horizontal box mean.
2. `VerticalResidualKernel` completes the separable 2-D box mean and calculates
   `residual = abs(input - local_mean)`.
3. `SupportedMaskKernel` selects pixels whose residual meets the threshold and
   whose 3x3 neighborhood has enough above-threshold pixels, including the center.
4. The host counts mask pixels and flags an image if the count meets
   `--min-defect-pixels`.

The box filter uses replicated image borders; the support filter counts only
real, in-bounds neighbors. Both are strictly isolated between images. Local
contrast reduces sensitivity to gradual illumination changes, while neighborhood
support rejects isolated noise. All three image-processing stages execute on the
GPU. File I/O, dataset synthesis, summary statistics, and optional CPU verification
execute on the CPU. **There is no CPU fallback for inspection.**

Defaults: radius 4 (9x9 background window), threshold 18 in 8-bit intensity units,
minimum 3 supported neighbors, and 20 anomaly pixels to flag an image.

## Requirements

- An NVIDIA GPU supported by the installed CUDA toolkit and driver.
- CUDA Toolkit with `nvcc` and the CUDA runtime development files.
- CMake >= 3.18 and a CUDA-compatible C++17 compiler.
- Linux: GCC and Make/Ninja. Windows: Visual Studio C++ Build Tools and Ninja.

The default target is compute capability **7.5**, matching the GTX 1650 used for
local validation. Override `CMAKE_CUDA_ARCHITECTURES` for another GPU. The driver
version shown by `nvidia-smi` is a compatibility ceiling, **not** the installed
toolkit version. Windows links the CUDA runtime statically.

## Quick start: Coursera lab / Linux

From the repository root:

```bash
bash scripts/build.sh build -DCMAKE_CUDA_ARCHITECTURES=75
bash scripts/run.sh build results/small 256 256 256 32
```

The run script generates **256 256x256 images**, runs tests, verifies every GPU
pixel against the CPU reference, and saves evidence under `results/small`.
Open `results/small/inspection/report.html` after downloading the results.

For a second, larger-image scenario:

```bash
bash scripts/run.sh build results/large 24 1024 1024 4
bash scripts/package.sh results artifacts/forgesight-execution.tar.gz
```

Run-script arguments are: build directory, fresh output directory, image count,
width, height, and batch capacity. Data is reused only from its matching
count/dimensions/seed directory. Use a new output directory for each run.

## Windows

With CMake and Ninja on `PATH`:

```powershell
.\scripts\build.ps1
.\scripts\run.ps1 -Output results\small
.\scripts\run.ps1 -Output results\large -Count 24 -Width 1024 -Height 1024 -BatchSize 4
.\scripts\package.ps1
```

The build script finds Visual Studio C++ Build Tools automatically. If CUDA is
not registered system-wide, pass `-CudaRoot "C:\path\to\cuda-toolkit"`.
Use `-Architectures "86"` (for example) to target a different GPU.
If scripts are blocked by local policy, invoke them using your organization's
approved PowerShell execution method; no permanent policy change is necessary.

## CLI

```text
forgesight generate --output data/surfaces --count 256 --width 256 --height 256 --seed 42
forgesight inspect --input data/surfaces --output results/inspection --batch-size 32 --verify
forgesight self-test --device 0
forgesight --help
```

| Command | Option | Default / behavior |
|---|---|---|
| generate | `--output` | `data/surfaces`; must be empty or new |
| generate | `--count` | 256; allowed 1-100000 |
| generate | `--width`, `--height` | 256; allowed 32-8192 |
| generate | `--seed` | 42; unsigned 32-bit seed |
| inspect | `--input` | `data/surfaces` |
| inspect | `--output` | `results/inspection`; must be empty or new |
| inspect | `--batch-size` | 32; allowed 1-1024 |
| inspect | `--radius` | 4; allowed 0-32 |
| inspect | `--threshold` | 18; finite number in (0,255] |
| inspect | `--min-neighbors` | 3; allowed 1-9 |
| inspect | `--min-defect-pixels` | 20; image-level decision threshold |
| inspect | `--preview-count` | 9; allowed 0-100 |
| inspect / self-test | `--device` | 0; CUDA device index |
| inspect | `--verify` | Optional full CPU comparison; fails on any mismatch |

Unknown/duplicate options, malformed input, mixed dimensions, nonfinite
thresholds, CUDA failures, and write failures return a nonzero exit status with
an explicit error. The last partial batch is supported. Lower batch capacity if
GPU allocation fails; ForgeSight never silently switches backends or drops data.

### Use your own images

Supply same-size **binary P5, 8-bit PGM** files ending in `.pgm`, directly inside
the input directory. Input ordering is deterministic by filename. PGM header
comments and LF/CRLF separators are supported; truncated, extra-frame, P2, and
16-bit files are rejected. Inspection supports dimensions from 1 to 8192.

Optional masks belong in `input/ground_truth/<input-filename>.pgm`, with exactly
0 for background and 255 for defects. Ground truth is used only to evaluate
results, never to decide which GPU pixels are anomalies. Labels are not required
for real images.

## Dataset and scale

The generator creates slowly varying illumination, periodic machining-like
texture, and bounded noise. Images cycle through **clean, scratch, pit** classes.
Scratches are narrow diagonal dark marks; pits are circular dark marks. The
generator also writes per-pixel ground truth and `manifest.csv`. The dataset is
synthetic and created by this project, so there are no third-party image licenses
or downloads. The seed makes repeated generation reproducible.

- Small scenario: 256 images x 256 x 256 = **16,777,216 pixels**.
- Large scenario: 24 images x 1024 x 1024 = **25,165,824 pixels**.
- Combined: **280 images and 41,943,040 pixels**.

### Verified execution included

Executed on an NVIDIA GeForce GTX 1650 with CUDA Toolkit 12.9.86:

| Run | Images | Pixels | Batches | Kernel time | Wall time before reports |
|---|---:|---:|---:|---:|---:|
| Small, 256x256 | 256 | 16,777,216 | 8 | 7.877 ms | 1,648.615 ms |
| Large, 1024x1024 | 24 | 25,165,824 | 6 | 10.774 ms | 2,015.194 ms |

Both final runs used `--verify`: maximum residual error **0**, mask mismatches
**0**, and synthetic image decisions correct for **280/280** inputs. All five
CTest tests passed, including 40 GPU/CPU comparison cases. The checked archive
is `artifacts/forgesight-execution.zip`; its logs and per-image rows substantiate
these numbers. Timings vary across reruns and are not a speedup claim.

Device buffers use exactly `10 * batch_capacity * width * height` bytes: one
byte each for input/mask and four bytes each for horizontal mean/residual.
Buffers are allocated once and reused. Input images are loaded batch by batch;
only lightweight per-image report metadata grows with dataset size. Processing
cost is O(pixels * (radius + 1)), not the square of the window width.

This is a deliberately simple baseline. It does not use asynchronous stream
overlap, shared-memory tiling, machine learning, or industrial calibration.
Broad uniform defect interiors can have low residuals; pit boundaries are easier
to detect than complete pit segmentation. Synthetic image-level accuracy must
not be interpreted as real-world defect-detection accuracy.

## Outputs and honest performance reporting

Each run script saves:

```text
results/<run>/
  commands.txt             Exact build-independent test/generate/inspect commands
  environment.log          nvidia-smi output, if available
  tests.log                Real test results
  generate.log             Generation log (or explicit dataset reuse)
  dataset_manifest.csv     Dataset classes, seed, dimensions, and defect sizes
  inspect.log              GPU name, per-batch counts, timing, verification
  inspection/
    summary.json           Counts, timings, validation, ground-truth totals
    per_image.csv          One row for every input
    report.html            Offline dashboard; no server or CDN required
    masks/*.pgm            Binary GPU output for every input
    previews/*_before.bmp  Original input previews
    previews/*_residual.bmp
    previews/*_after.bmp   Detected pixels in red
```

CUDA events separately measure upload, the three kernels, and download.
The event spans include any scheduling/staging overhead within those boundaries;
the first batch may include cold-start overhead. CPU reference time measures
reference computation only. Wall time includes initialization, input reads,
verification, and mask/preview writes, but excludes final report serialization.
These are single-run observations, **not a controlled speedup benchmark**.

`--verify` requires maximum absolute residual error <= **0.0005** and **zero**
mask mismatches, across every pixel of every image. Ground-truth results report
image-level confusion counts and pixel TP/FP/FN separately.

## Tests and style

```bash
ctest --test-dir build --output-on-failure
./build/forgesight self-test
```

CPU tests cover image bytes/header handling, malformed input, the actual residual
formula, noise suppression, batch isolation, dataset reproduction, and reports.
GPU tests run 40 comparisons across tiny images, border-heavy shapes, nonmultiple
thread blocks, multiple radii/support settings, and full/partial reused batches.
They require an actual GPU; unavailability is a failure, not a fabricated pass.

The small host-only library test build is useful for CI without a GPU:

```bash
cmake -S . -B build-host -DFORGESIGHT_BUILD_GPU=OFF
cmake --build build-host --parallel 2
ctest --test-dir build-host --output-on-failure
```

This mode does **not** build an inspection application and is **not assignment
execution proof**. GitHub CI runs these host tests; execute the CUDA tests in the
lab or on an NVIDIA machine.

C++ uses Google-style naming, two-space indentation, header guards, explicit
ownership, and sparse comments. `.clang-format` selects Google formatting.
Optional developer tools: `clang-format` and `cpplint`; these are not runtime
dependencies. Run cpplint with `--root=include --extensions=cc,h,cu
--filter=-legal/copyright,-build/c++17` over `src`, `include`, and `tests`.
The deliberate library exception is C++17 `std::filesystem`, keeping standalone
Windows/Linux directory handling simple rather than adopting Google's internal
library-approval restrictions. No per-file copyright boilerplate is required.

## Repository layout

- `src/pipeline_cuda.cu`: three CUDA kernels, checked calls, reusable RAII buffers.
- `src/pipeline_cpu.cc`: independent CPU implementation for verification.
- `src/image.cc`, `src/dataset.cc`: strict image I/O and synthetic dataset.
- `src/main.cc`, `src/report.cc`: CLI, batch orchestration, and reporting.
- `include/forgesight`: small public interfaces.
- `tests`, `scripts`, `.github/workflows`: validation and reproducible execution.
- `SUBMISSION.md`: assignment title, publication instructions, and description.
- `artifacts`: verified evidence archives intended for submission/version control.

## Publish and submit

Create an **empty public** repository named `forgesight-cuda` on your preferred
Git host. Then run, replacing the remote URL with the repository you created:

```bash
git init
git add CMakeLists.txt .gitignore .gitattributes .clang-format .github include src tests scripts README.md SUBMISSION.md LICENSE artifacts
git commit -m "Add ForgeSight CUDA surface inspection and execution evidence"
git branch -M main
git remote add origin YOUR_ACTUAL_PUBLIC_REPOSITORY_GIT_URL
git push -u origin main
```

The explicit add list excludes generated input data, local builds, and the
original assignment PDF. Evidence archives remain tracked. Do not upload toolkits
or credentials. Check the public repository in a logged-out browser, then paste
its **main-page URL**, not a clone command or an uncreated placeholder.

For the assignment, use the title/description in `SUBMISSION.md` and upload
`artifacts/forgesight-execution.zip` (or the generated `.tar.gz`). Extract an
archive before opening its HTML report so relative image links work.

License: MIT.
