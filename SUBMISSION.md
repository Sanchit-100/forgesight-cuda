# Assignment submission

## Project Title

**ForgeSight: CUDA-Powered Surface Defect Inspection at Scale**

## Code repository URL

**Pending publication.** Create a public repository and publish this project
using the commands in [README.md](README.md#publish-and-submit). Paste its actual
main-page URL into Coursera. No remote repository has been created or uploaded
by this local project setup; do not submit an invented or inaccessible URL.

Before submitting, open the URL while logged out and confirm the source,
README, build/run scripts, tests, and evidence archive are visible.

## Proof of execution artifacts

Upload **[forgesight-execution.zip](artifacts/forgesight-execution.zip)**.

Extract it, then open:

- `small/inspection/report.html`: 256 images, each 256x256.
- `large/inspection/report.html`: 24 images, each 1024x1024.

The archive contains actual GPU execution logs, NVIDIA device information,
test/build logs, manifests, one CSV row and binary output mask per image,
before/after previews, and JSON summaries. It covers **280 images and
41,943,040 pixels**. All pixels passed independent CPU verification with zero
residual error and zero mask mismatches. The reports also distinguish synthetic
image-level classification from pixel-level segmentation.

## Code Project Description

The following text is ready to adapt and paste into the assignment:

> ForgeSight is an end-to-end CUDA image-processing project for inspecting
> scratches and pits on textured surfaces. It generates a reproducible synthetic
> dataset with clean surfaces, narrow scratches, circular pits, gradual lighting
> changes, and noise. Each generated image has a ground-truth mask, making the
> results measurable without relying on third-party image downloads.
>
> The GPU pipeline uses three custom CUDA kernels. A horizontal box filter and
> a vertical filter estimate the local background, then calculate the absolute
> difference between each pixel and that background. A neighborhood-support
> kernel thresholds this local contrast and suppresses isolated responses.
> Images are processed in configurable batches using reused GPU buffers, so
> device memory depends on batch size rather than total dataset size. The CLI
> controls input/output paths, filter parameters, batch capacity, and verification.
>
> Execution on an NVIDIA GeForce GTX 1650 processed 256 small images and 24 large
> images, totaling 41,943,040 pixels. Both runs compared every GPU output pixel
> against an independent CPU implementation: maximum residual error and mask
> mismatches were both zero. Synthetic image-level decisions were correct for all
> 280 inputs. Evidence includes logs, per-image CSV results, binary masks, and an
> offline dashboard with before/after previews.
>
> Important implementation challenges were handling borders without mixing
> adjacent batched images, supporting partial batches, and surfacing CUDA and
> file-write errors. Focused CPU and GPU tests address these cases. The project
> also illustrates why kernel timing must be separated from end-to-end execution:
> transfers, file I/O, validation, and reporting remain part of the workflow.
> The detector is a simple local-contrast baseline, not an industrially validated
> model; it detects pit boundaries more readily than entire pit interiors.

## Rubric checklist

| Requirement | Submission evidence |
|---|---|
| Public code repository main-page URL | Publish first; this field remains pending |
| Complete code submission | `src`, `include`, CMake, tests, and scripts |
| Descriptive README with instructions | [README.md](README.md) |
| Command-line configuration | `generate`, `inspect`, `self-test`, `--help` |
| Google C++ style conventions | Google formatting and configured cpplint pass; documented `std::filesystem` library exception |
| Build and execution support files | CMake plus Bash and PowerShell scripts |
| Actual GPU computation | Three custom CUDA kernels; no CPU inspection fallback |
| Hundreds of small or tens of large inputs | Both: 256 small and 24 large inputs |
| Clear execution proof | Verified ZIP with per-batch logs and all 280 output masks |
| Purpose, algorithms, challenges, and results | Description above and detailed README |

Review the code and description so you can explain the algorithm in your own
words. Do not claim real-world accuracy or a benchmark speedup from these
synthetic, single-run measurements.
