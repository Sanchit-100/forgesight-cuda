#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "forgesight/gpu_pipeline.h"
#include "forgesight/image.h"

namespace forgesight {
namespace {

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void LogCleanup(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA cleanup error (%s): %s\n", operation,
                 cudaGetErrorString(status));
  }
}

template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) {
    CheckCuda(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)),
              "cudaMalloc");
  }
  ~DeviceBuffer() { LogCleanup(cudaFree(data_), "cudaFree"); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* data() const { return data_; }

 private:
  T* data_ = nullptr;
};

class Event {
 public:
  Event() { CheckCuda(cudaEventCreate(&event_), "cudaEventCreate"); }
  ~Event() { LogCleanup(cudaEventDestroy(event_), "cudaEventDestroy"); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  cudaEvent_t get() const { return event_; }
  void Record() { CheckCuda(cudaEventRecord(event_), "cudaEventRecord"); }

 private:
  cudaEvent_t event_ = nullptr;
};

__global__ void HorizontalMeanKernel(const std::uint8_t* input,
                                     float* horizontal, int width,
                                     std::size_t count, int radius) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) {
    return;
  }
  const int x = static_cast<int>(index % width);
  const std::size_t row = index - x;
  float sum = 0.0f;
  for (int dx = -radius; dx <= radius; ++dx) {
    sum += input[row + max(0, min(width - 1, x + dx))];
  }
  horizontal[index] = sum / (2 * radius + 1);
}

__global__ void VerticalResidualKernel(const std::uint8_t* input,
                                       const float* horizontal, float* residual,
                                       int width, int height, std::size_t count,
                                       int radius) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) {
    return;
  }
  const std::size_t image_size = static_cast<std::size_t>(width) * height;
  const std::size_t base = index / image_size * image_size;
  const int x = static_cast<int>(index % width);
  const int y = static_cast<int>((index - base) / width);
  float sum = 0.0f;
  for (int dy = -radius; dy <= radius; ++dy) {
    sum +=
        horizontal[base +
                   static_cast<std::size_t>(max(0, min(height - 1, y + dy))) *
                       width +
                   x];
  }
  residual[index] = fabsf(input[index] - sum / (2 * radius + 1));
}

__global__ void SupportedMaskKernel(const float* residual, std::uint8_t* mask,
                                    int width, int height, std::size_t count,
                                    float threshold, int min_neighbors) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) {
    return;
  }
  const std::size_t image_size = static_cast<std::size_t>(width) * height;
  const std::size_t base = index / image_size * image_size;
  const int x = static_cast<int>(index % width);
  const int y = static_cast<int>((index - base) / width);
  int neighbors = 0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height) {
        neighbors += residual[base + static_cast<std::size_t>(y + dy) * width +
                              x + dx] >= threshold;
      }
    }
  }
  mask[index] =
      residual[index] >= threshold && neighbors >= min_neighbors ? 255 : 0;
}

float Elapsed(const Event& start, const Event& stop) {
  float elapsed = 0.0f;
  CheckCuda(cudaEventElapsedTime(&elapsed, start.get(), stop.get()),
            "cudaEventElapsedTime");
  return elapsed;
}

}  // namespace

struct GpuPipeline::Impl {
  Impl(int image_width, int image_height, int capacity,
       const FilterOptions& filter)
      : width(image_width),
        height(image_height),
        options(filter),
        pixel_capacity(PixelCount(width, height) * capacity),
        input(pixel_capacity),
        horizontal(pixel_capacity),
        residual(pixel_capacity),
        masks(pixel_capacity) {}

  int width;
  int height;
  FilterOptions options;
  std::size_t pixel_capacity;
  std::string device;
  DeviceBuffer<std::uint8_t> input;
  DeviceBuffer<float> horizontal;
  DeviceBuffer<float> residual;
  DeviceBuffer<std::uint8_t> masks;
  Event start;
  Event uploaded;
  Event processed;
  Event downloaded;
};

GpuPipeline::GpuPipeline(int width, int height, int capacity,
                         const FilterOptions& options, int device) {
  ValidateFilter(options);
  PixelCount(width, height);
  if (capacity < 1 || capacity > 1024 || device < 0) {
    throw std::invalid_argument(
        "Require batch capacity [1,1024] and device >= 0");
  }
  int device_count = 0;
  CheckCuda(cudaGetDeviceCount(&device_count),
            "cudaGetDeviceCount (an NVIDIA CUDA GPU is required)");
  if (device >= device_count) {
    throw std::runtime_error("Requested CUDA device does not exist");
  }
  CheckCuda(cudaSetDevice(device), "cudaSetDevice");
  cudaDeviceProp properties{};
  CheckCuda(cudaGetDeviceProperties(&properties, device),
            "cudaGetDeviceProperties");
  impl_ = std::make_unique<Impl>(width, height, capacity, options);
  impl_->device = properties.name;
}

GpuPipeline::~GpuPipeline() = default;

BatchResult GpuPipeline::Run(const std::vector<std::uint8_t>& pixels) {
  Impl& work = *impl_;
  if (pixels.empty() ||
      pixels.size() % PixelCount(work.width, work.height) != 0 ||
      pixels.size() > work.pixel_capacity) {
    throw std::invalid_argument(
        "GPU batch is empty, incomplete, or over capacity");
  }
  BatchResult result;
  result.residual.resize(pixels.size());
  result.masks.resize(pixels.size());
  work.start.Record();
  CheckCuda(cudaMemcpy(work.input.data(), pixels.data(), pixels.size(),
                       cudaMemcpyHostToDevice),
            "Upload images");
  work.uploaded.Record();
  constexpr int kThreads = 256;
  const unsigned int blocks =
      static_cast<unsigned int>((pixels.size() + kThreads - 1) / kThreads);
  HorizontalMeanKernel<<<blocks, kThreads>>>(
      work.input.data(), work.horizontal.data(), work.width, pixels.size(),
      work.options.radius);
  CheckCuda(cudaGetLastError(), "Launch HorizontalMeanKernel");
  VerticalResidualKernel<<<blocks, kThreads>>>(
      work.input.data(), work.horizontal.data(), work.residual.data(),
      work.width, work.height, pixels.size(), work.options.radius);
  CheckCuda(cudaGetLastError(), "Launch VerticalResidualKernel");
  SupportedMaskKernel<<<blocks, kThreads>>>(
      work.residual.data(), work.masks.data(), work.width, work.height,
      pixels.size(), work.options.threshold, work.options.min_neighbors);
  CheckCuda(cudaGetLastError(), "Launch SupportedMaskKernel");
  work.processed.Record();
  CheckCuda(cudaMemcpy(result.residual.data(), work.residual.data(),
                       pixels.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "Download residuals");
  CheckCuda(cudaMemcpy(result.masks.data(), work.masks.data(), pixels.size(),
                       cudaMemcpyDeviceToHost),
            "Download masks");
  work.downloaded.Record();
  CheckCuda(cudaEventSynchronize(work.downloaded.get()), "Complete GPU batch");
  result.upload_ms = Elapsed(work.start, work.uploaded);
  result.kernel_ms = Elapsed(work.uploaded, work.processed);
  result.download_ms = Elapsed(work.processed, work.downloaded);
  return result;
}

const std::string& GpuPipeline::device_name() const { return impl_->device; }

std::size_t GpuPipeline::device_bytes() const {
  return impl_->pixel_capacity * (2 * sizeof(float) + 2 * sizeof(std::uint8_t));
}

}  // namespace forgesight
