#ifndef FORGESIGHT_GPU_PIPELINE_H_
#define FORGESIGHT_GPU_PIPELINE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "forgesight/pipeline.h"

namespace forgesight {

class GpuPipeline {
 public:
  GpuPipeline(int width, int height, int capacity, const FilterOptions& options,
              int device);
  ~GpuPipeline();
  GpuPipeline(const GpuPipeline&) = delete;
  GpuPipeline& operator=(const GpuPipeline&) = delete;

  BatchResult Run(const std::vector<std::uint8_t>& pixels);
  const std::string& device_name() const;
  std::size_t device_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace forgesight

#endif  // FORGESIGHT_GPU_PIPELINE_H_
