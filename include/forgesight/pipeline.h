#ifndef FORGESIGHT_PIPELINE_H_
#define FORGESIGHT_PIPELINE_H_

#include <cstdint>
#include <vector>

namespace forgesight {

struct FilterOptions {
  int radius = 4;
  float threshold = 18.0f;
  int min_neighbors = 3;
};

struct BatchResult {
  std::vector<float> residual;
  std::vector<std::uint8_t> masks;
  float upload_ms = 0.0f;
  float kernel_ms = 0.0f;
  float download_ms = 0.0f;
};

void ValidateFilter(const FilterOptions& options);
BatchResult ProcessCpu(const std::vector<std::uint8_t>& pixels, int width,
                       int height, const FilterOptions& options);

}  // namespace forgesight

#endif  // FORGESIGHT_PIPELINE_H_
