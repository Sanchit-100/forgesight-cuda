#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "forgesight/image.h"
#include "forgesight/pipeline.h"

namespace forgesight {

void ValidateFilter(const FilterOptions& options) {
  if (options.radius < 0 || options.radius > 32 ||
      !std::isfinite(options.threshold) || options.threshold <= 0.0f ||
      options.threshold > 255.0f || options.min_neighbors < 1 ||
      options.min_neighbors > 9) {
    throw std::invalid_argument(
        "Require radius [0,32], threshold (0,255], min-neighbors [1,9]");
  }
}

BatchResult ProcessCpu(const std::vector<std::uint8_t>& pixels, int width,
                       int height, const FilterOptions& options) {
  ValidateFilter(options);
  const std::size_t image_size = PixelCount(width, height);
  if (pixels.empty() || pixels.size() % image_size != 0) {
    throw std::invalid_argument(
        "CPU batch must contain whole, nonempty images");
  }
  BatchResult result;
  result.residual.resize(pixels.size());
  result.masks.resize(pixels.size());
  std::vector<float> horizontal(pixels.size());
  const int span = 2 * options.radius + 1;
  for (std::size_t base = 0; base < pixels.size(); base += image_size) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        float sum = 0.0f;
        for (int dx = -options.radius; dx <= options.radius; ++dx) {
          sum += pixels[base + static_cast<std::size_t>(y) * width +
                        std::clamp(x + dx, 0, width - 1)];
        }
        horizontal[base + static_cast<std::size_t>(y) * width + x] = sum / span;
      }
    }
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        float sum = 0.0f;
        for (int dy = -options.radius; dy <= options.radius; ++dy) {
          sum += horizontal[base +
                            static_cast<std::size_t>(
                                std::clamp(y + dy, 0, height - 1)) *
                                width +
                            x];
        }
        const std::size_t index =
            base + static_cast<std::size_t>(y) * width + x;
        result.residual[index] = std::fabs(pixels[index] - sum / span);
      }
    }
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        int neighbors = 0;
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (x + dx >= 0 && x + dx < width && y + dy >= 0 &&
                y + dy < height) {
              const std::size_t index =
                  base + static_cast<std::size_t>(y + dy) * width + x + dx;
              neighbors += result.residual[index] >= options.threshold;
            }
          }
        }
        const std::size_t index =
            base + static_cast<std::size_t>(y) * width + x;
        result.masks[index] = result.residual[index] >= options.threshold &&
                                      neighbors >= options.min_neighbors
                                  ? 255
                                  : 0;
      }
    }
  }
  return result;
}

}  // namespace forgesight
