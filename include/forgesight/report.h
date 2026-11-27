#ifndef FORGESIGHT_REPORT_H_
#define FORGESIGHT_REPORT_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "forgesight/image.h"
#include "forgesight/pipeline.h"

namespace forgesight {

struct ImageResult {
  std::string name;
  std::size_t anomaly_pixels = 0;
  bool predicted_defect = false;
  bool has_truth = false;
  bool expected_defect = false;
  std::size_t true_positive_pixels = 0;
  std::size_t false_positive_pixels = 0;
  std::size_t false_negative_pixels = 0;
  double max_cpu_error = 0.0;
  std::size_t mask_mismatches = 0;
  std::string preview;
};

struct RunSummary {
  std::string device;
  int width = 0;
  int height = 0;
  int batch_size = 0;
  int batches = 0;
  FilterOptions filter;
  std::size_t min_defect_pixels = 20;
  std::size_t device_bytes = 0;
  bool verified = false;
  double upload_ms = 0.0;
  double kernel_ms = 0.0;
  double download_ms = 0.0;
  double cpu_verification_ms = 0.0;
  double wall_ms = 0.0;
  std::vector<ImageResult> images;
};

void WritePreviews(const std::filesystem::path& output, const std::string& stem,
                   const Image& image, const std::vector<float>& residual,
                   const std::vector<std::uint8_t>& mask);
void WriteReports(const std::filesystem::path& output,
                  const RunSummary& summary);

}  // namespace forgesight

#endif  // FORGESIGHT_REPORT_H_
