#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "forgesight/image.h"
#include "forgesight/pipeline.h"
#include "forgesight/report.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Function>
void RequireFailure(Function function, const std::string& message) {
  bool failed = false;
  try {
    function();
  } catch (const std::exception&) {
    failed = true;
  }
  Require(failed, message);
}

void ImageTests(const std::filesystem::path& root) {
  const forgesight::Image image{3, 2, {10, 13, 32, 35, 0, 255}};
  forgesight::WritePgm(root / "roundtrip.pgm", image);
  Require(forgesight::ReadPgm(root / "roundtrip.pgm").pixels == image.pixels,
          "PGM round trip must preserve whitespace-valued raster bytes");
  {
    std::ofstream output(root / "comments.pgm", std::ios::binary);
    output << "P5\r\n# comment\r\n3 2\r\n255\r\n";
    output.write(reinterpret_cast<const char*>(image.pixels.data()), 6);
  }
  Require(forgesight::ReadPgm(root / "comments.pgm").pixels == image.pixels,
          "PGM comments and CRLF must not consume the first raster byte");
  {
    std::ofstream output(root / "truncated.pgm", std::ios::binary);
    output << "P5\n3 2\n255\nx";
  }
  RequireFailure([&] { forgesight::ReadPgm(root / "truncated.pgm"); },
                 "Truncated input must fail explicitly");
  RequireFailure([&] { forgesight::WritePgm(root / "bad.pgm", {3, 2, {1}}); },
                 "Mismatched output dimensions must fail");
  RequireFailure([] { forgesight::PixelCount(8193, 1); },
                 "Oversize images must fail");
  RequireFailure([&] { forgesight::RequireEmptyDirectory(root); },
                 "Existing data must not be overwritten");
}

void PipelineTests() {
  const std::vector<std::uint8_t> uniform(15, 90);
  const auto flat = forgesight::ProcessCpu(uniform, 5, 3, {4, 18, 3});
  Require(std::all_of(flat.residual.begin(), flat.residual.end(),
                      [](float value) { return value == 0; }),
          "Replicated borders must preserve a uniform image");
  std::vector<std::uint8_t> isolated(25, 0);
  isolated[12] = 255;
  const auto detected = forgesight::ProcessCpu(isolated, 5, 5, {1, 100, 1});
  Require(std::fabs(detected.residual[12] - 255.0f * 8 / 9) < 0.0005,
          "Residual must subtract the 3x3 local mean");
  Require(std::count(detected.masks.begin(), detected.masks.end(), 255) == 1 &&
              detected.masks[12] == 255,
          "A high threshold must select only the center impulse");
  const auto suppressed = forgesight::ProcessCpu(isolated, 5, 5, {1, 100, 3});
  Require(
      std::count(suppressed.masks.begin(), suppressed.masks.end(), 255) == 0,
      "Neighbor support must reject isolated impulses");
  const auto identity = forgesight::ProcessCpu(isolated, 5, 5, {0, 18, 1});
  Require(std::count(identity.masks.begin(), identity.masks.end(), 255) == 0,
          "Radius zero must have zero local contrast");
  std::vector<std::uint8_t> batch(30, 90);
  std::fill(batch.begin() + 15, batch.end(), 210);
  const auto separated = forgesight::ProcessCpu(batch, 5, 3, {4, 18, 3});
  Require(std::all_of(separated.residual.begin(), separated.residual.end(),
                      [](float value) { return value == 0; }),
          "Filtering must not bleed across images in a batch");
  RequireFailure([] { forgesight::ProcessCpu({1, 2}, 2, 2, {}); },
                 "Incomplete images must fail");
  RequireFailure([] { forgesight::ValidateFilter({4, NAN, 3}); },
                 "NaN thresholds must fail");
}

void DatasetTests(const std::filesystem::path& root) {
  forgesight::GenerateDataset(root / "first", 6, 32, 32, 42);
  forgesight::GenerateDataset(root / "second", 6, 32, 32, 42);
  for (int i = 0; i < 6; ++i) {
    const std::string name = "surface_0000" + std::to_string(i) + ".pgm";
    const auto image = forgesight::ReadPgm(root / "first" / name);
    const auto other = forgesight::ReadPgm(root / "second" / name);
    Require(image.pixels == other.pixels,
            "Same seed must reproduce the dataset");
    const auto truth =
        forgesight::ReadPgm(root / "first" / "ground_truth" / name);
    const auto defects =
        std::count(truth.pixels.begin(), truth.pixels.end(), 255);
    Require(
        (defects == 0) == (i % 3 == 0),
        "Clean, scratch, and pit ground truth must match generated classes");
  }
}

void ReportTests(const std::filesystem::path& root) {
  const auto output = root / "reports";
  std::filesystem::create_directory(output);
  forgesight::RunSummary summary;
  summary.device = "test GPU";
  summary.width = 3;
  summary.height = 2;
  forgesight::ImageResult image;
  image.name = "custom,\"<&.pgm";
  summary.images.push_back(image);
  forgesight::WriteReports(output, summary);
  std::ifstream input(output / "per_image.csv");
  const std::string csv((std::istreambuf_iterator<char>(input)), {});
  Require(csv.find("\"custom,\"\"<&.pgm\"") != std::string::npos,
          "CSV must escape user filenames");
  std::ifstream page(output / "report.html");
  const std::string html((std::istreambuf_iterator<char>(page)), {});
  Require(html.find("&lt;&amp;.pgm") != std::string::npos,
          "HTML must escape user filenames");
  Require(html.find("PASS for every pixel") == std::string::npos,
          "Unverified runs must not claim verification");
  forgesight::WriteBmp(output / "small.bmp", 3, 2,
                       std::vector<std::uint8_t>(18, 128));
  Require(std::filesystem::file_size(output / "small.bmp") == 78,
          "BMP rows must include four-byte alignment padding");
}

}  // namespace

int main() {
  const auto nonce =
      std::chrono::steady_clock::now().time_since_epoch().count();
  const auto root = std::filesystem::temp_directory_path() /
                    ("forgesight-core-" + std::to_string(nonce));
  try {
    std::filesystem::create_directory(root);
    ImageTests(root);
    PipelineTests();
    DatasetTests(root);
    ReportTests(root);
    std::filesystem::remove_all(root);
    std::cout << "CORE TESTS PASS (PGM, filter, generation, reports)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CORE TEST FAILURE: " << error.what()
              << "\nTemporary test data: " << root.string() << '\n';
    return 1;
  }
}
