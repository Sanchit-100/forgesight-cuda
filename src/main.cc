#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "forgesight/gpu_pipeline.h"
#include "forgesight/image.h"
#include "forgesight/pipeline.h"
#include "forgesight/report.h"

namespace forgesight {
namespace {

using Clock = std::chrono::steady_clock;
using Options = std::map<std::string, std::string>;
constexpr double kResidualTolerance = 0.0005;

double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void PrintHelp() {
  std::cout
      << "ForgeSight: CUDA local-contrast surface inspection\n\n"
      << "forgesight generate [--output data/surfaces] [--count 256]\n"
      << "  [--width 256] [--height 256] [--seed 42]\n"
      << "forgesight inspect [--input data/surfaces] [--output "
         "results/inspection]\n"
      << "  [--batch-size 32] [--radius 4] [--threshold 18] [--min-neighbors "
         "3]\n"
      << "  [--min-defect-pixels 20] [--preview-count 9] [--device 0] "
         "[--verify]\n"
      << "forgesight self-test [--device 0]\n\n"
      << "Input: a directory of same-size, binary 8-bit P5 .pgm images.\n"
      << "Optional labels: input/ground_truth/<same-filename>.pgm (0/255).\n"
      << "Output directories must be empty. inspect always requires CUDA;\n"
      << "--verify additionally compares every GPU pixel with a CPU "
         "reference.\n";
}

Options ParseOptions(int argc, char** argv,
                     const std::set<std::string>& allowed) {
  Options options;
  for (int i = 2; i < argc; ++i) {
    const std::string name = argv[i];
    if (!allowed.count(name)) {
      throw std::invalid_argument("Unknown option: " + name);
    }
    if (options.count(name)) {
      throw std::invalid_argument("Duplicate option: " + name);
    }
    if (name == "--verify") {
      options[name] = "true";
    } else {
      if (++i == argc || std::string(argv[i]).rfind("--", 0) == 0) {
        throw std::invalid_argument("Missing value for " + name);
      }
      options[name] = argv[i];
    }
  }
  return options;
}

std::string Get(const Options& options, const std::string& name,
                const std::string& fallback) {
  const auto found = options.find(name);
  return found == options.end() ? fallback : found->second;
}

std::int64_t Integer(const Options& options, const std::string& name,
                     std::int64_t fallback, std::int64_t minimum,
                     std::int64_t maximum) {
  const std::string text = Get(options, name, std::to_string(fallback));
  std::size_t used = 0;
  const std::int64_t value = std::stoll(text, &used);
  if (used != text.size() || value < minimum || value > maximum) {
    throw std::invalid_argument(name + " must be in [" +
                                std::to_string(minimum) + "," +
                                std::to_string(maximum) + "]");
  }
  return value;
}

FilterOptions Filter(const Options& options) {
  FilterOptions filter;
  filter.radius = static_cast<int>(Integer(options, "--radius", 4, 0, 32));
  filter.min_neighbors =
      static_cast<int>(Integer(options, "--min-neighbors", 3, 1, 9));
  const std::string threshold = Get(options, "--threshold", "18");
  std::size_t used = 0;
  filter.threshold = std::stof(threshold, &used);
  if (used != threshold.size()) {
    throw std::invalid_argument("Invalid --threshold value");
  }
  ValidateFilter(filter);
  return filter;
}

void Compare(const BatchResult& gpu, const BatchResult& cpu, std::size_t offset,
             std::size_t count, ImageResult* result) {
  for (std::size_t i = offset; i < offset + count; ++i) {
    const double error =
        std::fabs(static_cast<double>(gpu.residual.at(i)) - cpu.residual.at(i));
    if (!std::isfinite(error)) {
      throw std::runtime_error(
          "Nonfinite GPU/CPU residual during verification");
    }
    result->max_cpu_error = std::max(result->max_cpu_error, error);
    result->mask_mismatches += gpu.masks.at(i) != cpu.masks.at(i);
  }
  if (result->max_cpu_error > kResidualTolerance ||
      result->mask_mismatches != 0) {
    throw std::runtime_error(
        "GPU verification FAILED for " + result->name +
        ": max residual error " + std::to_string(result->max_cpu_error) +
        ", mask mismatches " + std::to_string(result->mask_mismatches));
  }
}

void Inspect(const Options& options) {
  const auto started = Clock::now();
  RunSummary summary;
  summary.filter = Filter(options);
  summary.batch_size =
      static_cast<int>(Integer(options, "--batch-size", 32, 1, 1024));
  summary.min_defect_pixels = static_cast<std::size_t>(
      Integer(options, "--min-defect-pixels", 20, 1, 67108864));
  summary.verified = options.count("--verify") != 0;
  const int previews =
      static_cast<int>(Integer(options, "--preview-count", 9, 0, 100));
  const int device = static_cast<int>(Integer(options, "--device", 0, 0, 1024));
  const std::filesystem::path input = Get(options, "--input", "data/surfaces");
  const std::filesystem::path output =
      Get(options, "--output", "results/inspection");
  if (!std::filesystem::is_directory(input)) {
    throw std::runtime_error("Input directory does not exist: " +
                             input.string());
  }
  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(input)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  if (files.empty()) {
    throw std::runtime_error("No .pgm inputs found in " + input.string());
  }
  const Image first = ReadPgm(files.front());
  summary.width = first.width;
  summary.height = first.height;
  const std::size_t image_size = PixelCount(first.width, first.height);
  GpuPipeline gpu(first.width, first.height, summary.batch_size, summary.filter,
                  device);
  summary.device = gpu.device_name();
  summary.device_bytes = gpu.device_bytes();
  RequireEmptyDirectory(output);
  std::filesystem::create_directory(output / "masks");
  std::filesystem::create_directory(output / "previews");
  std::cout << "backend=CUDA device=\"" << summary.device << "\"\n"
            << "images=" << files.size() << " dimensions=" << first.width << 'x'
            << first.height << " pixels=" << files.size() * image_size
            << " batch_capacity=" << summary.batch_size
            << " device_buffer_bytes=" << summary.device_bytes << '\n';
  for (std::size_t begin = 0; begin < files.size();
       begin += summary.batch_size) {
    const std::size_t end = std::min(files.size(), begin + summary.batch_size);
    std::vector<Image> images;
    std::vector<std::uint8_t> pixels;
    pixels.reserve((end - begin) * image_size);
    for (std::size_t i = begin; i < end; ++i) {
      Image image = ReadPgm(files[i]);
      if (image.width != first.width || image.height != first.height) {
        throw std::runtime_error("Mixed input dimensions: " +
                                 files[i].string());
      }
      pixels.insert(pixels.end(), image.pixels.begin(), image.pixels.end());
      images.push_back(std::move(image));
    }
    const BatchResult processed = gpu.Run(pixels);
    summary.upload_ms += processed.upload_ms;
    summary.kernel_ms += processed.kernel_ms;
    summary.download_ms += processed.download_ms;
    BatchResult reference;
    if (summary.verified) {
      const auto cpu_started = Clock::now();
      reference = ProcessCpu(pixels, first.width, first.height, summary.filter);
      summary.cpu_verification_ms += Milliseconds(cpu_started);
    }
    for (std::size_t i = begin; i < end; ++i) {
      const std::size_t offset = (i - begin) * image_size;
      ImageResult result;
      result.name = files[i].filename().string();
      if (summary.verified) {
        Compare(processed, reference, offset, image_size, &result);
      }
      Image mask{first.width, first.height,
                 std::vector<std::uint8_t>(
                     processed.masks.begin() + offset,
                     processed.masks.begin() + offset + image_size)};
      result.anomaly_pixels = static_cast<std::size_t>(
          std::count(mask.pixels.begin(), mask.pixels.end(), 255));
      result.predicted_defect =
          result.anomaly_pixels >= summary.min_defect_pixels;
      const auto truth_path = input / "ground_truth" / files[i].filename();
      if (std::filesystem::exists(truth_path)) {
        const Image truth = ReadPgm(truth_path);
        if (truth.width != first.width || truth.height != first.height) {
          throw std::runtime_error(
              "Ground-truth dimensions do not match input");
        }
        result.has_truth = true;
        for (std::size_t p = 0; p < image_size; ++p) {
          if (truth.pixels[p] != 0 && truth.pixels[p] != 255) {
            throw std::runtime_error("Ground-truth pixels must be 0 or 255");
          }
          const bool expected = truth.pixels[p] == 255;
          const bool predicted = mask.pixels[p] == 255;
          result.expected_defect = result.expected_defect || expected;
          result.true_positive_pixels += expected && predicted;
          result.false_positive_pixels += !expected && predicted;
          result.false_negative_pixels += expected && !predicted;
        }
      }
      WritePgm(output / "masks" / files[i].filename(), mask);
      if (i < static_cast<std::size_t>(previews)) {
        std::ostringstream stem;
        stem << "sample_" << std::setfill('0') << std::setw(3) << i;
        result.preview = stem.str();
        const std::vector<float> residual(
            processed.residual.begin() + offset,
            processed.residual.begin() + offset + image_size);
        WritePreviews(output / "previews", result.preview, images[i - begin],
                      residual, mask.pixels);
      }
      summary.images.push_back(std::move(result));
    }
    ++summary.batches;
    std::cout << "batch=" << summary.batches << " images=" << end - begin
              << " processed_total=" << end
              << " kernel_ms=" << processed.kernel_ms << '\n';
  }
  summary.wall_ms = Milliseconds(started);
  WriteReports(output, summary);
  std::size_t correct = 0;
  std::size_t labeled = 0;
  std::size_t defects = 0;
  double max_error = 0.0;
  for (const ImageResult& image : summary.images) {
    defects += image.predicted_defect;
    max_error = std::max(max_error, image.max_cpu_error);
    if (image.has_truth) {
      ++labeled;
      correct += image.predicted_defect == image.expected_defect;
    }
  }
  std::cout << std::setprecision(9)
            << "SUCCESS images=" << summary.images.size()
            << " pixels=" << summary.images.size() * image_size
            << " batches=" << summary.batches
            << " predicted_defects=" << defects
            << "\nkernel_ms=" << summary.kernel_ms
            << " upload_ms=" << summary.upload_ms
            << " download_ms=" << summary.download_ms
            << " wall_before_reports_ms=" << summary.wall_ms << '\n';
  if (summary.verified) {
    std::cout << "VERIFICATION PASS all_pixels=true max_residual_error="
              << max_error << " tolerance=" << kResidualTolerance
              << " mask_mismatches=0 cpu_reference_ms="
              << summary.cpu_verification_ms << '\n';
  }
  if (labeled) {
    std::cout << "ground_truth_correct_images=" << correct << '/' << labeled
              << '\n';
  }
  std::cout << "report=" << (output / "report.html").string() << '\n';
}

void SelfTest(int device) {
  const int shapes[][2] = {{1, 1}, {2, 3}, {17, 13}, {32, 19}, {65, 33}};
  const FilterOptions filters[] = {
      {0, 18.0f, 1}, {1, 25.0f, 3}, {4, 18.0f, 3}, {7, 40.0f, 9}};
  int cases = 0;
  for (const auto& shape : shapes) {
    const std::size_t image_size = PixelCount(shape[0], shape[1]);
    std::vector<std::uint8_t> pixels(image_size * 3);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
      const std::size_t image = i / image_size;
      pixels[i] =
          image == 0
              ? 17
              : static_cast<std::uint8_t>((i * 13 + (i / shape[0]) * 7) % 256);
    }
    for (const FilterOptions& filter : filters) {
      GpuPipeline gpu(shape[0], shape[1], 3, filter, device);
      for (int count : {3, 1}) {
        const std::vector<std::uint8_t> batch(
            pixels.begin(), pixels.begin() + image_size * count);
        const BatchResult result = gpu.Run(batch);
        const BatchResult reference =
            ProcessCpu(batch, shape[0], shape[1], filter);
        ImageResult comparison;
        comparison.name = "self-test";
        Compare(result, reference, 0, batch.size(), &comparison);
        ++cases;
      }
      bool rejected = false;
      try {
        gpu.Run(std::vector<std::uint8_t>(image_size * 4));
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      if (!rejected) {
        throw std::runtime_error("GPU failed to reject over-capacity batch");
      }
      rejected = false;
      try {
        gpu.Run({});
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      if (!rejected) {
        throw std::runtime_error("GPU failed to reject empty batch");
      }
    }
  }
  std::cout << "CUDA SELF-TEST PASS cases=" << cases
            << " masks=exact residual_tolerance=" << kResidualTolerance
            << " (tiny images, edges, nonmultiple blocks, batch isolation, "
               "partial final batches, invalid batches)\n";
}

int Run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  const std::string command = argv[1];
  if (argc == 3 && std::string(argv[2]) == "--help" &&
      (command == "generate" || command == "inspect" ||
       command == "self-test")) {
    PrintHelp();
    return 0;
  }
  if (command == "generate") {
    const Options options = ParseOptions(
        argc, argv, {"--output", "--count", "--width", "--height", "--seed"});
    const auto count =
        static_cast<int>(Integer(options, "--count", 256, 1, 100000));
    const auto width =
        static_cast<int>(Integer(options, "--width", 256, 32, 8192));
    const auto height =
        static_cast<int>(Integer(options, "--height", 256, 32, 8192));
    const auto seed = static_cast<std::uint32_t>(
        Integer(options, "--seed", 42, 0, 4294967295LL));
    const std::filesystem::path output =
        Get(options, "--output", "data/surfaces");
    GenerateDataset(output, count, width, height, seed);
    std::cout << "GENERATED images=" << count << " dimensions=" << width << 'x'
              << height << " pixels=" << PixelCount(width, height) * count
              << " seed=" << seed << " output=" << output.string() << '\n';
  } else if (command == "inspect") {
    const Options options =
        ParseOptions(argc, argv,
                     {"--input", "--output", "--batch-size", "--radius",
                      "--threshold", "--min-neighbors", "--min-defect-pixels",
                      "--preview-count", "--device", "--verify"});
    Inspect(options);
  } else if (command == "self-test") {
    const Options options = ParseOptions(argc, argv, {"--device"});
    SelfTest(static_cast<int>(Integer(options, "--device", 0, 0, 1024)));
  } else {
    throw std::invalid_argument("Unknown command: " + command);
  }
  return 0;
}

}  // namespace
}  // namespace forgesight

int main(int argc, char** argv) {
  try {
    return forgesight::Run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
}
