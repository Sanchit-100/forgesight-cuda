#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "forgesight/image.h"

namespace forgesight {

void GenerateDataset(const std::filesystem::path& output, int count, int width,
                     int height, std::uint32_t seed) {
  const std::size_t pixels = PixelCount(width, height);
  if (count < 1 || count > 100000 || width < 32 || height < 32) {
    throw std::invalid_argument(
        "Generation requires count in [1, 100000] and dimensions >= 32");
  }
  RequireEmptyDirectory(output);
  std::filesystem::create_directory(output / "ground_truth");
  std::ofstream manifest(output / "manifest.csv");
  manifest << "image,kind,seed,width,height,defect_pixels\n";
  std::mt19937 random(seed);
  for (int i = 0; i < count; ++i) {
    Image image{width, height, std::vector<std::uint8_t>(pixels)};
    Image truth{width, height, std::vector<std::uint8_t>(pixels, 0)};
    const double phase = static_cast<double>(random() % 628) / 100.0;
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int noise = static_cast<int>(random() % 7) - 3;
        const double shade = 12.0 * x / width + 8.0 * y / height;
        const double texture = 3.0 * std::sin(0.35 * y + phase);
        image.pixels[static_cast<std::size_t>(y) * width + x] =
            static_cast<std::uint8_t>(110.0 + shade + texture + noise);
      }
    }
    const int kind = i % 3;
    const int center_x = width / 4 + static_cast<int>(random() % (width / 2));
    const int center_y = height / 4 + static_cast<int>(random() % (height / 2));
    const int pit_radius = std::max(3, std::min(width, height) / 40);
    std::size_t defect_pixels = 0;
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int scratch_x = center_x + (y - center_y) / 10;
        const bool scratch = kind == 1 && y >= height / 8 &&
                             y < 7 * height / 8 && std::abs(x - scratch_x) <= 1;
        const int dx = x - center_x;
        const int dy = y - center_y;
        const bool pit =
            kind == 2 && dx * dx + dy * dy <= pit_radius * pit_radius;
        if (scratch || pit) {
          const std::size_t index = static_cast<std::size_t>(y) * width + x;
          image.pixels[index] = static_cast<std::uint8_t>(
              std::max(0, static_cast<int>(image.pixels[index]) - 75));
          truth.pixels[index] = 255;
          ++defect_pixels;
        }
      }
    }
    std::ostringstream name;
    name << "surface_" << std::setfill('0') << std::setw(5) << i << ".pgm";
    WritePgm(output / name.str(), image);
    WritePgm(output / "ground_truth" / name.str(), truth);
    const char* label = kind == 0 ? "clean" : (kind == 1 ? "scratch" : "pit");
    manifest << name.str() << ',' << label << ',' << seed << ',' << width << ','
             << height << ',' << defect_pixels << '\n';
  }
  manifest.close();
  if (!manifest) {
    throw std::runtime_error("Cannot write dataset manifest");
  }
}

}  // namespace forgesight
