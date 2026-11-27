#ifndef FORGESIGHT_IMAGE_H_
#define FORGESIGHT_IMAGE_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace forgesight {

struct Image {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;
};

std::size_t PixelCount(int width, int height);
Image ReadPgm(const std::filesystem::path& path);
void WritePgm(const std::filesystem::path& path, const Image& image);
void WriteBmp(const std::filesystem::path& path, int width, int height,
              const std::vector<std::uint8_t>& rgb);
void RequireEmptyDirectory(const std::filesystem::path& path);
void GenerateDataset(const std::filesystem::path& output, int count, int width,
                     int height, std::uint32_t seed);

}  // namespace forgesight

#endif  // FORGESIGHT_IMAGE_H_
