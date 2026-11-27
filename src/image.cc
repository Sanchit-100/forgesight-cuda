#include "forgesight/image.h"

#include <cctype>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace forgesight {
namespace {

std::string ReadToken(std::istream& input) {
  std::string token;
  while (input) {
    const int c = input.peek();
    if (c == '#') {
      input.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    } else if (c != EOF && std::isspace(static_cast<unsigned char>(c))) {
      input.get();
    } else {
      break;
    }
  }
  while (input) {
    const int c = input.peek();
    if (c == EOF || c == '#' || std::isspace(static_cast<unsigned char>(c))) {
      break;
    }
    token.push_back(static_cast<char>(input.get()));
  }
  if (token.empty()) {
    throw std::runtime_error("Missing PGM header field");
  }
  return token;
}

int ParseDimension(const std::string& token) {
  std::size_t used = 0;
  const int value = std::stoi(token, &used);
  if (used != token.size() || value <= 0) {
    throw std::runtime_error("Invalid PGM dimension");
  }
  return value;
}

void WriteLittleEndian(std::ostream& output, std::uint32_t value, int bytes) {
  for (int i = 0; i < bytes; ++i) {
    output.put(static_cast<char>((value >> (8 * i)) & 255));
  }
}

}  // namespace

std::size_t PixelCount(int width, int height) {
  if (width <= 0 || height <= 0 || width > 8192 || height > 8192) {
    throw std::invalid_argument("Image dimensions must be in [1, 8192]");
  }
  return static_cast<std::size_t>(width) * height;
}

Image ReadPgm(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Cannot open image: " + path.string());
  }
  if (ReadToken(input) != "P5") {
    throw std::runtime_error("Expected binary P5 PGM: " + path.string());
  }
  Image image;
  image.width = ParseDimension(ReadToken(input));
  image.height = ParseDimension(ReadToken(input));
  if (ReadToken(input) != "255") {
    throw std::runtime_error("Only 8-bit PGM with maxval 255 is supported");
  }
  const int separator = input.get();
  if (separator == EOF ||
      !std::isspace(static_cast<unsigned char>(separator))) {
    throw std::runtime_error("Missing PGM raster separator");
  }
  // Consume CRLF as one header delimiter, not arbitrary raster whitespace.
  if (separator == '\r' && input.peek() == '\n') {
    input.get();
  }
  image.pixels.resize(PixelCount(image.width, image.height));
  input.read(reinterpret_cast<char*>(image.pixels.data()),
             static_cast<std::streamsize>(image.pixels.size()));
  if (!input) {
    throw std::runtime_error("Truncated PGM raster: " + path.string());
  }
  if (input.peek() != EOF) {
    throw std::runtime_error("Unexpected trailing PGM data: " + path.string());
  }
  return image;
}

void WritePgm(const std::filesystem::path& path, const Image& image) {
  if (image.pixels.size() != PixelCount(image.width, image.height)) {
    throw std::invalid_argument("PGM pixel count does not match dimensions");
  }
  std::ofstream output(path, std::ios::binary);
  output << "P5\n" << image.width << ' ' << image.height << "\n255\n";
  output.write(reinterpret_cast<const char*>(image.pixels.data()),
               static_cast<std::streamsize>(image.pixels.size()));
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write image: " + path.string());
  }
}

void WriteBmp(const std::filesystem::path& path, int width, int height,
              const std::vector<std::uint8_t>& rgb) {
  const std::size_t pixels = PixelCount(width, height);
  if (rgb.size() != pixels * 3) {
    throw std::invalid_argument("BMP RGB size does not match dimensions");
  }
  const std::uint32_t row_bytes =
      (static_cast<std::uint32_t>(width) * 3 + 3) & ~3u;
  const std::uint32_t data_bytes = row_bytes * height;
  std::ofstream output(path, std::ios::binary);
  output.write("BM", 2);
  WriteLittleEndian(output, 54 + data_bytes, 4);
  WriteLittleEndian(output, 0, 4);
  WriteLittleEndian(output, 54, 4);
  WriteLittleEndian(output, 40, 4);
  WriteLittleEndian(output, width, 4);
  WriteLittleEndian(output, height, 4);
  WriteLittleEndian(output, 1, 2);
  WriteLittleEndian(output, 24, 2);
  WriteLittleEndian(output, 0, 4);
  WriteLittleEndian(output, data_bytes, 4);
  for (int i = 0; i < 4; ++i) {
    WriteLittleEndian(output, 0, 4);
  }
  for (int y = height - 1; y >= 0; --y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t offset = (static_cast<std::size_t>(y) * width + x) * 3;
      output.put(static_cast<char>(rgb[offset + 2]));
      output.put(static_cast<char>(rgb[offset + 1]));
      output.put(static_cast<char>(rgb[offset]));
    }
    for (std::uint32_t x = width * 3; x < row_bytes; ++x) {
      output.put(0);
    }
  }
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write BMP: " + path.string());
  }
}

void RequireEmptyDirectory(const std::filesystem::path& path) {
  if (std::filesystem::exists(path) && (!std::filesystem::is_directory(path) ||
                                        !std::filesystem::is_empty(path))) {
    throw std::runtime_error("Refusing to overwrite nonempty output: " +
                             path.string());
  }
  std::filesystem::create_directories(path);
}

}  // namespace forgesight
