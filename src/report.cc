#include "forgesight/report.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace forgesight {
namespace {

std::string Html(const std::string& text) {
  std::string result;
  for (char c : text) {
    switch (c) {
      case '&':
        result += "&amp;";
        break;
      case '<':
        result += "&lt;";
        break;
      case '>':
        result += "&gt;";
        break;
      case '"':
        result += "&quot;";
        break;
      case '\'':
        result += "&#39;";
        break;
      default:
        result += c;
    }
  }
  return result;
}

std::string Csv(const std::string& text) {
  std::string result = "\"";
  for (char c : text) {
    result += c == '"' ? "\"\"" : std::string(1, c);
  }
  return result + '"';
}

std::string Json(const std::string& text) {
  std::ostringstream output;
  output << '"';
  for (unsigned char c : text) {
    if (c == '"' || c == '\\') {
      output << '\\' << c;
    } else if (c < 32) {
      output << "\\u" << std::hex << std::setfill('0') << std::setw(4)
             << static_cast<int>(c) << std::dec;
    } else {
      output << c;
    }
  }
  output << '"';
  return output.str();
}

struct Totals {
  std::size_t predicted = 0;
  std::size_t labeled = 0;
  std::size_t correct = 0;
  std::size_t true_positive_images = 0;
  std::size_t false_positive_images = 0;
  std::size_t true_negative_images = 0;
  std::size_t false_negative_images = 0;
  std::size_t tp = 0;
  std::size_t fp = 0;
  std::size_t fn = 0;
  double max_error = 0.0;
  std::size_t mismatches = 0;
};

Totals Summarize(const RunSummary& summary) {
  Totals total;
  for (const ImageResult& image : summary.images) {
    total.predicted += image.predicted_defect;
    total.max_error = std::max(total.max_error, image.max_cpu_error);
    total.mismatches += image.mask_mismatches;
    if (image.has_truth) {
      ++total.labeled;
      total.correct += image.predicted_defect == image.expected_defect;
      total.true_positive_images +=
          image.predicted_defect && image.expected_defect;
      total.false_positive_images +=
          image.predicted_defect && !image.expected_defect;
      total.true_negative_images +=
          !image.predicted_defect && !image.expected_defect;
      total.false_negative_images +=
          !image.predicted_defect && image.expected_defect;
      total.tp += image.true_positive_pixels;
      total.fp += image.false_positive_pixels;
      total.fn += image.false_negative_pixels;
    }
  }
  return total;
}

}  // namespace

void WritePreviews(const std::filesystem::path& output, const std::string& stem,
                   const Image& image, const std::vector<float>& residual,
                   const std::vector<std::uint8_t>& mask) {
  const std::size_t count = PixelCount(image.width, image.height);
  if (image.pixels.size() != count || residual.size() != count ||
      mask.size() != count) {
    throw std::invalid_argument("Preview sizes must match the input image");
  }
  std::vector<std::uint8_t> before(count * 3);
  std::vector<std::uint8_t> heatmap(count * 3);
  std::vector<std::uint8_t> overlay(count * 3);
  for (std::size_t i = 0; i < count; ++i) {
    const auto gray = image.pixels[i];
    before[3 * i] = before[3 * i + 1] = before[3 * i + 2] = gray;
    const float strength = std::clamp(residual[i] / 64.0f, 0.0f, 1.0f);
    heatmap[3 * i] = static_cast<std::uint8_t>(255 * strength);
    heatmap[3 * i + 1] = static_cast<std::uint8_t>(80 * strength);
    heatmap[3 * i + 2] = static_cast<std::uint8_t>(45 + 30 * (1 - strength));
    overlay[3 * i] = mask[i] ? 255 : gray;
    overlay[3 * i + 1] = mask[i] ? 40 : gray;
    overlay[3 * i + 2] = mask[i] ? 50 : gray;
  }
  WriteBmp(output / (stem + "_before.bmp"), image.width, image.height, before);
  WriteBmp(output / (stem + "_residual.bmp"), image.width, image.height,
           heatmap);
  WriteBmp(output / (stem + "_after.bmp"), image.width, image.height, overlay);
}

void WriteReports(const std::filesystem::path& output,
                  const RunSummary& summary) {
  const Totals total = Summarize(summary);
  const std::size_t pixels =
      PixelCount(summary.width, summary.height) * summary.images.size();
  const double gpu_ms =
      summary.upload_ms + summary.kernel_ms + summary.download_ms;
  std::ofstream csv(output / "per_image.csv");
  csv << "image,width,height,anomaly_pixels,anomaly_fraction,predicted_label,"
         "expected_label,true_positive_pixels,false_positive_pixels,"
         "false_negative_pixels,max_cpu_error,mask_mismatches\n";
  csv << std::setprecision(9);
  for (const ImageResult& image : summary.images) {
    csv << Csv(image.name) << ',' << summary.width << ',' << summary.height
        << ',' << image.anomaly_pixels << ','
        << static_cast<double>(image.anomaly_pixels) /
               PixelCount(summary.width, summary.height)
        << ',' << (image.predicted_defect ? "defect" : "clean") << ',';
    if (image.has_truth) {
      csv << (image.expected_defect ? "defect" : "clean") << ','
          << image.true_positive_pixels << ',' << image.false_positive_pixels
          << ',' << image.false_negative_pixels;
    } else {
      csv << ",,,";
    }
    csv << ',';
    if (summary.verified) {
      csv << image.max_cpu_error << ',' << image.mask_mismatches;
    } else {
      csv << ',';
    }
    csv << '\n';
  }

  std::ofstream json(output / "summary.json");
  json << std::setprecision(9)
       << "{\n  \"project\": \"ForgeSight\",\n  \"backend\": \"CUDA\",\n"
       << "  \"device\": " << Json(summary.device) << ",\n"
       << "  \"images\": " << summary.images.size() << ",\n"
       << "  \"width\": " << summary.width << ",\n"
       << "  \"height\": " << summary.height << ",\n"
       << "  \"pixels\": " << pixels << ",\n"
       << "  \"batch_size\": " << summary.batch_size << ",\n"
       << "  \"batches\": " << summary.batches << ",\n"
       << "  \"device_buffer_bytes\": " << summary.device_bytes << ",\n"
       << "  \"filter\": {\"radius\": " << summary.filter.radius
       << ", \"threshold\": " << summary.filter.threshold
       << ", \"min_neighbors\": " << summary.filter.min_neighbors
       << ", \"min_defect_pixels\": " << summary.min_defect_pixels << "},\n"
       << "  \"timing_ms\": {\"upload\": " << summary.upload_ms
       << ", \"kernels\": " << summary.kernel_ms
       << ", \"download\": " << summary.download_ms
       << ", \"gpu_total\": " << gpu_ms
       << ", \"cpu_reference\": " << summary.cpu_verification_ms
       << ", \"wall_before_reports\": " << summary.wall_ms << "},\n"
       << "  \"verification\": {\"enabled\": "
       << (summary.verified ? "true" : "false") << ", \"tolerance\": 0.0005"
       << ", \"max_residual_error\": ";
  if (summary.verified) {
    json << total.max_error << ", \"mask_mismatches\": " << total.mismatches;
  } else {
    json << "null, \"mask_mismatches\": null";
  }
  json << "},\n  \"predicted_defect_images\": " << total.predicted << ",\n"
       << "  \"ground_truth\": {\"labeled_images\": " << total.labeled
       << ", \"correct_images\": " << total.correct
       << ", \"true_positive_images\": " << total.true_positive_images
       << ", \"false_positive_images\": " << total.false_positive_images
       << ", \"true_negative_images\": " << total.true_negative_images
       << ", \"false_negative_images\": " << total.false_negative_images
       << ", \"true_positive_pixels\": " << total.tp
       << ", \"false_positive_pixels\": " << total.fp
       << ", \"false_negative_pixels\": " << total.fn << "}\n}\n";

  std::ofstream html(output / "report.html");
  html
      << "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
         "<meta name=\"viewport\" "
         "content=\"width=device-width,initial-scale=1\">"
         "<title>ForgeSight | CUDA surface inspection</title><style>"
         "body{margin:0;background:#101722;color:#e4edf7;font:16px system-ui}"
         "main{max-width:1100px;margin:auto;padding:32px}"
         "h1{font-size:42px;margin:8px 0}h2{margin-top:32px}"
         "p{line-height:1.6;color:#bac9da}.tag{color:#65e3c6}"
         ".stats,.views{display:grid;grid-template-columns:repeat(3,1fr);gap:"
         "16px}"
         ".card,article{background:#1c2838;border:1px solid #32445b;"
         "border-radius:12px;padding:18px;margin-bottom:18px}"
         ".value{font-size:28px;font-weight:bold}img{width:100%;border-radius:"
         "6px}"
         "figure{margin:0}figcaption{padding:8px 0;color:#bac9da}"
         "table{width:100%;border-collapse:collapse;font-size:14px}"
         "th,td{text-align:left;border-bottom:1px solid #32445b;padding:9px}"
         ".table{overflow:auto}@media(max-width:650px){.stats,.views{"
         "grid-template-columns:1fr}main{padding:16px}}</style><main>"
         "<div class=\"tag\">CUDA AT SCALE / REPRODUCIBLE IMAGE "
         "PROCESSING</div>"
         "<h1>ForgeSight</h1><p>Local-contrast inspection of textured "
         "surfaces. "
         "CUDA computes background estimates, residuals, and supported anomaly "
         "masks; the CPU only handles files, reporting, and optional "
         "validation.</p>"
         "<div class=\"stats\"><div class=\"card\"><div class=\"value\">"
      << summary.images.size() << "</div>images in one execution</div>"
      << "<div class=\"card\"><div class=\"value\">" << pixels
      << "</div>pixels processed</div><div class=\"card\"><div class=\"value\">"
      << summary.batches << "</div>GPU batches</div></div><p><b>GPU:</b> "
      << Html(summary.device) << " | Dimensions: " << summary.width << " x "
      << summary.height << " | Batch capacity: " << summary.batch_size
      << " | Device buffers: " << summary.device_bytes << " bytes</p>";
  html << std::fixed << std::setprecision(3)
       << "<p><b>CUDA event timings:</b> kernels " << summary.kernel_ms
       << " ms; upload " << summary.upload_ms << " ms; download "
       << summary.download_ms
       << " ms. Wall time through output images: " << summary.wall_ms
       << " ms. These are single-run measurements, not a "
          "controlled speedup benchmark.</p><p><b>CPU verification:</b> ";
  if (summary.verified) {
    html << "PASS for every pixel. Maximum residual error: "
         << std::setprecision(9) << total.max_error
         << " (tolerance 0.0005); mask mismatches: " << total.mismatches
         << ". CPU reference computation: " << std::setprecision(3)
         << summary.cpu_verification_ms << " ms.";
  } else {
    html << "Not requested. Run with --verify for correctness evidence.";
  }
  html << "</p><p><b>Filter:</b> radius " << summary.filter.radius
       << ", threshold " << summary.filter.threshold << ", minimum neighbors "
       << summary.filter.min_neighbors << "; classify as defect with at least "
       << summary.min_defect_pixels << " mask pixels.</p>";
  if (total.labeled) {
    html << "<p><b>Ground-truth image decisions:</b> " << total.correct << '/'
         << total.labeled << " correct. TP " << total.true_positive_images
         << ", FP " << total.false_positive_images << ", TN "
         << total.true_negative_images << ", FN " << total.false_negative_images
         << ". Pixel TP / FP / FN: " << total.tp << " / " << total.fp << " / "
         << total.fn
         << ". Labels are synthetic, not an industrial validation. "
            "The filter emphasizes pit boundaries rather than filling their "
            "interiors, so image detection and pixel segmentation differ.</p>";
  }
  html << "<h2>Before / residual / after</h2>";
  for (const ImageResult& image : summary.images) {
    if (image.preview.empty()) {
      continue;
    }
    html << "<article><h3>" << Html(image.name) << " &mdash; "
         << (image.predicted_defect ? "defect" : "clean") << " ("
         << image.anomaly_pixels << " mask pixels)</h3><div class=\"views\">";
    const char* suffixes[] = {"_before.bmp", "_residual.bmp", "_after.bmp"};
    const char* captions[] = {"Before: input", "Local-contrast heatmap",
                              "After: detected pixels in red"};
    for (int i = 0; i < 3; ++i) {
      html << "<figure><img loading=\"lazy\" src=\"previews/"
           << Html(image.preview) << suffixes[i] << "\" alt=\"" << captions[i]
           << "\"><figcaption>" << captions[i] << "</figcaption></figure>";
    }
    html << "</div></article>";
  }
  html << "<h2>Every input</h2><p>Machine-readable results: "
          "<a href=\"per_image.csv\">per_image.csv</a> and "
          "<a href=\"summary.json\">summary.json</a>. Full binary masks are "
          "in the masks directory.</p><div class=\"table\"><table><thead><tr>"
          "<th>Image</th><th>Mask pixels</th><th>Prediction</th><th>Truth</th>"
          "</tr></thead><tbody>";
  for (const ImageResult& image : summary.images) {
    html << "<tr><td>" << Html(image.name) << "</td><td>"
         << image.anomaly_pixels << "</td><td>"
         << (image.predicted_defect ? "defect" : "clean") << "</td><td>"
         << (image.has_truth ? (image.expected_defect ? "defect" : "clean")
                             : "unavailable")
         << "</td></tr>";
  }
  html << "</tbody></table></div></main></html>\n";
  csv.close();
  json.close();
  html.close();
  if (!csv || !json || !html) {
    throw std::runtime_error("Cannot write complete run reports");
  }
}

}  // namespace forgesight
