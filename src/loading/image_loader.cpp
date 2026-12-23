#include "image_data.hpp"
#include "../../third_party/stb_image.h"
#include <memory>
#include <utility>

bool load_rgba_image(const std::string& path, image_data& output, std::string& error) {
    image_data next;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> decoded(
        stbi_load(path.c_str(), &next.width, &next.height, &next.source_channels, 4),
        &stbi_image_free);
    if(!decoded){
        const char* reason = stbi_failure_reason();
        error = path + ": " + (reason ? reason : "Image decoding failed.");
        return false;
    }
    const auto bytes = static_cast<std::size_t>(next.width) * next.height * 4;
    next.pixels.assign(decoded.get(), decoded.get() + bytes);
    output = std::move(next);
    error.clear();
    return true;
}
