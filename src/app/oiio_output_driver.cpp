/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "app/oiio_output_driver.h"

#include "scene/object.h"
#include "scene/scene.h"
#include "util/colorspace.h"
#include "util/image.h"
#include "util/unique_ptr.h"

#include <OpenImageIO/imagebuf.h>
#include <OpenImageIO/imagebufalgo.h>
#include <OpenImageIO/filesystem.h>

#include <cmath>
#include <fstream>

CCL_NAMESPACE_BEGIN

OIIOOutputDriver::OIIOOutputDriver(const string_view filepath,
                                   const string_view pass,
                                   const string_view depth_filepath,
                                   const string_view field_input_filepath,
                                   const string_view native_parent_filepath,
                                   const Scene *native_parent_scene,
                                   const bool field_input_straight,
                                   const bool raw_camera_sample_field,
                                   const RaydiosityReduction raydiosity_reduction,
                                   const string_view render_layers_filepath,
                                   std::vector<RenderLayerPass> render_layers,
                                   LogFunction log)
    : filepath_(filepath),
      pass_(pass),
      depth_filepath_(depth_filepath),
      field_input_filepath_(field_input_filepath),
      native_parent_filepath_(native_parent_filepath),
      render_layers_filepath_(render_layers_filepath),
      render_layers_(std::move(render_layers)),
      native_parent_scene_(native_parent_scene),
      field_input_straight_(field_input_straight),
      raw_camera_sample_field_(raw_camera_sample_field),
      raydiosity_reduction_(raydiosity_reduction),
      log_(log)
{
}

OIIOOutputDriver::~OIIOOutputDriver() = default;

void OIIOOutputDriver::write_render_tile(const Tile &tile)
{
  /* Only write the full buffer, no intermediate tiles. */
  if (!(tile.size == tile.full_size)) {
    return;
  }

  string temporary_parent;
  if (!native_parent_filepath_.empty()) {
    temporary_parent = native_parent_filepath_ + ".tmp-" + OIIO::Filesystem::unique_path();
  }
  bool ok = (temporary_parent.empty() || write_native_parent_records(tile, temporary_parent)) &&
            (field_input_straight_ || write_pass(tile, filepath_, pass_, false)) &&
            (depth_filepath_.empty() || write_pass(tile, depth_filepath_, "depth", true)) &&
            (field_input_filepath_.empty() || write_field_input(tile)) &&
            (render_layers_filepath_.empty() || write_render_layers(tile));
  if (!temporary_parent.empty()) {
    if (ok) {
      string error;
      ok = OIIO::Filesystem::rename(temporary_parent, native_parent_filepath_, error);
      if (!ok) {
        log_(string_printf("Failed to publish native Raydiosity parent records: %s", error.c_str()));
      }
    }
    if (!ok) {
      OIIO::Filesystem::remove(temporary_parent);
    }
  }
  failed_ |= !ok;
}

bool OIIOOutputDriver::write_render_layers(const Tile &tile)
{
  const string temporary = render_layers_filepath_ + ".tmp-" + OIIO::Filesystem::unique_path();
  std::ofstream stream(temporary, std::ios::binary);
  const int width = tile.size.x;
  const int height = tile.size.y;
  stream << "CYCLES_LAYERS_V1\n" << width << ' ' << height << ' ' << render_layers_.size() << '\n';
  for (const auto &layer : render_layers_) {
    if (layer.channels <= 0 || layer.name.empty()) {
      log_("Invalid render layer specification");
      stream.close();
      OIIO::Filesystem::remove(temporary);
      return false;
    }
    const size_t stride = size_t(width) * size_t(layer.channels);
    vector<float> plane(stride * size_t(height));
    if (!stream || !tile.get_pass_pixels(layer.name, layer.channels, plane.data())) {
      log_(string_printf("Failed to read render layer pass %s", layer.name.c_str()));
      stream.close();
      OIIO::Filesystem::remove(temporary);
      return false;
    }
    stream << layer.name << ' ' << layer.channels << '\n';
    for (int row = height - 1; row >= 0 && stream; --row) {
      stream.write(reinterpret_cast<const char *>(plane.data() + size_t(row) * stride),
                   stride * sizeof(float));
    }
  }
  stream.close();
  if (!stream) {
    log_(string_printf("Failed to write render layers %s", render_layers_filepath_.c_str()));
    OIIO::Filesystem::remove(temporary);
    return false;
  }
  string error;
  if (!OIIO::Filesystem::rename(temporary, render_layers_filepath_, error)) {
    log_(string_printf("Failed to publish render layers: %s", error.c_str()));
    OIIO::Filesystem::remove(temporary);
    return false;
  }
  return true;
}

bool OIIOOutputDriver::write_native_parent_records(const Tile &tile, const string &path)
{
  std::ofstream stream(path, std::ios::binary);
  const int width = tile.size.x;
  const int height = tile.size.y;
  stream << "CYCLES_NATIVE_PARENT_V2\n" << width << ' ' << height << '\n';
  const size_t stride = 4 * size_t(width);
  vector<float> plane(stride * height);
  for (const char *name : native_parent_pass_names) {
    if (!stream || !tile.get_pass_pixels(name, 4, plane.data())) {
      log_(string_printf("Failed to read native Raydiosity parent pass %s", name));
      return false;
    }
    for (int row = height - 1; row >= 0 && stream; --row) {
      stream.write(reinterpret_cast<const char *>(plane.data() + size_t(row) * stride),
                   stride * sizeof(float));
    }
  }
  stream << native_parent_scene_->objects.size() << '\n';
  for (const Object *object : native_parent_scene_->objects) {
    stream << object->get_device_index() + 1 << ' ' << object->name.length() << '\n';
    stream.write(object->name.c_str(), object->name.length());
    stream << '\n';
  }
  stream.close();
  if (!stream) {
    log_(string_printf("Failed to write native Raydiosity parent records %s",
                       native_parent_filepath_.c_str()));
    return false;
  }
  return true;
}

bool OIIOOutputDriver::write_field_input(const Tile &tile)
{
  std::ofstream stream(field_input_filepath_, std::ios::binary);
  const int width = tile.size.x;
  const int height = tile.size.y;
  stream << (field_input_straight_ ? "CYCLES_FIELD_INPUT_V3_STRAIGHT\n" :
                                     "CYCLES_FIELD_INPUT_V2\n")
         << width << ' ' << height << '\n';

  /* Write native-endian float color and camera distance planes. */
  const size_t pixel_count = size_t(width) * height;
  vector<float> pixels(pixel_count * 4);
  const auto write_plane = [&](const float *data, const int channels) {
    const size_t stride = size_t(width) * channels;
    for (int row = height - 1; row >= 0 && stream; --row) {
      stream.write(reinterpret_cast<const char *>(data + size_t(row) * stride),
                   stride * sizeof(float));
    }
    return bool(stream);
  };
  bool written = stream && tile.get_pass_pixels(pass_, 4, pixels.data());
  NativeRaydiosityReduction gather = {};
  int remaining = 0, guaranteed = 0;
  if (written && raydiosity_reduction_.accumulator) {
    const int end = raydiosity_reduction_.first + raydiosity_reduction_.count;
    if (size_t(end) > pixel_count) {
      return false;
    }
    /* Use the same top-down sample order as the field and the probe ordinal. */
    auto accumulator = *raydiosity_reduction_.accumulator;
    for (int ordinal = raydiosity_reduction_.first; ordinal < end && !accumulator.done(); ++ordinal) {
      const int row = height - 1 - ordinal / width;
      const int column = ordinal % width;
      const float *rgb = pixels.data() + 4 * (size_t(row) * width + column);
      accumulator.append(make_float3(rgb[0], rgb[1], rgb[2]));
    }
    gather = accumulator.result();
    remaining = accumulator.remaining();
    guaranteed = accumulator.guaranteed();
  }
  if (written && field_input_straight_) {
    vector<float> depths(pixel_count);
    written = tile.get_pass_pixels("primary_hit_depth", 1, depths.data());
    if (written) {
      if (!raw_camera_sample_field_) {
        /* Native limits pixel transparency after sample averaging when any camera ray hit. */
        for (size_t i = 0; i < pixel_count; ++i) {
          if (depths[i] > 0.0f && std::isfinite(depths[i])) {
            pixels[i * 4 + 3] = max(pixels[i * 4 + 3], 1.0f / 256.0f);
          }
        }
      }
      /* Write the float field before the beauty output applies its display gamma in place. */
      written = write_plane(pixels.data(), 4) && write_plane(depths.data(), 1) &&
                write_pass(tile, filepath_, pass_, false, pixels.data());
    }
  }
  else if (written) {
    written = write_plane(pixels.data(), 4) &&
              tile.get_pass_pixels("primary_hit_depth", 1, pixels.data()) &&
              write_plane(pixels.data(), 1);
  }
  stream.close();
  if (!written || !stream) {
    log_(string_printf("Failed to write field input %s", field_input_filepath_.c_str()));
    return false;
  }
  if (raydiosity_reduction_.batched) {
    log_(string_printf("Native Raydiosity batch: %d %d %d %.9g %.9g %.9g",
                       gather.fired,
                       remaining,
                       guaranteed,
                       double(gather.mean.x),
                       double(gather.mean.y),
                       double(gather.mean.z)));
  }
  else if (gather.fired > 0) {
    log_(string_printf("Native Raydiosity reduction: %d %.9g %.9g %.9g",
                       gather.fired,
                       double(gather.mean.x),
                       double(gather.mean.y),
                       double(gather.mean.z)));
  }
  return true;
}

bool OIIOOutputDriver::write_pass(const Tile &tile,
                                  const string &filepath,
                                  const string &pass,
                                  const bool depth,
                                  float *pixels)
{
  log_(string_printf("Writing image %s", filepath.c_str()));

  unique_ptr<ImageOutput> image_output(ImageOutput::create(filepath));
  if (image_output == nullptr) {
    log_("Failed to create image file");
    return false;
  }

  const int width = tile.size.x;
  const int height = tile.size.y;

  const int channels = depth ? 1 : 4;
  ImageSpec spec(width, height, channels, TypeDesc::FLOAT);
  if (depth) {
    spec.channelnames = {"Z"};
    spec.z_channel = 0;
  }
  else if (field_input_straight_) {
    spec.attribute("oiio:UnassociatedAlpha", 1);
  }
  vector<float> pass_pixels;
  if (pixels == nullptr) {
    pass_pixels.resize(size_t(width) * height * channels);
    pixels = pass_pixels.data();
    if (!tile.get_pass_pixels(pass, channels, pixels)) {
      log_("Failed to read render pass pixels");
      return false;
    }
  }
  if (!image_output->open(filepath, spec)) {
    log_("Failed to open image file");
    return false;
  }

  /* Manipulate offset and stride to convert from bottom-up to top-down convention. */
  OIIO::ImageBuf image_buffer(spec,
                              pixels + size_t(height - 1) * width * channels,
                              AutoStride,
                              -ptrdiff_t(width) * channels * ptrdiff_t(sizeof(float)),
                              AutoStride);

  /* Apply gamma correction for (some) non-linear file formats.
   * TODO: use OpenColorIO view transform if available. */
  if (!depth && ColorSpaceManager::detect_known_colorspace(
          u_colorspace_auto, "", image_output->format_name(), true) == u_colorspace_srgb)
  {
    const float g = 1.0f / 2.2f;
    OIIO::ImageBufAlgo::pow(image_buffer, image_buffer, {g, g, g, 1.0f});
  }

  /* Write to disk and close */
  image_buffer.set_write_format(TypeDesc::FLOAT);
  const bool written = image_buffer.write(image_output.get());
  const bool closed = image_output->close();
  if (!written || !closed) {
    log_(string_printf("Failed to write image %s", filepath.c_str()));
  }
  return written && closed;
}

CCL_NAMESPACE_END
