/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "app/oiio_output_driver.h"

#include "util/colorspace.h"
#include "util/image.h"
#include "util/unique_ptr.h"

#include <OpenImageIO/imagebuf.h>
#include <OpenImageIO/imagebufalgo.h>

CCL_NAMESPACE_BEGIN

OIIOOutputDriver::OIIOOutputDriver(const string_view filepath,
                                   const string_view pass,
                                   const string_view depth_filepath,
                                   LogFunction log)
    : filepath_(filepath),
      pass_(pass),
      depth_filepath_(depth_filepath),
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

  if (!write_pass(tile, filepath_, pass_, false) ||
      (!depth_filepath_.empty() && !write_pass(tile, depth_filepath_, "depth", true))) {
    failed_ = true;
  }
}

bool OIIOOutputDriver::write_pass(
    const Tile &tile, const string &filepath, const string &pass, const bool depth)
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
  vector<float> pixels(size_t(width) * height * channels);
  if (!tile.get_pass_pixels(pass, channels, pixels.data())) {
    log_("Failed to read render pass pixels");
    return false;
  }
  if (!image_output->open(filepath, spec)) {
    log_("Failed to open image file");
    return false;
  }

  /* Manipulate offset and stride to convert from bottom-up to top-down convention. */
  OIIO::ImageBuf image_buffer(spec,
                              pixels.data() + size_t(height - 1) * width * channels,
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
