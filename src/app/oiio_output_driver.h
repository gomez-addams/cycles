/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <functional>

#include "session/output_driver.h"

#include "util/string.h"

CCL_NAMESPACE_BEGIN

class OIIOOutputDriver : public OutputDriver {
 public:
  using LogFunction = std::function<void(const string &)>;

  OIIOOutputDriver(const string_view filepath,
                   const string_view pass,
                   const string_view depth_filepath,
                   const string_view field_input_filepath,
                   LogFunction log);
  ~OIIOOutputDriver() override;

  void write_render_tile(const Tile &tile) override;
  bool failed() const { return failed_; }

 protected:
  bool write_pass(const Tile &tile,
                  const string &filepath,
                  const string &pass,
                  const bool depth);
  string filepath_;
  string pass_;
  string depth_filepath_;
  string field_input_filepath_;
  bool write_field_input(const Tile &tile);
  LogFunction log_;
  bool failed_ = false;
};

CCL_NAMESPACE_END
