// ABOUTME: Implements collective AMReX checkpoint I/O and identity validation.
// ABOUTME: Identity and hierarchy metadata are verified before any field read.
#include "checkpoint.hpp"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_VisMF.H>

#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <regex>
#include <sstream>
#include <string_view>

namespace pyquokka::runtime {

namespace {

using Path = std::filesystem::path;

std::string trim_trailing_whitespace(std::string value) {
  while (!value.empty() && (value.back() == '\n' || value.back() == '\r' ||
                            value.back() == ' ' || value.back() == '\t')) {
    value.pop_back();
  }
  return value;
}

std::string read_text(Path const &path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw CheckpointMismatch("checkpoint has no " + path.filename().string() +
                             "; field data were not read");
  }
  std::ostringstream contents;
  contents << stream.rdbuf();
  if (!stream.good() && !stream.eof()) {
    throw CheckpointMismatch("could not read checkpoint metadata " +
                             path.string() + "; field data were not read");
  }
  return trim_trailing_whitespace(contents.str());
}

void write_text(Path const &path, std::string_view value) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) {
    throw std::runtime_error("could not create checkpoint metadata " +
                             path.string());
  }
  stream << value << '\n';
  if (!stream) {
    throw std::runtime_error("could not write checkpoint metadata " +
                             path.string());
  }
}

std::string real_json(double value) {
  std::ostringstream stream;
  stream << std::setprecision(std::numeric_limits<double>::max_digits10)
         << value;
  return stream.str();
}

std::string header_json(int coarse_step, double time, int finest_level) {
  return "{\"checkpoint_safe_point\":\"AFTER_COARSE_STEP\","
         "\"coarse_step\":" +
         std::to_string(coarse_step) +
         ",\"finest_level\":" + std::to_string(finest_level) +
         ",\"flux_debt\":0,\"hierarchy_synchronized\":true,"
         "\"mesh_epoch\":0,\"schema\":4,\"time\":" +
         real_json(time) + "}";
}

int json_integer(std::string const &json, std::string const &key) {
  std::smatch match;
  std::regex const pattern("\\\"" + key + "\\\"\\s*:\\s*([0-9]+)");
  if (!std::regex_search(json, match, pattern)) {
    throw CheckpointMismatch("checkpoint header has no " + key +
                             "; field data were not read");
  }
  return std::stoi(match[1].str());
}

amrex::BoxArray read_box_array(Path const &path) {
  std::ifstream stream(path);
  if (!stream) {
    throw CheckpointMismatch("checkpoint has no " + path.filename().string() +
                             "; field data were not read");
  }
  amrex::BoxArray result;
  if (result.readFrom(stream) == 0) {
    throw CheckpointMismatch("checkpoint grid layout is malformed; field data "
                             "were not read");
  }
  return result;
}

std::string level_metadata(
    int ghost_cells,
    std::optional<std::pair<int, int>> const &fine_bounds = std::nullopt) {
  std::string result = "{";
  if (fine_bounds) {
    result += "\"coarse_bounds\":[" + std::to_string(fine_bounds->first) + "," +
              std::to_string(fine_bounds->second) + "],";
  }
  result += "\"format\":\"AMReX_VisMF\",\"ghost_cells\":" +
            std::to_string(ghost_cells) + ",\"time_slot\":\"old\"}";
  return result;
}

void require_equal(std::string_view name, std::string const &expected,
                   std::string const &actual) {
  if (expected != actual) {
    throw CheckpointMismatch("checkpoint identity mismatch for " +
                             std::string(name) + "; field data were not read");
  }
}

void require_checkpoint_layout(Path const &checkpoint) {
  if (!std::filesystem::is_directory(checkpoint)) {
    throw CheckpointMismatch(
        "checkpoint directory does not exist: " + checkpoint.string() +
        "; field data were not read");
  }
}

std::string json_string(std::string const &json, std::string const &key) {
  std::smatch match;
  std::regex const pattern("\\\"" + key + "\\\"\\s*:\\s*\\\"([^\\\"]*)\\\"");
  if (!std::regex_search(json, match, pattern)) {
    throw CheckpointMismatch("checkpoint manifest has no " + key +
                             "; field data were not read");
  }
  return match[1].str();
}

std::string json_array(std::string const &json, std::string const &key) {
  auto const key_position = json.find("\"" + key + "\"");
  auto const begin = key_position == std::string::npos
                         ? std::string::npos
                         : json.find('[', key_position);
  if (begin == std::string::npos) {
    throw CheckpointMismatch("checkpoint manifest has no " + key +
                             "; field data were not read");
  }
  int depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (std::size_t index = begin; index < json.size(); ++index) {
    char const character = json[index];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (character == '\\') {
        escaped = true;
      } else if (character == '"') {
        in_string = false;
      }
      continue;
    }
    if (character == '"') {
      in_string = true;
    } else if (character == '[') {
      ++depth;
    } else if (character == ']' && --depth == 0) {
      return json.substr(begin, index - begin + 1);
    }
  }
  throw CheckpointMismatch("checkpoint manifest has malformed " + key +
                           "; field data were not read");
}

RestartRecord inspect_impl(Path const &checkpoint,
                           std::string const &expected_manifest,
                           std::string const &expected_plan) {
  require_checkpoint_layout(checkpoint);
  require_equal("software manifest", expected_manifest,
                read_text(checkpoint / "SoftwareManifest.json"));
  require_equal("simulation plan", expected_plan,
                read_text(checkpoint / "SimulationPlan.json"));
  auto const header = read_text(checkpoint / "Header.json");
  std::smatch schema;
  if (!std::regex_search(header, schema,
                         std::regex("\\\"schema\\\"\\s*:\\s*([0-9]+)")) ||
      schema[1].str() != "4") {
    throw CheckpointMismatch(
        "unsupported checkpoint schema; field data were not read");
  }
  if (!std::filesystem::is_regular_file(checkpoint / "DiagnosticState.json")) {
    throw CheckpointMismatch(
        "checkpoint omits diagnostic state; field data were not read");
  }
  return RestartRecord{
      header,
      std::filesystem::is_regular_file(checkpoint / "Diagnostics.json")
          ? read_text(checkpoint / "Diagnostics.json")
          : "[]",
      read_text(checkpoint / "DiagnosticState.json"),
      read_text(checkpoint / "SteeringLog.jsonl"),
  };
}

void verify_hierarchy_metadata(Path const &checkpoint,
                               AmrHierarchy const &hierarchy) {
  for (int level = 0; level < hierarchy.level_count(); ++level) {
    auto const directory = checkpoint / ("Level_" + std::to_string(level));
    auto const bounds = level == 1 ? hierarchy.fine_coarse_bounds()
                                   : std::nullopt;
    require_equal("level " + std::to_string(level) + " metadata",
                  level_metadata(hierarchy.old_state(level).nGrow(), bounds),
                  read_text(directory / "metadata.json"));
    if (read_box_array(directory / "BoxArray") != hierarchy.box_array(level)) {
      throw CheckpointMismatch("checkpoint level grid layout does not match; "
                               "field data were not read");
    }
  }
}

} // namespace

CheckpointManager::CheckpointManager(std::filesystem::path output_directory,
                                     std::string software_manifest_json,
                                     std::string simulation_plan_json)
    : output_directory_(std::move(output_directory)),
      software_manifest_json_(
          trim_trailing_whitespace(std::move(software_manifest_json))),
      simulation_plan_json_(
          trim_trailing_whitespace(std::move(simulation_plan_json))) {
  if (output_directory_.empty() || software_manifest_json_.empty() ||
      simulation_plan_json_.empty()) {
    throw std::invalid_argument(
        "checkpoint output and identity payloads must be configured");
  }
}

std::filesystem::path
CheckpointManager::write(int coarse_step, double time, AmrHierarchy &hierarchy,
                         amrex::MultiFab const &coarse_state,
                         CheckpointPayload const &payload) {
  std::ostringstream name;
  name << "chk" << std::setw(5) << std::setfill('0') << coarse_step;
  Path const destination = output_directory_ / name.str();

  int collision = std::filesystem::exists(destination) ? 1 : 0;
  amrex::ParallelDescriptor::ReduceIntMax(collision);
  if (collision != 0) {
    throw CheckpointExists("checkpoint already exists: " +
                           destination.string());
  }

  int metadata_failed = 0;
  std::string metadata_error;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    try {
      std::filesystem::create_directories(output_directory_);
      std::filesystem::create_directory(destination);
      for (int level = 0; level < hierarchy.level_count(); ++level) {
        auto const directory = destination / ("Level_" + std::to_string(level));
        std::filesystem::create_directory(directory);
        auto const bounds = level == 1 ? hierarchy.fine_coarse_bounds()
                                       : std::nullopt;
        write_text(directory / "metadata.json",
                   level_metadata(hierarchy.old_state(level).nGrow(), bounds));
        std::ofstream boxes(directory / "BoxArray");
        if (!boxes) {
          throw std::runtime_error("could not write checkpoint grid layout");
        }
        hierarchy.box_array(level).writeOn(boxes);
      }
      write_text(destination / "Header.json",
                 header_json(coarse_step, time, hierarchy.finest_level()));
      write_text(destination / "SoftwareManifest.json",
                 software_manifest_json_);
      write_text(destination / "SimulationPlan.json", simulation_plan_json_);
      write_text(destination / "Diagnostics.json", payload.diagnostics_json);
      write_text(destination / "DiagnosticState.json",
                 payload.diagnostic_state_json);
      write_text(destination / "SteeringLog.jsonl", payload.steering_log_jsonl);
    } catch (std::exception const &error) {
      metadata_failed = 1;
      metadata_error = error.what();
    }
  }
  amrex::ParallelDescriptor::ReduceIntMax(metadata_failed);
  if (metadata_failed != 0) {
    throw std::runtime_error(metadata_error.empty()
                                 ? "checkpoint metadata creation failed"
                                 : metadata_error);
  }
  amrex::ParallelDescriptor::Barrier();

  amrex::VisMF::Write(coarse_state,
                      (destination / "Level_0" / "CellState_old").string());
  for (int level = 1; level < hierarchy.level_count(); ++level) {
    amrex::VisMF::Write(
        hierarchy.old_state(level),
        (destination / ("Level_" + std::to_string(level)) / "CellState_old")
            .string());
  }
  amrex::ParallelDescriptor::Barrier();
  written_paths_.push_back(destination);
  return destination;
}

std::vector<std::filesystem::path> const &
CheckpointManager::written_paths() const noexcept {
  return written_paths_;
}

RestartRecord
CheckpointManager::restore(std::filesystem::path const &checkpoint,
                           AmrHierarchy &hierarchy) const {
  return restore(checkpoint, hierarchy, software_manifest_json_,
                 simulation_plan_json_);
}

RestartRecord
CheckpointManager::inspect(std::filesystem::path const &checkpoint,
                           std::string const &expected_software_manifest_json,
                           std::string const &expected_simulation_plan_json) {
  return inspect_impl(checkpoint,
                      trim_trailing_whitespace(expected_software_manifest_json),
                      trim_trailing_whitespace(expected_simulation_plan_json));
}

void CheckpointManager::verify_identity(std::filesystem::path const &checkpoint,
                                        CheckpointIdentity const &expected) {
  require_checkpoint_layout(checkpoint);
  auto const manifest = read_text(checkpoint / "SoftwareManifest.json");
  require_equal("sdk_build_id", expected.sdk_build_id,
                json_string(manifest, "sdk_build_id"));
  require_equal("sdk_header_sha256", expected.sdk_header_sha256,
                json_string(manifest, "sdk_header_sha256"));
  require_equal("runtime_dso_sha256", expected.runtime_dso_sha256,
                json_string(manifest, "runtime_dso_sha256"));
  require_equal("plugins", expected.plugins_json,
                json_array(manifest, "plugins"));
}

RestartRecord
CheckpointManager::restore(std::filesystem::path const &checkpoint,
                           AmrHierarchy &hierarchy,
                           std::string const &expected_software_manifest_json,
                           std::string const &expected_simulation_plan_json) {
  RestartRecord record = inspect(checkpoint, expected_software_manifest_json,
                                 expected_simulation_plan_json);
  int const finest_level = json_integer(record.header_json, "finest_level");
  if (finest_level < 0 || finest_level > hierarchy.maximum_level()) {
    throw CheckpointMismatch(
        "checkpoint finest level exceeds the compiled hierarchy; field data "
        "were not read");
  }
  std::vector<amrex::BoxArray> layouts;
  layouts.reserve(static_cast<std::size_t>(finest_level + 1));
  for (int level = 0; level <= finest_level; ++level) {
    layouts.push_back(read_box_array(
        checkpoint / ("Level_" + std::to_string(level)) / "BoxArray"));
  }
  std::smatch time_match;
  if (!std::regex_search(record.header_json, time_match,
                         std::regex("\\\"time\\\"\\s*:\\s*([-+0-9.eE]+)"))) {
    throw CheckpointMismatch(
        "checkpoint header has no time; field data were not read");
  }
  hierarchy.restore_layouts(layouts, std::stod(time_match[1].str()));
  verify_hierarchy_metadata(checkpoint, hierarchy);
  for (int level = 0; level < hierarchy.level_count(); ++level) {
    amrex::VisMF::Read(
        hierarchy.old_state(level),
        (checkpoint / ("Level_" + std::to_string(level)) / "CellState_old")
            .string());
    hierarchy.copy_old_to_new(level);
  }
  return record;
}

} // namespace pyquokka::runtime
