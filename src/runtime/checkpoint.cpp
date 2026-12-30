// ABOUTME: Implements typed checkpoint metadata and collective AMReX field I/O.
// ABOUTME: All metadata is decoded and validated before restart reads field
// data.
#include "checkpoint.hpp"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_VisMF.H>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>

namespace pyquokka::runtime {

namespace {

using Path = std::filesystem::path;
using compiler::Value;

// AMReX's default header also lists the extrema of every box as text. libc++
// cannot read a subnormal back from text, so one such value made a checkpoint
// unreadable. PyQuokka never uses the extrema; leave them out.
class HeaderWithoutExtrema {
public:
  HeaderWithoutExtrema() : previous_(amrex::VisMF::GetHeaderVersion()) {
    amrex::VisMF::SetHeaderVersion(amrex::VisMF::Header::NoFabHeader_v1);
  }
  ~HeaderWithoutExtrema() { amrex::VisMF::SetHeaderVersion(previous_); }
  HeaderWithoutExtrema(HeaderWithoutExtrema const &) = delete;
  HeaderWithoutExtrema &operator=(HeaderWithoutExtrema const &) = delete;

private:
  amrex::VisMF::Header::Version previous_;
};

[[noreturn]] void mismatch(std::string message) {
  throw CheckpointMismatch(std::move(message) + "; field data were not read");
}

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
    mismatch("checkpoint has no " + path.filename().string());
  }
  std::ostringstream contents;
  contents << stream.rdbuf();
  if (!stream.good() && !stream.eof()) {
    mismatch("could not read checkpoint metadata " + path.string());
  }
  return trim_trailing_whitespace(contents.str());
}

void write_text(Path const &path, std::string_view value) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) {
    amrex::Abort("could not create checkpoint metadata " + path.string());
  }
  stream << value << '\n';
  stream.close();
  if (!stream) {
    amrex::Abort("could not write checkpoint metadata " + path.string());
  }
}

void write_json(Path const &path, Value const &value) {
  write_text(path, compiler::canonical_json(value));
}

Value parse_json(std::string const &text, std::string_view description) {
  try {
    return compiler::parse_json(text);
  } catch (std::exception const &error) {
    mismatch("checkpoint " + std::string(description) + " is malformed (" +
             error.what() + ")");
  }
}

Value parse_json_file(Path const &path, std::string_view description) {
  return parse_json(read_text(path), description);
}

Value::Object const &object(Value const &value, std::string_view description) {
  return common::require_object(
      value, "checkpoint " + std::string(description), mismatch);
}

Value::Array const &array(Value const &value, std::string_view description) {
  return common::require_array(
      value, "checkpoint " + std::string(description), mismatch);
}

Value const &member(Value::Object const &value, std::string const &name,
                    std::string_view description) {
  return common::require_member(
      value, name, "checkpoint " + std::string(description), mismatch);
}

int integer(Value const &value, std::string_view description) {
  return common::require_int(value, "checkpoint " + std::string(description),
                             mismatch);
}

double real(Value const &value, std::string_view description) {
  return common::require_real(value, "checkpoint " + std::string(description),
                              mismatch);
}

bool boolean(Value const &value, std::string_view description) {
  return common::require_bool(value, "checkpoint " + std::string(description),
                              mismatch);
}

std::string string(Value const &value, std::string_view description) {
  return common::require_string(value, "checkpoint " + std::string(description),
                                mismatch);
}

CheckpointHeader decode_header(Value const &value) {
  auto const &fields = object(value, "header");
  auto const safe_point =
      string(member(fields, "checkpoint_safe_point", "header"),
             "header checkpoint_safe_point");
  auto const flux_debt =
      integer(member(fields, "flux_debt", "header"), "header flux_debt");
  auto const synchronized =
      boolean(member(fields, "hierarchy_synchronized", "header"),
              "header hierarchy_synchronized");
  auto const schema =
      integer(member(fields, "schema", "header"), "header schema");
  if (schema != checkpoint_schema_version) {
    mismatch("unsupported checkpoint schema");
  }
  if (safe_point !=
          compiler::safe_point_name(compiler::SafePoint::AfterCoarseStep) ||
      !synchronized || flux_debt != 0) {
    mismatch("checkpoint header is not a synchronized coarse-step snapshot");
  }
  CheckpointHeader result{
      integer(member(fields, "coarse_step", "header"), "header coarse_step"),
      integer(member(fields, "finest_level", "header"), "header finest_level"),
      integer(member(fields, "mesh_epoch", "header"), "header mesh_epoch"),
      real(member(fields, "time", "header"), "header time")};
  if (result.coarse_step < 0 || result.finest_level < 0 ||
      result.finest_level > maximum_checkpoint_finest_level ||
      result.mesh_epoch < 0 || result.time < 0.0) {
    mismatch("checkpoint header contains an out-of-range value");
  }
  return result;
}

LevelMetadata decode_level_metadata(Value const &value, int level) {
  auto const &fields = object(value, "level metadata");
  auto const format = string(member(fields, "format", "level metadata"),
                             "level metadata format");
  auto const time_slot = string(member(fields, "time_slot", "level metadata"),
                                "level metadata time_slot");
  LevelMetadata result{integer(member(fields, "ghost_cells", "level metadata"),
                               "level metadata ghost_cells"),
                       std::nullopt};
  if (auto const found = fields.find("coarse_bounds"); found != fields.end()) {
    auto const &bounds = array(found->second, "level coarse_bounds");
    if (bounds.size() != 2) {
      mismatch("checkpoint level coarse_bounds must have two entries");
    }
    result.coarse_bounds =
        std::pair{integer(bounds[0], "level coarse lower bound"),
                  integer(bounds[1], "level coarse upper bound")};
    if (result.coarse_bounds->first > result.coarse_bounds->second) {
      mismatch("checkpoint level coarse_bounds are reversed");
    }
  }
  if (format != "AMReX_VisMF" || time_slot != "old" || result.ghost_cells < 0 ||
      (level == 0 && result.coarse_bounds)) {
    mismatch("checkpoint level metadata is incompatible");
  }
  return result;
}

DiagnosticState decode_diagnostic_state(Value const &value) {
  DiagnosticState result;
  for (auto const &[instance_id, encoded] : object(value, "diagnostic state")) {
    result.emplace(instance_id,
                   string(encoded, "diagnostic state for " + instance_id));
  }
  return result;
}

std::vector<amrex::Real> decode_boundary_outflow(Value const &value) {
  std::vector<amrex::Real> result;
  for (auto const &item : array(value, "boundary outflow")) {
    result.push_back(common::require_real(
        item, "checkpoint boundary outflow",
        [](std::string const &message) { mismatch(message); }));
  }
  return result;
}

std::optional<std::size_t>
expected_state_components(Value::Object const &plan) {
  auto const found = plan.find("storage");
  if (found == plan.end()) {
    return std::nullopt;
  }
  auto const *items = std::get_if<Value::Array>(&found->second.storage);
  if (items == nullptr) {
    return std::nullopt;
  }
  std::int64_t total = 0;
  for (auto const &entry : *items) {
    auto const *binding = std::get_if<Value::Object>(&entry.storage);
    if (binding == nullptr) {
      continue;
    }
    auto const bundle = binding->find("bundle");
    auto const offset = binding->find("component_offset");
    auto const comps = binding->find("components");
    if (bundle == binding->end() || offset == binding->end() ||
        comps == binding->end()) {
      continue;
    }
    auto const *bundle_name = std::get_if<std::string>(&bundle->second.storage);
    auto const *offset_val = std::get_if<std::int64_t>(&offset->second.storage);
    auto const *comps_val = std::get_if<std::int64_t>(&comps->second.storage);
    if (bundle_name != nullptr && *bundle_name == "cell_state" &&
        offset_val != nullptr && comps_val != nullptr) {
      if (*offset_val < 0 || *comps_val < 0) {
        return std::nullopt;
      }
      total = std::max(total, *offset_val + *comps_val);
    }
  }
  return static_cast<std::size_t>(total);
}

Value::Array decode_steering_log(std::string const &jsonl) {
  Value::Array result;
  std::istringstream lines(jsonl);
  int line_number = 0;
  for (std::string line; std::getline(lines, line);) {
    ++line_number;
    if (line.empty()) {
      continue;
    }
    auto event =
        parse_json(line, "steering log line " + std::to_string(line_number));
    object(event, "steering log event");
    result.push_back(std::move(event));
  }
  return result;
}

std::string encode_steering_log(Value::Array const &events) {
  std::string result;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (index != 0) {
      result += '\n';
    }
    result += compiler::canonical_json(events[index]);
  }
  return result;
}

Value diagnostic_state_value(DiagnosticState const &states) {
  Value::Object result;
  for (auto const &[instance_id, encoded] : states) {
    result.emplace(instance_id, encoded);
  }
  return result;
}

amrex::BoxArray read_box_array(Path const &path) {
  std::ifstream stream(path);
  if (!stream) {
    mismatch("checkpoint has no " + path.filename().string());
  }
  amrex::BoxArray result;
  if (result.readFrom(stream) == 0) {
    mismatch("checkpoint grid layout is malformed");
  }
  return result;
}

void require_checkpoint_layout(Path const &checkpoint) {
  if (!std::filesystem::is_directory(checkpoint)) {
    mismatch("checkpoint directory does not exist: " + checkpoint.string());
  }
}

void require_equal(std::string_view name, Value const &expected,
                   Value const &actual) {
  if (expected != actual) {
    mismatch("checkpoint identity mismatch for " + std::string(name));
  }
}

RestartRecord inspect_impl(Path const &checkpoint,
                           Value::Object const &expected_manifest,
                           Value::Object const &expected_plan) {
  require_checkpoint_layout(checkpoint);
  auto manifest_value = parse_json_file(checkpoint / "SoftwareManifest.json",
                                        "software manifest");
  auto plan_value =
      parse_json_file(checkpoint / "SimulationPlan.json", "simulation plan");
  auto const &manifest = object(manifest_value, "software manifest");
  auto const &plan = object(plan_value, "simulation plan");
  require_equal("software manifest", Value(expected_manifest), manifest_value);
  require_equal("simulation plan", Value(expected_plan), plan_value);

  RestartRecord result;
  result.software_manifest = manifest;
  result.simulation_plan = plan;
  result.header =
      decode_header(parse_json_file(checkpoint / "Header.json", "header"));
  if (std::filesystem::is_regular_file(checkpoint / "Diagnostics.json")) {
    auto diagnostics =
        parse_json_file(checkpoint / "Diagnostics.json", "diagnostics");
    result.diagnostics = array(diagnostics, "diagnostics");
  }
  result.diagnostic_state = decode_diagnostic_state(
      parse_json_file(checkpoint / "DiagnosticState.json", "diagnostic state"));
  result.boundary_outflow = decode_boundary_outflow(
      parse_json_file(checkpoint / "BoundaryOutflow.json", "boundary outflow"));
  if (auto const components = expected_state_components(expected_plan)) {
    std::size_t const expected_size =
        *components * static_cast<std::size_t>(2 * AMREX_SPACEDIM);
    if (result.boundary_outflow.size() != expected_size) {
      mismatch("checkpoint boundary outflow size mismatch: expected " +
               std::to_string(expected_size) + ", got " +
               std::to_string(result.boundary_outflow.size()));
    }
  }
  result.steering_log =
      decode_steering_log(read_text(checkpoint / "SteeringLog.jsonl"));

  result.levels.reserve(
      static_cast<std::size_t>(result.header.finest_level + 1));
  for (int level = 0; level <= result.header.finest_level; ++level) {
    auto const directory = checkpoint / ("Level_" + std::to_string(level));
    result.levels.push_back(CheckpointLevel{
        decode_level_metadata(
            parse_json_file(directory / "metadata.json", "level metadata"),
            level),
        read_box_array(directory / "BoxArray")});
  }
  return result;
}

std::optional<std::pair<int, int>>
expected_fine_coarse_bounds(std::vector<CheckpointLevel> const &levels,
                            int refinement_ratio) {
  if (levels.size() <= 1) {
    return std::nullopt;
  }
  auto const &fine_layout = levels[1].layout;
  if (fine_layout.empty()) {
    mismatch("checkpoint level 1 layout is empty");
  }
  auto const fine_box = fine_layout.minimalBox();
  int const fine_lo = fine_box.smallEnd(0);
  int const fine_hi = fine_box.bigEnd(0) + 1;
  if (fine_lo % refinement_ratio != 0 || fine_hi % refinement_ratio != 0) {
    mismatch("checkpoint level 1 layout is not aligned to coarse cells");
  }
  return std::pair{fine_lo / refinement_ratio, fine_hi / refinement_ratio};
}

LevelMetadata expected_level_metadata(int ghost_cells,
                                      std::optional<std::pair<int, int>>
                                          fine_coarse_bounds,
                                      int level) {
  return {ghost_cells, level == 1 ? fine_coarse_bounds : std::nullopt};
}

} // namespace

compiler::Value CheckpointHeader::canonical() const {
  return Value::Object{
      {"checkpoint_safe_point",
       compiler::safe_point_name(compiler::SafePoint::AfterCoarseStep)},
      {"coarse_step", coarse_step},
      {"finest_level", finest_level},
      {"flux_debt", 0},
      {"hierarchy_synchronized", true},
      {"mesh_epoch", mesh_epoch},
      {"schema", checkpoint_schema_version},
      {"time", time}};
}

compiler::Value LevelMetadata::canonical() const {
  Value::Object result{{"format", "AMReX_VisMF"},
                       {"ghost_cells", ghost_cells},
                       {"time_slot", "old"}};
  if (coarse_bounds) {
    result["coarse_bounds"] =
        Value::Array{coarse_bounds->first, coarse_bounds->second};
  }
  return result;
}

CheckpointManager::CheckpointManager(std::filesystem::path output_directory,
                                     Value::Object software_manifest,
                                     Value::Object simulation_plan)
    : output_directory_(std::move(output_directory)),
      software_manifest_(std::move(software_manifest)),
      simulation_plan_(std::move(simulation_plan)) {
  if (output_directory_.empty()) {
    amrex::Abort("checkpoint output must be configured");
  }
}

std::filesystem::path
CheckpointManager::write(SynchronizedHierarchyView const &view,
                         CheckpointPayload const &payload) try {
  int const coarse_step = view.coarse_step();
  double const time = view.time();
  std::ostringstream name;
  name << "chk" << std::setw(5) << std::setfill('0') << coarse_step;
  Path const destination = output_directory_ / name.str();

  if (amrex::ParallelDescriptor::IOProcessor()) {
    std::error_code error;
    std::filesystem::create_directories(output_directory_, error);
    if (error) {
      amrex::Abort("could not create checkpoint output directory: " +
                   error.message());
    }
    bool const created = std::filesystem::create_directory(destination, error);
    if (error) {
      amrex::Abort("could not create checkpoint directory: " + error.message());
    }
    if (!created) {
      amrex::Abort("checkpoint already exists: " + destination.string());
    }
    for (int level = 0; level < view.level_count(); ++level) {
      auto const directory = destination / ("Level_" + std::to_string(level));
      std::filesystem::create_directory(directory, error);
      if (error) {
        amrex::Abort("could not create checkpoint level directory: " +
                     error.message());
      }
      write_json(
          directory / "metadata.json",
          LevelMetadata{view.state(level).nGrow(),
                        level == 1 ? view.fine_coarse_bounds() : std::nullopt}
              .canonical());
      std::ofstream boxes(directory / "BoxArray");
      view.state(level).boxArray().writeOn(boxes);
      boxes.close();
      if (!boxes) {
        amrex::Abort("could not write checkpoint grid layout");
      }
    }
    CheckpointHeader const header{coarse_step, (view.level_count() - 1),
                                  payload.mesh_epoch, time};
    write_json(destination / "Header.json", header.canonical());
    write_json(destination / "SoftwareManifest.json", software_manifest_);
    write_json(destination / "SimulationPlan.json", simulation_plan_);
    write_json(destination / "Diagnostics.json", payload.diagnostics);
    write_json(destination / "DiagnosticState.json",
               diagnostic_state_value(payload.diagnostic_state));
    auto const &outflow = view.boundary_ledger().totals();
    write_json(destination / "BoundaryOutflow.json",
               Value::Array(outflow.begin(), outflow.end()));
    write_text(destination / "SteeringLog.jsonl",
               encode_steering_log(payload.steering_log));
  }
  // Success synchronization: field writers need the directories created above.
  amrex::ParallelDescriptor::Barrier();

  HeaderWithoutExtrema const header_without_extrema;
  for (int level = 0; level < view.level_count(); ++level) {
    amrex::VisMF::Write(
        view.state(level),
        (destination / ("Level_" + std::to_string(level)) / "CellState_old")
            .string());
  }
  amrex::ParallelDescriptor::Barrier();
  written_paths_.push_back(destination);
  return destination;
} catch (std::exception const &error) {
  amrex::Abort(std::string("checkpoint write failed: ") + error.what());
  return {};
} catch (...) {
  amrex::Abort("checkpoint write failed with an unknown exception");
  return {};
}

std::vector<std::filesystem::path> const &
CheckpointManager::written_paths() const noexcept {
  return written_paths_;
}

void CheckpointManager::clear_written_paths() noexcept {
  written_paths_.clear();
}

RestartRecord
CheckpointManager::inspect(std::filesystem::path const &checkpoint) const {
  return inspect(checkpoint, software_manifest_, simulation_plan_);
}

RestartRecord
CheckpointManager::inspect(std::filesystem::path const &checkpoint,
                           Value::Object const &expected_software_manifest,
                           Value::Object const &expected_simulation_plan) {
  return inspect_impl(checkpoint, expected_software_manifest,
                      expected_simulation_plan);
}

compiler::Value::Object
CheckpointManager::verify_identity(std::filesystem::path const &checkpoint,
                                   CheckpointIdentity const &expected) {
  require_checkpoint_layout(checkpoint);
  auto manifest_value = parse_json_file(checkpoint / "SoftwareManifest.json",
                                        "software manifest");
  auto const &manifest = object(manifest_value, "software manifest");
  require_equal("dimension", AMREX_SPACEDIM,
                member(manifest, "dimension", "software manifest"));
  require_equal("build_id", expected.build_id,
                member(manifest, "build_id", "software manifest"));
  require_equal(
      "native_extension_sha256", expected.native_extension_sha256,
      member(manifest, "native_extension_sha256", "software manifest"));
  require_equal("compiled_components", expected.compiled_components,
                member(manifest, "compiled_components", "software manifest"));
  return manifest;
}

void CheckpointManager::restore_fields(std::filesystem::path const &checkpoint,
                                       AmrHierarchy &hierarchy,
                                       RestartRecord const &record) {
  if (record.header.finest_level < 0 ||
      record.header.finest_level > hierarchy.maximum_level() ||
      record.levels.size() !=
          static_cast<std::size_t>(record.header.finest_level + 1)) {
    mismatch("checkpoint finest level exceeds the compiled hierarchy");
  }
  if (record.levels.empty() ||
      record.levels[0].layout != hierarchy.expected_base_box_array()) {
    mismatch("checkpoint base grid layout does not match");
  }
  for (std::size_t level = 0; level < record.levels.size(); ++level) {
    if (record.levels[level].layout.empty()) {
      mismatch("checkpoint level " + std::to_string(level) +
               " layout is empty");
    }
  }
  int const expected_ghost_cells = hierarchy.ghost_cells();
  auto const fine_bounds =
      expected_fine_coarse_bounds(record.levels, hierarchy.refinement_ratio());
  for (std::size_t level = 0; level < record.levels.size(); ++level) {
    if (record.levels[level].metadata.canonical() !=
        expected_level_metadata(expected_ghost_cells, fine_bounds,
                                static_cast<int>(level))
            .canonical()) {
      mismatch("checkpoint level " + std::to_string(level) +
               " metadata does not match");
    }
  }
  std::vector<amrex::BoxArray> layouts;
  layouts.reserve(record.levels.size());
  for (auto const &level : record.levels) {
    layouts.push_back(level.layout);
  }
  hierarchy.restore_layouts(layouts, record.header.time);
  for (int level = 0; level < hierarchy.level_count(); ++level) {
    if (record.levels[static_cast<std::size_t>(level)].layout !=
        hierarchy.box_array(level)) {
      mismatch("checkpoint level grid layout does not match");
    }
  }
  for (int level = 0; level < hierarchy.level_count(); ++level) {
    amrex::VisMF::Read(
        hierarchy.old_state(level),
        (checkpoint / ("Level_" + std::to_string(level)) / "CellState_old")
            .string());
    hierarchy.copy_old_to_new(level);
  }
}

} // namespace pyquokka::runtime
