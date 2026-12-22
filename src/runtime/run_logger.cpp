// ABOUTME: Implements human-readable startup banners, throttled progress, and run summaries.
// ABOUTME: All output is emitted strictly on the AMReX I/O rank and flushed promptly.
#include "run_logger.hpp"

#include "value.hpp"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <pyquokka/source/v1/contracts.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace pyquokka::runtime {
namespace {

std::string format_duration(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0.0) {
    seconds = 0.0;
  }
  std::ostringstream out;
  if (seconds < 60.0) {
    out << std::fixed << std::setprecision(1) << seconds << "s";
  } else if (seconds < 3600.0) {
    int const total = static_cast<int>(std::lround(seconds));
    int const minutes = total / 60;
    int const secs = total % 60;
    out << minutes << "m " << std::setw(2) << std::setfill('0') << secs << "s";
  } else {
    int const total = static_cast<int>(std::lround(seconds));
    int const hours = total / 3600;
    int const minutes = (total % 3600) / 60;
    int const secs = total % 60;
    out << hours << "h " << std::setw(2) << std::setfill('0') << minutes << "m "
        << std::setw(2) << std::setfill('0') << secs << "s";
  }
  return out.str();
}

std::string format_step_time(double seconds_per_step) {
  std::ostringstream out;
  if (!std::isfinite(seconds_per_step) || seconds_per_step < 0.0) {
    return "0.00 ms/step";
  }
  if (seconds_per_step >= 1.0) {
    out << std::fixed << std::setprecision(2) << seconds_per_step << " s/step";
  } else if (seconds_per_step >= 1.0e-3) {
    out << std::fixed << std::setprecision(2) << (seconds_per_step * 1.0e3)
        << " ms/step";
  } else {
    out << std::fixed << std::setprecision(1) << (seconds_per_step * 1.0e6)
        << " us/step";
  }
  return out.str();
}

std::string format_rate(double cells_per_second) {
  std::ostringstream out;
  if (!std::isfinite(cells_per_second) || cells_per_second <= 0.0) {
    return "0 cells/s";
  }
  if (cells_per_second >= 1.0e9) {
    out << std::fixed << std::setprecision(2) << (cells_per_second / 1.0e9)
        << " Gcells/s";
  } else if (cells_per_second >= 1.0e6) {
    out << std::fixed << std::setprecision(2) << (cells_per_second / 1.0e6)
        << " Mcells/s";
  } else if (cells_per_second >= 1.0e3) {
    out << std::fixed << std::setprecision(2) << (cells_per_second / 1.0e3)
        << " kcells/s";
  } else {
    out << std::fixed << std::setprecision(1) << cells_per_second << " cells/s";
  }
  return out.str();
}

std::string format_sci(double value, int precision = 3) {
  std::ostringstream out;
  out << std::scientific << std::setprecision(precision) << value;
  return out.str();
}

std::string format_general(double value, int precision = 6) {
  std::ostringstream out;
  out << std::setprecision(precision) << value;
  return out.str();
}

std::string format_hierarchy_levels(AmrHierarchy const &hierarchy) {
  std::ostringstream out;
  for (int level = 0; level < hierarchy.level_count(); ++level) {
    if (level > 0) {
      out << ", ";
    }
    auto const &boxes = hierarchy.box_array(level);
    auto const cells = static_cast<std::uint64_t>(boxes.numPts());
    auto const count = static_cast<std::size_t>(boxes.size());
    out << "L" << level << " " << cells << " cells (" << count
        << (count == 1 ? " box)" : " boxes)");
  }
  return out.str();
}

std::string strip_instance_ordinal(std::string const &instance_id) {
  auto const pos = instance_id.rfind('#');
  if (pos != std::string::npos && pos + 1 < instance_id.size()) {
    return instance_id.substr(0, pos);
  }
  return instance_id;
}

std::string format_component_entry(
    std::string const &instance_id,
    std::map<std::string, std::vector<compiler::RuntimeParameterBinding const *>>
        const &params_by_instance) {
  std::ostringstream out;
  out << strip_instance_ordinal(instance_id);
  auto const found = params_by_instance.find(instance_id);
  if (found != params_by_instance.end() && !found->second.empty()) {
    out << " (";
    for (std::size_t i = 0; i < found->second.size(); ++i) {
      if (i > 0) {
        out << ", ";
      }
      auto const *param = found->second[i];
      out << param->name << "=" << common::canonical_json(param->value);
    }
    out << ")";
  }
  return out.str();
}

} // namespace

LogLevel parse_log_level(std::string_view name) {
  if (name == "quiet") {
    return LogLevel::Quiet;
  }
  if (name == "normal") {
    return LogLevel::Normal;
  }
  if (name == "verbose") {
    return LogLevel::Verbose;
  }
  throw std::invalid_argument("log_level must be 'quiet', 'normal', or 'verbose'");
}

RunLogger::RunLogger(RunLogConfig config) : config_(std::move(config)) {
  if (config_.step_interval < 0) {
    amrex::Abort("log step_interval must be non-negative");
  }
  if (!std::isfinite(config_.min_wall_interval) ||
      config_.min_wall_interval < 0.0) {
    amrex::Abort("log min_wall_interval must be non-negative and finite");
  }
}

bool RunLogger::enabled() const noexcept {
  return config_.level != LogLevel::Quiet;
}

bool RunLogger::verbose() const noexcept {
  return config_.level == LogLevel::Verbose;
}

RunLogConfig const &RunLogger::config() const noexcept { return config_; }

void RunLogger::reset_progress() noexcept {
  last_log_wall_seconds_ = 0.0;
  last_log_steps_taken_ = 0;
  window_cell_updates_ = 0;
  has_logged_step_ = false;
}

void RunLogger::emit(std::string const &text) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::cout << text << std::flush;
}

void RunLogger::log_restore(std::filesystem::path const &checkpoint, int step,
                            double time, int mesh_epoch,
                            AmrHierarchy const &hierarchy) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ostringstream out;
  out << "Restored checkpoint " << checkpoint.string() << " (step=" << step
      << ", t=" << format_general(time) << ", mesh_epoch=" << mesh_epoch
      << ", " << format_hierarchy_levels(hierarchy) << ")\n";
  emit(out.str());
}

void RunLogger::log_run_start(compiler::ExecutionPlan const &plan,
                              AmrHierarchy const &hierarchy,
                              std::filesystem::path const &output_directory,
                              std::string const &plan_hash, int plot_interval,
                              int start_step, double start_time,
                              double stop_time) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  int const nprocs = amrex::ParallelDescriptor::NProcs();
  std::string const short_hash =
      plan_hash.size() > 12 ? plan_hash.substr(0, 12) : plan_hash;
  char const *precision = sizeof(amrex::Real) == 8 ? "double" : "float";

  std::ostringstream out;
  out << "PyQuokka " << AMREX_SPACEDIM << "D (" << precision << ", CPU, "
      << nprocs << (nprocs == 1 ? " MPI rank" : " MPI ranks") << ")";
  if (!short_hash.empty()) {
    out << " | plan " << short_hash;
  }
  out << "\n";

  if (!config_.case_label.empty()) {
    out << "Case:      " << config_.case_label << "\n";
  }

  // Domain line
  out << "Domain:    ";
  for (std::size_t axis = 0; axis < plan.mesh.base_cells.size(); ++axis) {
    if (axis > 0) {
      out << "x";
    }
    out << plan.mesh.base_cells[axis];
  }
  out << " on ";
  for (std::size_t axis = 0; axis < plan.mesh.lower.size(); ++axis) {
    if (axis > 0) {
      out << " x ";
    }
    out << "[" << format_general(plan.mesh.lower[axis]) << ", "
        << format_general(plan.mesh.upper[axis]) << "]";
  }
  out << " (periodic: ";
  for (std::size_t axis = 0; axis < plan.mesh.periodic.size(); ++axis) {
    if (axis > 0) {
      out << ", ";
    }
    out << (plan.mesh.periodic[axis] ? "T" : "F");
  }
  for (std::size_t axis = 0; axis < plan.mesh.boundaries.size(); ++axis) {
    auto const &[lower, upper] = plan.mesh.boundaries[axis];
    out << (axis == 0 ? "; boundaries: " : ", ")
        << compiler::boundary_kind_name(lower) << "/"
        << compiler::boundary_kind_name(upper);
  }
  out << ")\n";

  // AMR line
  out << "AMR:       max_level=" << plan.mesh.max_level
      << ", max_grid_size=" << plan.mesh.max_grid_size;
  if (plan.mesh.max_level > 0) {
    out << ", ref_ratio=" << plan.mesh.refinement_ratio
        << ", subcycling=" << (plan.mesh.subcycling ? "on" : "off");
    if (plan.mesh.regrid_interval > 0) {
      out << ", regrid_interval=" << plan.mesh.regrid_interval;
    }
  }
  out << " | " << format_hierarchy_levels(hierarchy) << "\n";

  // Group parameters by instance_id
  std::map<std::string, std::vector<compiler::RuntimeParameterBinding const *>>
      params_by_instance;
  for (auto const &param : plan.parameters) {
    params_by_instance[param.instance_id].push_back(&param);
  }

  // Unique operator & diagnostic instances in plan order
  std::vector<std::string> operators;
  std::set<std::string> seen_operators;
  std::vector<std::string> diagnostics;
  std::set<std::string> seen_diagnostics;
  int max_stages = 0;
  for (auto const &node : plan.bound_nodes) {
    if (node.op == compiler::NodeOp::Advance ||
        node.op == compiler::NodeOp::ApplySplitSources) {
      max_stages = std::max(max_stages, node.stage_count);
      for (auto const &inv : node.invocations) {
        if (seen_operators.insert(inv.instance_id).second) {
          operators.push_back(inv.instance_id);
        }
      }
    } else if (node.op == compiler::NodeOp::Diagnostics) {
      for (auto const &inv : node.invocations) {
        if (seen_diagnostics.insert(inv.instance_id).second) {
          diagnostics.push_back(inv.instance_id);
        }
      }
    }
  }

  if (!operators.empty()) {
    out << "Physics:   ";
    for (std::size_t i = 0; i < operators.size(); ++i) {
      if (i > 0) {
        out << "; ";
      }
      out << format_component_entry(operators[i], params_by_instance);
    }
    out << "\n";
  }

  out << "Stepper:   ";
  if (!config_.integrator_id.empty()) {
    out << config_.integrator_id;
  } else {
    out << max_stages << "-stage RK";
  }
  if (start_step > 0 || start_time > 0.0) {
    out << " | start step=" << start_step << ", t=" << format_general(start_time)
        << " -> stop_time=" << format_general(stop_time) << "\n";
  } else {
    out << " | stop_time=" << format_general(stop_time) << "\n";
  }

  if (!diagnostics.empty()) {
    out << "Diag:      ";
    for (std::size_t i = 0; i < diagnostics.size(); ++i) {
      if (i > 0) {
        out << "; ";
      }
      out << format_component_entry(diagnostics[i], params_by_instance);
    }
    out << "\n";
  }

  out << "Output:    " << output_directory.string();
  if (plot_interval > 0) {
    out << " (plot_interval=" << plot_interval << ")";
  } else {
    out << " (plotfiles disabled)";
  }
  out << "\n\n";

  emit(out.str());
}

void RunLogger::log_step(StepLogSample const &sample,
                         AmrHierarchy const &hierarchy) {
  window_cell_updates_ += sample.step_cell_updates;
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }

  bool should_log = false;
  if (config_.level == LogLevel::Verbose) {
    should_log = true;
  } else if (sample.steps_taken == 1 || sample.is_final_step) {
    should_log = true;
  } else if (config_.step_interval > 0) {
    should_log = (sample.step % config_.step_interval == 0);
  } else {
    double const since_last = sample.elapsed_seconds - last_log_wall_seconds_;
    should_log = (since_last >= config_.min_wall_interval);
  }

  if (!should_log) {
    return;
  }

  int const window_steps =
      std::max(1, sample.steps_taken - last_log_steps_taken_);
  double const window_wall =
      has_logged_step_ ? (sample.elapsed_seconds - last_log_wall_seconds_)
                       : sample.elapsed_seconds;

  double const pct =
      sample.stop_time > 0.0
          ? std::clamp(100.0 * sample.time / sample.stop_time, 0.0, 100.0)
          : 100.0;

  std::ostringstream out;
  out << "step " << std::setw(5) << sample.step << " | t="
      << format_sci(sample.time, 3) << " (" << std::fixed << std::setw(5)
      << std::setprecision(1) << pct << "%) | dt=" << format_sci(sample.dt, 3);

  if (window_wall > 0.0) {
    double const sec_per_step = window_wall / static_cast<double>(window_steps);
    double const cells_per_sec =
        static_cast<double>(window_cell_updates_) / window_wall;
    out << " | " << format_step_time(sec_per_step) << " | "
        << format_rate(cells_per_sec);
  }

  if (hierarchy.level_count() > 1) {
    std::uint64_t total_cells = 0;
    for (int level = 0; level < hierarchy.level_count(); ++level) {
      total_cells +=
          static_cast<std::uint64_t>(hierarchy.box_array(level).numPts());
    }
    out << " | L0.." << (hierarchy.level_count() - 1) << " (" << total_cells
        << " cells)";
  }

  out << " | elapsed " << format_duration(sample.elapsed_seconds);

  double const advanced_time = sample.time - sample.start_time;
  double const remaining_time = sample.stop_time - sample.time;
  if (!sample.is_final_step && advanced_time > 0.0 && remaining_time > 0.0 &&
      sample.elapsed_seconds >= 0.05) {
    double const eta = sample.elapsed_seconds * (remaining_time / advanced_time);
    if (std::isfinite(eta)) {
      out << " | ETA " << format_duration(eta);
    }
  }

  if (config_.level == LogLevel::Verbose) {
    if (sample.hit_stop_time) {
      out << " | limit=stop_time";
    } else if (!sample.limiting_instance.empty()) {
      out << " | limit=" << strip_instance_ordinal(sample.limiting_instance)
          << "@L" << sample.limiting_level;
    }
  }

  out << "\n";
  emit(out.str());

  last_log_wall_seconds_ = sample.elapsed_seconds;
  last_log_steps_taken_ = sample.steps_taken;
  window_cell_updates_ = 0;
  has_logged_step_ = true;
}

void RunLogger::log_plotfile(std::filesystem::path const &path, int step,
                             double time) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ostringstream out;
  out << "  -> wrote " << path.string() << " (step=" << step
      << ", t=" << format_sci(time, 3) << ")\n";
  emit(out.str());
}

void RunLogger::log_checkpoint(std::filesystem::path const &path, int step,
                               double time) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ostringstream out;
  out << "  -> wrote checkpoint " << path.string() << " (step=" << step
      << ", t=" << format_sci(time, 3) << ")\n";
  emit(out.str());
}

void RunLogger::log_regrid(int base_level, int mesh_epoch,
                           AmrHierarchy const &hierarchy) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ostringstream out;
  out << "  -> regrid from L" << base_level << " (mesh_epoch=" << mesh_epoch
      << "): " << format_hierarchy_levels(hierarchy) << "\n";
  emit(out.str());
}

void RunLogger::log_steering_event(SteeringEvent const &event) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ostringstream out;
  out << "  -> steering (step=" << event.coarse_step
      << ", t=" << format_sci(event.time, 3) << "): ";
  switch (event.kind) {
  case SteeringCommandKind::SetParameter:
    out << "set " << strip_instance_ordinal(event.component_id) << "."
        << event.parameter << " = " << common::canonical_json(event.new_value)
        << " (was " << common::canonical_json(event.old_value) << ")";
    break;
  case SteeringCommandKind::SetDiagnosticInterval:
    out << "set " << strip_instance_ordinal(event.component_id)
        << ".every = " << common::canonical_json(event.new_value) << " (was "
        << common::canonical_json(event.old_value) << ")";
    break;
  case SteeringCommandKind::RequestCheckpoint:
    out << "checkpoint requested";
    break;
  case SteeringCommandKind::RequestStop:
    out << "stop requested";
    break;
  }
  out << "\n";
  emit(out.str());
}

void RunLogger::log_diagnostic_record(DiagnosticRecord const &record) const {
  if (!verbose() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  std::ostringstream out;
  out << "  -> diagnostic " << strip_instance_ordinal(record.instance_id)
      << " (step=" << record.coarse_step << ", t=" << format_sci(record.time, 3)
      << "): ";
  bool first = true;
  for (auto const &[key, value] : record.values) {
    if (!first) {
      out << ", ";
    }
    first = false;
    out << key << "=" << format_general(value, 8);
  }
  out << "\n";
  emit(out.str());
}

void RunLogger::log_run_complete(
    std::string const &plan_hash, std::filesystem::path const &output_directory,
    int start_step, double start_time, int final_step, double final_time,
    bool stopped_by_steering, double wall_time_seconds,
    std::uint64_t total_cell_updates, std::vector<double> const &dt_history,
    std::vector<std::filesystem::path> const &plotfiles,
    std::vector<std::filesystem::path> const &checkpoints,
    HierarchyStateSummary const &state, AmrHierarchy const &hierarchy) const {
  if (!enabled() || !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  int const steps_taken = final_step - start_step;
  int const nprocs = amrex::ParallelDescriptor::NProcs();

  std::ostringstream out;
  out << "\nRun complete ("
      << (stopped_by_steering ? "stopped by steering" : "reached stop_time")
      << ")\n";
  out << "  steps:       " << final_step << " coarse "
      << (final_step == 1 ? "step" : "steps");
  if (start_step > 0) {
    out << " (+" << steps_taken << " this run)";
  }
  out << " (t = " << format_general(start_time) << " -> "
      << format_general(final_time) << ")\n";

  if (!dt_history.empty()) {
    auto const [min_it, max_it] =
        std::minmax_element(dt_history.begin(), dt_history.end());
    double dt_sum = 0.0;
    for (double dt : dt_history) {
      dt_sum += dt;
    }
    double const dt_mean = dt_sum / static_cast<double>(dt_history.size());
    out << "  dt:          min=" << format_sci(*min_it, 3)
        << ", mean=" << format_sci(dt_mean, 3)
        << ", max=" << format_sci(*max_it, 3) << "\n";
  }

  out << "  wall time:   " << std::fixed << std::setprecision(2)
      << wall_time_seconds << " s";
  if (steps_taken > 0 && wall_time_seconds > 0.0) {
    double const sec_per_step =
        wall_time_seconds / static_cast<double>(steps_taken);
    double const rate =
        static_cast<double>(total_cell_updates) / wall_time_seconds;
    out << " (" << format_step_time(sec_per_step) << ", " << format_rate(rate);
    if (nprocs > 1) {
      out << ", " << format_rate(rate / static_cast<double>(nprocs))
          << "/rank";
    }
    out << ")";
  }
  out << "\n";

  if (hierarchy.level_count() > 1 || verbose()) {
    out << "  hierarchy:   " << format_hierarchy_levels(hierarchy) << "\n";
  }
  if (verbose()) {
    for (std::size_t level = 0; level < state.levels.size(); ++level) {
      out << "  state L" << level << ":    " << state.levels[level].cells
          << " cells, sha=" << state.levels[level].fingerprint << "\n";
    }
  }

  out << "  outputs:     " << plotfiles.size()
      << (plotfiles.size() == 1 ? " plotfile, " : " plotfiles, ")
      << checkpoints.size()
      << (checkpoints.size() == 1 ? " checkpoint" : " checkpoints");
  if (!plotfiles.empty() || !checkpoints.empty()) {
    out << " -> " << output_directory.string();
  }
  out << "\n";

  if (!plan_hash.empty()) {
    out << "  plan_sha256: " << plan_hash << "\n";
  }

  emit(out.str());
}

void RunLogger::log_profile(RunProfile const &profile,
                            double wall_time_seconds) const {
  if (!profile.enabled || !config_.enable_profile ||
      !amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  struct Row {
    char const *name;
    PhaseTiming timing;
  };
  std::vector<Row> rows{
      {"advance", profile.advance},
      {"select_timestep", profile.select_timestep},
      {"fill_ghosts", profile.fill_ghosts},
      {"reflux_avg_down", profile.reflux_and_average_down},
      {"regrid", profile.regrid},
      {"diagnostics_io", profile.diagnostics_and_io},
      {"steering", profile.steering},
      {"checkpoint", profile.checkpoint},
      {"commit", profile.commit},
  };
  rows.erase(
      std::remove_if(rows.begin(), rows.end(),
                     [](Row const &row) { return row.timing.calls == 0; }),
      rows.end());
  std::stable_sort(rows.begin(), rows.end(), [](Row const &a, Row const &b) {
    return a.timing.seconds > b.timing.seconds;
  });

  std::ostringstream out;
  out << "\nProfile summary (wall time: " << std::fixed << std::setprecision(3)
      << wall_time_seconds << " s)\n";
  out << "  " << std::left << std::setw(18) << "phase" << std::right
      << std::setw(8) << "calls" << std::setw(12) << "total (s)"
      << std::setw(12) << "avg (ms)" << std::setw(9) << "share" << "\n";
  for (auto const &row : rows) {
    double const avg_ms =
        (row.timing.seconds * 1.0e3) / static_cast<double>(row.timing.calls);
    double const share =
        wall_time_seconds > 0.0
            ? (100.0 * row.timing.seconds / wall_time_seconds)
            : 0.0;
    out << "  " << std::left << std::setw(18) << row.name << std::right
        << std::setw(8) << row.timing.calls << std::setw(12) << std::fixed
        << std::setprecision(4) << row.timing.seconds << std::setw(12)
        << std::setprecision(3) << avg_ms << std::setw(8)
        << std::setprecision(1) << share << "%\n";
  }
  std::cout << out.str() << std::flush;
}

} // namespace pyquokka::runtime
