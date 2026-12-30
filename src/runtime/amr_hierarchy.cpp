// ABOUTME: Implements native AMR hierarchy allocation and state ownership.
// ABOUTME: This module contains no Python objects or binding-layer knowledge.
#include "amr_hierarchy.hpp"
#include "runtime_environment.hpp"

#include <AMReX.H>

#include <AMReX_BC_TYPES.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MultiFab.H>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

namespace pyquokka::runtime {

namespace {

amrex::RealBox real_box(AmrHierarchyConfig const &config) {
  return {config.lower, config.upper};
}

amrex::Vector<int> base_cells(AmrHierarchyConfig const &config) {
  return {config.base_cells.begin(), config.base_cells.end()};
}

amrex::Vector<amrex::IntVect>
refinement_ratios(AmrHierarchyConfig const &config) {
  return amrex::Vector<amrex::IntVect>(
      static_cast<std::size_t>(config.max_level),
      amrex::IntVect(config.refinement_ratio));
}

amrex::Array<int, AMREX_SPACEDIM>
periodicity(AmrHierarchyConfig const &config) {
  amrex::Array<int, AMREX_SPACEDIM> result{};
  std::copy(config.periodic.begin(), config.periodic.end(), result.begin());
  return result;
}

BoundaryRules complete_rules(AmrHierarchyConfig const &config) {
  if (!config.boundary_rules.conditions.empty()) {
    return config.boundary_rules;
  }
  BoundaryRules result;
  result.conditions.resize(
      static_cast<std::size_t>(std::max(config.state_components, 0)));
  for (auto &condition : result.conditions) {
    for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
      condition.setLo(direction, amrex::BCType::int_dir);
      condition.setHi(direction, amrex::BCType::int_dir);
    }
  }
  return result;
}

void interpolate_from_coarse(amrex::MultiFab &fine, amrex::Real time,
                             amrex::MultiFab &coarse,
                             amrex::Geometry const &coarse_geometry,
                             amrex::Geometry const &fine_geometry,
                             int refinement_ratio,
                             amrex::Interpolater &interpolater,
                             BoundaryRules const &rules) {
  PhysicalBoundary coarse_boundary(coarse_geometry, rules);
  PhysicalBoundary fine_boundary(fine_geometry, rules);
  amrex::InterpFromCoarseLevel(
      fine, time, coarse, 0, 0, fine.nComp(), coarse_geometry, fine_geometry,
      coarse_boundary, 0, fine_boundary, 0,
      amrex::IntVect(refinement_ratio), &interpolater, rules.conditions, 0);
}

void remap_level(amrex::MultiFab &destination, amrex::Real time,
                 amrex::MultiFab &coarse, amrex::MultiFab &fine,
                 amrex::Geometry const &coarse_geometry,
                 amrex::Geometry const &fine_geometry, int refinement_ratio,
                 amrex::Interpolater &interpolater,
                 BoundaryRules const &rules) {
  amrex::Vector<amrex::MultiFab *> coarse_sources{&coarse};
  amrex::Vector<amrex::Real> coarse_times{time};
  amrex::Vector<amrex::MultiFab *> fine_sources{&fine};
  amrex::Vector<amrex::Real> fine_times{time};
  PhysicalBoundary coarse_boundary(coarse_geometry, rules);
  PhysicalBoundary fine_boundary(fine_geometry, rules);
  amrex::FillPatchTwoLevels(
      destination, time, coarse_sources, coarse_times, fine_sources, fine_times,
      0, 0, destination.nComp(), coarse_geometry, fine_geometry,
      coarse_boundary, 0, fine_boundary, 0,
      amrex::IntVect(refinement_ratio), &interpolater, rules.conditions, 0);
}

} // namespace

AmrHierarchy::AmrHierarchy(AmrHierarchyConfig config,
                           AmrHierarchyCallbacks callbacks)
    : amrex::AmrCore(real_box(config), config.max_level, base_cells(config), 0,
                     refinement_ratios(config), periodicity(config)),
      config_(std::move(config)),
      interpolater_(std::max(config_.state_components, 0),
                    config_.interpolation_references),
      boundary_rules_(complete_rules(config_)),
      boundary_ledger_(std::max(config_.state_components, 0)),
      callbacks_(std::move(callbacks)),
      state_old_(static_cast<std::size_t>(config_.max_level + 1)),
      state_new_(static_cast<std::size_t>(config_.max_level + 1)),
      face_flux_(static_cast<std::size_t>(config_.max_level + 1)),
      flux_registers_(static_cast<std::size_t>(config_.max_level + 1)) {
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (!(config_.upper[axis] > config_.lower[axis])) {
      amrex::Abort("AMR domain upper bound must exceed lower bound");
    }
    if (config_.base_cells[axis] <= 0) {
      amrex::Abort("AMR base cell count must be positive");
    }
  }
  if (config_.max_level < 0) {
    amrex::Abort("AMR maximum level cannot be negative");
  }
  if (config_.refinement_ratio < 1) {
    amrex::Abort("AMR refinement ratio must be positive");
  }
  if (config_.state_components <= 0) {
    amrex::Abort("AMR state component count must be positive");
  }
  if (config_.ghost_cells < 0) {
    amrex::Abort("AMR ghost width cannot be negative");
  }
  if (!callbacks_.initialize) {
    amrex::Abort("AMR initialization callback is required");
  }
  if (static_cast<int>(boundary_rules_.conditions.size()) !=
      config_.state_components) {
    amrex::Abort("AMR hierarchy requires one boundary condition per component");
  }
  for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
    if (config_.periodic[axis] == 0 && config_.boundary_rules.conditions.empty()) {
      amrex::Abort("a non-periodic axis requires boundary conditions");
    }
  }
  // Filling fine ghosts reads the coarse cells beneath them plus one more for
  // the conservative-linear slope. AMReX leaves coarse cells outside the parent
  // level unset, so proper nesting must cover that entire stencil.
  int const ratio = config_.refinement_ratio;
  SetNProper((config_.ghost_cells + ratio - 1) / ratio + 1);
}

void AmrHierarchy::initialize_from_scratch(amrex::Real time) try {
  boundary_ledger_.reset();
  InitFromScratch(time);
  ++epoch_.value;
} catch (FatalError const &) {
  throw;
} catch (std::exception const &error) {
  amrex::Abort(std::string("hierarchy initialization failed: ") + error.what());
} catch (...) {
  amrex::Abort("hierarchy initialization failed with an unknown exception");
}

void AmrHierarchy::clear() {
  boundary_ledger_.reset();
  for (auto &flux_register : flux_registers_) {
    flux_register.reset();
  }
  for (int level = static_cast<int>(state_old_.size()) - 1; level >= 0;
       --level) {
    ClearLevel(level);
    ClearDistributionMap(level);
    ClearBoxArray(level);
  }
  SetFinestLevel(-1);
  ++epoch_.value;
}

void AmrHierarchy::fill_same_level(amrex::MultiFab &state, int level,
                                   amrex::Real time) const {
  state.FillBoundary(Geom(level).periodicity());
  PhysicalBoundary const boundary(Geom(level), boundary_rules_);
  boundary(state, 0, state.nComp(), state.nGrowVect(), time, 0);
}

void AmrHierarchy::copy_old_to_new(int level) {
  check_level(level);
  amrex::MultiFab::Copy(new_state(level), old_state(level), 0, 0,
                        old_state(level).nComp(), old_state(level).nGrow());
}

void AmrHierarchy::swap_time_slots(int level) {
  check_level(level);
  std::swap(state_old_[static_cast<std::size_t>(level)],
            state_new_[static_cast<std::size_t>(level)]);
}

int AmrHierarchy::level_count() const noexcept { return finestLevel() + 1; }

int AmrHierarchy::finest_level() const noexcept { return finestLevel(); }

int AmrHierarchy::maximum_level() const noexcept { return maxLevel(); }

int AmrHierarchy::refinement_ratio() const noexcept {
  return config_.refinement_ratio;
}

int AmrHierarchy::ghost_cells() const noexcept { return config_.ghost_cells; }

pyquokka::HierarchyEpoch AmrHierarchy::epoch() const noexcept { return epoch_; }

amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
AmrHierarchy::cell_size(int level) const {
  check_level(level);
  return geometry(level).CellSizeArray();
}

std::optional<std::pair<int, int>> AmrHierarchy::fine_coarse_bounds() const {
  if (finestLevel() < 1 || state_old_[1] == nullptr) {
    return std::nullopt;
  }
  auto const fine_box = state_old_[1]->boxArray().minimalBox();
  int const fine_lo = fine_box.smallEnd(0);
  int const fine_hi = fine_box.bigEnd(0) + 1;
  if (fine_lo % config_.refinement_ratio != 0 ||
      fine_hi % config_.refinement_ratio != 0) {
    amrex::Abort("the fine region is not aligned to coarse cells");
  }
  return std::pair{fine_lo / config_.refinement_ratio,
                   fine_hi / config_.refinement_ratio};
}

amrex::BoxArray const &AmrHierarchy::box_array(int level) const {
  check_level(level);
  return boxArray(level);
}

amrex::BoxArray AmrHierarchy::expected_base_box_array() const {
  return finestLevel() >= 0 ? boxArray(0) : MakeBaseGrids();
}

void AmrHierarchy::restore_layouts(
    std::vector<amrex::BoxArray> const &layouts, amrex::Real) {
  if (layouts.empty() ||
      layouts.size() > static_cast<std::size_t>(maximum_level() + 1)) {
    amrex::Abort("checkpoint level layouts are invalid");
  }
  if (layouts.front() != expected_base_box_array()) {
    amrex::Abort("checkpoint base grid layout does not match");
  }
  if (finestLevel() < 0) {
    amrex::DistributionMapping mapping(layouts[0]);
    SetBoxArray(0, layouts[0]);
    SetDistributionMap(0, mapping);
    allocate_uninitialized_level(0, layouts[0], mapping);
    SetFinestLevel(0);
  } else {
    for (int level = finestLevel(); level > 0; --level) {
      ClearLevel(level);
      ClearDistributionMap(level);
      ClearBoxArray(level);
    }
    SetFinestLevel(0);
  }
  for (std::size_t index = 1; index < layouts.size(); ++index) {
    int const level = static_cast<int>(index);
    amrex::DistributionMapping mapping(layouts[index]);
    SetBoxArray(level, layouts[index]);
    SetDistributionMap(level, mapping);
    allocate_uninitialized_level(level, layouts[index], mapping);
    SetFinestLevel(level);
  }
  ++epoch_.value;
}

amrex::MultiFab &AmrHierarchy::old_state(int level) {
  check_level(level);
  return *state_old_[static_cast<std::size_t>(level)];
}

amrex::MultiFab const &AmrHierarchy::old_state(int level) const {
  check_level(level);
  return *state_old_[static_cast<std::size_t>(level)];
}

amrex::MultiFab &AmrHierarchy::new_state(int level) {
  check_level(level);
  return *state_new_[static_cast<std::size_t>(level)];
}

amrex::MultiFab const &AmrHierarchy::new_state(int level) const {
  check_level(level);
  return *state_new_[static_cast<std::size_t>(level)];
}

amrex::MultiFab &AmrHierarchy::face_flux(int level, int direction) {
  check_level(level);
  if (direction < 0 || direction >= AMREX_SPACEDIM) {
    amrex::Abort("face-flux direction is outside the dimension");
  }
  return *face_flux_[static_cast<std::size_t>(level)]
              [static_cast<std::size_t>(direction)];
}

amrex::Geometry &AmrHierarchy::geometry(int level) {
  check_level(level);
  return Geom(level);
}

amrex::Geometry const &AmrHierarchy::geometry(int level) const {
  check_level(level);
  return Geom(level);
}

FluxRegister *AmrHierarchy::flux_register(int fine_level) noexcept {
  if (fine_level <= 0 ||
      static_cast<std::size_t>(fine_level) >= flux_registers_.size()) {
    return nullptr;
  }
  return flux_registers_[static_cast<std::size_t>(fine_level)].get();
}

void AmrHierarchy::regrid_level(int coarse_level, amrex::Real time) {
  if (coarse_level < 0 || coarse_level >= maxLevel()) {
    amrex::Abort("regrid coarse level is outside the hierarchy");
  }
  regrid(coarse_level, time);
  ++epoch_.value;
}

void AmrHierarchy::MakeNewLevelFromScratch(
    int level, amrex::Real time, amrex::BoxArray const &boxes,
    amrex::DistributionMapping const &mapping) {
  allocate_level(level, time, boxes, mapping);
}

void AmrHierarchy::MakeNewLevelFromCoarse(
    int level, amrex::Real time, amrex::BoxArray const &boxes,
    amrex::DistributionMapping const &mapping) {
  auto state = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  interpolate_from_coarse(*state, time, old_state(level - 1), Geom(level - 1),
                          Geom(level), config_.refinement_ratio, interpolater_,
                          boundary_rules_);
  install_level(level, boxes, mapping, std::move(state));
}

void AmrHierarchy::RemakeLevel(int level, amrex::Real time,
                               amrex::BoxArray const &boxes,
                               amrex::DistributionMapping const &mapping) {
  auto state = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  remap_level(*state, time, old_state(level - 1), old_state(level),
              Geom(level - 1), Geom(level), config_.refinement_ratio,
              interpolater_, boundary_rules_);
  install_level(level, boxes, mapping, std::move(state));
}

void AmrHierarchy::ClearLevel(int level) {
  if (level < 0 || static_cast<std::size_t>(level) >= state_old_.size()) {
    return;
  }
  if (level > 0) {
    flux_registers_[static_cast<std::size_t>(level)].reset();
  }
  for (auto &flux : face_flux_[static_cast<std::size_t>(level)]) {
    flux.reset();
  }
  state_new_[static_cast<std::size_t>(level)].reset();
  state_old_[static_cast<std::size_t>(level)].reset();
}

void AmrHierarchy::ErrorEst(int level, amrex::TagBoxArray &tags, amrex::Real,
                            int) {
  tags.setVal(amrex::TagBox::CLEAR);
  if (callbacks_.tag_cells) {
    try {
      callbacks_.tag_cells(level, Geom(level), old_state(level), tags);
    } catch (FatalError const &) {
      throw;
    } catch (std::exception const &error) {
      amrex::Abort("PyQuokka tagging callback failed on level " +
                   std::to_string(level) + ": " + error.what());
    } catch (...) {
      amrex::Abort(
          "PyQuokka tagging callback failed with an unknown exception");
    }
  }
}

void AmrHierarchy::install_level(int level, amrex::BoxArray const &boxes,
                                 amrex::DistributionMapping const &mapping,
                                 std::unique_ptr<amrex::MultiFab> state) {
  auto next = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  amrex::MultiFab::Copy(*next, *state, 0, 0, config_.state_components,
                        config_.ghost_cells);
  auto const index = static_cast<std::size_t>(level);
  state_old_[index] = std::move(state);
  state_new_[index] = std::move(next);
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const face_boxes = amrex::convert(
        boxes, amrex::IntVect::TheDimensionVector(direction));
    face_flux_[index][static_cast<std::size_t>(direction)] =
        std::make_unique<amrex::MultiFab>(
            face_boxes, mapping, config_.state_components, 0);
  }
  if (level > 0) {
    flux_registers_[index] = std::make_unique<FluxRegister>(
        *state_old_[index], config_.refinement_ratio, level);
  }
}

void AmrHierarchy::allocate_level(int level, amrex::Real time,
                                  amrex::BoxArray const &boxes,
                                  amrex::DistributionMapping const &mapping) {
  auto state = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  state->setVal(std::numeric_limits<amrex::Real>::quiet_NaN());
  try {
    callbacks_.initialize(level, time, Geom(level), *state);
  } catch (FatalError const &) {
    throw;
  } catch (std::exception const &error) {
    amrex::Abort("PyQuokka initialization callback failed on level " +
                 std::to_string(level) + ": " + error.what());
  } catch (...) {
    amrex::Abort(
        "PyQuokka initialization callback failed with an unknown exception");
  }
  if (state->contains_nan(0, config_.state_components, 0)) {
    amrex::Abort("level " + std::to_string(level) +
                 " initial condition left NaNs");
  }
  fill_same_level(*state, level, time);
  install_level(level, boxes, mapping, std::move(state));
}

void AmrHierarchy::allocate_uninitialized_level(
    int level, amrex::BoxArray const &boxes,
    amrex::DistributionMapping const &mapping) {
  auto const index = static_cast<std::size_t>(level);
  state_old_[index] = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  state_new_[index] = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
    auto const face_boxes = amrex::convert(
        boxes, amrex::IntVect::TheDimensionVector(direction));
    face_flux_[index][static_cast<std::size_t>(direction)] =
        std::make_unique<amrex::MultiFab>(
            face_boxes, mapping, config_.state_components, 0);
  }
  if (level > 0) {
    flux_registers_[index] = std::make_unique<FluxRegister>(
        *state_old_[index], config_.refinement_ratio, level);
  }
}

void AmrHierarchy::check_level(int level) const {
  if (level < 0 || static_cast<std::size_t>(level) >= state_old_.size() ||
      state_old_[static_cast<std::size_t>(level)] == nullptr ||
      state_new_[static_cast<std::size_t>(level)] == nullptr) {
    amrex::Abort("AMR level is not allocated");
  }
  for (auto const &flux : face_flux_[static_cast<std::size_t>(level)]) {
    if (flux == nullptr) {
      amrex::Abort("AMR level face fluxes are not allocated");
    }
  }
}

} // namespace pyquokka::runtime
