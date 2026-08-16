// ABOUTME: Implements native AMR hierarchy allocation and state ownership.
// ABOUTME: This module contains no Python objects or binding-layer knowledge.
#include "amr_hierarchy.hpp"

#include <AMReX_BoxIterator.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>

#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace pyquokka::runtime {

namespace {

amrex::RealBox real_box(AmrHierarchyConfig const &config) {
  return {config.lower, config.upper};
}

amrex::Vector<int> base_cells(AmrHierarchyConfig const &config) {
  return {config.base_cells};
}

amrex::Vector<amrex::IntVect>
refinement_ratios(AmrHierarchyConfig const &config) {
  return amrex::Vector<amrex::IntVect>(
      static_cast<std::size_t>(config.max_level),
      amrex::IntVect(config.refinement_ratio));
}

amrex::Array<int, AMREX_SPACEDIM>
periodicity(AmrHierarchyConfig const &config) {
  return {config.periodic ? 1 : 0};
}

std::uint64_t mix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

} // namespace

AmrHierarchy::AmrHierarchy(AmrHierarchyConfig config,
                           AmrHierarchyCallbacks callbacks)
    : amrex::AmrCore(real_box(config), config.max_level, base_cells(config), 0,
                     refinement_ratios(config), periodicity(config)),
      config_(std::move(config)), callbacks_(std::move(callbacks)),
      state_old_(static_cast<std::size_t>(config_.max_level + 1)),
      state_new_(static_cast<std::size_t>(config_.max_level + 1)),
      face_flux_(static_cast<std::size_t>(config_.max_level + 1)) {
  if (!(config_.upper > config_.lower)) {
    throw std::invalid_argument(
        "AMR domain upper bound must exceed lower bound");
  }
  if (config_.base_cells <= 0) {
    throw std::invalid_argument("AMR base cell count must be positive");
  }
  if (config_.max_level < 0) {
    throw std::invalid_argument("AMR maximum level cannot be negative");
  }
  if (config_.refinement_ratio < 1) {
    throw std::invalid_argument("AMR refinement ratio must be positive");
  }
  if (config_.state_components <= 0) {
    throw std::invalid_argument("AMR state component count must be positive");
  }
  if (config_.ghost_cells < 0) {
    throw std::invalid_argument("AMR ghost width cannot be negative");
  }
  if (!callbacks_.initialize) {
    throw std::invalid_argument("AMR initialization callback is required");
  }
}

void AmrHierarchy::initialize_from_scratch(amrex::Real time) {
  InitFromScratch(time);
  if (finestLevel() >= 1) {
    flux_register_ = std::make_unique<FluxRegister1D>(old_state(1),
                                                      config_.refinement_ratio);
  }
}

void AmrHierarchy::clear() {
  flux_register_.reset();
  for (int level = static_cast<int>(state_old_.size()) - 1; level >= 0;
       --level) {
    ClearLevel(level);
  }
}

void AmrHierarchy::clear_level(int level) { ClearLevel(level); }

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

amrex::Real AmrHierarchy::coarse_dx() const noexcept {
  return (config_.upper - config_.lower) /
         static_cast<amrex::Real>(config_.base_cells);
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
    throw std::runtime_error("the fine region is not aligned to coarse cells");
  }
  return std::pair{fine_lo / config_.refinement_ratio,
                   fine_hi / config_.refinement_ratio};
}

LocalLevelSummary AmrHierarchy::local_summary(int level) const {
  auto const &state = old_state(level);
  LocalLevelSummary result;
  amrex::Gpu::streamSynchronize();
  for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    auto const values = state.const_array(iterator);
    for (amrex::BoxIterator cell(valid_box); cell.ok(); ++cell) {
      auto const &index = cell();
      for (int component = 0; component < state.nComp(); ++component) {
        std::uint64_t bits = 0;
        amrex::Real const value = values(index, component);
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        auto const key =
            mix64(bits ^ mix64(static_cast<std::uint64_t>(index[0])) ^
                  mix64(static_cast<std::uint64_t>(component)) ^
                  mix64(static_cast<std::uint64_t>(level)));
        result.checksum_sum += key;
        result.checksum_xor ^= mix64(key + 0x517cc1b727220a95ULL);
      }
      ++result.cells;
    }
  }
  return result;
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

amrex::MultiFab &AmrHierarchy::face_flux(int level) {
  check_level(level);
  return *face_flux_[static_cast<std::size_t>(level)];
}

amrex::Geometry &AmrHierarchy::geometry(int level) {
  check_level(level);
  return Geom(level);
}

amrex::Geometry const &AmrHierarchy::geometry(int level) const {
  check_level(level);
  return Geom(level);
}

FluxRegister1D *AmrHierarchy::flux_register() noexcept {
  return flux_register_.get();
}

void AmrHierarchy::MakeNewLevelFromScratch(
    int level, amrex::Real time, amrex::BoxArray const &boxes,
    amrex::DistributionMapping const &mapping) {
  allocate_level(level, time, boxes, mapping);
}

void AmrHierarchy::MakeNewLevelFromCoarse(
    int level, amrex::Real time, amrex::BoxArray const &boxes,
    amrex::DistributionMapping const &mapping) {
  if (time != 0.0) {
    throw std::runtime_error("post-initialization level creation is deferred");
  }
  allocate_level(level, time, boxes, mapping);
}

void AmrHierarchy::RemakeLevel(int, amrex::Real, amrex::BoxArray const &,
                               amrex::DistributionMapping const &) {
  throw std::runtime_error("runtime regridding is disabled in the MVP");
}

void AmrHierarchy::ClearLevel(int level) {
  if (level < 0 || static_cast<std::size_t>(level) >= state_old_.size()) {
    return;
  }
  if (level == 1) {
    flux_register_.reset();
  }
  face_flux_[static_cast<std::size_t>(level)].reset();
  state_new_[static_cast<std::size_t>(level)].reset();
  state_old_[static_cast<std::size_t>(level)].reset();
}

void AmrHierarchy::ErrorEst(int level, amrex::TagBoxArray &tags, amrex::Real,
                            int) {
  tags.setVal(amrex::TagBox::CLEAR);
  if (callbacks_.tag_cells) {
    callbacks_.tag_cells(level, Geom(level), tags);
  }
}

void AmrHierarchy::allocate_level(int level, amrex::Real time,
                                  amrex::BoxArray const &boxes,
                                  amrex::DistributionMapping const &mapping) {
  auto state = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  state->setVal(std::numeric_limits<amrex::Real>::quiet_NaN());
  callbacks_.initialize(level, time, Geom(level), *state);
  if (state->contains_nan(0, config_.state_components, 0)) {
    throw std::runtime_error("level " + std::to_string(level) +
                             " initial condition left NaNs");
  }
  state->FillBoundary(Geom(level).periodicity());

  auto next = std::make_unique<amrex::MultiFab>(
      boxes, mapping, config_.state_components, config_.ghost_cells);
  amrex::MultiFab::Copy(*next, *state, 0, 0, config_.state_components,
                        config_.ghost_cells);
  auto const face_boxes =
      amrex::convert(boxes, amrex::IntVect::TheDimensionVector(0));
  auto flux = std::make_unique<amrex::MultiFab>(face_boxes, mapping,
                                                config_.state_components, 0);

  auto const index = static_cast<std::size_t>(level);
  state_old_[index] = std::move(state);
  state_new_[index] = std::move(next);
  face_flux_[index] = std::move(flux);
}

void AmrHierarchy::check_level(int level) const {
  if (level < 0 || static_cast<std::size_t>(level) >= state_old_.size() ||
      state_old_[static_cast<std::size_t>(level)] == nullptr ||
      state_new_[static_cast<std::size_t>(level)] == nullptr ||
      face_flux_[static_cast<std::size_t>(level)] == nullptr) {
    throw std::out_of_range("AMR level is not allocated");
  }
}

} // namespace pyquokka::runtime
