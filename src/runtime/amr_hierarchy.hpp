// ABOUTME: Declares the native owner of the AMReX hierarchy and level state.
// ABOUTME: User initialization and tagging enter only through typed callbacks.
#pragma once

#include "amr_execution.hpp"

#include <AMReX_AmrCore.H>
#include <AMReX_MultiFab.H>
#include <AMReX_TagBox.H>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace pyquokka::runtime {

struct AmrHierarchyConfig {
  amrex::Real lower = 0.0;
  amrex::Real upper = 1.0;
  int base_cells = 0;
  int max_level = 0;
  int refinement_ratio = 1;
  int state_components = 0;
  int ghost_cells = 0;
  bool periodic = false;
};

struct AmrHierarchyCallbacks {
  std::function<void(int, amrex::Real, amrex::Geometry const &,
                     amrex::MultiFab &)>
      initialize;
  std::function<void(int, amrex::Geometry const &, amrex::TagBoxArray &)>
      tag_cells;
};

struct LocalLevelSummary {
  std::uint64_t checksum_sum = 0;
  std::uint64_t checksum_xor = 0;
  std::uint64_t cells = 0;
};

class AmrHierarchy final : public amrex::AmrCore {
public:
  AmrHierarchy(AmrHierarchyConfig config, AmrHierarchyCallbacks callbacks);

  void initialize_from_scratch(amrex::Real time);
  void clear();
  void clear_level(int level);
  void copy_old_to_new(int level);
  void swap_time_slots(int level);

  [[nodiscard]] int level_count() const noexcept;
  [[nodiscard]] int finest_level() const noexcept;
  [[nodiscard]] int maximum_level() const noexcept;
  [[nodiscard]] int refinement_ratio() const noexcept;
  [[nodiscard]] amrex::Real coarse_dx() const noexcept;
  [[nodiscard]] std::optional<std::pair<int, int>> fine_coarse_bounds() const;
  [[nodiscard]] LocalLevelSummary local_summary(int level) const;

  amrex::MultiFab &old_state(int level);
  amrex::MultiFab const &old_state(int level) const;
  amrex::MultiFab &new_state(int level);
  amrex::MultiFab &face_flux(int level);
  amrex::Geometry &geometry(int level);
  amrex::Geometry const &geometry(int level) const;
  FluxRegister1D *flux_register() noexcept;

protected:
  void
  MakeNewLevelFromScratch(int level, amrex::Real time,
                          amrex::BoxArray const &boxes,
                          amrex::DistributionMapping const &mapping) override;
  void
  MakeNewLevelFromCoarse(int level, amrex::Real time,
                         amrex::BoxArray const &boxes,
                         amrex::DistributionMapping const &mapping) override;
  void RemakeLevel(int level, amrex::Real time, amrex::BoxArray const &boxes,
                   amrex::DistributionMapping const &mapping) override;
  void ClearLevel(int level) override;
  void ErrorEst(int level, amrex::TagBoxArray &tags, amrex::Real time,
                int ngrow) override;

private:
  void allocate_level(int level, amrex::Real time, amrex::BoxArray const &boxes,
                      amrex::DistributionMapping const &mapping);
  void check_level(int level) const;

  AmrHierarchyConfig config_;
  AmrHierarchyCallbacks callbacks_;
  std::vector<std::unique_ptr<amrex::MultiFab>> state_old_;
  std::vector<std::unique_ptr<amrex::MultiFab>> state_new_;
  std::vector<std::unique_ptr<amrex::MultiFab>> face_flux_;
  std::unique_ptr<FluxRegister1D> flux_register_;
};

} // namespace pyquokka::runtime
