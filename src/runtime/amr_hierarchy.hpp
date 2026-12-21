// ABOUTME: Declares the native owner of the AMReX hierarchy and level state.
// ABOUTME: User initialization and tagging enter only through typed callbacks.
#pragma once

#include "boundary_fill.hpp"
#include "boundary_ledger.hpp"
#include "flux_register.hpp"
#include "state_interpolater.hpp"

#include <pyquokka/contracts.hpp>

#include <AMReX_AmrCore.H>
#include <AMReX_MultiFab.H>
#include <AMReX_TagBox.H>

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace pyquokka::runtime {

struct AmrHierarchyConfig {
  std::array<amrex::Real, AMREX_SPACEDIM> lower{};
  std::array<amrex::Real, AMREX_SPACEDIM> upper{};
  std::array<int, AMREX_SPACEDIM> base_cells{};
  int max_level = 0;
  int refinement_ratio = 1;
  int state_components = 0;
  int ghost_cells = 0;
  std::array<int, AMREX_SPACEDIM> periodic{};
  std::vector<InterpolationReference> interpolation_references;
  // Without conditions when every axis is periodic.
  BoundaryRules boundary_rules;
};

struct AmrHierarchyCallbacks {
  std::function<void(int, amrex::Real, amrex::Geometry const &,
                     amrex::MultiFab &)>
      initialize;
  std::function<void(int, amrex::Geometry const &, amrex::MultiFab const &,
                     amrex::TagBoxArray &)>
      tag_cells;
};

class AmrHierarchy final : public amrex::AmrCore {
public:
  AmrHierarchy(AmrHierarchyConfig config, AmrHierarchyCallbacks callbacks);

  void initialize_from_scratch(amrex::Real time);
  void clear();
  void copy_old_to_new(int level);
  void swap_time_slots(int level);

  [[nodiscard]] int level_count() const noexcept;
  [[nodiscard]] int finest_level() const noexcept;
  [[nodiscard]] int maximum_level() const noexcept;
  [[nodiscard]] int refinement_ratio() const noexcept;
  [[nodiscard]] int ghost_cells() const noexcept;
  [[nodiscard]] pyquokka::HierarchyEpoch epoch() const noexcept;
  [[nodiscard]] amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
  cell_size(int level) const;
  [[nodiscard]] std::optional<std::pair<int, int>> fine_coarse_bounds() const;
  [[nodiscard]] amrex::BoxArray const &box_array(int level) const;
  [[nodiscard]] amrex::BoxArray expected_base_box_array() const;
  void restore_layouts(std::vector<amrex::BoxArray> const &layouts,
                       amrex::Real time);

  amrex::MultiFab &old_state(int level);
  amrex::MultiFab const &old_state(int level) const;
  amrex::MultiFab &new_state(int level);
  amrex::MultiFab const &new_state(int level) const;
  amrex::MultiFab &face_flux(int level, int direction = 0);
  amrex::Geometry &geometry(int level);
  amrex::Geometry const &geometry(int level) const;
  FluxRegister *flux_register(int fine_level = 1) noexcept;
  // Used for every coarse-to-fine transfer: ghost fills, new levels, regrids.
  StateInterpolater &interpolater() noexcept { return interpolater_; }
  [[nodiscard]] BoundaryRules const &boundary_rules() const noexcept {
    return boundary_rules_;
  }
  // What has left the domain since initialization. Part of the evolved state:
  // it is checkpointed, and regridding does not change it.
  BoundaryLedger &boundary_ledger() noexcept { return boundary_ledger_; }
  [[nodiscard]] BoundaryLedger const &boundary_ledger() const noexcept {
    return boundary_ledger_;
  }
  // Fills ghost cells from the same level, periodic images and physical
  // boundaries. Ghost cells over a coarser level are left alone.
  void fill_same_level(amrex::MultiFab &state, int level,
                       amrex::Real time) const;
  void regrid_level(int coarse_level, amrex::Real time);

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
  void install_level(int level, amrex::BoxArray const &boxes,
                     amrex::DistributionMapping const &mapping,
                     std::unique_ptr<amrex::MultiFab> state);
  void allocate_level(int level, amrex::Real time, amrex::BoxArray const &boxes,
                      amrex::DistributionMapping const &mapping);
  void allocate_uninitialized_level(int level, amrex::BoxArray const &boxes,
                                    amrex::DistributionMapping const &mapping);
  void check_level(int level) const;

  AmrHierarchyConfig config_;
  StateInterpolater interpolater_;
  BoundaryRules boundary_rules_;
  BoundaryLedger boundary_ledger_;
  AmrHierarchyCallbacks callbacks_;
  std::vector<std::unique_ptr<amrex::MultiFab>> state_old_;
  std::vector<std::unique_ptr<amrex::MultiFab>> state_new_;
  using FaceFluxStorage =
      std::array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>;
  std::vector<FaceFluxStorage> face_flux_;
  std::vector<std::unique_ptr<FluxRegister>> flux_registers_;
  pyquokka::HierarchyEpoch epoch_{0};
};

} // namespace pyquokka::runtime
