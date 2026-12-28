// ABOUTME: Canonical kernel pairs comparing raw amrex::Real / Array4 vs.
// ABOUTME: nominal Quantity and typed view wrappers under -O2 optimization.
#include <pyquokka/family.hpp>
#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/resolved_view.hpp>

#include <cmath>

extern "C" void raw_hydro_pressure_kernel(amrex::Real const *__restrict rho,
                                          amrex::Real const *__restrict mx,
                                          amrex::Real const *__restrict my,
                                          amrex::Real const *__restrict mz,
                                          amrex::Real const *__restrict etot,
                                          amrex::Real gamma, int count,
                                          amrex::Real *__restrict out) noexcept {
  for (int i = 0; i < count; ++i) {
    amrex::Real const d = rho[i];
    amrex::Real const e = etot[i];
    if (!(d > 0.0) || !std::isfinite(d) || !std::isfinite(e)) {
      out[i] = -1.0;
      continue;
    }
    amrex::GpuArray<amrex::Real, 3> const mom{mx[i], my[i], mz[i]};
    amrex::Real const eint = e - 0.5 * pyquokka::hydro::squared_norm(mom) / d;
    if (!(eint > 0.0) || !std::isfinite(eint) ||
        !pyquokka::hydro::valid_gamma(gamma)) {
      out[i] = -1.0;
      continue;
    }
    amrex::Real const p = (gamma - 1.0) * eint;
    out[i] = (p > 0.0 && std::isfinite(p)) ? p : -1.0;
  }
}

extern "C" void typed_hydro_pressure_kernel(
    amrex::Real const *__restrict rho, amrex::Real const *__restrict mx,
    amrex::Real const *__restrict my, amrex::Real const *__restrict mz,
    amrex::Real const *__restrict etot, amrex::Real gamma, int count,
    amrex::Real *__restrict out) noexcept {
  for (int i = 0; i < count; ++i) {
    auto const d =
        pyquokka::QuantityAccess::make<pyquokka::hydro::Density>(rho[i]);
    auto const m = pyquokka::QuantityAccess::make<pyquokka::hydro::Momentum>(
        amrex::GpuArray<amrex::Real, 3>{mx[i], my[i], mz[i]});
    auto const e =
        pyquokka::QuantityAccess::make<pyquokka::hydro::TotalEnergy>(etot[i]);
    auto const eint = pyquokka::hydro::recover_internal_energy(e, m, d);
    if (!eint.ok()) {
      out[i] = -1.0;
      continue;
    }
    auto const p =
        pyquokka::hydro::ideal_gas_pressure(d, eint.value_unchecked(), gamma);
    out[i] = p.ok() ? p.value_unchecked().raw() : -1.0;
  }
}

// Both flux kernels choose the upwind side outside the loop, as the stock
// upwind plugin does, so the pair differs only in the typed wrappers and the
// bounded `for_each_face` combinator.
template <int shift>
AMREX_FORCE_INLINE void raw_flux_loop(amrex::Box const &box,
                                      amrex::Array4<amrex::Real const> state,
                                      amrex::Array4<amrex::Real> flux,
                                      amrex::Real speed) noexcept {
  amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
    flux(i, j, k, 0) = speed * state(i + shift, j, k, 0);
  });
}

extern "C" void raw_flux_view_kernel(amrex::Box const &box,
                                     amrex::Array4<amrex::Real const> state,
                                     amrex::Array4<amrex::Real> flux,
                                     amrex::Real speed) noexcept {
  if (speed >= 0.0) {
    raw_flux_loop<-1>(box, state, flux, speed);
  } else {
    raw_flux_loop<0>(box, state, flux, speed);
  }
}

namespace {
using UpwindState =
    pyquokka::CellReadView<pyquokka::hydro::Density,
                           pyquokka::Stencil::isotropic(1, AMREX_SPACEDIM)>;
using XDensityFlux =
    pyquokka::FaceFluxView<pyquokka::FluxOf<pyquokka::hydro::Density>,
                           pyquokka::Axis::x>;

// Mirrors the stock upwind plugin: the upwind side is chosen outside the loop
// and each loop iterates through `for_each_face` with one statically checked
// offset.
template <int upwind_offset>
AMREX_FORCE_INLINE void typed_flux_loop(UpwindState const &state,
                                        XDensityFlux const &flux,
                                        amrex::Real speed) noexcept {
  pyquokka::for_each_face(
      flux,
      [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<pyquokka::Axis::x> face) noexcept {
        auto const upwind = state.neighbor<upwind_offset>(face);
        flux.store(face, pyquokka::FluxOf<pyquokka::hydro::Density>::from_raw(
                             speed * upwind.raw()));
      });
}
} // namespace

// Both scratch kernels allocate one value per cell of the update box grown by
// one cell, fill it from the state, and hand the storage to an opaque
// consumer, so the pair differs only in `derive_cells` and the typed views.
// Reads of the scratch go through an ordinary CellReadView, which the
// flux_view pair already covers.
extern "C" void consume_scratch(amrex::Array4<amrex::Real const> const &scratch,
                                amrex::Box const &box) noexcept;

extern "C" void consume_scratch_view(
    pyquokka::CellReadView<pyquokka::hydro::Density,
                           pyquokka::Stencil::isotropic(1, AMREX_SPACEDIM)>
        const &scratch) noexcept;

extern "C" void raw_scratch_kernel(amrex::Box const &region,
                                   amrex::Array4<amrex::Real const> state) noexcept {
  if (!amrex::grow(region, -1).ok()) {
    amrex::Abort("invalid scratch update box");
  }
  amrex::FArrayBox scratch(region, 1, amrex::The_Async_Arena());
  auto const derived = scratch.array();
  amrex::ParallelFor(region,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       derived(i, j, k, 0) = 2.0 * state(i, j, k, 0);
                     });
  consume_scratch(scratch.const_array(), region);
}

extern "C" void typed_scratch_kernel(UpwindState state) noexcept {
  constexpr pyquokka::Stencil extent =
      pyquokka::Stencil::isotropic(1, AMREX_SPACEDIM);
  auto const scratch =
      pyquokka::derive_cells<extent, pyquokka::hydro::Density>(
          state,
          [=] AMREX_GPU_DEVICE(pyquokka::GrownCell<extent> cell) noexcept {
            return pyquokka::QuantityAccess::make<pyquokka::hydro::Density>(
                2.0 * state.at(cell).raw());
          });
  consume_scratch_view(scratch.view<pyquokka::hydro::Density>());
}

// Both family kernels do the work of one face: sum over the members, then
// store one flux per member. The member count is a run-time value in both. The
// loop over faces is left out because the flux_view pair already covers it.
extern "C" void raw_family_kernel(int i, int j, int k,
                                  amrex::Array4<amrex::Real const> state,
                                  amrex::Array4<amrex::Real> flux,
                                  amrex::Real speed, int count) noexcept {
  amrex::Real total = 0.0;
  for (int n = 0; n < count; ++n) {
    total += state(i - 1, j, k, n);
  }
  for (int n = 0; n < count; ++n) {
    flux(i, j, k, n) = speed * total * state(i - 1, j, k, n);
  }
}

namespace {
struct Species {
  static constexpr char const *name = "species";
};
struct Total {
  amrex::Real value = 0.0;
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Total &
  operator+=(Total const &other) noexcept {
    value += other.value;
    return *this;
  }
};
} // namespace

extern "C" void typed_family_kernel(
    pyquokka::LoopFace<pyquokka::Axis::x> face,
    pyquokka::FamilyReadView<pyquokka::hydro::Density, Species,
                             pyquokka::Stencil::isotropic(1, AMREX_SPACEDIM)>
        state,
    pyquokka::FamilyFaceFluxView<pyquokka::hydro::Density, Species,
                                 pyquokka::Axis::x>
        flux,
    amrex::Real speed) noexcept {
  using Member = pyquokka::FamilyIndex<Species>;
  auto const total =
      pyquokka::fold_family<Total>(state.members(), [&](Member n) noexcept {
        return Total{state.neighbor<-1>(face, n).raw()};
      });
  pyquokka::fill_family_flux(flux, face, [&](Member n) noexcept {
    return pyquokka::FluxOf<pyquokka::hydro::Density>::from_raw(
        speed * total.value * state.neighbor<-1>(face, n).raw());
  });
}

// Both family-scratch kernels allocate one value per cell and per member on
// the grown box, fill it from the family state, and hand the result to an
// opaque consumer, comparing `derive_family_cells` with a hand-written loop.
extern "C" void consume_family_scratch(
    amrex::Array4<amrex::Real const> const &scratch, amrex::Box const &box,
    int count) noexcept;

extern "C" void consume_family_scratch_view(
    pyquokka::FamilyReadView<pyquokka::hydro::Density, Species,
                             pyquokka::Stencil::isotropic(1, AMREX_SPACEDIM)>
        const &scratch) noexcept;

extern "C" void raw_family_scratch_kernel(
    amrex::Box const &region, amrex::Array4<amrex::Real const> state,
    int count) noexcept {
  if (!amrex::grow(region, -1).ok()) {
    amrex::Abort("invalid family scratch update box");
  }
  if (count <= 0) {
    amrex::Abort("invalid family scratch member count");
  }
  amrex::FArrayBox scratch(region, count, amrex::The_Async_Arena());
  auto const derived = scratch.array();
  amrex::ParallelFor(region,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       for (int n = 0; n < count; ++n) {
                         derived(i, j, k, n) = 2.0 * state(i, j, k, n);
                       }
                     });
  consume_family_scratch(scratch.const_array(), region, count);
}

extern "C" void typed_family_scratch_kernel(
    pyquokka::FamilyReadView<pyquokka::hydro::Density, Species,
                             pyquokka::Stencil::isotropic(1, AMREX_SPACEDIM)>
        state) noexcept {
  constexpr pyquokka::Stencil extent =
      pyquokka::Stencil::isotropic(1, AMREX_SPACEDIM);
  auto const scratch =
      pyquokka::derive_family_cells<extent, pyquokka::hydro::Density>(
          state,
          [=] AMREX_GPU_DEVICE(pyquokka::GrownCell<extent> cell,
                               pyquokka::FamilyIndex<Species> n) noexcept {
            return pyquokka::QuantityAccess::make<pyquokka::hydro::Density>(
                2.0 * state.at(cell, n).raw());
          });
  consume_family_scratch_view(scratch.view<pyquokka::hydro::Density>());
}

extern "C" void typed_flux_view_kernel(UpwindState state, XDensityFlux flux,
                                       amrex::Real speed) noexcept {
  if (speed >= 0.0) {
    typed_flux_loop<-1>(state, flux, speed);
  } else {
    typed_flux_loop<0>(state, flux, speed);
  }
}
