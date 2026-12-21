// ABOUTME: Canonical kernel pairs comparing raw amrex::Real / Array4 vs.
// ABOUTME: nominal Quantity and typed view wrappers under -O2 optimization.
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

extern "C" void typed_flux_view_kernel(UpwindState state, XDensityFlux flux,
                                       amrex::Real speed) noexcept {
  if (speed >= 0.0) {
    typed_flux_loop<-1>(state, flux, speed);
  } else {
    typed_flux_loop<0>(state, flux, speed);
  }
}
