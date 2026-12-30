// This prototype is not a canonical style reference.
// Read RISKS.md and docs/plugin-authoring.md before adapting this code.

#include <AMReX_Gpu.H>
#include <AMReX_GpuBuffer.H>
#include <AMReX_Reduce.H>

#include <pyquokka/hydro/hllc_flux.hpp>
#include <pyquokka/hydro/llf_flux.hpp>
#include <pyquokka/hydro/material_mixture.hpp>
#include <pyquokka/physics/hydro.hpp>
#include <pyquokka/source/v1/plugin.hpp>

#include <cmath>
#include <limits>
#include <string>

namespace {

using pyquokka::Axis;
using pyquokka::CellReadView;
using pyquokka::DirectionalFluxView;
using pyquokka::FamilyValues;
using pyquokka::hydro::MaterialIndex;
using pyquokka::hydro::Materials;
using pyquokka::hydro::MixtureState;
using pyquokka::hydro::Momentum;
using pyquokka::hydro::PrimitiveState;
using pyquokka::hydro::StiffenedGasMixture;
using pyquokka::hydro::TotalEnergy;
using pyquokka::plugin::FamilyRealParameter;
using pyquokka::plugin::ParameterLookup;
using pyquokka::plugin::RealParameter;
using pyquokka::plugin::TaskContext;

// Mass of one material per total cell volume.
struct PartialDensityTag {};
using PartialDensity = pyquokka::Quantity<PartialDensityTag>;

constexpr pyquokka::Stencil mixture_stencil =
    pyquokka::plugin::isotropic_stencil(2);

using PartialDensityView =
    pyquokka::FamilyReadView<PartialDensity, Materials, mixture_stencil>;

struct MixtureViews {
  PartialDensityView partial_density;
  CellReadView<Momentum, mixture_stencil> momentum;
  CellReadView<TotalEnergy, mixture_stencil> total_energy;
};

struct MixtureFluxes {
  pyquokka::FamilyDirectionalFluxView<PartialDensity, Materials>
      partial_density;
  DirectionalFluxView<Momentum> momentum;
  DirectionalFluxView<TotalEnergy> total_energy;
};

struct MixtureParameters {
  FamilyRealParameter<Materials> gamma{"gamma", 5.0 / 3.0};
  FamilyRealParameter<Materials> stiffening_pressure{"stiffening_pressure",
                                                     0.0};
  FamilyRealParameter<Materials> energy_offset{"energy_offset", 0.0};
  FamilyRealParameter<Materials> specific_heat{"specific_heat", 1.0};
  RealParameter cfl{"cfl", 0.4};
};

// Per-cell scratch. Thermal energy is per volume and excludes every
// material's energy offset.
struct VelocityTag {};
struct ThermalEnergyTag {};
struct LowPartialDensityTag {};
struct HighPartialDensityTag {};
using Velocity = pyquokka::Vec3Quantity<VelocityTag>;
using ThermalEnergy = pyquokka::Quantity<ThermalEnergyTag>;
using LowPartialDensity = pyquokka::Quantity<LowPartialDensityTag>;
using HighPartialDensity = pyquokka::Quantity<HighPartialDensityTag>;

struct Sum {
  amrex::Real value = 0.0;
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Sum &
  operator+=(Sum const &other) noexcept {
    value += other.value;
    return *this;
  }
};

struct Bulk {
  amrex::Real density = 0.0;
  amrex::Real offset_energy = 0.0; // sum rho_k q_k
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Bulk &
  operator+=(Bulk const &other) noexcept {
    density += other.density;
    offset_energy += other.offset_energy;
    return *this;
  }
};

// Velocity and thermal energy of one cell of a loop over cells.
template <typename CellT>
[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::GpuTuple<Velocity, ThermalEnergy>
    velocity_and_thermal_energy(MixtureViews const &views,
                                FamilyValues<Materials> const &energy_offset,
                                CellT cell) noexcept {
  auto const bulk = pyquokka::fold_family<Bulk>(
      views.partial_density.members(), [&](MaterialIndex k) noexcept {
        amrex::Real const rho = views.partial_density.at(cell, k).raw();
        return Bulk{rho, rho * energy_offset[k]};
      });
  auto const momentum = views.momentum.at(cell).raw();
  amrex::GpuArray<amrex::Real, 3> const velocity{
      momentum[0] / bulk.density,
      momentum[1] / bulk.density,
      momentum[2] / bulk.density,
  };
  amrex::Real const kinetic =
      0.5 * pyquokka::hydro::squared_norm(momentum) / bulk.density;
  return amrex::makeTuple(
      pyquokka::QuantityAccess::make<Velocity>(velocity),
      pyquokka::QuantityAccess::make<ThermalEnergy>(
          views.total_energy.at(cell).raw() - kinetic - bulk.offset_energy));
}

StiffenedGasMixture checked_mixture(ParameterLookup const &lookup,
                                    MixtureParameters const &parameters) {
  auto const gamma = lookup.get(parameters.gamma);
  auto const stiffening = lookup.get(parameters.stiffening_pressure);
  auto const offset = lookup.get(parameters.energy_offset);
  auto const heat = lookup.get(parameters.specific_heat);
  auto const invalid = pyquokka::fold_family<Sum>(
      gamma.members(), [&](MaterialIndex k) noexcept {
        bool const ok = pyquokka::hydro::valid_gamma(gamma[k]) &&
                        std::isfinite(stiffening[k]) && stiffening[k] >= 0.0 &&
                        std::isfinite(offset[k]) && std::isfinite(heat[k]) &&
                        heat[k] > 0.0;
        return Sum{ok ? 0.0 : 1.0};
      });
  if (invalid.value > 0.0) {
    amrex::Abort("material hydro requires, for every material, finite "
                 "gamma > 1, stiffening_pressure >= 0, specific_heat > 0 and "
                 "a finite energy_offset");
  }
  return {gamma, stiffening, heat};
}

amrex::Real dt_constraint(TaskContext const &context,
                          ParameterLookup const &lookup,
                          MixtureViews const &views,
                          MixtureParameters const &parameters) {
  auto const mixture = checked_mixture(lookup, parameters);
  auto const energy_offset = lookup.get(parameters.energy_offset);
  amrex::Real const cfl = lookup.get(parameters.cfl);
  if (!(cfl > 0.0 && cfl * AMREX_SPACEDIM <= 1.0)) {
    amrex::Abort("material hydro requires 0 < cfl <= 1 / dimension");
  }
  amrex::Real minimum_spacing = std::numeric_limits<amrex::Real>::infinity();
  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr Axis A = axis_tag.value;
    if (context.periodic.along<A>() == 0) {
      amrex::Abort("material hydro requires periodic boundaries");
    }
    minimum_spacing = amrex::min(minimum_spacing, context.dx.along<A>());
  });
  amrex::Real const maximum_signal =
      pyquokka::reduce_cells<amrex::ReduceOpMax>(
          views.total_energy,
          [=] AMREX_GPU_DEVICE(pyquokka::LoopCell cell) noexcept -> amrex::Real {
            auto const [velocity, thermal] =
                velocity_and_thermal_energy(views, energy_offset, cell);
            auto const state = mixture.from_thermal_energy(
                [&](MaterialIndex k) noexcept {
                  return views.partial_density.at(cell, k).raw();
                },
                thermal.raw());
            amrex::Real const signal =
                std::sqrt(pyquokka::hydro::squared_norm(velocity.raw())) +
                state.sound_speed;
            return state.valid && std::isfinite(signal)
                       ? signal
                       : std::numeric_limits<amrex::Real>::infinity();
          });
  if (!std::isfinite(maximum_signal)) {
    amrex::Abort("material hydro: a cell is outside the EOS domain");
  }
  return cfl * minimum_spacing / maximum_signal;
}

template <typename Solver>
int evaluate_rhs(ParameterLookup const &lookup, MixtureViews const &views,
                 MixtureFluxes const &fluxes,
                 MixtureParameters const &parameters, Solver) {
  auto const mixture = checked_mixture(lookup, parameters);
  auto const energy_offset = lookup.get(parameters.energy_offset);
  auto const partial_density = views.partial_density;
  auto const materials = partial_density.members();

  auto const scratch =
      pyquokka::derive_cells<mixture_stencil, Velocity, ThermalEnergy>(
          views.total_energy,
          [=] AMREX_GPU_DEVICE(
              pyquokka::GrownCell<mixture_stencil> cell) noexcept {
            return velocity_and_thermal_energy(views, energy_offset, cell);
          });
  CellReadView<Velocity, mixture_stencil> const velocity =
      scratch.template view<Velocity>();
  CellReadView<ThermalEnergy, mixture_stencil> const thermal_energy =
      scratch.template view<ThermalEnergy>();

  // Set by any face whose state leaves the EOS domain. for_each_face runs its
  // kernel in a noexcept lambda, so the abort has to wait until the loop ends.
  amrex::Gpu::Buffer<int> invalid_face({0});
  int *const invalid = invalid_face.data();

  pyquokka::for_each_axis([&](auto axis_tag) {
    constexpr Axis A = axis_tag.value;
    auto const partial_flux = fluxes.partial_density.axis<A>();
    auto const momentum_flux = fluxes.momentum.axis<A>();
    auto const energy_flux = fluxes.total_energy.axis<A>();

    // Reconstruct each material's partial density once per cell along axis A.
    constexpr auto reach = pyquokka::plugin::axis_stencil(A, 1);
    auto const partial_edges = pyquokka::derive_family_cells<
        reach, LowPartialDensity, HighPartialDensity>(
        partial_density,
        [=] AMREX_GPU_DEVICE(pyquokka::GrownCell<reach> cell,
                             MaterialIndex k) noexcept {
          amrex::Real const minus =
              partial_density.along<A, -1>(cell, k).raw();
          amrex::Real const center =
              partial_density.along<A, 0>(cell, k).raw();
          amrex::Real const plus =
              partial_density.along<A, 1>(cell, k).raw();
          amrex::Real const half_slope =
              0.5 * pyquokka::hydro::plm_slope(plus - center, center - minus);
          return amrex::makeTuple(
              pyquokka::QuantityAccess::make<LowPartialDensity>(center -
                                                                half_slope),
              pyquokka::QuantityAccess::make<HighPartialDensity>(center +
                                                                 half_slope));
        });
    auto const low_partial = partial_edges.template view<LowPartialDensity>();
    auto const high_partial = partial_edges.template view<HighPartialDensity>();

    pyquokka::for_each_face(
        energy_flux, [=] AMREX_GPU_DEVICE(pyquokka::LoopFace<A> face) noexcept {
          // PLM value at this face from the cell on side `s` (-1: the cell
          // below the face, +1: the cell above it).
          auto const plm = [](amrex::Real minus, amrex::Real center,
                              amrex::Real plus, int s) noexcept {
            return center - 0.5 * s *
                                pyquokka::hydro::plm_slope(plus - center,
                                                           center - minus);
          };
          auto const partial_below = [&](MaterialIndex k) noexcept {
            return high_partial.template neighbor<-1>(face, k).raw();
          };
          auto const partial_above = [&](MaterialIndex k) noexcept {
            return low_partial.template neighbor<0>(face, k).raw();
          };
          auto const v0 = velocity.neighbor<-2>(face);
          auto const v1 = velocity.neighbor<-1>(face);
          auto const v2 = velocity.neighbor<0>(face);
          auto const v3 = velocity.neighbor<1>(face);
          amrex::Real const u0 = thermal_energy.neighbor<-2>(face).raw();
          amrex::Real const u1 = thermal_energy.neighbor<-1>(face).raw();
          amrex::Real const u2 = thermal_energy.neighbor<0>(face).raw();
          amrex::Real const u3 = thermal_energy.neighbor<1>(face).raw();

          // The face state's energy excludes the offsets; they are added to
          // the energy flux below, carried by each material's mass flux.
          auto const face_state = [&](auto const &partial, amrex::Real thermal,
                                      MixtureState &eos) noexcept {
            eos = mixture.from_thermal_energy(partial, thermal);
            PrimitiveState state{};
            state.density =
                pyquokka::fold_family<Sum>(materials, [&](MaterialIndex k) {
                  return Sum{partial(k)};
                }).value;
            state.pressure = eos.pressure;
            state.sound_speed = eos.sound_speed;
            state.total_energy = thermal;
            return state;
          };
          MixtureState left_eos{};
          MixtureState right_eos{};
          PrimitiveState left =
              face_state(partial_below, plm(u0, u1, u2, -1), left_eos);
          PrimitiveState right =
              face_state(partial_above, plm(u1, u2, u3, +1), right_eos);
          if (!left_eos.valid || !right_eos.valid) {
            amrex::Gpu::Atomic::Max(invalid, 1);
            return;
          }
          left.velocity = {
              plm(v0[0], v1[0], v2[0], -1),
              plm(v0[1], v1[1], v2[1], -1),
              plm(v0[2], v1[2], v2[2], -1),
          };
          right.velocity = {
              plm(v1[0], v2[0], v3[0], +1),
              plm(v1[1], v2[1], v3[1], +1),
              plm(v1[2], v2[2], v3[2], +1),
          };
          left.total_energy += 0.5 * left.density *
                               pyquokka::hydro::squared_norm(left.velocity);
          right.total_energy += 0.5 * right.density *
                                pyquokka::hydro::squared_norm(right.velocity);
          if (!std::isfinite(left.total_energy) ||
              !std::isfinite(right.total_energy)) {
            amrex::Gpu::Atomic::Max(invalid, 1);
            return;
          }

          auto const fan = Solver::template fan<A>(
              left, right, amrex::max(left_eos.gruneisen, right_eos.gruneisen));
          auto const flux = fan.template euler<A>(left, right);
          amrex::Real const vn_left =
              pyquokka::component_along<A>(left.velocity);
          amrex::Real const vn_right =
              pyquokka::component_along<A>(right.velocity);
          auto const mass_flux = [&](MaterialIndex k) noexcept {
            amrex::Real const below = partial_below(k);
            amrex::Real const above = partial_above(k);
            return fan.carried(below, above, vn_left, vn_right);
          };
          pyquokka::fill_family_flux(
              partial_flux, face, [&](MaterialIndex k) noexcept {
                return pyquokka::FluxOf<PartialDensity>::from_raw(mass_flux(k));
              });
          auto const offset_flux = pyquokka::fold_family<Sum>(
              materials, [&](MaterialIndex k) noexcept {
                return Sum{energy_offset[k] * mass_flux(k)};
              });
          momentum_flux.store(
              face, pyquokka::FluxOf<Momentum>::from_raw(flux.momentum));
          energy_flux.store(face,
                            pyquokka::FluxOf<TotalEnergy>::from_raw(
                                flux.total_energy + offset_flux.value));
        });
  });
  if (*invalid_face.copyToHost() != 0) {
    amrex::Abort("material hydro: a reconstructed face state is outside the "
                 "EOS domain");
  }
  return 0;
}

// Compressible Euler equations for N >= 1 stiffened gases that share one
// velocity, pressure and temperature in each cell. N and the material names
// come from the per-material parameter mappings in the case file (ADR 0009);
// single-material hydro is the N = 1 case. The evolved Fields are the N
// partial densities, total momentum and total energy; bulk density is always
// their sum.
// `stiffened_gas` uses the general-EOS HLLC flux (ADR 0011), which keeps
// contacts sharp, and `stiffened_gas_llf` uses the more diffusive LLF flux.
//
// Guarantees
// - Each material's mass, momentum and total energy are conserved to roundoff.
// - PLM acts on partial densities, velocity and thermal energy per volume.
//   Face partial densities stay non-negative. A face state is in the EOS
//   domain if both cells it is limited against are, and contain nothing softer
//   (of lower stiffening_pressure) than the cell being reconstructed; for
//   N = 1 this holds unconditionally.
// - A contact between two materials at uniform pressure, temperature and
//   velocity stays uniform to roundoff. With HLLC, a contact at rest with equal
//   binary64 pressures is preserved bit for bit on a single grid.
// - Changing one material's energy_offset by d and total_energy by rho_k d
//   changes nothing else, to roundoff, on any number of AMR levels.
// - A cell outside the EOS domain stops the run; it is never repaired.
//
// Valid input: every partial density >= 0, their sum > 0, and thermal energy
// per volume greater than the smallest stiffening_pressure of any material
// present in the cell.
//
// Limitations
// - Materials mixed in a cell reach one temperature at once. A contact between
//   materials at different temperatures therefore heats or cools as it moves
//   across cells, and its pressure is disturbed.
// - Beside a softer material, the face state of a cell without it can leave the
//   EOS domain, which stops the run.
// - With three or more materials meeting in one stencil the limiter acts on
//   each separately, so a contact is uniform only to truncation error.
// - HLLC adds less dissipation than LLF, so strong shocks and rarefactions into
//   near-vacuum can leave the EOS domain without first-order fallback, and
//   grid-aligned shocks can grow carbuncles in 2D. LLF smears contacts,
//   including stationary ones.
// - Periodic 1D and 2D on CPU.
pyquokka::plugin::Plugin plugin_definition() {
  using namespace pyquokka::plugin;

  Field partial_density("org.pyquokka.hydro.partial_density.cell_average@1");
  partial_density.members<Materials>()
      .dimensions(DimensionSpec::mass_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  Field momentum("org.pyquokka.hydro.momentum_density.cell_average@1");
  momentum.shape({3})
      .dimensions(DimensionSpec::momentum_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  Field total_energy("org.pyquokka.hydro.total_energy_density.cell_average@1");
  total_energy.dimensions(DimensionSpec::energy_density())
      .centering(Centering::cell, Sampling::cell_average)
      .persistence(Persistence::checkpointed)
      .evolution(Evolution::conserved);

  MixtureParameters parameters;
  parameters.cfl.mutable_at("AFTER_COARSE_STEP");

  // Interpolate the energy without the offset part, whose zero is arbitrary.
  total_energy.interpolate_relative_to(partial_density,
                                       parameters.energy_offset);

  Plugin plugin("org.pyquokka.hydro.material", "0.1.0");
  // One operator per interface flux; they differ in nothing else.
  auto const add_operator = [&](std::string const &id, char const *task,
                                auto solver) {
    plugin
        .add(Component::operator_component(id))
        .field(partial_density)
        .field(momentum)
        .field(total_energy)
        .provides({Capability::dt_constraint(total_energy),
                   Capability::flux(partial_density), Capability::flux(momentum),
                   Capability::flux(total_energy)})
        .task(typed_task(task)
                  .method_of_lines()
                  .scope(Scope::level)
                  .reads<MixtureViews>(
                      read_family<PartialDensity, Materials, mixture_stencil>(
                          partial_density),
                      read_field<Momentum, mixture_stencil>(momentum),
                      read_field<TotalEnergy, mixture_stencil>(total_energy))
                  .contributes_flux<MixtureFluxes>(
                      flux_family<PartialDensity, Materials>(partial_density),
                      flux_field<Momentum>(momentum),
                      flux_field<TotalEnergy>(total_energy))
                  .timestep([parameters](TaskContext const &context,
                                         ParameterLookup const &lookup,
                                         MixtureViews const &views) {
                    return dt_constraint(context, lookup, views, parameters);
                  })
                  .evaluate_rhs([parameters, solver](
                                    TaskContext const &,
                                    ParameterLookup const &lookup,
                                    MixtureViews const &views,
                                    MixtureFluxes const &fluxes) {
                    return evaluate_rhs(lookup, views, fluxes, parameters,
                                        solver);
                  })
                  .build())
        .parameter(parameters.gamma)
        .parameter(parameters.stiffening_pressure)
        .parameter(parameters.energy_offset)
        .parameter(parameters.specific_heat)
        .parameter(parameters.cfl)
        .expose_field("partial_densities", partial_density)
        .expose_field("momentum", momentum)
        .expose_field("total_energy", total_energy);
  };
  std::string const name = "org.pyquokka.hydro.material:stiffened_gas";
  add_operator(name, "StiffenedGasHllcFlux", pyquokka::hydro::Hllc{});
  add_operator(name + "_llf", "StiffenedGasLlfFlux", pyquokka::hydro::Llf{});
  return plugin;
}

} // namespace

PYQUOKKA_COMPILED_PLUGIN(plugin_definition)
