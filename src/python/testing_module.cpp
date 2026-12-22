// ABOUTME: Defines the test-only _testing nanobind module for kernel and runtime tests.
// ABOUTME: Exposes batched hydro kernels plus native AMReX helpers without pyamrex.
#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_PlotFileUtil.H>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <pyquokka/hydro/ideal_gas_hllc.hpp>
#include <pyquokka/hydro/hllc_flux.hpp>
#include <pyquokka/hydro/material_llf.hpp>
#include <pyquokka/hydro/material_mixture.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace nb = nanobind;

namespace {

using pyquokka::hydro::ConservedState;
using pyquokka::hydro::EulerFlux;
using pyquokka::hydro::PrimitiveState;
using pyquokka::hydro::SlopeLimiter;

// Batched states use five columns. Primitive rows are
// (density, velocity_x, velocity_y, velocity_z, pressure); conserved rows are
// (density, momentum_x, momentum_y, momentum_z, total_energy); flux rows are
// (mass, momentum_x, momentum_y, momentum_z, total_energy).
constexpr std::size_t state_width = 5;

using InputRealArray =
    nb::ndarray<amrex::Real const, nb::c_contig, nb::device::cpu>;
using OutputRealArray = nb::ndarray<nb::numpy, amrex::Real>;

void require_rows(InputRealArray const &array, char const *name) {
  if (array.ndim() != 2 || array.shape(1) != state_width) {
    throw std::invalid_argument(std::string(name) + " must have shape (N, 5)");
  }
}

OutputRealArray new_rows(std::size_t count) {
  auto *data = new amrex::Real[count * state_width];
  nb::capsule owner(data, [](void *ptr) noexcept {
    delete[] static_cast<amrex::Real *>(ptr);
  });
  std::size_t const shape[2] = {count, state_width};
  return OutputRealArray(data, 2, shape, owner);
}

// Builds the derived sound speed and total energy from primitive columns.
// Inadmissible rows get pressure -1, matching the header's invalid marker.
PrimitiveState primitive_from_row(amrex::Real const *row, amrex::Real gamma) {
  PrimitiveState state{};
  state.density = row[0];
  for (int component = 0; component < 3; ++component) {
    state.velocity[component] = row[1 + component];
  }
  amrex::Real const velocity_squared =
      pyquokka::hydro::squared_norm(state.velocity);
  state.pressure = row[4];
  if (!pyquokka::hydro::valid_gamma(gamma) || !(state.density > 0.0) ||
      !(state.pressure > 0.0)) {
    state.pressure = -1.0;
    return state;
  }
  state.sound_speed = std::sqrt(gamma * state.pressure / state.density);
  state.total_energy =
      state.pressure / (gamma - 1.0) + 0.5 * state.density * velocity_squared;
  return state;
}

void write_primitive(PrimitiveState const &state, amrex::Real *row) {
  row[0] = state.density;
  for (int component = 0; component < 3; ++component) {
    row[1 + component] = state.velocity[component];
  }
  row[4] = state.pressure;
}

void write_flux(EulerFlux const &flux, amrex::Real *row) {
  row[0] = flux.mass;
  for (int component = 0; component < 3; ++component) {
    row[1 + component] = flux.momentum[component];
  }
  row[4] = flux.total_energy;
}

SlopeLimiter parse_limiter(std::string const &name) {
  if (name == "minmod") {
    return SlopeLimiter::minmod;
  }
  if (name == "sweby") {
    return SlopeLimiter::sweby;
  }
  if (name == "mc") {
    return SlopeLimiter::mc;
  }
  throw std::invalid_argument("unknown slope limiter: " + name);
}

OutputRealArray conserved_to_primitive(InputRealArray const &conserved,
                                       amrex::Real gamma) {
  require_rows(conserved, "conserved");
  auto const count = conserved.shape(0);
  auto result = new_rows(count);
  auto const *input = conserved.data();
  auto *output = result.data();
  for (std::size_t n = 0; n < count; ++n) {
    auto const *row = input + n * state_width;
    ConservedState state{};
    state.density = row[0];
    for (int component = 0; component < 3; ++component) {
      state.momentum[component] = row[1 + component];
    }
    state.total_energy = row[4];
    write_primitive(pyquokka::hydro::conserved_to_primitive(state, gamma),
                    output + n * state_width);
  }
  return result;
}

OutputRealArray primitive_to_conserved(InputRealArray const &primitive,
                                       amrex::Real gamma) {
  require_rows(primitive, "primitive");
  auto const count = primitive.shape(0);
  auto result = new_rows(count);
  auto const *input = primitive.data();
  auto *output = result.data();
  for (std::size_t n = 0; n < count; ++n) {
    auto const state = primitive_from_row(input + n * state_width, gamma);
    auto *row = output + n * state_width;
    row[0] = state.density;
    for (int component = 0; component < 3; ++component) {
      row[1 + component] = state.density * state.velocity[component];
    }
    row[4] = state.total_energy;
  }
  return result;
}

OutputRealArray reconstruct_plm(InputRealArray const &stencils, int side,
                                amrex::Real gamma, std::string const &limiter) {
  if (stencils.ndim() != 3 || stencils.shape(1) != 3 ||
      stencils.shape(2) != state_width) {
    throw std::invalid_argument("stencils must have shape (N, 3, 5)");
  }
  if (side != -1 && side != 1) {
    throw std::invalid_argument("side must be -1 or +1");
  }
  auto const slope_limiter = parse_limiter(limiter);
  auto const count = stencils.shape(0);
  auto result = new_rows(count);
  auto const *input = stencils.data();
  auto *output = result.data();
  for (std::size_t n = 0; n < count; ++n) {
    auto const *stencil = input + n * 3 * state_width;
    auto const minus = primitive_from_row(stencil, gamma);
    auto const center = primitive_from_row(stencil + state_width, gamma);
    auto const plus = primitive_from_row(stencil + 2 * state_width, gamma);
    write_primitive(pyquokka::hydro::reconstruct_plm(minus, center, plus, side,
                                                     gamma, slope_limiter),
                    output + n * state_width);
  }
  return result;
}

OutputRealArray hllc_flux(InputRealArray const &left,
                          InputRealArray const &right, amrex::Real gamma,
                          int normal) {
  require_rows(left, "left");
  require_rows(right, "right");
  if (left.shape(0) != right.shape(0)) {
    throw std::invalid_argument("left and right batches differ in length");
  }
  if (normal < 0 || normal >= AMREX_SPACEDIM) {
    throw std::invalid_argument("normal must be a simulated axis");
  }
  auto const count = left.shape(0);
  auto result = new_rows(count);
  auto const *left_rows = left.data();
  auto const *right_rows = right.data();
  auto *output = result.data();
  pyquokka::for_each_axis([&](auto axis_tag) {
    if (static_cast<int>(axis_tag.value) != normal) {
      return;
    }
    for (std::size_t n = 0; n < count; ++n) {
      auto const left_state =
          primitive_from_row(left_rows + n * state_width, gamma);
      auto const right_state =
          primitive_from_row(right_rows + n * state_width, gamma);
      write_flux(pyquokka::hydro::hllc_flux<axis_tag.value>(
                     left_state, right_state, gamma),
                 output + n * state_width);
    }
  });
  return result;
}

// Calls `fn` with the axis numbered `normal` as a compile-time constant.
template <typename Fn> void with_axis(int normal, Fn const &fn) {
  using pyquokka::Axis;
  switch (normal) {
  case 0:
    return fn(std::integral_constant<Axis, Axis::x>{});
  case 1:
    return fn(std::integral_constant<Axis, Axis::y>{});
  case 2:
    return fn(std::integral_constant<Axis, Axis::z>{});
  default:
    throw std::invalid_argument("normal must be 0, 1, or 2");
  }
}

OutputRealArray physical_flux(InputRealArray const &primitive,
                              amrex::Real gamma, int normal) {
  require_rows(primitive, "primitive");
  auto const count = primitive.shape(0);
  auto result = new_rows(count);
  auto const *input = primitive.data();
  auto *output = result.data();
  with_axis(normal, [&](auto axis_tag) {
    for (std::size_t n = 0; n < count; ++n) {
      auto const state = primitive_from_row(input + n * state_width, gamma);
      write_flux(pyquokka::hydro::physical_flux<axis_tag.value>(state),
                 output + n * state_width);
    }
  });
  return result;
}

// Material rows are (density, velocity_x, velocity_y, velocity_z,
// specific_energy). An EOS is (gamma, stiffening_pressure, energy_offset).
using pyquokka::hydro::MaterialPrimitive;
using pyquokka::hydro::StiffenedGas;

StiffenedGas stiffened_gas(std::array<amrex::Real, 3> const &parameters) {
  StiffenedGas const eos{parameters[0], parameters[1], parameters[2]};
  if (!eos.valid_parameters()) {
    throw std::invalid_argument("invalid stiffened-gas parameters");
  }
  return eos;
}

MaterialPrimitive material_from_row(amrex::Real const *row) {
  return {row[0], {row[1], row[2], row[3]}, row[4]};
}

void write_material(MaterialPrimitive const &state, amrex::Real *row) {
  row[0] = state.density;
  for (int component = 0; component < 3; ++component) {
    row[1 + component] = state.velocity[component];
  }
  row[4] = state.specific_energy;
}

// Columns 0-2 are pressure, sound speed and validity (1 or 0); the rest are 0.
OutputRealArray stiffened_gas_state(InputRealArray const &states,
                                    std::array<amrex::Real, 3> parameters) {
  require_rows(states, "states");
  auto const eos = stiffened_gas(parameters);
  auto const count = states.shape(0);
  auto result = new_rows(count);
  for (std::size_t n = 0; n < count; ++n) {
    auto const *row = states.data() + n * state_width;
    auto *out = result.data() + n * state_width;
    auto const state = eos.from_density_energy(row[0], row[4]);
    out[0] = state.pressure;
    out[1] = state.sound_speed;
    out[2] = state.valid ? 1.0 : 0.0;
    out[3] = out[4] = 0.0;
  }
  return result;
}

OutputRealArray material_primitive(InputRealArray const &conserved) {
  require_rows(conserved, "conserved");
  auto const count = conserved.shape(0);
  auto result = new_rows(count);
  for (std::size_t n = 0; n < count; ++n) {
    auto const *row = conserved.data() + n * state_width;
    write_material(pyquokka::hydro::material_primitive(
                       {row[0], {row[1], row[2], row[3]}, row[4]}),
                   result.data() + n * state_width);
  }
  return result;
}

OutputRealArray reconstruct_material_plm(InputRealArray const &stencils,
                                         int side) {
  if (stencils.ndim() != 3 || stencils.shape(1) != 3 ||
      stencils.shape(2) != state_width) {
    throw std::invalid_argument("stencils must have shape (N, 3, 5)");
  }
  if (side != -1 && side != 1) {
    throw std::invalid_argument("side must be -1 or +1");
  }
  auto const count = stencils.shape(0);
  auto result = new_rows(count);
  for (std::size_t n = 0; n < count; ++n) {
    auto const *row = stencils.data() + n * 3 * state_width;
    write_material(pyquokka::hydro::reconstruct_material_plm(
                       material_from_row(row),
                       material_from_row(row + state_width),
                       material_from_row(row + 2 * state_width), side),
                   result.data() + n * state_width);
  }
  return result;
}

OutputRealArray material_flux(InputRealArray const &left,
                              InputRealArray const &right,
                              std::array<amrex::Real, 3> parameters, int normal,
                              std::string const &solver) {
  if (solver != "hlle" && solver != "llf" && solver != "hllc") {
    throw std::invalid_argument("solver must be hlle, llf or hllc");
  }
  require_rows(left, "left");
  require_rows(right, "right");
  if (left.shape(0) != right.shape(0)) {
    throw std::invalid_argument("left and right batches differ in length");
  }
  if (normal < 0 || normal >= 3) {
    throw std::invalid_argument("normal must be 0, 1, or 2");
  }
  auto const eos = stiffened_gas(parameters);
  auto const count = left.shape(0);
  auto result = new_rows(count);
  with_axis(normal, [&](auto axis_tag) {
    for (std::size_t n = 0; n < count; ++n) {
      auto const l = material_from_row(left.data() + n * state_width);
      auto const r = material_from_row(right.data() + n * state_width);
      auto const l_eos = eos.from_density_energy(l.density, l.specific_energy);
      auto const r_eos = eos.from_density_energy(r.density, r.specific_energy);
      auto const evaluate = [&](auto flux) {
        return pyquokka::hydro::material_flux<axis_tag.value>(flux, l, l_eos, r,
                                                              r_eos);
      };
      write_flux(solver == "hlle"   ? evaluate(pyquokka::hydro::Hlle{})
                 : solver == "hllc" ? evaluate(pyquokka::hydro::Hllc{})
                                    : evaluate(pyquokka::hydro::Llf{}),
                 result.data() + n * state_width);
    }
  });
  return result;
}

// Row n of `partial_densities` holds one value per material. `eos` is
// (gamma, stiffening_pressure, specific_heat), one value per material each.
// Columns of the result are pressure, temperature, sound speed, validity and
// Grueneisen parameter.
OutputRealArray mixture_state(InputRealArray const &partial_densities,
                              InputRealArray const &thermal_energy,
                              std::array<std::vector<amrex::Real>, 3> eos) {
  using pyquokka::hydro::MaterialIndex;
  using pyquokka::hydro::Materials;
  using Access = pyquokka::detail::FamilyAccess;
  using Values = pyquokka::FamilyValues<Materials>;
  auto const materials = eos[0].size();
  if (materials == 0 || eos[1].size() != materials ||
      eos[2].size() != materials || partial_densities.ndim() != 2 ||
      partial_densities.shape(1) != materials || thermal_energy.ndim() != 1 ||
      thermal_energy.shape(0) != partial_densities.shape(0)) {
    throw std::invalid_argument("mixture arrays have inconsistent shapes");
  }
  auto const bind = [](std::vector<amrex::Real> const &values) {
    return Access::make<Values>(std::span<amrex::Real const>(values));
  };
  pyquokka::hydro::StiffenedGasMixture const mixture(bind(eos[0]), bind(eos[1]),
                                                     bind(eos[2]));
  auto const count = partial_densities.shape(0);
  auto result = new_rows(count);
  for (std::size_t n = 0; n < count; ++n) {
    auto const *row = partial_densities.data() + n * materials;
    auto const state = mixture.from_thermal_energy(
        [row](MaterialIndex k) { return row[Access::value(k)]; },
        thermal_energy.data()[n]);
    auto *out = result.data() + n * state_width;
    out[0] = state.pressure;
    out[1] = state.temperature;
    out[2] = state.sound_speed;
    out[3] = state.valid ? 1.0 : 0.0;
    out[4] = state.gruneisen;
  }
  return result;
}

void initialize_amrex_with_args(std::vector<std::string> arguments) {
  std::vector<char *> pointers;
  pointers.reserve(arguments.size() + 1);
  for (auto &argument : arguments) {
    pointers.push_back(argument.data());
  }
  pointers.push_back(nullptr);
  int argc = static_cast<int>(arguments.size());
  char **argv = pointers.data();
  amrex::Initialize(argc, argv);
}

struct ScopedTestAmrex {
  bool owns = false;

  ScopedTestAmrex() {
    if (!amrex::Initialized()) {
      initialize_amrex_with_args({
          "pyquokka-testing",
          "amrex.verbose=0",
          "tiny_profiler.enabled=0",
          "amrex.signal_handling=0",
      });
      owns = true;
    }
  }

  ~ScopedTestAmrex() {
    if (owns && amrex::Initialized()) {
      amrex::Finalize();
    }
  }
};

void initialize_amrex_with_exceptions() {
  if (!amrex::Initialized()) {
    initialize_amrex_with_args({
        "pyquokka-testing",
        "amrex.verbose=0",
        "tiny_profiler.enabled=0",
        "amrex.throw_exception=1",
        "amrex.signal_handling=0",
    });
  }
  amrex::system::throw_exception = true;
}

nb::dict read_plotfile(std::string const &path) {
  ScopedTestAmrex scope;
  amrex::PlotFileData plotfile(path);
  if (plotfile.spaceDim() != AMREX_SPACEDIM) {
    throw std::invalid_argument(
        "plotfile dimension does not match compiled dimension");
  }
  nb::dict result;
  int const finest_level = plotfile.finestLevel();
  for (auto const &name : plotfile.varNames()) {
    nb::list levels;
    for (int level = 0; level <= finest_level; ++level) {
      amrex::Box const domain = plotfile.probDomain(level);
      std::vector<std::size_t> shape;
      shape.reserve(AMREX_SPACEDIM);
      std::size_t total = 1;
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        auto const extent = static_cast<std::size_t>(domain.length(axis));
        shape.push_back(extent);
        total *= extent;
      }
      auto *data = new amrex::Real[total];
      std::fill(data, data + total,
                std::numeric_limits<amrex::Real>::quiet_NaN());

      std::vector<std::size_t> strides(AMREX_SPACEDIM, 1);
      for (int axis = AMREX_SPACEDIM - 2; axis >= 0; --axis) {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
      }

      amrex::MultiFab mf = plotfile.get(level, name);
      for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
        amrex::Box const valid = mfi.validbox();
        auto const arr = mf.const_array(mfi);
        for (amrex::BoxIterator cell(valid); cell.ok(); ++cell) {
          auto const &idx = cell();
          std::size_t offset = 0;
          for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
            offset +=
                static_cast<std::size_t>(idx[axis] - domain.smallEnd(axis)) *
                strides[axis];
          }
          data[offset] = arr(idx, 0);
        }
      }
      nb::capsule owner(data, [](void *ptr) noexcept {
        delete[] static_cast<amrex::Real *>(ptr);
      });
      levels.append(nb::cast(
          OutputRealArray(data, shape.size(), shape.data(), owner)));
    }
    result[nb::str(name.data(), name.size())] = std::move(levels);
  }
  return result;
}

} // namespace

NB_MODULE(PYQUOKKA_MODULE_NAME, module) {
  module.doc() =
      "Test-only entry points to PyQuokka device functions and AMReX helpers";
  module.attr("spacedim") = AMREX_SPACEDIM;
  module.def("conserved_to_primitive", &conserved_to_primitive,
             nb::arg("conserved"), nb::arg("gamma"));
  module.def("primitive_to_conserved", &primitive_to_conserved,
             nb::arg("primitive"), nb::arg("gamma"));
  module.def("reconstruct_plm", &reconstruct_plm, nb::arg("stencils"),
             nb::arg("side"), nb::arg("gamma"), nb::arg("limiter") = "sweby");
  module.def("hllc_flux", &hllc_flux, nb::arg("left"), nb::arg("right"),
             nb::arg("gamma"), nb::arg("normal"));
  module.def("physical_flux", &physical_flux, nb::arg("primitive"),
             nb::arg("gamma"), nb::arg("normal"));
  module.def("stiffened_gas_state", &stiffened_gas_state, nb::arg("states"),
             nb::arg("eos"));
  module.def("mixture_state", &mixture_state, nb::arg("partial_densities"),
             nb::arg("thermal_energy"), nb::arg("eos"));
  module.def("material_primitive", &material_primitive, nb::arg("conserved"));
  module.def("reconstruct_material_plm", &reconstruct_material_plm,
             nb::arg("stencils"), nb::arg("side"));
  module.def("material_flux", &material_flux, nb::arg("left"),
             nb::arg("right"), nb::arg("eos"), nb::arg("normal"),
             nb::arg("solver"));
  module.def("initialize_amrex_with_exceptions",
             &initialize_amrex_with_exceptions);
  module.def("read_plotfile", &read_plotfile, nb::arg("path"));
}
