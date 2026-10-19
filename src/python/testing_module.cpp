// ABOUTME: Defines the test-only _testing pybind11 module of batched hydro
// kernels. ABOUTME: Each call evaluates a whole NumPy batch in one C++ loop so
// property tests pay one Python round trip per batch, not per state.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <pyquokka/hydro/ideal_gas_hllc.hpp>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

using pyquokka::hydro::ConservedState;
using pyquokka::hydro::EulerFlux;
using pyquokka::hydro::PrimitiveState;
using pyquokka::hydro::SlopeLimiter;

// Batched states use five columns. Primitive rows are
// (density, velocity_x, velocity_y, velocity_z, pressure); conserved rows are
// (density, momentum_x, momentum_y, momentum_z, total_energy); flux rows are
// (mass, momentum_x, momentum_y, momentum_z, total_energy).
constexpr py::ssize_t state_width = 5;

using RealArray = py::array_t<amrex::Real, py::array::c_style |
                                               py::array::forcecast>;

void require_rows(RealArray const &array, char const *name) {
  if (array.ndim() != 2 || array.shape(1) != state_width) {
    throw std::invalid_argument(std::string(name) + " must have shape (N, 5)");
  }
}

RealArray new_rows(py::ssize_t count) {
  return RealArray({count, state_width});
}

// Builds the derived sound speed and total energy from primitive columns.
// Inadmissible rows get pressure -1, matching the header's invalid marker.
PrimitiveState primitive_from_row(amrex::Real const *row, amrex::Real gamma) {
  PrimitiveState state{};
  state.density = row[0];
  amrex::Real velocity_squared = 0.0;
  for (int component = 0; component < 3; ++component) {
    state.velocity[component] = row[1 + component];
    velocity_squared += row[1 + component] * row[1 + component];
  }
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

RealArray conserved_to_primitive(RealArray const &conserved,
                                 amrex::Real gamma) {
  require_rows(conserved, "conserved");
  auto const count = conserved.shape(0);
  auto result = new_rows(count);
  auto const *input = conserved.data();
  auto *output = result.mutable_data();
  for (py::ssize_t n = 0; n < count; ++n) {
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

RealArray primitive_to_conserved(RealArray const &primitive,
                                 amrex::Real gamma) {
  require_rows(primitive, "primitive");
  auto const count = primitive.shape(0);
  auto result = new_rows(count);
  auto const *input = primitive.data();
  auto *output = result.mutable_data();
  for (py::ssize_t n = 0; n < count; ++n) {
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

RealArray reconstruct_plm(RealArray const &stencils, int side,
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
  auto *output = result.mutable_data();
  for (py::ssize_t n = 0; n < count; ++n) {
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

RealArray hllc_flux(RealArray const &left, RealArray const &right,
                    amrex::Real gamma, int normal) {
  require_rows(left, "left");
  require_rows(right, "right");
  if (left.shape(0) != right.shape(0)) {
    throw std::invalid_argument("left and right batches differ in length");
  }
  auto const count = left.shape(0);
  auto result = new_rows(count);
  auto const *left_rows = left.data();
  auto const *right_rows = right.data();
  auto *output = result.mutable_data();
  for (py::ssize_t n = 0; n < count; ++n) {
    auto const left_state =
        primitive_from_row(left_rows + n * state_width, gamma);
    auto const right_state =
        primitive_from_row(right_rows + n * state_width, gamma);
    write_flux(pyquokka::hydro::hllc_flux(left_state, right_state, gamma,
                                          normal),
               output + n * state_width);
  }
  return result;
}

RealArray physical_flux(RealArray const &primitive, amrex::Real gamma,
                        int normal) {
  require_rows(primitive, "primitive");
  if (normal < 0 || normal >= 3) {
    throw std::invalid_argument("normal must be 0, 1, or 2");
  }
  auto const count = primitive.shape(0);
  auto result = new_rows(count);
  auto const *input = primitive.data();
  auto *output = result.mutable_data();
  for (py::ssize_t n = 0; n < count; ++n) {
    auto const state = primitive_from_row(input + n * state_width, gamma);
    write_flux(pyquokka::hydro::physical_flux(state, normal),
               output + n * state_width);
  }
  return result;
}

} // namespace

PYBIND11_MODULE(_testing, module) {
  module.doc() = "Test-only batched entry points to PyQuokka device functions";
  module.attr("spacedim") = AMREX_SPACEDIM;
  module.def("conserved_to_primitive", &conserved_to_primitive,
             py::arg("conserved"), py::arg("gamma"));
  module.def("primitive_to_conserved", &primitive_to_conserved,
             py::arg("primitive"), py::arg("gamma"));
  module.def("reconstruct_plm", &reconstruct_plm, py::arg("stencils"),
             py::arg("side"), py::arg("gamma"), py::arg("limiter") = "sweby");
  module.def("hllc_flux", &hllc_flux, py::arg("left"), py::arg("right"),
             py::arg("gamma"), py::arg("normal"));
  module.def("physical_flux", &physical_flux, py::arg("primitive"),
             py::arg("gamma"), py::arg("normal"));
}
