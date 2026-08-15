#include <AMReX_BC_TYPES.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_FluxRegister.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PhysBCFunct.H>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <pyquokka/plugin_abi.hpp>
#include <pyquokka/runtime_abi.hpp>

#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <memory>

namespace py = pybind11;

namespace {

template <typename Api>
Api const& component_api(std::uintptr_t address) {
  if (address == 0) {
    throw py::value_error("plugin registered a null component API");
  }
  auto const& api = *reinterpret_cast<Api const*>(address);
  if (api.api_version != 1 || api.struct_size < sizeof(Api)) {
    throw py::value_error("plugin registered an incompatible component API");
  }
  return api;
}

amrex::Box cell_box(py::ssize_t cells) {
  if (cells <= 0 || cells > std::numeric_limits<int>::max()) {
    throw py::value_error("array does not contain a representable cell region");
  }
  return {amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
          amrex::IntVect(AMREX_D_DECL(static_cast<int>(cells) - 1, 0, 0))};
}

std::unique_ptr<amrex::MultiFab>
make_face_flux_1d(amrex::MultiFab const& state) {
  auto const face_boxes = amrex::convert(
      state.boxArray(), amrex::IntVect::TheDimensionVector(0));
  return std::make_unique<amrex::MultiFab>(face_boxes,
                                           state.DistributionMap(), 1, 0);
}

class FluxRegister1D {
public:
  FluxRegister1D(amrex::MultiFab const& fine_state, int refinement_ratio)
      : register_(fine_state.boxArray(), fine_state.DistributionMap(),
                  amrex::IntVect(refinement_ratio), 1, 1) {
    if (refinement_ratio <= 0) {
      throw py::value_error("refinement ratio must be positive");
    }
    reset();
  }

  void reset() { register_.setVal(0.0); }

  void add_coarse(amrex::MultiFab const& flux, amrex::Real dt) {
    register_.CrseInit(flux, 0, 0, 0, 1, -dt,
                       amrex::FluxRegister::COPY);
  }

  void add_fine(amrex::MultiFab const& flux, amrex::Real dt) {
    register_.FineAdd(flux, 0, 0, 0, 1, dt);
  }

  void reflux(amrex::MultiFab& coarse_state,
              amrex::Geometry const& coarse_geometry) {
    register_.Reflux(coarse_state, 1.0, 0, 0, 1, coarse_geometry);
  }

private:
  amrex::FluxRegister register_;
};

amrex::Real local_composite_mass(
    pyquokka_diagnostic_api_v1 const& api, amrex::MultiFab const& values,
    amrex::iMultiFab const& included, amrex::Real cell_volume) {
  amrex::Real result = 0.0;
  for (amrex::MFIter iterator(values); iterator.isValid(); ++iterator) {
    auto const valid_box = iterator.validbox();
    pyquokka::RealCellReadView1D const values_view(
        valid_box, values.const_array(iterator));
    pyquokka::CellMaskReadView1D const included_view(
        valid_box, included.const_array(iterator));
    result += api.composite_mass(values_view, included_view, cell_volume);
  }
  return result;
}

std::uint64_t mix64(std::uint64_t value) noexcept {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

} // namespace

PYBIND11_MODULE(_native, module) {
  module.doc() = "PyQuokka native runtime and pyAMReX interoperability spike";
  module.def("runtime_sdk_build_id", [] { return PYQUOKKA_SDK_BUILD_ID; });
  module.def("runtime_identity_json", [] { return PYQUOKKA_SDK_IDENTITY_JSON; });
  module.def(
      "round_trip_multifab",
      [](amrex::MultiFab& multifab, double value) -> amrex::MultiFab& {
        multifab.setVal(value);
        return multifab;
      },
      py::arg("multifab"), py::arg("value") = 42.0,
      py::return_value_policy::reference,
      "Set a pyAMReX MultiFab in place and return the same C++ object.");
  module.def("make_face_flux_1d", &make_face_flux_1d, py::arg("state"));
  py::class_<FluxRegister1D>(module, "FluxRegister1D")
      .def(py::init<amrex::MultiFab const&, int>(), py::arg("fine_state"),
           py::arg("refinement_ratio"))
      .def("reset", &FluxRegister1D::reset)
      .def("add_coarse", &FluxRegister1D::add_coarse, py::arg("flux"),
           py::arg("dt"))
      .def("add_fine", &FluxRegister1D::add_fine, py::arg("flux"),
           py::arg("dt"))
      .def("reflux", &FluxRegister1D::reflux, py::arg("coarse_state"),
           py::arg("coarse_geometry"));
  module.def(
      "fill_patch_two_levels_1d",
      [](amrex::MultiFab& fine_state, amrex::Real time,
         amrex::MultiFab& coarse_old, amrex::Real coarse_old_time,
         amrex::MultiFab& coarse_new, amrex::Real coarse_new_time,
         amrex::Real fine_time, amrex::Geometry const& coarse_geometry,
         amrex::Geometry const& fine_geometry, int refinement_ratio) {
        if (refinement_ratio <= 0) {
          throw py::value_error("refinement ratio must be positive");
        }
        amrex::Vector<amrex::MultiFab*> coarse_sources{&coarse_old,
                                                       &coarse_new};
        amrex::Vector<amrex::Real> coarse_times{coarse_old_time,
                                                coarse_new_time};
        amrex::Vector<amrex::MultiFab*> fine_sources{&fine_state};
        amrex::Vector<amrex::Real> fine_times{fine_time};
        amrex::Vector<amrex::BCRec> boundary_conditions(1);
        boundary_conditions[0].setLo(0, amrex::BCType::int_dir);
        boundary_conditions[0].setHi(0, amrex::BCType::int_dir);
        amrex::PhysBCFunctNoOp coarse_boundary;
        amrex::PhysBCFunctNoOp fine_boundary;
        amrex::FillPatchTwoLevels(
            fine_state, time, coarse_sources, coarse_times, fine_sources,
            fine_times, 0, 0, 1, coarse_geometry, fine_geometry,
            coarse_boundary, 0, fine_boundary, 0,
            amrex::IntVect(refinement_ratio), &amrex::cell_cons_interp,
            boundary_conditions, 0);
      },
      py::arg("fine_state"), py::arg("time"), py::arg("coarse_old"),
      py::arg("coarse_old_time"), py::arg("coarse_new"),
      py::arg("coarse_new_time"), py::arg("fine_time"),
      py::arg("coarse_geometry"), py::arg("fine_geometry"),
      py::arg("refinement_ratio"));
  module.def(
      "advance_multifab_1d",
      [](std::uintptr_t api_address, amrex::MultiFab const& old_state,
         amrex::MultiFab& next_state, amrex::MultiFab& face_flux,
         amrex::Real dx, amrex::Real dt, amrex::Real velocity) {
        if (old_state.nComp() != 1 || next_state.nComp() != 1 ||
            face_flux.nComp() != 1 || old_state.nGrow() < 1 ||
            old_state.boxArray() != next_state.boxArray() ||
            face_flux.boxArray() != amrex::convert(
                                        old_state.boxArray(),
                                        amrex::IntVect::TheDimensionVector(0))) {
          throw py::value_error("incompatible MultiFab operator bindings");
        }
        auto const& api =
            component_api<pyquokka_advection_api_v1>(api_address);
        for (amrex::MFIter iterator(old_state); iterator.isValid(); ++iterator) {
          auto const valid_box = iterator.validbox();
          auto const ghost_box = amrex::grow(valid_box, 1);
          auto const flux_box = amrex::surroundingNodes(valid_box, 0);
          pyquokka::RealCellReadView1D const old_view(
              ghost_box, old_state.const_array(iterator));
          pyquokka::RealCellWriteView1D const next_view(
              valid_box, next_state.array(iterator));
          pyquokka::RealFaceFluxView1D const flux_view(
              flux_box, face_flux.array(iterator));
          int const status =
              api.advance(old_view, next_view, flux_view, dx, dt, velocity);
          if (status != 0) {
            throw py::value_error("native MultiFab advance failed with status " +
                                  std::to_string(status));
          }
        }
      },
      py::arg("api_address"), py::arg("old_state"),
      py::arg("next_state"), py::arg("face_flux"), py::arg("dx"),
      py::arg("dt"), py::arg("velocity"));
  module.def(
      "average_down_1d",
      [](amrex::MultiFab const& fine_state, amrex::MultiFab& coarse_state,
         amrex::Geometry const& fine_geometry,
         amrex::Geometry const& coarse_geometry, int refinement_ratio) {
        amrex::average_down(fine_state, coarse_state, fine_geometry,
                            coarse_geometry, 0, 1,
                            amrex::IntVect(refinement_ratio));
      },
      py::arg("fine_state"), py::arg("coarse_state"),
      py::arg("fine_geometry"), py::arg("coarse_geometry"),
      py::arg("refinement_ratio"));
  module.def(
      "composite_mass_multifab_1d",
      [](std::uintptr_t api_address, amrex::MultiFab const& state,
         amrex::Real cell_volume) {
        auto const& api =
            component_api<pyquokka_diagnostic_api_v1>(api_address);
        amrex::iMultiFab included(state.boxArray(), state.DistributionMap(), 1,
                                  0);
        included.setVal(1);
        amrex::Real result =
            local_composite_mass(api, state, included, cell_volume);
        amrex::ParallelDescriptor::ReduceRealSum(result);
        return result;
      },
      py::arg("api_address"), py::arg("state"), py::arg("cell_volume"));
  module.def(
      "composite_mass_two_levels_1d",
      [](std::uintptr_t api_address, amrex::MultiFab const& coarse_state,
         amrex::MultiFab const& fine_state,
         amrex::Geometry const& coarse_geometry, int refinement_ratio,
         amrex::Real coarse_cell_volume) {
        if (refinement_ratio <= 0) {
          throw py::value_error("refinement ratio must be positive");
        }
        auto const& api =
            component_api<pyquokka_diagnostic_api_v1>(api_address);
        auto coarse_included = amrex::makeFineMask(
            coarse_state, fine_state.boxArray(),
            amrex::IntVect(refinement_ratio), coarse_geometry.periodicity(), 1,
            0);
        amrex::iMultiFab fine_included(
            fine_state.boxArray(), fine_state.DistributionMap(), 1, 0);
        fine_included.setVal(1);
        amrex::Real result = local_composite_mass(
            api, coarse_state, coarse_included, coarse_cell_volume);
        result += local_composite_mass(
            api, fine_state, fine_included,
            coarse_cell_volume / static_cast<amrex::Real>(refinement_ratio));
        amrex::ParallelDescriptor::ReduceRealSum(result);
        return result;
      },
      py::arg("api_address"), py::arg("coarse_state"),
      py::arg("fine_state"), py::arg("coarse_geometry"),
      py::arg("refinement_ratio"), py::arg("coarse_cell_volume"));
  module.def(
      "local_multifab_fingerprint_1d",
      [](amrex::MultiFab const& state, int level) {
        std::uint64_t sum = 0;
        std::uint64_t xor_value = 0;
        std::uint64_t cells = 0;
        amrex::Gpu::streamSynchronize();
        for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
          auto const valid_box = iterator.validbox();
          auto const values = state.const_array(iterator);
          for (amrex::BoxIterator cell(valid_box); cell.ok(); ++cell) {
            auto const& index = cell();
            std::uint64_t bits = 0;
            amrex::Real const value = values(index, 0);
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            auto const key = mix64(
                bits ^ mix64(static_cast<std::uint64_t>(index[0])) ^
                mix64(static_cast<std::uint64_t>(level)));
            sum += key;
            xor_value ^= mix64(key + 0x517cc1b727220a95ULL);
            ++cells;
          }
        }
        return py::make_tuple(sum, xor_value, cells);
      },
      py::arg("state"), py::arg("level"));
  module.def(
      "periodic_sine_l1_error_1d",
      [](amrex::MultiFab const& state, amrex::Real lower,
         amrex::Real cell_width, amrex::Real time, amrex::Real velocity) {
        amrex::Real error = 0.0;
        amrex::Long cells = 0;
        amrex::Gpu::streamSynchronize();
        for (amrex::MFIter iterator(state); iterator.isValid(); ++iterator) {
          auto const valid_box = iterator.validbox();
          auto const values = state.const_array(iterator);
          for (amrex::BoxIterator cell(valid_box); cell.ok(); ++cell) {
            auto const& index = cell();
            amrex::Real const x =
                lower + (static_cast<amrex::Real>(index[0]) + 0.5) *
                            cell_width;
            amrex::Real const exact =
                1.0 + 0.1 * std::sin(2.0 * std::acos(-1.0) *
                                     (x - velocity * time));
            error += std::abs(values(index, 0) - exact);
            ++cells;
          }
        }
        amrex::ParallelDescriptor::ReduceRealSum(error);
        amrex::ParallelDescriptor::ReduceLongSum(cells);
        return error / static_cast<amrex::Real>(cells);
      },
      py::arg("state"), py::arg("lower"), py::arg("cell_width"),
      py::arg("time"), py::arg("velocity"));
  module.def(
      "advance_1d",
      [](std::uintptr_t api_address,
         py::array_t<amrex::Real,
                     py::array::c_style | py::array::forcecast> old_state,
         int ghost_cells, amrex::Real dx, amrex::Real dt,
         amrex::Real velocity) {
        if (old_state.ndim() != 1 || ghost_cells < 1) {
          throw py::value_error(
              "old state must be one-dimensional with at least one ghost cell");
        }
        py::ssize_t const cells = old_state.size() - 2 * ghost_cells;
        auto const valid_box = cell_box(cells);
        auto const ghost_box = amrex::grow(valid_box, ghost_cells);
        auto const flux_box = amrex::surroundingNodes(valid_box, 0);

        py::array_t<amrex::Real> next_state(cells);
        py::array_t<amrex::Real> face_flux(cells + 1);
        pyquokka::RealCellReadView1D const old_view(
            ghost_box,
            amrex::Array4<amrex::Real const>(old_state.data(), ghost_box, 1));
        pyquokka::RealCellWriteView1D const next_view(
            valid_box,
            amrex::Array4<amrex::Real>(next_state.mutable_data(), valid_box, 1));
        pyquokka::RealFaceFluxView1D const flux_view(
            flux_box,
            amrex::Array4<amrex::Real>(face_flux.mutable_data(), flux_box, 1));

        auto const& api =
            component_api<pyquokka_advection_api_v1>(api_address);
        int const status = api.advance(old_view, next_view, flux_view, dx, dt,
                                       velocity);
        return py::make_tuple(status, std::move(next_state),
                              std::move(face_flux));
      },
      py::arg("api_address"), py::arg("old_state"), py::arg("ghost_cells"),
      py::arg("dx"), py::arg("dt"), py::arg("velocity"));
  module.def(
      "composite_mass_1d",
      [](std::uintptr_t api_address,
         py::array_t<amrex::Real,
                     py::array::c_style | py::array::forcecast> values,
         py::array_t<int, py::array::c_style | py::array::forcecast> included,
         amrex::Real cell_volume) {
        if (values.ndim() != 1 || included.ndim() != 1 ||
            values.size() != included.size()) {
          throw py::value_error(
              "diagnostic data and inclusion mask must be matching 1D arrays");
        }
        auto const& api =
            component_api<pyquokka_diagnostic_api_v1>(api_address);
        if (values.size() == 0) {
          return amrex::Real{0.0};
        }
        auto const region = cell_box(values.size());
        pyquokka::RealCellReadView1D const values_view(
            region,
            amrex::Array4<amrex::Real const>(values.data(), region, 1));
        pyquokka::CellMaskReadView1D const included_view(
            region, amrex::Array4<int const>(included.data(), region, 1));
        return api.composite_mass(values_view, included_view, cell_volume);
      },
      py::arg("api_address"), py::arg("values"), py::arg("included"),
      py::arg("cell_volume"));
}
