#pragma once

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_REAL.H>
#include <AMReX_Reduce.H>

#include <pyquokka/contracts.hpp>
#include <pyquokka/source/v1/quantity.hpp>

#include <type_traits>
#include <utility>

namespace pyquokka {

template <typename T, Centering centering, AccessMode access>
class ResolvedView {
public:
  static_assert(!std::is_pointer_v<T>);
  static_assert(access != AccessMode::read || std::is_const_v<T>);
  static_assert(access == AccessMode::read || !std::is_const_v<T>);

  using value_type = T;
  static constexpr Centering data_centering = centering;
  static constexpr AccessMode access_mode = access;

  ResolvedView(amrex::Box region, amrex::Array4<T> array,
               int components = 1, int direction = -1) noexcept
      : region_(std::move(region)), array_(array), components_(components),
        direction_(direction) {}

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  [[nodiscard]] amrex::Array4<T> const &array() const noexcept {
    return array_;
  }

  [[nodiscard]] int components() const noexcept { return components_; }

  [[nodiscard]] int direction() const noexcept { return direction_; }

  [[nodiscard]] bool ok() const noexcept {
    if (!region_.ok() || !array_.ok() || components_ <= 0 ||
        array_.nComp() < components_ || !array_.contains(region_.smallEnd()) ||
        !array_.contains(region_.bigEnd())) {
      return false;
    }
    if constexpr (centering == Centering::cell) {
      return region_.cellCentered() && direction_ == -1;
    } else {
      if (direction_ < 0 || direction_ >= AMREX_SPACEDIM ||
          !region_.ixType().nodeCentered(direction_)) {
        return false;
      }
      for (int axis = 0; axis < AMREX_SPACEDIM; ++axis) {
        if (axis != direction_ && !region_.ixType().cellCentered(axis)) {
          return false;
        }
      }
      return true;
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<T> array_;
  int components_ = 1;
  int direction_ = -1;
};

using RealCellReadView =
    ResolvedView<amrex::Real const, Centering::cell, AccessMode::read>;
using RealCellWriteView =
    ResolvedView<amrex::Real, Centering::cell, AccessMode::create>;
using RealFaceFluxView =
    ResolvedView<amrex::Real, Centering::face, AccessMode::contribute>;

namespace detail {
struct LoopIndexAccess;
} // namespace detail

// The cell or face a bounded loop combinator (`for_each_cell`,
// `for_each_face`, `reduce_cells`) is currently visiting. These tokens carry
// no public constructors and no arithmetic: kernels receive them only from a
// bounded loop over a typed view's valid update box or face box and name every
// read by a compile-time offset checked against the view's declared Stencil.
class LoopCell {
public:
  [[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr int i() const noexcept {
    return i_;
  }
  [[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr int j() const noexcept {
    return j_;
  }
  [[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr int k() const noexcept {
    return k_;
  }

private:
  AMREX_GPU_HOST_DEVICE constexpr LoopCell(int i, int j, int k) noexcept
      : i_(i), j_(j), k_(k) {}
  friend struct detail::LoopIndexAccess;
  int i_;
  int j_;
  int k_;
};

template <Axis A> class LoopFace {
public:
  static constexpr Axis axis = A;

  [[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr int i() const noexcept {
    return i_;
  }
  [[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr int j() const noexcept {
    return j_;
  }
  [[nodiscard]] AMREX_GPU_HOST_DEVICE constexpr int k() const noexcept {
    return k_;
  }

private:
  AMREX_GPU_HOST_DEVICE constexpr LoopFace(int i, int j, int k) noexcept
      : i_(i), j_(j), k_(k) {}
  friend struct detail::LoopIndexAccess;
  int i_;
  int j_;
  int k_;
};

namespace detail {
struct LoopIndexAccess {
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      LoopCell
      cell(int i, int j, int k) noexcept {
    return LoopCell(i, j, k);
  }

  template <Axis A>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      LoopFace<A>
      face(int i, int j, int k) noexcept {
    return LoopFace<A>(i, j, k);
  }
};
} // namespace detail

// Concrete typed views over resolved AMReX arrays. Structural checks (view
// validity, component count, axis) run once at view construction rather than
// inside physics callbacks.
//
// CellReadView<Q, S> reads quantity Q with declared Stencil S.
//
// Guarantee: every read names its offset from the visited cell or face as a
// template argument, and an offset outside S is a compile error. `at` reads
// relative to an update cell; `neighbor` reads relative to a face. The same S
// is the stencil recorded in the Task contract, because `read_field<Q, S>`
// supplies both. Because `LoopCell` and `LoopFace<A>` are constructed only by
// the bounded loop combinators (`for_each_cell`, `for_each_face`,
// `reduce_cells`), a kernel cannot forge shifted indices or iterate over an
// oversized box.
//
// Limitations: the guarantee assumes all views passed to one callback share
// the same underlying update box (enforced by `invoke_operator`). `neighbor`
// covers offsets along the face normal only. An offset chosen at run time must
// be written as a selection between statically checked reads. Run-time
// auditing of ghost reads (PYQUOKKA_AUDIT_CONTRACTS) remains an independent
// defense-in-depth check.
template <typename QuantityT, Stencil S = Stencil{}> class CellReadView {
public:
  static_assert(
      S.valid_for_dimension(AMREX_SPACEDIM),
      "CellReadView Stencil must contain 0 on every active axis and be zero "
      "on inactive axes");

  using quantity_type = QuantityT;
  static constexpr Stencil stencil = S;

  explicit CellReadView(RealCellReadView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != QuantityT::components) {
      amrex::Abort("invalid typed CellReadView binding");
    }
  }

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  [[nodiscard]] amrex::Box valid_box() const noexcept { return valid_box(S); }

  [[nodiscard]] amrex::Box valid_box(int ghost_cells) const noexcept {
    return amrex::grow(region_, -ghost_cells);
  }

  [[nodiscard]] amrex::Box
  valid_box(amrex::IntVect const &ghost_axes) const noexcept {
    return amrex::grow(region_, -ghost_axes);
  }

  [[nodiscard]] amrex::Box valid_box(Stencil const &stencil) const noexcept {
    auto const widths = stencil.ghost_axes(AMREX_SPACEDIM);
    return amrex::grow(
        region_, -amrex::IntVect(AMREX_D_DECL(widths[0], widths[1], widths[2])));
  }

  // The cell displaced by (di, dj, dk) from the visited update cell.
  template <int di = 0, int dj = 0, int dk = 0>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  at(LoopCell cell) const noexcept {
    static_assert(S.contains_cell_offset(di, dj, dk),
                  "read offset is outside the Stencil declared for this "
                  "CellReadView");
    return load(cell.i() + di, cell.j() + dj, cell.k() + dk);
  }

  // The cell at (face index + normal) along the face's axis: neighbor<-1> is
  // the cell on the low side of the face and neighbor<0> the cell on the high
  // side.
  template <int normal, Axis A>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  neighbor(LoopFace<A> face) const noexcept {
    static_assert(S.contains_face_offset(static_cast<int>(A), normal),
                  "face-relative read offset is outside the Stencil declared "
                  "for this CellReadView");
    return load(face.i() + (A == Axis::x ? normal : 0),
                face.j() + (A == Axis::y ? normal : 0),
                face.k() + (A == Axis::z ? normal : 0));
  }

private:
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  load(int i, int j, int k) const noexcept {
    if constexpr (QuantityT::components == 1) {
      return QuantityAccess::make<QuantityT>(array_(i, j, k, 0));
    } else {
      amrex::GpuArray<amrex::Real, QuantityT::components> values{};
      for (int c = 0; c < QuantityT::components; ++c) {
        values[c] = array_(i, j, k, c);
      }
      return QuantityAccess::make<QuantityT>(values);
    }
  }

  amrex::Box region_;
  amrex::Array4<amrex::Real const> array_;
};

template <typename FluxT, Axis A> class FaceFluxView {
public:
  using flux_type = FluxT;
  static constexpr Axis axis = A;

  explicit FaceFluxView(RealFaceFluxView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != FluxT::components ||
        view.direction() != static_cast<int>(A)) {
      amrex::Abort("invalid typed FaceFluxView binding");
    }
  }

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
  store(LoopFace<A> face, FluxT const &flux) const noexcept {
    if constexpr (FluxT::components == 1) {
      array_(face.i(), face.j(), face.k(), 0) = flux.raw();
    } else {
      auto const &values = flux.raw();
      for (int c = 0; c < FluxT::components; ++c) {
        array_(face.i(), face.j(), face.k(), c) = values[c];
      }
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<amrex::Real> array_;
};

template <typename QuantityT> class DirectionalFluxView {
public:
  using quantity_type = QuantityT;
  using flux_type = FluxOf<QuantityT>;

#if AMREX_SPACEDIM == 1
  explicit DirectionalFluxView(FaceFluxView<flux_type, Axis::x> x) noexcept
      : x_(x) {}
#elif AMREX_SPACEDIM == 2
  DirectionalFluxView(FaceFluxView<flux_type, Axis::x> x,
                      FaceFluxView<flux_type, Axis::y> y) noexcept
      : x_(x), y_(y) {}
#elif AMREX_SPACEDIM == 3
  DirectionalFluxView(FaceFluxView<flux_type, Axis::x> x,
                      FaceFluxView<flux_type, Axis::y> y,
                      FaceFluxView<flux_type, Axis::z> z) noexcept
      : x_(x), y_(y), z_(z) {}
#endif

  template <Axis A>
  [[nodiscard]] FaceFluxView<flux_type, A> const &axis() const noexcept {
    if constexpr (A == Axis::x) {
      return x_;
    }
#if AMREX_SPACEDIM >= 2
    else if constexpr (A == Axis::y) {
      return y_;
    }
#endif
#if AMREX_SPACEDIM >= 3
    else if constexpr (A == Axis::z) {
      return z_;
    }
#endif
  }

private:
  FaceFluxView<flux_type, Axis::x> x_;
#if AMREX_SPACEDIM >= 2
  FaceFluxView<flux_type, Axis::y> y_;
#endif
#if AMREX_SPACEDIM >= 3
  FaceFluxView<flux_type, Axis::z> z_;
#endif
};

template <typename RateT> class CellRateView {
public:
  using rate_type = RateT;

  explicit CellRateView(RealCellWriteView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != RateT::components) {
      amrex::Abort("invalid typed CellRateView binding");
    }
  }

  [[nodiscard]] amrex::Box const &region() const noexcept { return region_; }

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
  store(LoopCell cell, RateT const &rate) const noexcept {
    if constexpr (RateT::components == 1) {
      array_(cell.i(), cell.j(), cell.k(), 0) = rate.raw();
    } else {
      auto const &values = rate.raw();
      for (int c = 0; c < RateT::components; ++c) {
        array_(cell.i(), cell.j(), cell.k(), c) = values[c];
      }
    }
  }

private:
  amrex::Box region_;
  amrex::Array4<amrex::Real> array_;
};

// Bounded loop combinators: the sole constructors of LoopCell and LoopFace<A>.
// Each combinator iterates strictly over the view's valid update box or face
// box so kernels cannot forge shifted indices or read beyond declared stencils.
template <typename QuantityT, Stencil S, typename Fn>
void for_each_cell(CellReadView<QuantityT, S> const &view, Fn fn) {
  auto const valid = view.valid_box();
  if (!valid.ok()) {
    amrex::Abort("invalid cell-loop valid box");
  }
  amrex::ParallelFor(valid,
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       fn(detail::LoopIndexAccess::cell(i, j, k));
                     });
}

template <typename RateT, typename Fn>
void for_each_cell(CellRateView<RateT> const &view, Fn fn) {
  amrex::ParallelFor(view.region(),
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       fn(detail::LoopIndexAccess::cell(i, j, k));
                     });
}

template <typename FluxT, Axis A, typename Fn>
void for_each_face(FaceFluxView<FluxT, A> const &view, Fn fn) {
  amrex::ParallelFor(view.region(),
                     [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                       fn(detail::LoopIndexAccess::face<A>(i, j, k));
                     });
}

template <typename ReduceOp, typename QuantityT, Stencil S, typename Fn>
[[nodiscard]] auto reduce_cells(CellReadView<QuantityT, S> const &view, Fn fn) {
  using ResultT = std::invoke_result_t<Fn, LoopCell>;
  auto const valid = view.valid_box();
  if (!valid.ok()) {
    amrex::Abort("invalid cell-reduction valid box");
  }
  amrex::ReduceOps<ReduceOp> reduce_ops;
  amrex::ReduceData<ResultT> reduce_data(reduce_ops);
  reduce_ops.eval(valid, reduce_data,
                  [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                      -> amrex::GpuTuple<ResultT> {
                    return {fn(detail::LoopIndexAccess::cell(i, j, k))};
                  });
  return amrex::get<0>(reduce_data.value());
}

} // namespace pyquokka
