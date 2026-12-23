#pragma once

#include <AMReX.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_REAL.H>
#include <AMReX_Reduce.H>
#include <AMReX_Tuple.H>

#include <pyquokka/contracts.hpp>
#include <pyquokka/source/v1/quantity.hpp>

#include <cstddef>
#include <tuple>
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
struct ViewAccess;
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

// The cell `derive_cells<G, ...>` is currently visiting: a cell of the update
// box grown by Stencil G. Like LoopCell it has no public constructor and no
// arithmetic. Its extent is part of its type, so a read at a compile-time
// offset from it is checked against the extent plus the offset.
template <Stencil G> class GrownCell {
public:
  static_assert(
      G.valid_for_dimension(AMREX_SPACEDIM),
      "GrownCell Stencil must contain 0 on every active axis and be zero on "
      "inactive axes");

  static constexpr Stencil extent = G;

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
  AMREX_GPU_HOST_DEVICE constexpr GrownCell(int i, int j, int k) noexcept
      : i_(i), j_(j), k_(k) {}
  friend struct detail::LoopIndexAccess;
  int i_;
  int j_;
  int k_;
};

namespace detail {
struct LoopIndexAccess {
  template <Stencil G>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr
      GrownCell<G>
      grown(int i, int j, int k) noexcept {
    return GrownCell<G>(i, j, k);
  }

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
// relative to a cell, `along` reads relative to a cell along one axis, and
// `neighbor` reads relative to a face. The same S
// is the stencil recorded in the Task contract, because `read_field<Q, S>`
// supplies both. Because `LoopCell` and `LoopFace<A>` are constructed only by
// the bounded loop combinators (`for_each_cell`, `for_each_face`,
// `reduce_cells`), a kernel cannot forge shifted indices or iterate over an
// oversized box.
//
// Limitations: the guarantee assumes all views passed to one callback share
// the same underlying update box (enforced by `invoke_operator` and the
// typed-task binder; views handed out by a `CellScratch` share it by
// construction). `neighbor`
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

  // The cell displaced by (di, dj, dk) from a cell of the update box grown by
  // G, visited by `derive_cells<G, ...>`. In bounds only if G shifted by the
  // offset stays inside S.
  template <int di = 0, int dj = 0, int dk = 0, Stencil G = Stencil{}>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  at(GrownCell<G> cell) const noexcept {
    static_assert(S.contains_grown_cell_offset(G, di, dj, dk),
                  "read offset plus the GrownCell extent is outside the "
                  "Stencil declared for this CellReadView");
    return load(cell.i() + di, cell.j() + dj, cell.k() + dk);
  }

  // The cell `offset` steps along axis A from the visited cell, for kernels
  // written once for every axis. Same checks as `at`.
  template <Axis A, int offset>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  along(LoopCell cell) const noexcept {
    static_assert(static_cast<std::size_t>(A) < AMREX_SPACEDIM,
                  "CellReadView::along<A, offset> needs a simulated axis");
    return at<(A == Axis::x ? offset : 0), (A == Axis::y ? offset : 0),
              (A == Axis::z ? offset : 0)>(cell);
  }

  template <Axis A, int offset, Stencil G>
  [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE QuantityT
  along(GrownCell<G> cell) const noexcept {
    static_assert(static_cast<std::size_t>(A) < AMREX_SPACEDIM,
                  "CellReadView::along<A, offset> needs a simulated axis");
    return at<(A == Axis::x ? offset : 0), (A == Axis::y ? offset : 0),
              (A == Axis::z ? offset : 0)>(cell);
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
  // Only the typed-task binder and CellScratch bind a typed read view, through
  // detail::ViewAccess. A kernel cannot wrap storage it allocated itself.
  friend struct detail::ViewAccess;

  explicit CellReadView(RealCellReadView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != QuantityT::components) {
      amrex::Abort("invalid typed CellReadView binding");
    }
  }

  // For storage whose box and component count are correct by construction
  // (CellScratch), so the structural checks above have nothing to test.
  CellReadView(amrex::Box const &region,
               amrex::Array4<amrex::Real const> const &array) noexcept
      : region_(region), array_(array) {}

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
  // Only the typed-task binder constructs a typed flux view, through
  // detail::ViewAccess. A kernel cannot wrap its own box to forge LoopFace<A>.
  friend struct detail::ViewAccess;

  explicit FaceFluxView(RealFaceFluxView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != FluxT::components ||
        view.direction() != static_cast<int>(A)) {
      amrex::Abort("invalid typed FaceFluxView binding");
    }
  }

  amrex::Box region_;
  amrex::Array4<amrex::Real> array_;
};

template <typename QuantityT> class DirectionalFluxView {
public:
  using quantity_type = QuantityT;
  using flux_type = FluxOf<QuantityT>;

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
  friend struct detail::ViewAccess;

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
  // Only the typed-task binder constructs a typed rate view, through
  // detail::ViewAccess. A kernel cannot wrap its own box to forge LoopCell.
  friend struct detail::ViewAccess;

  explicit CellRateView(RealCellWriteView const &view)
      : region_(view.region()), array_(view.array()) {
    if (!view.ok() || view.components() != RateT::components) {
      amrex::Abort("invalid typed CellRateView binding");
    }
  }

  amrex::Box region_;
  amrex::Array4<amrex::Real> array_;
};

namespace detail {
struct ViewAccess {
  template <typename QuantityT, Stencil S = Stencil{}>
  [[nodiscard]] static CellReadView<QuantityT, S>
  cell_read(RealCellReadView const &view) {
    return CellReadView<QuantityT, S>(view);
  }

  template <typename QuantityT, Stencil S>
  [[nodiscard]] static CellReadView<QuantityT, S>
  scratch_cell_read(amrex::Box const &region,
                    amrex::Array4<amrex::Real const> const &array) noexcept {
    return CellReadView<QuantityT, S>(region, array);
  }

  template <typename FluxT, Axis A>
  [[nodiscard]] static FaceFluxView<FluxT, A>
  face_flux(RealFaceFluxView const &view) {
    return FaceFluxView<FluxT, A>(view);
  }

  template <typename QuantityT, typename... FaceViews>
  [[nodiscard]] static DirectionalFluxView<QuantityT>
  directional_flux(FaceViews... views) noexcept {
    return DirectionalFluxView<QuantityT>(views...);
  }

  template <typename RateT>
  [[nodiscard]] static CellRateView<RateT>
  cell_rate(RealCellWriteView const &view) {
    return CellRateView<RateT>(view);
  }
};
} // namespace detail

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

namespace detail {
struct ScratchAccess;

template <std::size_t Index, typename... QuantityTs>
inline constexpr int scratch_component_offset = [] {
  constexpr int counts[] = {QuantityTs::components...};
  int offset = 0;
  for (std::size_t i = 0; i < Index; ++i) {
    offset += counts[i];
  }
  return offset;
}();

template <typename QuantityT>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
store_scratch(amrex::Array4<amrex::Real> const &array, int i, int j, int k,
              int offset, QuantityT const &value) noexcept {
  if constexpr (QuantityT::components == 1) {
    array(i, j, k, offset) = value.raw();
  } else {
    auto const &values = value.raw();
    for (int c = 0; c < QuantityT::components; ++c) {
      array(i, j, k, offset + c) = values[c];
    }
  }
}

template <typename... QuantityTs, std::size_t... Index>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
store_scratch_tuple(amrex::Array4<amrex::Real> const &array, int i, int j,
                    int k, amrex::GpuTuple<QuantityTs...> const &values,
                    std::index_sequence<Index...>) noexcept {
  (store_scratch(array, i, j, k,
                 scratch_component_offset<Index, QuantityTs...>,
                 amrex::get<Index>(values)),
   ...);
}
} // namespace detail

// Plugin-private scratch filled by `derive_cells<G, Q...>`: one value of each
// quantity Q for every cell of the update box grown by Stencil G.
//
// Guarantee: quantities have distinct types and are read by type, never by
// position. `view<Q>()` is a CellReadView<Q, G>, so every later read of the
// scratch is checked against G exactly as a read of a runtime-bound Field is
// checked against its declared Stencil. Every cell was written by
// `derive_cells`; none is uninitialized.
//
// Limitations: the scratch owns its storage and its views borrow it, so it
// must outlive every loop that reads them; a view cannot be taken from a
// temporary. It lives for one callback invocation on one box and is not shared
// with other Tasks, other boxes, or the Task's timestep callback. It is not a
// Field or Resource and is invisible to the Execution Plan.
template <Stencil G, typename... QuantityTs> class CellScratch {
public:
  static_assert(
      G.valid_for_dimension(AMREX_SPACEDIM),
      "CellScratch Stencil must contain 0 on every active axis and be zero on "
      "inactive axes");
  static_assert(sizeof...(QuantityTs) >= 1,
                "CellScratch needs at least one quantity");

private:
  template <typename Q>
  static constexpr int count =
      (static_cast<int>(std::is_same_v<Q, QuantityTs>) + ...);

public:
  static_assert(((count<QuantityTs> == 1) && ...),
                "CellScratch quantities must have distinct types");

  static constexpr Stencil extent = G;
  static constexpr int components = (QuantityTs::components + ...);

  CellScratch(CellScratch &&) noexcept = default;
  CellScratch &operator=(CellScratch &&) noexcept = default;
  CellScratch(CellScratch const &) = delete;
  CellScratch &operator=(CellScratch const &) = delete;

  // The view of quantity Q, named by its type.
  template <typename Q> [[nodiscard]] CellReadView<Q, G> view() const & {
    static_assert(count<Q> == 1,
                  "CellScratch::view<Q> needs a quantity stored in this scratch");
    return detail::ViewAccess::scratch_cell_read<Q, G>(
        data_.box(),
        data_.const_array(
            detail::scratch_component_offset<index_of<Q>(), QuantityTs...>));
  }

  template <typename Q> void view() const && = delete;

private:
  friend struct detail::ScratchAccess;

  // Position of Q, or the last position if Q is absent, which view<Q> rejects.
  template <typename Q>
  [[nodiscard]] static constexpr std::size_t index_of() noexcept {
    constexpr bool matches[] = {std::is_same_v<Q, QuantityTs>...};
    std::size_t index = 0;
    while (index + 1 < sizeof...(QuantityTs) && !matches[index]) {
      ++index;
    }
    return index;
  }

  explicit CellScratch(amrex::Box const &box)
      : data_(box, components, amrex::The_Async_Arena()) {}

  amrex::FArrayBox data_;
};

namespace detail {
struct ScratchAccess {
  template <Stencil G, typename... QuantityTs>
  [[nodiscard]] static CellScratch<G, QuantityTs...>
  make(amrex::Box const &box) {
    return CellScratch<G, QuantityTs...>(box);
  }

  template <Stencil G, typename... QuantityTs>
  [[nodiscard]] static amrex::Array4<amrex::Real>
  array(CellScratch<G, QuantityTs...> &scratch) noexcept {
    return scratch.data_.array();
  }
};
} // namespace detail

// Fills plugin-private scratch: evaluates `fn` once for every cell of the
// update box grown by Stencil G and stores what it returns. `view` supplies
// the update box; any typed read view bound to the callback names the same
// one. `fn` takes a GrownCell<G> and returns amrex::GpuTuple<Q...> (or a bare
// Q when there is one quantity).
//
// Guarantee: the loop box is chosen here, not by the kernel, and a read of an
// input view at offset d inside `fn` compiles only if G shifted by d lies
// inside that view's declared Stencil. `fn` returns values and never indexes
// the scratch, so every scratch cell is written.
//
// Limitations: the grown box extends G's ghost width on both sides of each
// axis, as runtime-bound read regions do, so an asymmetric G is checked as
// its symmetric hull. The scratch is allocated on every call.
template <Stencil G, typename... QuantityTs, typename AnchorT, Stencil S,
          typename Fn>
[[nodiscard]] CellScratch<G, QuantityTs...>
derive_cells(CellReadView<AnchorT, S> const &view, Fn fn) {
  using ResultT = std::invoke_result_t<Fn, GrownCell<G>>;
  constexpr bool bare_result =
      sizeof...(QuantityTs) == 1 &&
      (std::is_same_v<ResultT, QuantityTs> && ...);
  static_assert(
      bare_result || std::is_same_v<ResultT, amrex::GpuTuple<QuantityTs...>>,
      "derive_cells kernel must return amrex::GpuTuple of the scratch "
      "quantities, in order");

  auto const update = view.valid_box();
  if (!update.ok()) {
    amrex::Abort("invalid scratch update box");
  }
  // The view's region is the update box grown by S's ghost widths, so the
  // update box grown by G's is that region resized by the difference, which
  // is a compile-time constant (zero when the widths agree).
  constexpr auto scratch_widths = G.ghost_axes(AMREX_SPACEDIM);
  constexpr auto view_widths = S.ghost_axes(AMREX_SPACEDIM);
  auto const grown = amrex::grow(
      view.region(),
      amrex::IntVect(AMREX_D_DECL(scratch_widths[0] - view_widths[0],
                                  scratch_widths[1] - view_widths[1],
                                  scratch_widths[2] - view_widths[2])));
  auto scratch = detail::ScratchAccess::make<G, QuantityTs...>(grown);
  auto const array = detail::ScratchAccess::array(scratch);
  amrex::ParallelFor(
      grown, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        auto const values = fn(detail::LoopIndexAccess::grown<G>(i, j, k));
        if constexpr (bare_result) {
          detail::store_scratch(array, i, j, k, 0, values);
        } else {
          detail::store_scratch_tuple(
              array, i, j, k, values,
              std::index_sequence_for<QuantityTs...>{});
        }
      });
  return scratch;
}

} // namespace pyquokka
