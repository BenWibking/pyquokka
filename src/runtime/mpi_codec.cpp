// ABOUTME: Implements MPI broadcasts for strings and common::Value payloads.
// ABOUTME: Guards the common::Value::Storage variant shape at compile time.
#include "mpi_codec.hpp"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <cstdint>
#include <limits>
#include <utility>
#include <variant>

namespace pyquokka::runtime {
namespace {

static_assert(std::variant_size_v<common::Value::Storage> == 7,
              "broadcast_value must cover every common::Value::Storage type");

int io_rank() { return amrex::ParallelDescriptor::IOProcessorNumber(); }

void broadcast_size(std::size_t &size) {
  std::uint64_t encoded = static_cast<std::uint64_t>(size);
  amrex::ParallelDescriptor::Bcast(&encoded, 1, io_rank());
  size = static_cast<std::size_t>(encoded);
}

} // namespace

void broadcast_string(std::string &value) {
  std::size_t size = value.size();
  broadcast_size(size);
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    value.assign(size, '\0');
  }
  if (size > 0) {
    if (size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      amrex::Abort("broadcast string exceeds MPI message size");
    }
    amrex::ParallelDescriptor::Bcast(value.data(), static_cast<int>(size),
                                     io_rank());
  }
}

void broadcast_value(common::Value &value) {
  int kind = static_cast<int>(value.storage.index());
  amrex::ParallelDescriptor::Bcast(&kind, 1, io_rank());
  switch (kind) {
  case 0:
    value = nullptr;
    return;
  case 1: {
    int encoded = amrex::ParallelDescriptor::IOProcessor() &&
                          std::get<bool>(value.storage)
                      ? 1
                      : 0;
    amrex::ParallelDescriptor::Bcast(&encoded, 1, io_rank());
    value = encoded != 0;
    return;
  }
  case 2: {
    std::int64_t encoded = amrex::ParallelDescriptor::IOProcessor()
                               ? std::get<std::int64_t>(value.storage)
                               : 0;
    amrex::ParallelDescriptor::Bcast(&encoded, 1, io_rank());
    value = encoded;
    return;
  }
  case 3: {
    double encoded = amrex::ParallelDescriptor::IOProcessor()
                         ? std::get<double>(value.storage)
                         : 0.0;
    amrex::ParallelDescriptor::Bcast(&encoded, 1, io_rank());
    value = encoded;
    return;
  }
  case 4: {
    std::string text = amrex::ParallelDescriptor::IOProcessor()
                           ? std::get<std::string>(value.storage)
                           : std::string{};
    broadcast_string(text);
    value = std::move(text);
    return;
  }
  case 5: {
    common::Value::Array items =
        amrex::ParallelDescriptor::IOProcessor()
            ? std::get<common::Value::Array>(value.storage)
            : common::Value::Array{};
    std::size_t count = items.size();
    broadcast_size(count);
    if (!amrex::ParallelDescriptor::IOProcessor()) {
      items.resize(count);
    }
    for (auto &item : items) {
      broadcast_value(item);
    }
    value = std::move(items);
    return;
  }
  case 6: {
    common::Value::Object entries =
        amrex::ParallelDescriptor::IOProcessor()
            ? std::get<common::Value::Object>(value.storage)
            : common::Value::Object{};
    std::size_t count = entries.size();
    broadcast_size(count);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      for (auto &[key, child] : entries) {
        std::string copy = key;
        broadcast_string(copy);
        broadcast_value(child);
      }
    } else {
      entries.clear();
      for (std::size_t index = 0; index < count; ++index) {
        std::string key;
        common::Value child;
        broadcast_string(key);
        broadcast_value(child);
        entries.emplace(std::move(key), std::move(child));
      }
    }
    value = std::move(entries);
    return;
  }
  default:
    amrex::Abort("unknown runtime value tag");
  }
}

} // namespace pyquokka::runtime
