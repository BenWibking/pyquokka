// ABOUTME: Converts between Python objects and pyquokka::common::Value.
// ABOUTME: Shared across compiler, checkpoint, and execution pybind11 bindings.
#pragma once

#include "value.hpp"

#include <pybind11/pybind11.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace pyquokka::native {

namespace py = pybind11;

inline common::Value value_from_python(py::handle value,
                                       std::string_view context = "native") {
  if (value.is_none()) {
    return nullptr;
  }
  if (py::isinstance<py::bool_>(value)) {
    return py::cast<bool>(value);
  }
  if (py::isinstance<py::int_>(value)) {
    return py::cast<std::int64_t>(value);
  }
  if (py::isinstance<py::float_>(value)) {
    return py::cast<double>(value);
  }
  if (py::isinstance<py::str>(value)) {
    return py::cast<std::string>(value);
  }
  if (py::isinstance<py::dict>(value)) {
    common::Value::Object result;
    for (auto const &[key, child] : py::reinterpret_borrow<py::dict>(value)) {
      result.emplace(py::cast<std::string>(key),
                     value_from_python(child, context));
    }
    return result;
  }
  if (py::isinstance<py::sequence>(value)) {
    common::Value::Array result;
    for (auto const &child : py::reinterpret_borrow<py::sequence>(value)) {
      result.push_back(value_from_python(child, context));
    }
    return result;
  }
  throw py::type_error(std::string(context) +
                       " values must be JSON-compatible");
}

inline common::Value::Object
object_from_python(py::handle value, std::string_view name,
                   std::string_view context = "native") {
  auto converted = value_from_python(value, context);
  auto *object = std::get_if<common::Value::Object>(&converted.storage);
  if (object == nullptr) {
    throw py::type_error(std::string(name) + " must be a mapping");
  }
  return std::move(*object);
}

inline common::Value::Array
array_from_python(py::handle value, std::string_view name,
                  std::string_view context = "native") {
  auto converted = value_from_python(value, context);
  auto *array = std::get_if<common::Value::Array>(&converted.storage);
  if (array == nullptr) {
    throw py::type_error(std::string(name) + " must be a sequence");
  }
  return std::move(*array);
}

inline py::object value_to_python(common::Value const &value) {
  return std::visit(
      [](auto const &item) -> py::object {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) {
          return py::none();
        } else if constexpr (std::is_same_v<T, common::Value::Array>) {
          py::list result;
          for (auto const &child : item) {
            result.append(value_to_python(child));
          }
          return std::move(result);
        } else if constexpr (std::is_same_v<T, common::Value::Object>) {
          py::dict result;
          for (auto const &[key, child] : item) {
            result[py::str(key)] = value_to_python(child);
          }
          return std::move(result);
        } else {
          return py::cast(item);
        }
      },
      value.storage);
}

} // namespace pyquokka::native
