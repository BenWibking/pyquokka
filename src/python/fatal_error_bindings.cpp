// ABOUTME: Translates native fatal errors to pyquokka.errors.FatalRuntimeError
// ABOUTME: and chains the Python callback exception that caused them.
#include "fatal_error_bindings.hpp"

#include "runtime_environment.hpp"

#include <AMReX.H>

#include <nanobind/stl/string.h>

#include <exception>
#include <string>
#include <utility>

namespace nb = nanobind;

namespace pyquokka::native {

namespace {

// Owned reference to the exception of the most recent failed Python callback.
// A raw pointer, so that nothing is released after interpreter shutdown.
PyObject *pending_callback_error = nullptr;

void translate_fatal_error(std::exception_ptr const &pointer, void *) {
  try {
    std::rethrow_exception(pointer);
  } catch (runtime::FatalError const &error) {
    nb::object cause =
        nb::steal(std::exchange(pending_callback_error, nullptr));
    nb::object type =
        nb::module_::import_("pyquokka.errors").attr("FatalRuntimeError");
    nb::object exception = type(error.what());
    if (cause.is_valid()) {
      PyException_SetCause(exception.ptr(), cause.release().ptr());
    }
    PyErr_SetObject(type.ptr(), exception.ptr());
  }
}

} // namespace

void fail_from_python_callback(nb::python_error &error,
                               std::string_view prefix) {
  std::string message(prefix);
  if (amrex::system::error_handler != nullptr) {
    // Raised: the traceback travels with the chained exception.
    message += nb::cast<std::string>(error.type().attr("__name__")) + ": " +
               nb::cast<std::string>(nb::str(error.value()));
  } else {
    // Aborted: the message is all that is reported, so keep the traceback.
    message += error.what();
  }
  Py_XDECREF(std::exchange(pending_callback_error,
                           error.value().inc_ref().ptr()));
  amrex::Abort(message);
  std::terminate(); // amrex::Abort does not return
}

void bind_fatal_errors(nb::module_ &) {
  nb::register_exception_translator(&translate_fatal_error);
}

} // namespace pyquokka::native
