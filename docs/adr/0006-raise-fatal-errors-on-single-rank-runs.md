# ADR 0006: Raise fatal runtime errors on single-rank Python runs

## Status

Proposed for maintainer review (implemented).

## Context

Every fatal error in native execution goes through `amrex::Abort()`, and
`RuntimeEnvironment` forces AMReX to abort the process rather than throw. The
[architecture](../architecture.md#fatal-runtime-errors) stated that a fatal
error "cannot be caught as a Python exception or resumed".

That rule exists for MPI. A rank that throws instead of aborting leaves the
other ranks blocked in their next reduction or ghost exchange, and then hangs
itself in MPI finalization. Aborting at the point of detection is the only
response that needs no cooperation from the other ranks.

On a single rank the rule buys nothing and costs a lot:

- A failed run kills a notebook kernel, a REPL, or a whole `pytest` session.
- A Python callback's exception reaches the user as text inside an abort
  message. Its type, its traceback, and a debugger's access to it are lost.
- Each failure test needs its own subprocess.

## Decision

1. **`RuntimeEnvironment` takes a `FatalErrorPolicy`.** `Abort`, the default,
   is the previous behavior. `RaiseWhenSerial` makes `amrex::Abort()`,
   `amrex::Error()`, and failed AMReX assertions throw
   `pyquokka::runtime::FatalError` when the job has exactly one rank, and abort
   otherwise. The Python layer requests `RaiseWhenSerial` for every run.
   Native C++ clients keep `Abort` unless they ask.
2. **Multi-rank behavior is unchanged.** The detecting rank still aborts
   immediately, with no error broadcast, reduction, or barrier.
3. **The mechanism is an AMReX error handler.** AMReX consults its error
   handler before its own exception mode, and its `RuntimeError` is an alias of
   `std::runtime_error`. A handler that throws a distinct type lets the binding
   layer tell a fatal error from any other `std::runtime_error`.
   `amrex::system::throw_exception` stays off under both policies.
4. **Python sees `pyquokka.errors.FatalRuntimeError`,** a `PyQuokkaError`. When
   a Python callback caused the failure, its exception is the `__cause__`, with
   its original type and traceback, and the message names it in one line.
5. **A raised fatal error still ends the run.** `Simulation.run` tears down the
   session, the hierarchy, and the AMReX environment before the exception
   leaves. Nothing can be resumed. The process can start a new run or restart
   from a checkpoint. Callback leases expire on the way out.
6. **Native messages do not depend on the policy.** The runtime's own
   catch-and-abort sites rethrow `FatalError` unchanged, so they add no
   prefixes that an aborting run would not print. The one deliberate
   difference is a failed Python callback: an aborting run prints its
   traceback in the message, because nothing else survives, while a raised
   error carries it on the chained exception.

## Consequences

- Single-rank failures are ordinary exceptions. The single-rank failure tests
  now run in-process, assert the chained cause, and check that the same
  process can run again. Two-rank tests still assert an MPI abort and no hang.
- Whether a failure can be caught depends on the rank count. A script that
  catches `FatalRuntimeError` on one rank will see the job abort on two.
  Making errors catchable under MPI would need an agreement step at every
  synchronization point, and is not proposed.
- `KeyboardInterrupt` and other `BaseException`s raised inside a callback are
  reported as a `FatalRuntimeError` with the original as `__cause__`.
- A fatal error raised from a `noexcept` function still terminates the
  process, through `std::terminate` rather than `amrex::Abort()`.
  `Checked<Quantity>::value()` in the source-plugin interface is the one known
  case. It is left alone here because editing that header changes the build
  identity.
- The catch sites inside `pyquokka/source/v1/plugin.hpp` are also unchanged
  for that reason. If plugin code itself calls `amrex::Abort()`, a
  single-rank run reports the message with a `plugin ... callback failed:`
  prefix that an aborting run does not print.
- Exceptions now unwind through AMReX frames (`AmrCore` regridding, `MFIter`
  loops) on single-rank CPU runs. This is safe only because the run is
  discarded afterwards. It is not a basis for retrying a step. OpenMP and GPU
  backends, where a throw inside a parallel region or kernel cannot unwind,
  are outside the supported targets.
- The build identity, the canonical Execution Plan, and restart identity are
  unchanged. No file under `include/pyquokka/source/v1/` or `plugins/` is
  touched.
