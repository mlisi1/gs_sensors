#include "PythonRuntime.hh"

#include <dlfcn.h>

#include <mutex>

#include <gz/common/Console.hh>
#include <pybind11/embed.h>

namespace py = pybind11;

namespace gs_sensors_gz
{
bool EnsurePythonRuntime()
{
  static std::once_flag once;
  static bool ok = false;
  std::call_once(once, []
  {
    // gz-plugin dlopens this plugin RTLD_LOCAL, so libpython's symbols are
    // not visible to the extension modules Python loads later (numpy,
    // torch): re-open it RTLD_GLOBAL first.
    if (!dlopen(GS_SENSORS_GZ_LIBPYTHON, RTLD_NOW | RTLD_GLOBAL))
    {
      gzerr << "gs_camera: cannot load " << GS_SENSORS_GZ_LIBPYTHON << ": "
            << dlerror() << "\n";
      return;
    }
    if (Py_IsInitialized())
    {
      // Someone else (e.g. gz-sim's Python system loader) owns it.
      ok = true;
      return;
    }
    // No Python signal handlers: Ctrl+C must stay gz-sim's.
    py::initialize_interpreter(false);
    // Never finalized: tearing down torch/CUDA at exit is crash-prone, and
    // the process exit reclaims everything. Release the GIL taken by
    // initialization; every call site acquires it.
    PyEval_SaveThread();
    ok = true;
  });
  return ok;
}
}  // namespace gs_sensors_gz
