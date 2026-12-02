// The embedded CPython interpreter, shared by every gs_camera in the
// process and alive until the process exits.
#ifndef GS_SENSORS_GZ_PYTHONRUNTIME_HH_
#define GS_SENSORS_GZ_PYTHONRUNTIME_HH_

namespace gs_sensors_gz
{
/// \brief Start the interpreter once (thread-safe), or adopt one another
/// plugin already started. Afterwards no thread holds the GIL: take it with
/// pybind11::gil_scoped_acquire around every Python call.
/// \return False if Python could not be started (logged).
bool EnsurePythonRuntime();
}  // namespace gs_sensors_gz

#endif
