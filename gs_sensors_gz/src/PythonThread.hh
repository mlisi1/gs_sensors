// The threads that run Python for every gs_camera in the process (one by
// default, <python_threads> in the GsCameraSystem block). Python is never
// entered from any other thread; calls queue here and each runs on the
// next free thread. Every thread renders on its own CUDA stream, so async
// cameras' renders can overlap on the GPU.
//
// gz-sim 8 itself starts the interpreter on its main (simulation) thread
// (libgz-sim8 embeds pybind11 for Python systems) and keeps the GIL there.
// Left alone, that thread holds the GIL forever: async renders only ran
// when it happened to let go (2-5x slower), and shutdown deadlocked joining
// a worker that waited for it. So the first Call() from a thread that holds
// the GIL releases it and keeps it released ("borrowed") until
// ReturnBorrowedGil() hands it back on that same thread.
#ifndef GS_SENSORS_GZ_PYTHONTHREAD_HH_
#define GS_SENSORS_GZ_PYTHONTHREAD_HH_

#include <functional>

namespace gs_sensors_gz
{
class PythonThread
{
public:
  /// \brief The process-wide instance; the first call starts the threads
  /// and the interpreter. Never destroyed (CPython with torch loaded is not
  /// safely finalizable); process exit ends it.
  static PythonThread &Instance();

  /// \brief How many threads Instance() starts (default 1). Only before
  /// the first Instance() call; false (and ignored) after it.
  static bool SetThreadCount(unsigned int _count);

  /// \brief False if the interpreter could not be started (logged).
  bool Ok() const { return this->ok; }

  /// \brief Run _fn on the Python thread with the GIL held, and wait.
  /// Exceptions thrown by _fn are rethrown here (Python errors as
  /// std::runtime_error). If the caller holds the GIL, it is borrowed.
  void Call(const std::function<void()> &_fn);

  /// \brief Give a borrowed GIL back to the thread it was borrowed from.
  /// Call on that thread (gz-sim's main thread: ~GsCameraSystem) once no
  /// gs_camera will render again. No-op on any other thread.
  static void ReturnBorrowedGil();

private:
  PythonThread();
  struct Impl;
  Impl *impl;
  bool ok{false};
};

/// \brief torch.cuda.synchronize() if torch has CUDA. Call on a Python
/// thread (inside Call) after uploading data other threads will read.
void SyncCuda();
}  // namespace gs_sensors_gz

#endif
