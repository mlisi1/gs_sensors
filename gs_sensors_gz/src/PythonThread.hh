// The threads that run Python for every gs_camera in the process
// (<python_threads> in the GsCameraSystem block, 3 by default). Python is never
// entered from any other thread. Each thread has its own queue ("lane")
// and renders on its own CUDA stream, so cameras on different lanes can
// overlap on the GPU. A camera keeps one lane for its whole life
// (AcquireLane): torch's caching allocator keeps a memory pool per stream,
// and a camera hopping across streams grew every pool (one camera on 3
// threads reserved 5.2 GB instead of 2.1).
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

  /// \brief How many threads Instance() starts (1 unless set). Only before
  /// the first Instance() call; false (and ignored) after it.
  static bool SetThreadCount(unsigned int _count);

  /// \brief False if the interpreter could not be started (logged).
  bool Ok() const { return this->ok; }

  /// \brief Run _fn on lane _lane's Python thread with the GIL held, and
  /// wait. Exceptions thrown by _fn are rethrown here (Python errors as
  /// std::runtime_error). If the caller holds the GIL, it is borrowed.
  void Call(const std::function<void()> &_fn, unsigned int _lane = 0);

  /// \brief The lane with the fewest cameras (lowest index on a tie), now
  /// counted as one more. Give it back with ReleaseLane.
  unsigned int AcquireLane();

  /// \brief A lane AcquireLane returned, once its camera is gone.
  void ReleaseLane(unsigned int _lane);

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
