#include "PythonThread.hh"

#include <dlfcn.h>

#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gz/common/Console.hh>
#include <pybind11/embed.h>

namespace py = pybind11;

namespace gs_sensors_gz
{
namespace
{
std::mutex gBorrowMutex;
PyThreadState *gBorrowedState = nullptr;
std::thread::id gBorrower;

/// If this thread holds the GIL (gz-sim's main thread does), release it and
/// remember its state so ReturnBorrowedGil() can restore it.
void BorrowGilIfHeld()
{
  if (!Py_IsInitialized() || !PyGILState_Check())
    return;
  std::lock_guard<std::mutex> lock(gBorrowMutex);
  gBorrowedState = PyEval_SaveThread();
  gBorrower = std::this_thread::get_id();
  gzmsg << "gs_camera: released the GIL held by gz-sim's simulation thread "
        << "(gz-sim started the Python interpreter); gs_camera runs Python on "
        << "its own thread.\n";
}
}  // namespace

void PythonThread::ReturnBorrowedGil()
{
  std::lock_guard<std::mutex> lock(gBorrowMutex);
  if (gBorrowedState && gBorrower == std::this_thread::get_id())
  {
    PyEval_RestoreThread(gBorrowedState);
    gBorrowedState = nullptr;
  }
}

struct PythonThread::Impl
{
  /// One per thread: its queue and how many cameras use it.
  struct Lane
  {
    std::condition_variable cv;
    std::deque<std::packaged_task<void()>> tasks;
    unsigned int cameras{0};
  };
  std::mutex mutex;  // guards every lane
  std::vector<std::unique_ptr<Lane>> lanes;
};

namespace
{
std::mutex gCountMutex;
unsigned int gThreadCount = 1;  // GsCameraSystem sets it
bool gStarted = false;

/// Give this thread its own CUDA stream (torch's current stream is per
/// thread), so renders on different Python threads can overlap on the GPU.
/// Without torch or CUDA there is nothing to overlap: no-op.
void UseOwnCudaStream()
{
  try
  {
    py::module_ torch = py::module_::import("torch");
    if (torch.attr("cuda").attr("is_available")().cast<bool>())
    {
      torch.attr("cuda").attr("set_stream")(torch.attr("cuda").attr("Stream")());
    }
  }
  catch (const std::exception &_e)
  {
    gzwarn << "gs_camera: no own CUDA stream for a Python thread: " << _e.what()
           << "\n";
  }
}
}  // namespace

void SyncCuda()
{
  py::module_ torch = py::module_::import("torch");
  if (torch.attr("cuda").attr("is_available")().cast<bool>())
    torch.attr("cuda").attr("synchronize")();
}

bool PythonThread::SetThreadCount(unsigned int _count)
{
  std::lock_guard<std::mutex> lock(gCountMutex);
  if (gStarted)
    return false;
  gThreadCount = _count < 1 ? 1 : _count;
  return true;
}

PythonThread &PythonThread::Instance()
{
  // Leaked on purpose, see the header.
  static PythonThread *instance = new PythonThread();
  return *instance;
}

PythonThread::PythonThread() : impl(new Impl)
{
  unsigned int count;
  {
    std::lock_guard<std::mutex> lock(gCountMutex);
    gStarted = true;
    count = gThreadCount;
  }
  // The new threads may need the GIL to start (when gz-sim already started
  // the interpreter): let go of it first if this thread holds it.
  BorrowGilIfHeld();
  // Every busy CUDA stream grows its own torch memory pool; expandable
  // segments keep that small (3 streams, cameras turning: 3.1 GB reserved
  // instead of 6.7). Read by torch at its first CUDA allocation, so it
  // also works when gz-sim started the interpreter. A user's value wins.
  if (count > 1 && setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True", 0) == 0 &&
      std::string(std::getenv("PYTORCH_CUDA_ALLOC_CONF")) == "expandable_segments:True")
  {
    gzmsg << "gs_camera: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n";
  }
  for (unsigned int i = 0; i < count; ++i)
    this->impl->lanes.push_back(std::make_unique<Impl::Lane>());
  // Started one after another: the first one starts (or adopts) the
  // interpreter, the others attach to it.
  this->ok = true;
  for (unsigned int i = 0; i < count && this->ok; ++i)
  {
    std::promise<bool> started;
    auto startedFuture = started.get_future();
    std::thread([this, &started, i, count]
    {
      PyThreadState *state = nullptr;
      if (i == 0)
      {
        // gz-plugin dlopens this plugin RTLD_LOCAL, so libpython's symbols
        // are not visible to the extension modules Python loads later
        // (numpy, torch): re-open it RTLD_GLOBAL first.
        if (!dlopen(GS_SENSORS_GZ_LIBPYTHON, RTLD_NOW | RTLD_GLOBAL))
        {
          gzerr << "gs_camera: cannot load " << GS_SENSORS_GZ_LIBPYTHON << ": "
                << dlerror() << "\n";
          started.set_value(false);
          return;
        }
        if (!Py_IsInitialized())
        {
          // No Python signal handlers: Ctrl+C must stay gz-sim's.
          py::initialize_interpreter(false);
        }
        else
        {
          // Someone else (e.g. gz-sim's Python system loader) started it.
          (void)PyGILState_Ensure();  // never released: lives until exit
        }
      }
      else
      {
        (void)PyGILState_Ensure();  // a thread state for this thread, kept
      }
      if (count > 1)
        UseOwnCudaStream();
      // This thread's state stays for its whole life; the GIL is only held
      // while a task runs.
      state = PyEval_SaveThread();
      started.set_value(true);

      Impl::Lane &lane = *this->impl->lanes[i];
      std::unique_lock<std::mutex> lock(this->impl->mutex);
      while (true)
      {
        lane.cv.wait(lock, [&lane] { return !lane.tasks.empty(); });
        auto task = std::move(lane.tasks.front());
        lane.tasks.pop_front();
        lock.unlock();
        PyEval_RestoreThread(state);
        task();  // exceptions are stored in the task's future
        state = PyEval_SaveThread();
        lock.lock();
      }
    }).detach();
    this->ok = startedFuture.get();
  }
  if (this->ok && count > 1)
    gzmsg << "gs_camera: " << count << " Python threads, one CUDA stream each.\n";
}

unsigned int PythonThread::AcquireLane()
{
  std::lock_guard<std::mutex> lock(this->impl->mutex);
  unsigned int best = 0;
  for (unsigned int i = 1; i < this->impl->lanes.size(); ++i)
  {
    if (this->impl->lanes[i]->cameras < this->impl->lanes[best]->cameras)
      best = i;
  }
  if (!this->impl->lanes.empty())
    ++this->impl->lanes[best]->cameras;
  return best;
}

void PythonThread::ReleaseLane(unsigned int _lane)
{
  std::lock_guard<std::mutex> lock(this->impl->mutex);
  if (_lane < this->impl->lanes.size() && this->impl->lanes[_lane]->cameras > 0)
    --this->impl->lanes[_lane]->cameras;
}

void PythonThread::Call(const std::function<void()> &_fn, unsigned int _lane)
{
  // Waiting while holding the GIL would deadlock the Python thread.
  BorrowGilIfHeld();
  // A py::error_already_set owns Python objects and takes the GIL in its
  // destructor: turn it into a plain exception on this (Python) thread.
  std::packaged_task<void()> task([&_fn]
  {
    try
    {
      _fn();
    }
    catch (const py::error_already_set &_e)
    {
      throw std::runtime_error(_e.what());
    }
  });
  auto done = task.get_future();
  if (this->impl->lanes.empty())
    throw std::runtime_error("gs_camera: no Python thread is running");
  Impl::Lane &lane = *this->impl->lanes[_lane % this->impl->lanes.size()];
  {
    std::lock_guard<std::mutex> lock(this->impl->mutex);
    lane.tasks.push_back(std::move(task));
  }
  lane.cv.notify_one();
  done.get();
}
}  // namespace gs_sensors_gz
