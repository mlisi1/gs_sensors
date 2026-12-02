// One background thread with a one-slot mailbox, for <timing>async</timing>:
// a job submitted while another is pending or running is refused (the
// caller drops that frame) rather than queued, so latency never builds up.
#ifndef GS_SENSORS_GZ_RENDERWORKER_HH_
#define GS_SENSORS_GZ_RENDERWORKER_HH_

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace gs_sensors_gz
{
class RenderWorker
{
public:
  RenderWorker() : thread([this] { this->Run(); }) {}

  /// \brief Finishes the running job (if any), then joins.
  ~RenderWorker()
  {
    {
      std::lock_guard<std::mutex> lock(this->mutex);
      this->stop = true;
    }
    this->cv.notify_one();
    this->thread.join();
  }

  RenderWorker(const RenderWorker &) = delete;
  RenderWorker &operator=(const RenderWorker &) = delete;

  /// \return False if the worker is busy; the job is then discarded.
  bool TrySubmit(std::function<void()> _job)
  {
    {
      std::lock_guard<std::mutex> lock(this->mutex);
      if (this->busy)
        return false;
      this->busy = true;
      this->job = std::move(_job);
    }
    this->cv.notify_one();
    return true;
  }

  /// \brief Block until no job is pending or running.
  void WaitIdle()
  {
    std::unique_lock<std::mutex> lock(this->mutex);
    this->idleCv.wait(lock, [this] { return !this->busy; });
  }

private:
  void Run()
  {
    std::unique_lock<std::mutex> lock(this->mutex);
    while (true)
    {
      this->cv.wait(lock, [this] { return this->stop || this->job; });
      if (this->stop)
        return;
      auto current = std::move(this->job);
      this->job = nullptr;
      lock.unlock();
      current();
      lock.lock();
      this->busy = false;
      this->idleCv.notify_all();
    }
  }

  std::mutex mutex;
  std::condition_variable cv;
  std::condition_variable idleCv;
  std::function<void()> job;
  bool busy{false};
  bool stop{false};
  // Declared last: started after the members above are initialised.
  std::thread thread;
};
}  // namespace gs_sensors_gz

#endif
