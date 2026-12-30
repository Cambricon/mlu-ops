/*************************************************************************
 * Copyright (C) [2024] by Cambricon, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************/

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <new>

#include "mlu_op_internal_api.h"

#include "macros.h"
#include "logging.h"
#include "subscriber.hpp"

namespace mluop {
namespace pubsub {

namespace {

constexpr std::uint64_t kPubGateClosedBit = std::uint64_t{1} << 63;
constexpr std::uint64_t kPubGateRefMask = kPubGateClosedBit - 1;

std::atomic<std::uint64_t> g_pub_gate_state{0};
std::atomic<Publisher *> g_publisher{nullptr};
std::atomic<bool> g_pub_shutdown_registered{false};

std::mutex &pubInitMutex() {
  alignas(std::mutex) static std::byte storage[sizeof(std::mutex)];
  static std::mutex *const mutex = ::new (storage) std::mutex();
  return *mutex;
}

}  // namespace

void Publisher::releaseGateRef() noexcept {
  const std::uint64_t prev =
      g_pub_gate_state.fetch_sub(1, std::memory_order_acq_rel);
  if (MLUOP_PREDICT_FALSE((prev & kPubGateClosedBit) != 0 &&
                          (prev & kPubGateRefMask) == 1)) {
    delete g_publisher.exchange(nullptr, std::memory_order_acq_rel);
  }
}

void Publisher::closeAcquisition() noexcept {
  g_pub_shutdown_registered.store(true, std::memory_order_release);
  const std::uint64_t prev =
      g_pub_gate_state.fetch_or(kPubGateClosedBit, std::memory_order_acq_rel);
  if ((prev & kPubGateClosedBit) == 0 && (prev & kPubGateRefMask) == 0) {
    delete g_publisher.exchange(nullptr, std::memory_order_acq_rel);
  }
}

void Publisher::Releaser::operator()(Publisher *pub) const noexcept {
  if (pub != nullptr) {
    Publisher::releaseGateRef();
  }
}

void Publisher::registerShutdown() {
  if (g_pub_shutdown_registered.load(std::memory_order_acquire) ||
      (g_pub_gate_state.load(std::memory_order_acquire) & kPubGateClosedBit) !=
          0) {
    return;
  }
  struct StopPublisher {
    ~StopPublisher() noexcept { Publisher::closeAcquisition(); }
  };
  static StopPublisher stop;
  (void)stop;
  g_pub_shutdown_registered.store(true, std::memory_order_release);
}

Publisher::Lease Publisher::acquire() {
  const std::uint64_t prev =
      g_pub_gate_state.fetch_add(1, std::memory_order_acquire);
  if (MLUOP_PREDICT_FALSE((prev & kPubGateClosedBit) != 0)) {
    releaseGateRef();
    return nullptr;
  }
  Publisher *pub = g_publisher.load(std::memory_order_acquire);
  if (MLUOP_PREDICT_FALSE(pub == nullptr)) {
    try {
      registerShutdown();
      std::lock_guard<std::mutex> lock(pubInitMutex());
      pub = g_publisher.load(std::memory_order_relaxed);
      if (pub == nullptr) {
        auto *created = new Publisher();
        g_publisher.store(created, std::memory_order_release);
        pub = created;
      }
    } catch (...) {
      releaseGateRef();
      throw;
    }
  }
  return Lease(pub);
}

Publisher::Lease Publisher::tryAcquireExisting() {
  const std::uint64_t prev =
      g_pub_gate_state.fetch_add(1, std::memory_order_acquire);
  if (MLUOP_PREDICT_FALSE((prev & kPubGateClosedBit) != 0)) {
    releaseGateRef();
    return nullptr;
  }
  Publisher *pub = g_publisher.load(std::memory_order_acquire);
  if (pub == nullptr) {
    releaseGateRef();
    return nullptr;
  }
  return Lease(pub);
}

void Publisher::publish(EventType event, const void *params) {
  auto pub = tryAcquireExisting();
  if (MLUOP_PREDICT_FALSE(!pub)) return;
  // TODO(NONE): handle event type ALL
  ReadLock lock(pub->mtx_pubsub_);
  auto it = pub->subscriber_manager_.find(event);
  if (it == pub->subscriber_manager_.end()) return;
  for (const auto &handler : it->second) {
    handler.second.first(params, handler.second.second);
  }
}

size_t Publisher::subscribe(EventType event,
                            std::function<void(const void *, void *)> handler,
                            void *usr) {
#if 0
  instance().subscriber_manager[event].emplace_back(handler, usr);
  return instance().subscriber_manager[event].size();
#endif
  auto pub = acquire();
  if (MLUOP_PREDICT_FALSE(!pub)) return 0;
  std::shared_ptr<char> key(new char);
  WriteLock lock(pub->mtx_pubsub_);
  pub->subscriber_manager_[event][key] = {handler, usr};
  size_t key_idx = reinterpret_cast<size_t>(key.get());
  pub->ugly_key_store_[key_idx] = key;
  return key_idx;
}

void Publisher::unsubscribeLocked(EventType event, size_t idx) {
  auto kv_key = ugly_key_store_.find(idx);
  if (kv_key == ugly_key_store_.end()) return;
  if (kv_key->second.use_count() > 0) {
    subscriber_manager_[event].erase(kv_key->second);
    ugly_key_store_.erase(idx);
  }
}

void Publisher::unsubscribe(EventType event, size_t idx) {
  // TODO(NONE): return type should be status enum
  // TODO(NONE): check idx existence, check key existence
  auto pub = tryAcquireExisting();
  if (MLUOP_PREDICT_FALSE(!pub)) return;
  WriteLock lock(pub->mtx_pubsub_);
  pub->unsubscribeLocked(event, idx);
}

// save ::subscribe called internally (which has no corresponding ::unsubscribe)
void Publisher::save_internal_subscriber(EventType event, size_t idx) {
  auto pub = acquire();
  if (MLUOP_PREDICT_FALSE(!pub)) return;
  WriteLock lock(pub->mtx_pubsub_);
  pub->internal_subscribers_.emplace_back(event, idx);
}

Publisher::~Publisher() {
  for (auto &sub : internal_subscribers_) {
    unsubscribeLocked(std::get<0>(sub), std::get<1>(sub));
  }
  if (!ugly_key_store_.empty()) {
    LOG(WARNING) << "forgot unsubscribe mluOp event or unsubscribe will be "
                    "called after this destructor";
  }
}

}  // namespace pubsub
}  // namespace mluop

MLUOP_WIN_API mluOpStatus_t mluOpInternalSubscribe(
    mluOpInternalEventType event_type, mluOpInternalHandler_t handler,
    void *usr, mluOpSubscriber_t *subscriber) {
  // TODO(NONE): param check event_type
  static_assert((uint32_t)mluop::pubsub::EventType::CNRT_INVOKE_KERNEL ==
                (uint32_t)MLUOP_EVENT_CNRT_INVOKE_KERNEL);
  static_assert((uint32_t)mluop::pubsub::EventType::MLUOP_API ==
                (uint32_t)MLUOP_EVENT_MLUOP_API);
  PARAM_CHECK("[mluOpInternalUnsubscribe]", subscriber != NULL);
  size_t idx_ = mluop::pubsub::Publisher::subscribe(
      (mluop::pubsub::EventType)event_type, handler, usr);
  *((size_t *)(subscriber->idx)) = idx_;
  subscriber->event_type = event_type;
  return MLUOP_STATUS_SUCCESS;
}

MLUOP_WIN_API mluOpStatus_t
mluOpInternalUnsubscribe(mluOpSubscriber_t subscriber) {
  size_t idx = *((size_t *)(subscriber.idx));
  mluop::pubsub::Publisher::unsubscribe(
      (mluop::pubsub::EventType)(subscriber.event_type), idx);
  return MLUOP_STATUS_SUCCESS;
}
