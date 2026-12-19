// agents_horizon_opt_MTP 7H N1: native decode layer-step path of
// `_GlobalExpertCache` / `ExpertCacheOffloader` (expert_cache.py), lean mode.
//
// Same decisions as the Python path, up to ties between equal eviction
// scores (Python breaks those by numpy's introselect order, here by lower
// slot), and the Python residency containers (`key_to_slot`, `slot_to_key`,
// the slot sets and numpy mirrors, `last_used`, `fc_prefetch_unused`) are
// written through, so the Python paths (prefill, stats, tests) see the same
// state. Copies go out as one cudaMemcpyBatchAsync per batch.
//
// Horizon-OPT's next-use tables (q1/q2) live here when the native core is on;
// `HorizonOPTEviction` exposes them as numpy views. The installed forecast is
// also kept as entries sorted by (tick, key id), so a layer-step's prefetch
// candidates are a walk from the first tick after now instead of a scan of
// every key: an entry is a candidate iff it is its key's live q1 tick and
// the key is not resident, which is exactly `fc_prefetch_candidates`.
//
// MoE-Infinity MI-L (agents/paper_mlsys/moe-infinty PLAN Phase 9, `enable_mil`):
// demand and prefetch victims by `MoEInfinityPEAMEviction` (Algorithm 1 over
// the summed pEAM with layer proximity at the current layer, ties to the
// least recently used, then the lower slot), the same double operations in
// the same order as `_scores`; prefetch = `_mil_prefetch_issue`'s candidates
// through `load`'s free-slot order and victim rule, one batched copy.
//
// Horizon-OPT soft tier (`set_forecast_soft`, simulator `hopt_w_rank`): ranks 9..32 of
// the forecast's top-32 form a tier between the unpredicted keys and the
// top-8. A key's tier is that of its next usable predicted step; inside the
// soft tier the deepest rank code goes first, then the least recently used.
// Per key the core keeps the first usable soft step (`sd_`) and two eviction
// tables, so a score is fmax(last_used + sa, qe): one add more than plain
// horizon-OPT.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// Section timers for benchmarks only: compiled in with -DEC_PROFILE (never by
// ec_native.load), read with prof().
#ifdef EC_PROFILE
}  // namespace
#include <chrono>
namespace {
struct ProfSec {
  int64_t ns = 0, n = 0;
};
struct ProfGuard {
  ProfSec& s;
  std::chrono::steady_clock::time_point t0;
  explicit ProfGuard(ProfSec& sec) : s(sec), t0(std::chrono::steady_clock::now()) {}
  ~ProfGuard() {
    s.ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0)
                .count();
    ++s.n;
  }
};
#define EC_PROF_CAT2(a, b) a##b
#define EC_PROF_CAT(a, b) EC_PROF_CAT2(a, b)
#define EC_PROF(i) ProfGuard EC_PROF_CAT(_pg_, __LINE__)(prof_[i])
#else
#define EC_PROF(i)
#endif
constexpr int64_t kSmallVictims = 16;
enum { kPInstall, kPOnStep, kPLoad, kPScan, kPFcPrefetch, kPVqBuild, kPVqNext, kPFcCand, kPEvict,
       kPAdmit, kPSubmit, kPN };

constexpr double kOff = 4.0e15;  // HorizonOPTEviction._OFF
constexpr int kMaxDepths = 16;   // _FC_MAX_DEPTHS
constexpr size_t kVqLen = 128;   // ExpertCacheOffloader._FCP_VQ_LEN
constexpr double kSoft = 2.0e15;           // HorizonOPTEviction._SOFT
constexpr double kCodeStep = 17179869184.0;  // 2**34 > any tick
const double kNaN = std::numeric_limits<double>::quiet_NaN();

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("ec_core ") + what + ": " +
                             cudaGetErrorString(e));
  }
}

// std::fmax(a, b) for a never NaN (b NaN -> a), without the libm call GCC
// emits for fmax unless finite math is assumed
inline double max_nan(double a, double b) { return b > a ? b : a; }

int64_t floordiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

template <class T>
T* data_of(py::array& a, const char* name) {
  if (!(a.flags() & py::array::c_style) || a.itemsize() != sizeof(T)) {
    throw std::invalid_argument(std::string("ec_core: bad array ") + name);
  }
  return static_cast<T*>(a.mutable_data());
}

cudaStream_t as_stream(uint64_t h) { return reinterpret_cast<cudaStream_t>(h); }
cudaEvent_t as_event(uint64_t h) { return reinterpret_cast<cudaEvent_t>(h); }

struct VqEntry {
  int32_t slot;
  int64_t kid;
  double lu;  // last_used when queued (unpredicted), -1 for predicted
  double q;   // q1 when queued (predicted), NaN for unpredicted
  // policy-order queue (`set_pf_victim_policy`): q = the demand score when
  // queued, tier 0 unforecast / 1 soft / 2 top-8, tick = its predicted step
  int tier = 0;
  int64_t tick = 0;
};

struct Pending {
  uint64_t ev;
  int64_t seq;
};

class Core {
 public:
  Core(py::object cache, int L, int E, int P, py::list key_objs)
      : L_(L), E_(E), P_(P), K_(int64_t(L) * E) {
    cache_ = cache;
    k2s_ = cache.attr("key_to_slot");
    s2k_ = cache.attr("slot_to_key");
    free_set_ = cache.attr("_free_slots_set");
    occ_set_ = cache.attr("_occupied_slots");
    last_used_ = cache.attr("last_used").attr("_d");
    freq_ = cache.attr("freq").attr("_d");
    occ_a_ = cache.attr("_occ_mask");
    pin_a_ = cache.attr("_pinned_mask");
    skid_a_ = cache.attr("_slot_key_id");
    slu_a_ = cache.attr("_slot_last_used");
    slayer_a_ = cache.attr("_slot_layer_idx");
    sload_a_ = cache.attr("_slot_load_tick");
    sfreq_a_ = cache.attr("_slot_freq");
    occ_ = data_of<bool>(occ_a_, "_occ_mask");
    pin_ = data_of<bool>(pin_a_, "_pinned_mask");
    skid_ = data_of<int64_t>(skid_a_, "_slot_key_id");
    slu_ = data_of<double>(slu_a_, "_slot_last_used");
    slayer_ = data_of<int64_t>(slayer_a_, "_slot_layer_idx");
    sload_ = data_of<double>(sload_a_, "_slot_load_tick");
    sfreq_ = data_of<double>(sfreq_a_, "_slot_freq");
    if (py::len(key_objs) != size_t(K_)) throw std::invalid_argument("key_objs");
    key_obj_.reserve(K_);
    for (auto o : key_objs) key_obj_.push_back(py::reinterpret_borrow<py::object>(o));
    slot_obj_.reserve(P);
    for (int s = 0; s < P; ++s) slot_obj_.push_back(py::int_(s));
    key_slot_.assign(K_, -1);
    pin_gen_.assign(K_, 0);
    pend_seq_.assign(K_, -1);
    q1_ = py::array_t<double>(K_);
    q2_ = py::array_t<double>(K_);
    q1p_ = static_cast<double*>(q1_.mutable_data());
    q2p_ = static_cast<double*>(q2_.mutable_data());
    std::fill(q1p_, q1p_ + K_, kNaN);
    std::fill(q2p_, q2p_ + K_, kNaN);
    qe_ = py::array_t<double>(K_);
    sa_ = py::array_t<double>(K_);
    qep_ = static_cast<double*>(qe_.mutable_data());
    sap_ = static_cast<double*>(sa_.mutable_data());
    std::fill(qep_, qep_ + K_, kNaN);
    std::fill(sap_, sap_ + K_, 0.0);
    scode_.assign(int64_t(kMaxDepths + 1) * K_, 0);  // row kMaxDepths stays 0
    smask_.assign(K_, 0);
    sd_.assign(K_, uint8_t(kMaxDepths));
    mqe_.assign(P_, kNaN);
    msa_.assign(P_, 0.0);
    resync();
  }

  // -- setup ----------------------------------------------------------------
  void bind_copies(py::list dst_base, py::list dst_stride, py::list src_base,
                   py::list src_stride, py::list nbytes, uint64_t copy_stream) {
    np_ = int(py::len(dst_base));
    dst_base_.clear();
    dst_stride_.clear();
    src_stride_.clear();
    nbytes_.clear();
    for (int p = 0; p < np_; ++p) {
      dst_base_.push_back(dst_base[p].cast<uint64_t>());
      dst_stride_.push_back(dst_stride[p].cast<uint64_t>());
      src_stride_.push_back(src_stride[p].cast<uint64_t>());
      nbytes_.push_back(nbytes[p].cast<size_t>());
    }
    src_base_.assign(size_t(L_) * np_, 0);
    for (int l = 0; l < L_; ++l) {
      py::list row = src_base[l];
      for (int p = 0; p < np_; ++p) src_base_[size_t(l) * np_ + p] = row[p].cast<uint64_t>();
    }
    copy_stream_ = copy_stream;
    attr_ = cudaMemcpyAttributes{};
    attr_.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attr_.flags = cudaMemcpyFlagPreferOverlapWithCompute;
  }

  void bind_map(py::list dev_ptrs, py::list stage_host, py::list stage_events) {
    map_dev_.clear();
    for (auto o : dev_ptrs) map_dev_.push_back(o.cast<uint64_t>());
    stage_host_.clear();
    stage_ev_.clear();
    for (auto o : stage_host) stage_host_.push_back(o.cast<uint64_t>());
    for (auto o : stage_events) stage_ev_.push_back(o.cast<uint64_t>());
    stage_i_ = 0;
  }

  // key_slot from the slot mirrors (after any Python-path residency change)
  void resync() {
    std::fill(key_slot_.begin(), key_slot_.end(), -1);
    n_occ_ = 0;
    for (int s = 0; s < P_; ++s) {
      if (occ_[s]) {
        key_slot_[skid_[s]] = s;
        ++n_occ_;
      }
    }
    mirror_all();
  }

  // Per-slot copies of the resident key's eviction terms, so the demand scan
  // reads contiguous slot arrays: score = fmax(last_used + msa, mqe) with
  // mqe = qe (soft tier) or q1 (top-8 only), msa = sa or 0.
  void mirror_key(int32_t s, int64_t k) {
    mqe_[s] = soft_ ? qep_[k] : q1p_[k];
    msa_[s] = soft_ ? sap_[k] : 0.0;
  }
  void mirror_all() {
    for (int s = 0; s < P_; ++s)
      if (occ_[s]) mirror_key(s, skid_[s]);
  }

  // -- horizon-OPT tables ---------------------------------------------------
  void set_forecast(py::array mask, int64_t t0, int64_t now_tick) {
    install(mask, t0, now_tick, nullptr, 0, 0);
  }

  // `set_forecast` with the block's soft tier: `codes` (n_rows, n_steps, K)
  // uint8, per kept request the rank code (9..32) per step and key, 0 where
  // none. Rows merge by the best (lowest) code; a step in the key's top-8
  // mask keeps the top-8 (its code is ignored). The next install drops it.
  void set_forecast_soft(py::array mask, py::array codes, int n_rows, int n_steps,
                         int64_t t0, int64_t now_tick) {
    if (n_rows < 1 || n_steps < 0 || n_steps > kMaxDepths ||
        codes.size() != int64_t(n_rows) * n_steps * K_)
      throw std::invalid_argument("soft codes size");
    auto c = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>::ensure(codes);
    install(mask, t0, now_tick, c.data(), n_rows, n_steps);
  }

  void install(py::array mask, int64_t t0, int64_t now_tick, const uint8_t* soft,
               int n_rows, int n_steps) {
    EC_PROF(kPInstall);
    if (mask.size() != K_) throw std::invalid_argument("forecast mask size");
    mask_.resize(K_);
    auto m = py::array_t<uint16_t, py::array::c_style | py::array::forcecast>::ensure(mask);
    std::copy(m.data(), m.data() + K_, mask_.begin());
    t0_ = t0;
    has_block_ = true;
    soft_ = soft != nullptr;
    if (soft_) load_soft(soft, n_rows, n_steps);
    recompute(now_tick + 1);
    // entries by (tick, key id): bucket b = d * L + l has tick t0 + 1 + b
    const int nb = kMaxDepths * L_;
    bstart_.assign(nb + 1, 0);
    for (int64_t k = 0; k < K_; ++k) {
      uint32_t x = mask_[k];
      const int l = int(k / E_);
      while (x) {
        ++bstart_[__builtin_ctz(x) * L_ + l + 1];
        x &= x - 1;
      }
    }
    for (int b = 0; b < nb; ++b) bstart_[b + 1] += bstart_[b];
    ent_.assign(bstart_[nb], 0);
    std::vector<int32_t> pos(bstart_.begin(), bstart_.end() - 1);
    for (int64_t k = 0; k < K_; ++k) {
      uint32_t x = mask_[k];
      const int l = int(k / E_);
      while (x) {
        ent_[pos[__builtin_ctz(x) * L_ + l]++] = int32_t(k);
        x &= x - 1;
      }
    }
  }

  void clear_forecast() {
    has_block_ = false;
    std::fill(q1p_, q1p_ + K_, kNaN);
    std::fill(q2p_, q2p_ + K_, kNaN);
    drop_soft();
  }

  // scode_ (step-major) = the rows' best code, smask_ = its steps outside
  // the top-8 mask; one pass over the keys
  void load_soft(const uint8_t* src, int n_rows, int n_steps) {
    const int64_t rs = int64_t(n_steps) * K_;
    if (n_rows == 1) {
      std::memcpy(scode_.data(), src, size_t(rs));
    } else {
      // uint8 wrap: 0 -> 255 before the min, back to 0 after
      std::memcpy(scode_.data(), src, size_t(rs));
      uint8_t* d = scode_.data();
      for (int r = 1; r < n_rows; ++r) {
        const uint8_t* q = src + r * rs;
        for (int64_t i = 0; i < rs; ++i)
          d[i] = uint8_t(std::min<uint8_t>(uint8_t(d[i] - 1u), uint8_t(q[i] - 1u)) + 1u);
      }
    }
    uint16_t* sm = smask_.data();
    const uint16_t* mk = mask_.data();
    const uint8_t* c = scode_.data();
    if (n_steps == 3) {  // the deployed shape (7 rows, 2 verified -> 3 steps): one fused pass
      const uint8_t *r0 = c, *r1 = c + K_, *r2 = c + 2 * K_;
      for (int64_t k = 0; k < K_; ++k)
        sm[k] = uint16_t((uint16_t(r0[k] != 0) | uint16_t(r1[k] != 0) << 1 | uint16_t(r2[k] != 0) << 2) &
                         ~mk[k]);
    } else {
      for (int64_t k = 0; k < K_; ++k) sm[k] = 0;
      for (int j = 0; j < n_steps; ++j) {
        const uint8_t* row = c + int64_t(j) * K_;
        for (int64_t k = 0; k < K_; ++k) sm[k] |= uint16_t(uint16_t(row[k] != 0) << j);
      }
      for (int64_t k = 0; k < K_; ++k) sm[k] &= uint16_t(~mk[k]);
    }
  }

  // HorizonOPTEviction._recompute
  void recompute(int64_t threshold) {
    for (int l = 0; l < L_; ++l) {
      const int64_t base = t0_ + 1 + l;
      int64_t dmin = -floordiv(base - threshold, L_);
      dmin = std::min<int64_t>(std::max<int64_t>(dmin, 0), kMaxDepths);
      const uint32_t keep = dmin >= kMaxDepths ? 0u : (0xFFFFu & ~((1u << dmin) - 1u));
      const double off = kOff - double(base);
      const int64_t o = int64_t(l) * E_;
      for (int e = 0; e < E_; ++e) {
        const uint32_t m1 = mask_[o + e] & keep;
        const uint32_t m2 = m1 & (m1 - 1);
        q1p_[o + e] = m1 ? off - double(__builtin_ctz(m1)) * L_ : kNaN;
        q2p_[o + e] = m2 ? off - double(__builtin_ctz(m2)) * L_ : kNaN;
      }
      if (soft_) soft_layer(o, keep);
    }
    recomputed_at_ = threshold;
    mirror_all();
  }

  // Soft tables of one layer's keys (after its q1): sd = first usable soft
  // step (kMaxDepths if none); soft iff it comes before the first usable
  // top-8 step (steps are disjoint), then qe = NaN, sa = kSoft - code *
  // kCodeStep, else qe = q1, sa = 0. Branch-free.
  void soft_layer(int64_t o, uint32_t keep) {
    static const double nan_add[2] = {0.0, kNaN};
    const uint16_t* sm = smask_.data() + o;
    const uint16_t* mk = mask_.data() + o;
    uint8_t* sd = sd_.data() + o;
    const double* q1 = q1p_ + o;
    double* qe = qep_ + o;
    double* sa = sap_ + o;
    const uint8_t* code = scode_.data() + o;
    for (int e = 0; e < E_; ++e) {
      const int d = __builtin_ctz((sm[e] & keep) | (1u << kMaxDepths));
      const int d8 = __builtin_ctz((mk[e] & keep) | (1u << kMaxDepths));
      const int soft = d < d8;
      sd[e] = uint8_t(d);
      qe[e] = q1[e] + nan_add[soft];
      sa[e] = double(soft) * (kSoft - double(code[int64_t(d) * K_ + e]) * kCodeStep);
    }
  }

  // one key's soft tables from sd and q1 (layer `l`), after a consumed step
  void retier(int64_t k, int l) {
    const int d = sd_[k];
    const bool soft = d < kMaxDepths &&
                      !(q1p_[k] >= kOff - double(t0_ + 1 + l) - double(d) * L_);
    qep_[k] = soft ? kNaN : q1p_[k];
    sap_[k] = soft ? kSoft - double(scode_[int64_t(d) * K_ + k]) * kCodeStep : 0.0;
  }


  // HorizonOPTEviction.on_step
  void on_step(int layer, int64_t tick) {
    EC_PROF(kPOnStep);
    const int prev = prev_layer_;
    prev_layer_ = layer;
    if (!has_block_) return;
    if ((layer == 0 && tick != recomputed_at_) || tick - recomputed_at_ >= L_) {
      recompute(tick);
    } else if (prev >= 0 && tick > recomputed_at_) {
      const double done = kOff - double(tick - 1);
      double* q1 = q1p_ + int64_t(prev) * E_;
      const double* q2 = q2p_ + int64_t(prev) * E_;
      if (!soft_) {
        const int64_t o = int64_t(prev) * E_;
        for (int e = 0; e < E_; ++e) {
          if (q1[e] == done) {
            q1[e] = q2[e];
            const int32_t s = key_slot_[o + e];
            if (s >= 0) mqe_[s] = q1[e];
          }
        }
      } else {
        // the soft step layer `prev` just ran (none if tick - 1 is not one)
        const int64_t rel = tick - 1 - (t0_ + 1 + prev);
        const int d0 = rel >= 0 && rel % L_ == 0 && rel / L_ < kMaxDepths ? int(rel / L_) : -1;
        const uint32_t above = d0 < 0 ? 0u : 0xFFFFu & ~((2u << d0) - 1u);
        const int64_t o = int64_t(prev) * E_;
        for (int64_t k = o; k < o + E_; ++k) {
          bool ch = false;
          if (q1p_[k] == done) {
            q1p_[k] = q2p_[k];
            ch = true;
          }
          if (sd_[k] == d0) {
            sd_[k] = uint8_t(__builtin_ctz((smask_[k] & above) | (1u << kMaxDepths)));
            ch = true;
          }
          if (ch) {
            retier(k, prev);
            const int32_t s = key_slot_[k];
            if (s >= 0) mirror_key(s, k);
          }
        }
      }
    }
  }

  // -- decode layer-step ----------------------------------------------------
  // Pending-prefetch wait, hit/miss split, bump (tick already advanced by the
  // caller), pin. `route` is the pinned routing readback (int32 or int64).
  // Returns (needed, hits, misses, prefetched-unused hits, late wait).
  py::tuple begin_layer(int layer, uint64_t route_ptr, int64_t n_route, int itemsize,
                        int64_t tick, uint64_t cur_stream, bool count_used,
                        bool step_policy) {
    needed_.clear();
    if (itemsize == 4) {
      const int32_t* r = reinterpret_cast<const int32_t*>(route_ptr);
      needed_.assign(r, r + n_route);
    } else {
      const int64_t* r = reinterpret_cast<const int64_t*>(route_ptr);
      needed_.assign(r, r + n_route);
    }
    std::sort(needed_.begin(), needed_.end());
    needed_.erase(std::unique(needed_.begin(), needed_.end()), needed_.end());
    const int64_t kbase = int64_t(layer) * E_;
    last_tick_ = tick;
    const int late = wait_pending_needed(kbase, cur_stream);

    ++gen_;
    misses_.clear();
    int hits = 0, used = 0;
    const bool any_unused = count_used && PySet_GET_SIZE(fc_unused().ptr()) > 0;
    for (int64_t g : needed_) {
      const int64_t kid = kbase + g;
      pin_gen_[kid] = gen_;
      const int32_t s = key_slot_[kid];
      if (s >= 0) {
        ++hits;
        if (any_unused) {
          int r = PySet_Discard(fc_unused_.ptr(), key_obj_[kid].ptr());
          if (r < 0) throw py::error_already_set();
          used += r;
        }
      } else {
        misses_.push_back(g);
      }
    }
    if (step_policy) on_step(layer, tick);
    py::int_ t(tick);
    double fmax_new = 0.0;
    for (int64_t g : needed_) {
      const int64_t kid = kbase + g;
      PyObject* key = key_obj_[kid].ptr();
      if (fm_) {  // `bump` with freq upkeep: freq first, then last_used
        const double f = dict_float(freq_.ptr(), key) + 1.0;
        py::int_ fo(static_cast<int64_t>(f));
        if (PyDict_SetItem(freq_.ptr(), key, fo.ptr()) < 0) throw py::error_already_set();
        if (key_slot_[kid] >= 0) sfreq_[key_slot_[kid]] = f;
        fmax_new = std::max(fmax_new, f);
      }
      if (PyDict_SetItem(last_used_.ptr(), key, t.ptr()) < 0) throw py::error_already_set();
      const int32_t s = key_slot_[kid];
      if (s >= 0) {
        slu_[s] = double(tick);
        pin_[s] = true;
        pinned_.push_back(s);
      }
    }
    int fm_used = 0;
    if (fm_) {
      if (fmax_new > cache_.attr("_max_freq").cast<double>())
        cache_.attr("_max_freq") = py::int_(int64_t(fmax_new));
      // C3: this layer's shielded keys leave the shield; the ones needed and
      // resident before this layer's loads count as used
      auto& sl = shield_by_layer_[layer];
      for (int64_t kid : sl) {
        if (!shield_on_[kid]) continue;
        if (pin_gen_[kid] == gen_ && key_slot_[kid] >= 0) ++fm_used;
        shield_on_[kid] = 0;
      }
      sl.clear();
    }
    return py::make_tuple(needed_.size(), hits, misses_.size(), used, late, fm_used);
  }

  // Demand load of this layer-step's misses (`_GlobalExpertCache.load`, lean):
  // victims = the `n - free` lowest-scored unpinned residents (LRU:
  // last_used; horizon-OPT: fmax(q1, last_used)). Returns (free slots before
  // the load, victims, prefetched-unused victims); 0 misses: (-1, 0, 0), no
  // events recorded.
  py::tuple load_misses(int layer, int64_t tick, uint64_t cur_stream, uint64_t fork_ev,
                        uint64_t done_ev, uint64_t t0_ev, uint64_t t1_ev, bool hopt) {
    EC_PROF(kPLoad);
    const size_t n = misses_.size();
    if (n == 0) return py::make_tuple(-1, 0, 0);
    const int free_total = P_ - n_occ_;
    slots_.clear();
    free_slots(n, slots_);
    const int n_free = int(slots_.size());
    int n_vict = 0, wasted = 0;
    if (slots_.size() < n) {
      const size_t need = n - slots_.size();
      if (fm_) {
        fm_victims(need, /*shield_tier=*/false);
        for (int32_t v : last_victims_) {
          wasted += evict(v);
          slots_.push_back(v);
          ++n_vict;
        }
      } else if (mil_) {
        mil_victims(need, layer, vict_);
        for (int32_t v : vict_) {
          wasted += evict(v);
          slots_.push_back(v);
          ++n_vict;
        }
      } else {
      const bool q = hopt && has_block_;
      {
        EC_PROF(kPScan);
        // scores of every slot (vectorizable), unoccupied / pinned ones +inf, then the
        // `need` lowest (score, slot) pairs
        sbuf_.resize(P_);
        double* sb = sbuf_.data();
        const double inf = std::numeric_limits<double>::infinity();
        if (q) {
          for (int s = 0; s < P_; ++s) {
            const double a = slu_[s] + msa_[s], b = mqe_[s];
            const double sc = b > a ? b : a;
            sb[s] = (occ_[s] & !pin_[s]) ? sc : inf;
          }
        } else {
          for (int s = 0; s < P_; ++s) sb[s] = (occ_[s] & !pin_[s]) ? slu_[s] : inf;
        }
        lowest_of(need, cand_, sb);
      }
      for (auto& c : cand_) {
        if (q) ++tier_vict_[c.first < kSoft / 2 ? 0 : c.first < (kSoft + kOff) / 2 ? 1 : 2];
        wasted += evict(c.second);
        slots_.push_back(c.second);
        ++n_vict;
      }
      }
    }
    ck(cudaEventRecord(as_event(fork_ev), as_stream(cur_stream)), "record fork");
    ck(cudaStreamWaitEvent(as_stream(copy_stream_), as_event(fork_ev), 0), "wait fork");
    if (t0_ev) ck(cudaEventRecord(as_event(t0_ev), as_stream(copy_stream_)), "record t0");
    const int64_t kbase = int64_t(layer) * E_;
    for (size_t i = 0; i < n; ++i)
      admit(kbase + misses_[i], slots_[i], layer, tick, int(i) < n_free);
    submit(kbase, misses_.data(), n);
    if (t1_ev) ck(cudaEventRecord(as_event(t1_ev), as_stream(copy_stream_)), "record t1");
    ck(cudaEventRecord(as_event(done_ev), as_stream(copy_stream_)), "record done");
    return py::make_tuple(free_total, n_vict, wasted);
  }

  // 7G forecast prefetch (`_fc_prefetch_issue` + `fc_prefetch_load`, lean):
  // up to `budget` candidates nearest first (ticks <= max_tick unless < 0),
  // each into a free slot or `_fcp_next_victim`'s slot for its floor, until
  // one has none. Returns (candidates, loaded, prefetched-unused victims,
  // sum of candidate ticks ahead of now, unpredicted victims, predicted
  // victims, stops, victim-queue builds).
  py::tuple fc_prefetch(int cur_layer, int64_t now, int64_t budget, int64_t max_tick,
                        uint64_t cur_stream, uint64_t fork_ev, uint64_t done_ev) {
    EC_PROF(kPFcPrefetch);
    cands_.clear();
    cand_ticks_.clear();
    if (has_block_ && budget > 0) {
      EC_PROF(kPFcCand);
      const int nb = kMaxDepths * L_;
      int64_t b = std::max<int64_t>(now - t0_, 0);  // first bucket with tick > now
      for (; b < nb && int64_t(cands_.size()) < budget; ++b) {
        const int64_t t = t0_ + 1 + b;
        if (max_tick >= 0 && t > max_tick) break;
        const double qt = kOff - double(t);
        for (int32_t i = bstart_[b]; i < bstart_[b + 1]; ++i) {
          const int32_t kid = ent_[i];
          if (q1p_[kid] != qt || key_slot_[kid] >= 0) continue;
          cands_.push_back(kid);
          cand_ticks_.push_back(t);
          if (int64_t(cands_.size()) >= budget) break;
        }
      }
    }
    const size_t nc = cands_.size();
    int64_t ahead = 0;
    for (int64_t t : cand_ticks_) ahead += t - now;
    stop_ = evict_unpred_ = evict_pred_ = vq_builds_ = 0;
    if (nc == 0) return py::make_tuple(0, 0, 0, 0, 0, 0, 0, 0);
    const int64_t base = now - cur_layer;
    if (vq_i_ >= vq_.size() || now - vq_tick_ >= L_) rebuild_victims(now);
    slots_.clear();
    free_slots(nc, slots_, /*highest_first=*/true);
    const size_t n_free = slots_.size();
    int wasted = 0;
    for (size_t i = slots_.size(); i < nc; ++i) {
      const int64_t floor = base + (floordiv(cand_ticks_[i] - base, L_) + 1) * L_;
      const int32_t v = pf_policy_ ? next_victim_policy(floor, now) : next_victim(floor, now);
      if (v < 0) break;
      wasted += evict(v);
      slots_.push_back(v);
    }
    const size_t n = slots_.size();
    if (n == 0)
      return py::make_tuple(nc, 0, 0, ahead, evict_unpred_, evict_pred_, stop_, vq_builds_);
    ck(cudaEventRecord(as_event(fork_ev), as_stream(cur_stream)), "record fc fork");
    ck(cudaStreamWaitEvent(as_stream(copy_stream_), as_event(fork_ev), 0), "wait fc fork");
    const int64_t tick = now;
    for (size_t i = 0; i < n; ++i) {
      const int64_t kid = cands_[i];
      admit(kid, slots_[i], int(kid / E_), tick, i < n_free);
      if (PySet_Add(fc_unused().ptr(), key_obj_[kid].ptr()) < 0) throw py::error_already_set();
    }
    submit_kids(cands_.data(), n);
    ck(cudaEventRecord(as_event(done_ev), as_stream(copy_stream_)), "record fc done");
    const int64_t seq = next_seq_++;
    pending_.push_back({done_ev, seq});
    for (size_t i = 0; i < n; ++i) pend_seq_[cands_[i]] = seq;
    return py::make_tuple(nc, n, wasted, ahead, evict_unpred_, evict_pred_, stop_,
                          vq_builds_);
  }

  // Wait for this layer-step's miss copies (if any), then `publish` with the
  // static map: fill a pinned staging map, one async upload.
  void publish(int layer, uint64_t cur_stream, uint64_t miss_ev) {
    cudaStream_t cs = as_stream(cur_stream);
    if (miss_ev) ck(cudaStreamWaitEvent(cs, as_event(miss_ev), 0), "wait miss");
    const size_t i = stage_i_;
    stage_i_ = (stage_i_ + 1) % stage_host_.size();
    ck(cudaEventSynchronize(as_event(stage_ev_[i])), "stage sync");
    int32_t* host = reinterpret_cast<int32_t*>(stage_host_[i]);
    std::fill(host, host + E_, -1);
    const int64_t kbase = int64_t(layer) * E_;
    for (int64_t g : needed_) host[g] = key_slot_[kbase + g];
    ck(cudaMemcpyAsync(reinterpret_cast<void*>(map_dev_[layer]), host, sizeof(int32_t) * E_,
                       cudaMemcpyHostToDevice, cs),
       "map upload");
    ck(cudaEventRecord(as_event(stage_ev_[i]), cs), "stage record");
  }

  void end_layer() {
    for (int32_t s : pinned_) pin_[s] = false;
    pinned_.clear();
    ++gen_;  // nothing pinned between layer-steps
  }

  // Python-path layer-step: wait for pending prefetch batches holding any of
  // `kids`; returns 1 if the newest such batch was still in flight.
  int wait_pending(py::array_t<int64_t, py::array::c_style | py::array::forcecast> kids,
                   uint64_t cur_stream) {
    drop_done();
    if (pending_.empty()) return 0;
    int64_t best = -1;
    auto k = kids.unchecked<1>();
    for (py::ssize_t i = 0; i < k.shape(0); ++i) best = std::max(best, pend_seq_[k(i)]);
    return wait_through(best, cur_stream);
  }

  // -- MoE-Infinity MI-L -------------------------------------------------------
  // Victims by MI-L's keep-score from now on; `prox` = the policy's `_prox`
  // ([L, L], row = current layer), `eps` = Algorithm 1's epsilon.
  void enable_mil(py::array prox, double eps) {
    mil_px_ = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(prox);
    if (!mil_px_ || mil_px_.size() != int64_t(L_) * L_) throw std::invalid_argument("prox");
    mil_px_p_ = mil_px_.data();
    mil_eps_ = eps;
    mil_ = true;
  }

  // `on_forecast_probs`: the summed pEAM (L * E) and its row sums (L).
  void set_mil_table(py::array table, py::array row_sum) {
    mil_t_ = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(table);
    mil_rs_ = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(row_sum);
    if (!mil_t_ || mil_t_.size() != K_ || !mil_rs_ || mil_rs_.size() != L_)
      throw std::invalid_argument("mil table");
    mil_t_p_ = mil_t_.data();
    mil_rs_p_ = mil_rs_.data();
    has_mil_table_ = true;
  }

  void clear_mil_table() {
    has_mil_table_ = false;
    mil_t_ = py::array_t<double>();
    mil_rs_ = py::array_t<double>();
  }

  // -- FineMoE (agents/paper_mlsys/finemoe PLAN D25-D27; paper arm:
  // agents/paper_sigmetrics/agents_fair_finemoe_moe-infinty PLAN 4.4) ----------
  // Victims by FineMoEEviction's `p * freq` (`p` read in place), ties by lower
  // key id; `freq` kept per needed key per layer-step as `bump` does; prefetch
  // batches with the shield (C3): a prefetched key is evicted by another
  // prefetch only after every unshielded candidate, until its layer has run.
  void set_finemoe(py::array p) {
    if (p.size() != K_) throw std::invalid_argument("finemoe p size");
    fm_p_a_ = p;
    fm_p_ = data_of<double>(fm_p_a_, "finemoe p");
    fm_ = true;
    shield_on_.assign(K_, 0);
    shield_by_layer_.assign(L_, {});
  }

  // the shield is per step (FineMoERuntime.begin_step)
  void clear_shield() {
    for (auto& sl : shield_by_layer_) {
      for (int64_t kid : sl) shield_on_[kid] = 0;
      sl.clear();
    }
  }

  // `_finemoe_prefetch_issue`'s `load(keys, shield, ..., source="prefetch")`,
  // lean: the non-resident `kids` (queue order) into free slots (lowest
  // first), then into the lowest-scored unpinned residents, unshielded ones
  // first; one batched copy after a fork on `cur_stream`, `done_ev` on the
  // copy stream; the batch is pending for later layer-steps and its keys are
  // shielded. Returns (loaded, free slots before, victims, prefetched-unused
  // victims); nothing to load: (0, -1, 0, 0), no events recorded.
  // FineMoE's prefetch queue (`finemoe.PrefetchQueue`, fair-baselines Phase 4e):
  // its flat `_p` (float64 [K]) and `_pending` (bool [K]), read and cleared in
  // place.
  void set_fm_queue(py::array p, py::array pending) {
    fq_p_ = py::array_t<double, py::array::c_style>::ensure(p);
    fq_pend_ = py::array_t<bool, py::array::c_style>::ensure(pending);
    if (!fq_p_ || fq_p_.size() != K_ || !fq_pend_ || fq_pend_.size() != K_)
      throw std::invalid_argument("fm queue");
  }

  // `PrefetchQueue.top(now, resident, budget)` (pending keys of layers after
  // `now`, not resident, by `p / (l - now)` descending, ties to the lower key),
  // `discard` of them, then `fm_prefetch` of them. Returns (keys, n, free
  // slots, victims, wasted).
  py::tuple fm_queue_prefetch(int now, int budget, int64_t tick, uint64_t cur_stream,
                              uint64_t fork_ev, uint64_t done_ev) {
    if (!fq_p_ || !fq_pend_) throw std::runtime_error("ec_core: no fm queue");
    py::array_t<int64_t> out(0);
    if (budget <= 0) return py::make_tuple(out, 0, -1, 0, 0);
    const double* p = fq_p_.data();
    bool* pend = fq_pend_.mutable_data();
    fq_.clear();
    for (int64_t kid = int64_t(std::max(now + 1, 0)) * E_; kid < K_; ++kid) {
      if (!pend[kid] || key_slot_[kid] >= 0) continue;
      fq_.emplace_back(p[kid] / double(kid / E_ - now), kid);
    }
    if (fq_.empty()) return py::make_tuple(out, 0, -1, 0, 0);
    const size_t m = std::min(fq_.size(), size_t(budget));
    auto better = [](const std::pair<double, int64_t>& a, const std::pair<double, int64_t>& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    };
    std::partial_sort(fq_.begin(), fq_.begin() + m, fq_.end(), better);
    py::array_t<int64_t> keys(m);
    int64_t* kp = keys.mutable_data();
    for (size_t i = 0; i < m; ++i) {
      kp[i] = fq_[i].second;
      pend[kp[i]] = false;
    }
    py::tuple r = fm_prefetch(keys, tick, cur_stream, fork_ev, done_ev);
    return py::make_tuple(keys, r[0], r[1], r[2], r[3]);
  }

  py::tuple fm_prefetch(py::array_t<int64_t, py::array::c_style | py::array::forcecast> kids,
                        int64_t tick, uint64_t cur_stream, uint64_t fork_ev, uint64_t done_ev) {
    if (!fm_) throw std::runtime_error("ec_core: fm_prefetch without set_finemoe");
    auto k = kids.unchecked<1>();
    cands_.clear();
    for (py::ssize_t i = 0; i < k.shape(0); ++i) {
      if (key_slot_[k(i)] < 0) cands_.push_back(k(i));
    }
    last_victims_.clear();
    const size_t n = cands_.size();
    if (n == 0) return py::make_tuple(0, -1, 0, 0);
    const int free_total = P_ - n_occ_;
    slots_.clear();
    free_slots(n, slots_);
    const size_t n_free = slots_.size();
    int wasted = 0;
    if (n_free < n) {
      fm_victims(n - n_free, /*shield_tier=*/true);
      for (int32_t s : last_victims_) {
        wasted += evict(s);
        slots_.push_back(s);
      }
    }
    ck(cudaEventRecord(as_event(fork_ev), as_stream(cur_stream)), "record fm fork");
    ck(cudaStreamWaitEvent(as_stream(copy_stream_), as_event(fork_ev), 0), "wait fm fork");
    for (size_t i = 0; i < n; ++i)
      admit(cands_[i], slots_[i], int(cands_[i] / E_), tick, i < n_free);
    submit_kids(cands_.data(), n);
    ck(cudaEventRecord(as_event(done_ev), as_stream(copy_stream_)), "record fm done");
    const int64_t seq = next_seq_++;
    pending_.push_back({done_ev, seq});
    for (size_t i = 0; i < n; ++i) {
      const int64_t kid = cands_[i];
      pend_seq_[kid] = seq;
      if (!shield_on_[kid]) {
        shield_on_[kid] = 1;
        shield_by_layer_[kid / E_].push_back(kid);
      }
    }
    return py::make_tuple(n, free_total, last_victims_.size(), wasted);
  }

  // check mode: the shielded key ids (ascending)
  py::array_t<int64_t> shield_kids() {
    std::vector<int64_t> v;
    for (const auto& sl : shield_by_layer_) {
      for (int64_t kid : sl) {
        if (shield_on_[kid]) v.push_back(kid);
      }
    }
    std::sort(v.begin(), v.end());
    py::array_t<int64_t> a(v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
  }

  // Paper MoE-Infinity (`MoEInfinityEviction`): victims by a keep-score table
  // the predictor rebuilds per layer (`MoEInfinityPredictor.ptable`, K
  // doubles); no table = every score 0 = least recently used. Reuses the MI-L
  // victim order and `mil_prefetch`.
  void enable_ptab() {
    mil_ = true;
    ptab_mode_ = true;
  }

  void set_ptab(py::array table) {
    ptab_ = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(table);
    if (!ptab_ || ptab_.size() != K_) throw std::invalid_argument("ptab");
    ptab_p_ = ptab_.data();
    has_ptab_ = true;
    has_pe_ = false;
  }

  void clear_ptab() {
    has_ptab_ = false;
    has_pe_ = false;
    ptab_ = py::array_t<double>();
    pe_x_ = py::array();
  }

  // Paper MoE-Infinity without the full table (fair-baselines Phase 4e): the
  // score of key kid (layer l) is `(x[kid] * f[l] + eps) * coef[l]`, the same
  // double operations as `_nb_ptable`, computed for the keys scanned only.
  // `x` = the summed pEAM, float32 (one request: the matched entry's row) or
  // float64, [K]; `f`, `coef` = [L] doubles. Replaces any `set_ptab` table.
  void set_peam(py::array x, py::array f, py::array coef, double eps) {
    if (py::isinstance<py::array_t<float>>(x)) {
      auto a = py::array_t<float, py::array::c_style>::ensure(x);
      if (!a || a.size() != K_) throw std::invalid_argument("peam x");
      pe_x32_ = a.data();
      pe_x64_ = nullptr;
      pe_x_ = a;
    } else {
      auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(x);
      if (!a || a.size() != K_) throw std::invalid_argument("peam x");
      pe_x64_ = a.data();
      pe_x32_ = nullptr;
      pe_x_ = a;
    }
    pe_f_ = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(f);
    pe_coef_ = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(coef);
    if (!pe_f_ || pe_f_.size() != L_ || !pe_coef_ || pe_coef_.size() != L_)
      throw std::invalid_argument("peam f/coef");
    pe_f_p_ = pe_f_.data();
    pe_coef_p_ = pe_coef_.data();
    pe_eps_ = eps;
    has_pe_ = true;
    has_ptab_ = false;
  }

  // MI-L prefetch (`_mil_prefetch_issue` -> `load`, lean): layer `nxt`'s
  // candidate expert ids `gids` in order, resident ones skipped, the first
  // `budget`; free slots lowest first, then `mil_victims` at `cur_layer`.
  // Returns (non-resident candidates, loaded, free slots before the load,
  // victims, prefetched-unused victims).
  py::tuple mil_prefetch(int cur_layer, int nxt,
                         py::array_t<int64_t, py::array::c_style | py::array::forcecast> gids,
                         int64_t budget, uint64_t cur_stream, uint64_t fork_ev,
                         uint64_t done_ev) {
    mil_candidates(nxt, gids, budget, cands_);
    const int64_t nc = mil_nc_;
    const size_t n = cands_.size();
    if (n == 0) return py::make_tuple(nc, 0, 0, 0, 0);
    const int free_total = P_ - n_occ_;
    slots_.clear();
    free_slots(n, slots_);
    int wasted = 0, n_vict = 0;
    if (slots_.size() < n) {
      mil_victims(n - slots_.size(), cur_layer, vict_);
      for (int32_t v : vict_) {
        wasted += evict(v);
        slots_.push_back(v);
        ++n_vict;
      }
    }
    ck(cudaEventRecord(as_event(fork_ev), as_stream(cur_stream)), "record mil fork");
    ck(cudaStreamWaitEvent(as_stream(copy_stream_), as_event(fork_ev), 0), "wait mil fork");
    for (size_t i = 0; i < n; ++i) {
      const int64_t kid = cands_[i];
      admit(kid, slots_[i], nxt, last_tick_, int(i) < free_total);
      if (PySet_Add(fc_unused().ptr(), key_obj_[kid].ptr()) < 0) throw py::error_already_set();
    }
    submit_kids(cands_.data(), n);
    ck(cudaEventRecord(as_event(done_ev), as_stream(copy_stream_)), "record mil done");
    const int64_t seq = next_seq_++;
    pending_.push_back({done_ev, seq});
    for (size_t i = 0; i < n; ++i) pend_seq_[cands_[i]] = seq;
    return py::make_tuple(nc, int64_t(n), free_total, n_vict, wasted);
  }

  // Check mode / tests (no side effects): MI-L scores of `kids` at
  // `cur_layer`, the victims a load needing `need` slots would take, the
  // keys `mil_prefetch` would load.
  py::array_t<double> mil_scores(
      py::array_t<int64_t, py::array::c_style | py::array::forcecast> kids, int cur_layer) {
    auto k = kids.unchecked<1>();
    py::array_t<double> out(k.shape(0));
    double* o = out.mutable_data();
    for (py::ssize_t i = 0; i < k.shape(0); ++i) o[i] = mil_score(k(i), cur_layer);
    return out;
  }

  py::array_t<int32_t> mil_peek_victims(int64_t need, int cur_layer) {
    std::vector<int32_t> v;
    mil_victims(need, cur_layer, v);
    py::array_t<int32_t> out(v.size());
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
  }

  py::array_t<int64_t> mil_peek_prefetch(
      int nxt, py::array_t<int64_t, py::array::c_style | py::array::forcecast> gids,
      int64_t budget) {
    std::vector<int64_t> c;
    mil_candidates(nxt, gids, budget, c);
    py::array_t<int64_t> out(c.size());
    std::copy(c.begin(), c.end(), out.mutable_data());
    return out;
  }

  // -- views / introspection --------------------------------------------------
  py::array q1() { return q1_; }
  py::array q2() { return q2_; }
  py::array qe() { return qe_; }
  py::array sa() { return sa_; }
  bool has_soft() const { return soft_; }
  // horizon-OPT demand victims by tier: (unpredicted, soft, top-8)
  py::tuple tier_victims() const {
    return py::make_tuple(tier_vict_[0], tier_vict_[1], tier_vict_[2]);
  }
  // prefetch victims by tier, policy-order queue only: (unpredicted, soft, top-8)
  py::tuple pf_tier_victims() const {
    return py::make_tuple(pf_tier_vict_[0], pf_tier_vict_[1], pf_tier_vict_[2]);
  }
  // prefetch victims in the demand-eviction order (`_fcp_*_victims_policy`)
  // instead of the 7G queue
  void set_pf_victim_policy(bool on) {
    pf_policy_ = on;
    vq_.clear();
    vq_i_ = 0;
  }
  bool has_block() const { return has_block_; }
  int64_t recomputed_at() const { return recomputed_at_; }
  int prev_layer() const { return prev_layer_; }
  size_t n_pending() const { return pending_.size(); }
  py::array_t<int32_t> key_slot() {
    return py::array_t<int32_t>(K_, key_slot_.data());
  }
  // Candidate list the next `fc_prefetch` would use (no side effects).
  py::tuple peek_candidates(int64_t now, int64_t budget, int64_t max_tick) {
    std::vector<int64_t> k, t;
    if (has_block_) {
      const int nb = kMaxDepths * L_;
      for (int64_t b = std::max<int64_t>(now - t0_, 0);
           b < nb && int64_t(k.size()) < budget; ++b) {
        const int64_t tt = t0_ + 1 + b;
        if (max_tick >= 0 && tt > max_tick) break;
        for (int32_t i = bstart_[b]; i < bstart_[b + 1] && int64_t(k.size()) < budget; ++i) {
          const int32_t kid = ent_[i];
          if (q1p_[kid] != kOff - double(tt) || key_slot_[kid] >= 0) continue;
          k.push_back(kid);
          t.push_back(tt);
        }
      }
    }
    py::array_t<int64_t> ka(k.size()), ta(t.size());
    std::copy(k.begin(), k.end(), ka.mutable_data());
    std::copy(t.begin(), t.end(), ta.mutable_data());
    return py::make_tuple(ka, ta);
  }

 private:
  // `MoEInfinityPEAMEviction._scores` for one key: same operations, same order.
  double mil_score(int64_t kid, int cur_layer) const {
    if (ptab_mode_) {
      if (has_ptab_) return ptab_p_[kid];
      if (!has_pe_) return 0.0;
      const int l = int(kid / E_);
      const double x = pe_x32_ ? double(pe_x32_[kid]) : pe_x64_[kid];
      return (x * pe_f_p_[l] + pe_eps_) * pe_coef_p_[l];
    }
    if (!has_mil_table_) return 0.0;
    const int c = std::min(std::max(cur_layer, 0), L_ - 1);
    const int l = int(kid / E_);
    const double f = mil_px_p_[int64_t(c) * L_ + l];
    const double s = f * mil_rs_p_[l];
    if (!(s > 0)) return 0.0;
    const double num = (f * mil_t_p_[kid] + mil_eps_) * (1.0 - double(l) / double(L_));
    return num / s;
  }

  // FineMoE: `need` victims into `last_victims_`, most evictable first, among
  // the unpinned residents by (`p * freq`, key id); with `shield_tier` the
  // unshielded candidates first.
  void fm_victims(size_t need, bool shield_tier) {
    last_victims_.clear();
    fcand_.clear();
    fcand2_.clear();
    for (int s = 0; s < P_; ++s) {
      if (!occ_[s] || pin_[s]) continue;
      const int64_t kid = skid_[s];
      (shield_tier && shield_on_[kid] ? fcand2_ : fcand_)
          .emplace_back(fm_p_[kid] * sfreq_[s], kid, s);
    }
    if (fcand_.size() + fcand2_.size() < need) throw std::runtime_error("ec_core: pool exhausted");
    fm_take(fcand_, need);
    if (last_victims_.size() < need) fm_take(fcand2_, need - last_victims_.size());
  }

  void fm_take(std::vector<std::tuple<double, int64_t, int32_t>>& c, size_t m) {
    if (c.size() > m) {
      std::nth_element(c.begin(), c.begin() + m, c.end());
      c.resize(m);
    }
    std::sort(c.begin(), c.end());
    for (const auto& x : c) last_victims_.push_back(std::get<2>(x));
  }

  // The `need` unpinned residents with the lowest (score, last_used, slot),
  // in that order (`_smallest_lex`; exact double ties to the lower slot).
  void mil_victims(int64_t need, int cur_layer, std::vector<int32_t>& out) {
    out.clear();
    if (need <= 0) return;
    mcand_.clear();
    if (need <= kSmallVictims) {
      // fair-baselines Phase 4e: the `need` smallest (score, last use, slot)
      // in one pass, kept sorted -- the same keys as nth_element + sort below
      // (a total order: slots are distinct), without the full candidate array.
      int64_t seen = 0;
      for (int s = 0; s < P_; ++s) {
        if (!occ_[s] || pin_[s]) continue;
        ++seen;
        const std::tuple<double, double, int32_t> t(mil_score(skid_[s], cur_layer), slu_[s], s);
        if (int64_t(mcand_.size()) == need) {
          if (!(t < mcand_.back())) continue;
          mcand_.pop_back();
        }
        mcand_.insert(std::upper_bound(mcand_.begin(), mcand_.end(), t), t);
      }
      if (seen < need) throw std::runtime_error("ec_core: pool exhausted");
      for (auto& c : mcand_) out.push_back(std::get<2>(c));
      return;
    }
    for (int s = 0; s < P_; ++s) {
      if (!occ_[s] || pin_[s]) continue;
      mcand_.emplace_back(mil_score(skid_[s], cur_layer), slu_[s], s);
    }
    if (int64_t(mcand_.size()) < need) throw std::runtime_error("ec_core: pool exhausted");
    if (int64_t(mcand_.size()) > need) {
      std::nth_element(mcand_.begin(), mcand_.begin() + need, mcand_.end());
      mcand_.resize(need);
    }
    std::sort(mcand_.begin(), mcand_.end());
    for (auto& c : mcand_) out.push_back(std::get<2>(c));
  }

  // `_mil_prefetch_issue`'s key list: layer `nxt`'s `gids` not resident, the
  // first `budget` of them; `mil_nc_` = all non-resident candidates.
  void mil_candidates(int nxt, py::array_t<int64_t, py::array::c_style | py::array::forcecast>& gids,
                      int64_t budget, std::vector<int64_t>& out) {
    out.clear();
    mil_nc_ = 0;
    auto g = gids.unchecked<1>();
    const int64_t kbase = int64_t(nxt) * E_;
    for (py::ssize_t i = 0; i < g.shape(0); ++i) {
      const int64_t kid = kbase + g(i);
      if (key_slot_[kid] >= 0) continue;
      ++mil_nc_;
      if (int64_t(out.size()) < budget) out.push_back(kid);
    }
  }

  py::object& fc_unused() {
    if (!fc_unused_) fc_unused_ = cache_.attr("fc_prefetch_unused");
    return fc_unused_;
  }

  // Up to `n` free slots (only while the pool is filling), lowest first
  // (`load`'s `list(free set)` order) or highest first (`fc_prefetch_load`
  // pops that list).
  void drop_soft() { soft_ = false; }

  // `lowest_victims` over precomputed slot scores (+inf = not a candidate)
  void lowest_of(size_t need, std::vector<std::pair<double, int32_t>>& out, const double* sb) {
    out.clear();
    size_t n = 0;
    const double inf = std::numeric_limits<double>::infinity();
    double top = inf;  // the heap's largest score once it holds `need`
    for (int s = 0; s < P_; ++s) {
      const double x = sb[s];
      if (x == inf) continue;
      ++n;
      if (out.size() < need) {
        out.emplace_back(x, s);
        std::push_heap(out.begin(), out.end());
        if (out.size() == need) top = out.front().first;
      } else if (x <= top) {
        const std::pair<double, int32_t> c(x, s);
        if (c < out.front()) {
          std::pop_heap(out.begin(), out.end());
          out.back() = c;
          std::push_heap(out.begin(), out.end());
          top = out.front().first;
        }
      }
    }
    if (n < need) throw std::runtime_error("ec_core: pool exhausted");
    std::sort_heap(out.begin(), out.end());
  }

  // The `need` lowest (score, slot) pairs over the unpinned residents,
  // ascending: what nth_element + sort over all of them gives, kept in a
  // bounded max-heap while scanning (`need` is a layer-step's misses).
  template <class Score>
  void lowest_victims(size_t need, std::vector<std::pair<double, int32_t>>& out, Score score) {
    out.clear();
    size_t n = 0;
    for (int s = 0; s < P_; ++s) {
      if (!occ_[s] || pin_[s]) continue;
      ++n;
      const std::pair<double, int32_t> c(score(s), s);
      if (out.size() < need) {
        out.push_back(c);
        std::push_heap(out.begin(), out.end());
      } else if (c < out.front()) {
        std::pop_heap(out.begin(), out.end());
        out.back() = c;
        std::push_heap(out.begin(), out.end());
      }
    }
    if (n < need) throw std::runtime_error("ec_core: pool exhausted");
    std::sort_heap(out.begin(), out.end());
  }

  void free_slots(size_t n, std::vector<int32_t>& out, bool highest_first = false) {
    if (n_occ_ >= P_) return;
    if (highest_first) {
      for (int s = P_ - 1; s >= 0 && out.size() < n; --s) {
        if (!occ_[s]) out.push_back(s);
      }
      return;
    }
    for (int s = 0; s < P_ && out.size() < n; ++s) {
      if (!occ_[s]) out.push_back(s);
    }
  }

  // Evict slot `s`'s key. The slot is refilled in the same call, so the
  // Python slot sets (occupied/free) are left as they are; the mirrors mark
  // it free meanwhile (a victim-queue rebuild must not offer it again).
  // Returns 1 if the key was a prefetched, still-unused one.
  int evict(int32_t s) {
    EC_PROF(kPEvict);
    const int64_t vkid = skid_[s];
    PyObject* vkey = key_obj_[vkid].ptr();
    if (PyDict_DelItem(k2s_.ptr(), vkey) < 0) throw py::error_already_set();
    key_slot_[vkid] = -1;
    int wasted = 0;
    if (PySet_GET_SIZE(fc_unused().ptr()) > 0) {
      wasted = PySet_Discard(fc_unused_.ptr(), vkey);
      if (wasted < 0) throw py::error_already_set();
    }
    if (PyList_SetItem(s2k_.ptr(), s, py::none().release().ptr()) < 0)
      throw py::error_already_set();
    occ_[s] = false;
    --n_occ_;
    return wasted;
  }

  // `_GlobalExpertCache._copy_into` bookkeeping (lean) for one key.
  // `was_free`: a free slot (not one `evict` emptied in this call).
  void admit(int64_t kid, int32_t s, int layer, int64_t tick, bool was_free) {
    EC_PROF(kPAdmit);
    PyObject* key = key_obj_[kid].ptr();
    if (PyList_SetItem(s2k_.ptr(), s, py::reinterpret_borrow<py::object>(key).release().ptr()) < 0)
      throw py::error_already_set();
    if (PyDict_SetItem(k2s_.ptr(), key, slot_obj_[s].ptr()) < 0) throw py::error_already_set();
    if (was_free) {
      if (PySet_Discard(free_set_.ptr(), slot_obj_[s].ptr()) < 0) throw py::error_already_set();
      if (PySet_Add(occ_set_.ptr(), slot_obj_[s].ptr()) < 0) throw py::error_already_set();
    }
    occ_[s] = true;
    ++n_occ_;
    key_slot_[kid] = s;
    if (pin_gen_[kid] == gen_) {
      pin_[s] = true;
      pinned_.push_back(s);
    }
    sfreq_[s] = dict_float(freq_.ptr(), key);
    slu_[s] = dict_float(last_used_.ptr(), key);
    slayer_[s] = layer;
    sload_[s] = double(tick);
    skid_[s] = kid;
    mirror_key(s, kid);
  }

  static double dict_float(PyObject* d, PyObject* key) {
    PyObject* v = PyDict_GetItemWithError(d, key);
    if (v == nullptr) {
      if (PyErr_Occurred()) throw py::error_already_set();
      return 0.0;
    }
    const double x = PyFloat_AsDouble(v);
    if (x == -1.0 && PyErr_Occurred()) throw py::error_already_set();
    return x;
  }

  void submit(int64_t kbase, const int64_t* gids, size_t n) {
    EC_PROF(kPSubmit);
    kids_tmp_.resize(n);
    for (size_t i = 0; i < n; ++i) kids_tmp_[i] = kbase + gids[i];
    submit_kids(kids_tmp_.data(), n);
  }

  // One cudaMemcpyBatchAsync for keys `kids` into `slots_` (same order).
  void submit_kids(const int64_t* kids, size_t n) {
    EC_PROF(kPSubmit);
    const size_t m = n * np_;
    dsts_.resize(m);
    srcs_.resize(m);
    sizes_.resize(m);
    for (size_t i = 0; i < n; ++i) {
      const int64_t kid = kids[i];
      const int l = int(kid / E_);
      const uint64_t g = uint64_t(kid % E_);
      const uint64_t s = uint64_t(slots_[i]);
      for (int p = 0; p < np_; ++p) {
        const size_t j = i * np_ + p;
        dsts_[j] = reinterpret_cast<void*>(dst_base_[p] + s * dst_stride_[p]);
        srcs_[j] = reinterpret_cast<const void*>(src_base_[size_t(l) * np_ + p] +
                                                 g * src_stride_[p]);
        sizes_[j] = nbytes_[p];
      }
    }
    size_t attr_idx = 0;
    ck(cudaMemcpyBatchAsync(dsts_.data(), srcs_.data(), sizes_.data(), m, &attr_, &attr_idx,
                            1, as_stream(copy_stream_)),
       "cudaMemcpyBatchAsync");
  }

  void drop_done() {
    while (!pending_.empty()) {
      const cudaError_t e = cudaEventQuery(as_event(pending_.front().ev));
      if (e == cudaErrorNotReady) break;
      ck(e, "query pending");
      pending_.pop_front();
    }
  }

  int wait_pending_needed(int64_t kbase, uint64_t cur_stream) {
    drop_done();
    if (pending_.empty()) return 0;
    int64_t best = -1;
    for (int64_t g : needed_) best = std::max(best, pend_seq_[kbase + g]);
    return wait_through(best, cur_stream);
  }

  // `_wait_for_pending_prefetch`: batch `seq` is the newest pending one
  // holding a needed key; wait for it and drop it and every older one.
  int wait_through(int64_t seq, uint64_t cur_stream) {
    if (seq < 0 || pending_.empty() || seq < pending_.front().seq) return 0;
    const size_t idx = size_t(seq - pending_.front().seq);  // seqs are consecutive
    const cudaError_t e = cudaEventQuery(as_event(pending_[idx].ev));
    int late = 0;
    if (e == cudaErrorNotReady) {
      late = 1;
    } else {
      ck(e, "query pending");
    }
    ck(cudaStreamWaitEvent(as_stream(cur_stream), as_event(pending_[idx].ev), 0),
       "wait pending");
    pending_.erase(pending_.begin(), pending_.begin() + idx + 1);
    return late;
  }

  void rebuild_victims(int64_t now) {
    if (pf_policy_) build_victims_policy(now); else build_victims(now);
  }

  // `HorizonOPTEviction.score` of a resident slot (the demand order)
  double demand_score(int32_t s) const {
    return has_block_ ? max_nan(slu_[s] + msa_[s], mqe_[s]) : slu_[s];
  }

  // tier of a demand score and the predicted step of a forecast key
  int tier_of(double sc) const { return sc < kSoft / 2 ? 0 : sc < (kSoft + kOff) / 2 ? 1 : 2; }
  int64_t tick_of(int64_t kid, int tier, double sc) const {
    if (tier == 2) return int64_t(kOff - sc);
    if (tier == 1) return t0_ + 1 + kid / E_ + int64_t(sd_[kid]) * L_;
    return 0;
  }

  // `_fcp_build_victims_policy`: the 2 * kVqLen unpinned residents with the
  // lowest demand scores, lowest first (unforecast LRU, soft deepest code then
  // LRU, top-8 farthest first)
  void build_victims_policy(int64_t now) {
    EC_PROF(kPVqBuild);
    cand_.clear();
    for (int s = 0; s < P_; ++s) {
      if (!occ_[s] || pin_[s]) continue;
      cand_.emplace_back(demand_score(s), s);
    }
    const size_t n = 2 * kVqLen;
    if (cand_.size() > n) {
      std::nth_element(cand_.begin(), cand_.begin() + n, cand_.end());
      cand_.resize(n);
    }
    std::sort(cand_.begin(), cand_.end());
    vq_.clear();
    for (auto& c : cand_) {
      const int32_t s = c.second;
      const int t = tier_of(c.first);
      vq_.push_back({s, skid_[s], slu_[s], c.first, t, tick_of(skid_[s], t, c.first)});
    }
    vq_i_ = 0;
    vq_tick_ = now;
    ++vq_builds_;
  }

  // `_fcp_next_victim_policy`: the next queued slot still holding the same
  // unpinned key with the same score (and predicted step); a top-8 entry
  // predicted before `floor` stops the queue (every later one is nearer), a
  // soft one is skipped (soft entries are ordered by code, not step); -1 also
  // when the queue is spent after one rebuild at this layer-step
  int32_t next_victim_policy(int64_t floor, int64_t now) {
    EC_PROF(kPVqNext);
    while (true) {
      size_t i = vq_i_;
      while (i < vq_.size()) {
        const VqEntry& v = vq_[i];
        if (v.tier == 2 && v.tick < floor) {
          vq_i_ = i;
          ++stop_;
          return -1;
        }
        ++i;
        if (v.tier == 1 && v.tick < floor) continue;
        const int32_t s = v.slot;
        if (!(occ_[s] && !pin_[s] && skid_[s] == v.kid)) continue;
        const double sc = demand_score(s);
        if (sc != v.q || tick_of(v.kid, v.tier, sc) != v.tick) continue;
        vq_i_ = i;
        if (v.tier == 0) ++evict_unpred_; else ++evict_pred_;
        ++pf_tier_vict_[v.tier];
        return s;
      }
      vq_i_ = i;
      if (vq_tick_ == now) {
        ++stop_;
        return -1;
      }
      build_victims_policy(now);
    }
  }

  // `_fcp_build_victims`
  void build_victims(int64_t now) {
    EC_PROF(kPVqBuild);
    std::vector<std::pair<double, int32_t>> un, pr;
    for (int s = 0; s < P_; ++s) {
      if (!occ_[s] || pin_[s]) continue;
      const double q = q1p_[skid_[s]];
      if (std::isnan(q)) {
        un.emplace_back(slu_[s], s);
      } else {
        pr.emplace_back(q, s);
      }
    }
    const size_t n_un = un.size();
    if (un.size() > kVqLen) {
      std::nth_element(un.begin(), un.begin() + kVqLen, un.end());
      un.resize(kVqLen);
    }
    std::sort(un.begin(), un.end());
    vq_.clear();
    for (auto& x : un) vq_.push_back({x.second, skid_[x.second], x.first, kNaN});
    if (n_un <= kVqLen) {
      if (pr.size() > kVqLen) {
        std::nth_element(pr.begin(), pr.begin() + kVqLen, pr.end());
        pr.resize(kVqLen);
      }
      std::sort(pr.begin(), pr.end());
      for (auto& x : pr) vq_.push_back({x.second, skid_[x.second], -1.0, x.first});
    }
    vq_i_ = 0;
    vq_tick_ = now;
    ++vq_builds_;
  }

  // `_fcp_next_victim`
  int32_t next_victim(int64_t floor, int64_t now) {
    EC_PROF(kPVqNext);
    while (true) {
      size_t i = vq_i_;
      while (i < vq_.size()) {
        const VqEntry& v = vq_[i];
        if (!std::isnan(v.q) && kOff - v.q < double(floor)) {
          vq_i_ = i;
          ++stop_;
          return -1;
        }
        ++i;
        const int32_t s = v.slot;
        if (!(occ_[s] && !pin_[s] && skid_[s] == v.kid)) continue;
        if (std::isnan(v.q)) {
          if (slu_[s] == v.lu && std::isnan(q1p_[v.kid])) {
            vq_i_ = i;
            ++evict_unpred_;
            return s;
          }
        } else if (q1p_[v.kid] == v.q) {
          vq_i_ = i;
          ++evict_pred_;
          return s;
        }
      }
      vq_i_ = i;
      if (vq_tick_ == now) {
        ++stop_;
        return -1;
      }
      build_victims(now);
    }
  }

  const int L_, E_, P_;
  const int64_t K_;
  py::object cache_, k2s_, s2k_, free_set_, occ_set_, last_used_, freq_, fc_unused_;
  py::array occ_a_, pin_a_, skid_a_, slu_a_, slayer_a_, sload_a_, sfreq_a_;
  bool *occ_ = nullptr, *pin_ = nullptr;
  int64_t *skid_ = nullptr, *slayer_ = nullptr;
  double *slu_ = nullptr, *sload_ = nullptr, *sfreq_ = nullptr;
  std::vector<py::object> key_obj_, slot_obj_;
  std::vector<int32_t> key_slot_;
  std::vector<uint32_t> pin_gen_;
  uint32_t gen_ = 1;
  std::vector<int32_t> pinned_;
  int n_occ_ = 0;
  // copies
  int np_ = 0;
  std::vector<uint64_t> dst_base_, dst_stride_, src_base_, src_stride_;
  std::vector<size_t> nbytes_;
  uint64_t copy_stream_ = 0;
  cudaMemcpyAttributes attr_{};
  std::vector<void*> dsts_;
  std::vector<const void*> srcs_;
  std::vector<size_t> sizes_;
  std::vector<int64_t> kids_tmp_;
  // static map
  std::vector<uint64_t> map_dev_, stage_host_, stage_ev_;
  size_t stage_i_ = 0;
  // horizon-OPT
  std::vector<uint16_t> mask_;
  int64_t t0_ = 0, recomputed_at_ = 0;
  int prev_layer_ = -1;
  bool has_block_ = false;
  py::array_t<double> q1_, q2_;
  double *q1p_ = nullptr, *q2p_ = nullptr;
  // soft tier
  bool soft_ = false;
  std::vector<uint16_t> smask_;
  std::vector<uint8_t> scode_;  // (kMaxDepths + 1, K) step-major
  std::vector<uint8_t> sd_;
  std::vector<double> mqe_, msa_;  // per slot (`mirror_key`)
  std::vector<double> sbuf_;        // demand-scan scores per slot
  py::array_t<double> qe_, sa_;
  double *qep_ = nullptr, *sap_ = nullptr;
  int64_t tier_vict_[3] = {0, 0, 0};
  std::vector<int32_t> bstart_, ent_;
  // per-call scratch
  std::vector<int64_t> needed_, misses_, cands_, cand_ticks_;
  std::vector<int32_t> slots_;
  std::vector<std::pair<double, int32_t>> cand_;
  // prefetch victims / pending batches
  std::vector<VqEntry> vq_;
  size_t vq_i_ = 0;
  int64_t vq_tick_ = std::numeric_limits<int64_t>::min() / 2;
  int stop_ = 0, evict_unpred_ = 0, evict_pred_ = 0, vq_builds_ = 0;
  bool pf_policy_ = false;
#ifdef EC_PROFILE
 public:
  ProfSec prof_[kPN];
  py::dict prof() const {
    static const char* names[kPN] = {"install", "on_step", "load_misses", "scan", "fc_prefetch",
                                     "vq_build", "vq_next", "fc_cand", "evict", "admit", "submit"};
    py::dict d;
    for (int i = 0; i < kPN; ++i) d[names[i]] = py::make_tuple(prof_[i].ns, prof_[i].n);
    return d;
  }
 private:
#endif
  int64_t pf_tier_vict_[3] = {0, 0, 0};
  std::deque<Pending> pending_;
  std::vector<int64_t> pend_seq_;
  int64_t next_seq_ = 0;
  // MoE-Infinity MI-L
  // FineMoE
  bool fm_ = false;
  py::array_t<double> fq_p_;
  py::array_t<bool> fq_pend_;
  std::vector<std::pair<double, int64_t>> fq_;
  py::array fm_p_a_;
  const double* fm_p_ = nullptr;
  std::vector<uint8_t> shield_on_;
  std::vector<std::vector<int64_t>> shield_by_layer_;
  std::vector<int32_t> last_victims_;
  std::vector<std::tuple<double, int64_t, int32_t>> fcand_, fcand2_;
  bool mil_ = false, has_mil_table_ = false, ptab_mode_ = false, has_ptab_ = false;
  py::array_t<double> ptab_;
  const double* ptab_p_ = nullptr;
  bool has_pe_ = false;
  py::array pe_x_;
  py::array_t<double> pe_f_, pe_coef_;
  const float* pe_x32_ = nullptr;
  const double *pe_x64_ = nullptr, *pe_f_p_ = nullptr, *pe_coef_p_ = nullptr;
  double pe_eps_ = 0.0;
  double mil_eps_ = 0.0;
  py::array_t<double> mil_px_, mil_t_, mil_rs_;
  const double *mil_px_p_ = nullptr, *mil_t_p_ = nullptr, *mil_rs_p_ = nullptr;
  std::vector<std::tuple<double, double, int32_t>> mcand_;
  std::vector<int32_t> vict_;
  int64_t mil_nc_ = 0, last_tick_ = 0;
};

}  // namespace

PYBIND11_MODULE(_ec_core, m) {
  py::class_<Core>(m, "Core")
      .def(py::init<py::object, int, int, int, py::list>())
      .def("bind_copies", &Core::bind_copies)
      .def("bind_map", &Core::bind_map)
      .def("resync", &Core::resync)
      .def("set_forecast", &Core::set_forecast)
      .def("clear_forecast", &Core::clear_forecast)
      .def("set_forecast_soft", &Core::set_forecast_soft)
      .def("qe", &Core::qe)
      .def("sa", &Core::sa)
      .def("has_soft", &Core::has_soft)
      .def("tier_victims", &Core::tier_victims)
      .def("pf_tier_victims", &Core::pf_tier_victims)
      .def("set_pf_victim_policy", &Core::set_pf_victim_policy)
#ifdef EC_PROFILE
      .def("prof", &Core::prof)
#endif
      .def("recompute", &Core::recompute)
      .def("on_step", &Core::on_step)
      .def("begin_layer", &Core::begin_layer)
      .def("load_misses", &Core::load_misses)
      .def("fc_prefetch", &Core::fc_prefetch)
      .def("publish", &Core::publish)
      .def("end_layer", &Core::end_layer)
      .def("wait_pending", &Core::wait_pending)
      .def("q1", &Core::q1)
      .def("q2", &Core::q2)
      .def("key_slot", &Core::key_slot)
      .def("peek_candidates", &Core::peek_candidates)
      .def("enable_mil", &Core::enable_mil)
      .def("set_finemoe", &Core::set_finemoe)
      .def("clear_shield", &Core::clear_shield)
      .def("fm_prefetch", &Core::fm_prefetch)
      .def("set_fm_queue", &Core::set_fm_queue)
      .def("fm_queue_prefetch", &Core::fm_queue_prefetch)
      .def("shield_kids", &Core::shield_kids)
      .def("enable_ptab", &Core::enable_ptab)
      .def("set_ptab", &Core::set_ptab)
      .def("clear_ptab", &Core::clear_ptab)
      .def("set_peam", &Core::set_peam)
      .def("set_mil_table", &Core::set_mil_table)
      .def("clear_mil_table", &Core::clear_mil_table)
      .def("mil_prefetch", &Core::mil_prefetch)
      .def("mil_scores", &Core::mil_scores)
      .def("mil_peek_victims", &Core::mil_peek_victims)
      .def("mil_peek_prefetch", &Core::mil_peek_prefetch)
      .def_property_readonly("has_block", &Core::has_block)
      .def_property_readonly("recomputed_at", &Core::recomputed_at)
      .def_property_readonly("prev_layer", &Core::prev_layer)
      .def_property_readonly("n_pending", &Core::n_pending);
}
