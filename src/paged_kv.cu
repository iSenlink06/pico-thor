#include "paged_kv.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace pico {

namespace {

inline uint64_t hash_radix_block(const int32_t* ids, int n) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ ((uint64_t)n * 0xbf58476d1ce4e5b9ull);
    for (int i = 0; i < n; ++i) {
        uint64_t v = (uint64_t)(uint32_t)ids[i] + 0x9e3779b97f4a7c15ull;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    }
    return h;
}

// CoW-copy `[0 .. n_tok)` tokens & `[0 .. n_tok>>2)` idx groups across all 10 QSA layers in 1 launch!
__global__ void k_paged_kv_cow_page(const PagedKvPool::LayerBases* __restrict__ layers,
                                    KvDType kv_dtype,
                                    int32_t src_pid,
                                    int32_t dst_pid,
                                    int n_tok) {
    const int qi = (int)blockIdx.x;
    if (qi >= kQsaLayers) return;
    const PagedKvPool::LayerBases& lb = layers[qi];
    const int tx = (int)threadIdx.x;

    if (kv_dtype == KvDType::FP8) {
        const size_t total_u4 = (size_t)n_tok * kQsaKVDim / 16;
        const size_t s_off = (size_t)src_pid * kQsaPageTokens * kQsaKVDim;
        const size_t d_off = (size_t)dst_pid * kQsaPageTokens * kQsaKVDim;
        const uint4* sk = reinterpret_cast<const uint4*>(lb.k_fp8 + s_off);
        const uint4* sv = reinterpret_cast<const uint4*>(lb.v_fp8 + s_off);
        uint4* dk       = reinterpret_cast<uint4*>(lb.k_fp8 + d_off);
        uint4* dv       = reinterpret_cast<uint4*>(lb.v_fp8 + d_off);
        for (size_t i = tx; i < total_u4; i += blockDim.x) {
            dk[i] = __ldg(sk + i);
            dv[i] = __ldg(sv + i);
        }
        const int n_sc = n_tok * kQsaKVHeads;
        const size_t ss_off = (size_t)src_pid * kQsaPageTokens * kQsaKVHeads;
        const size_t ds_off = (size_t)dst_pid * kQsaPageTokens * kQsaKVHeads;
        for (int i = tx; i < n_sc; i += blockDim.x) {
            lb.k_scale[ds_off + i] = lb.k_scale[ss_off + i];
            lb.v_scale[ds_off + i] = lb.v_scale[ss_off + i];
        }
    } else {
        const size_t total_u4 = (size_t)n_tok * kQsaKVDim * sizeof(__nv_bfloat16) / 16;
        const size_t s_off = (size_t)src_pid * kQsaPageTokens * kQsaKVDim;
        const size_t d_off = (size_t)dst_pid * kQsaPageTokens * kQsaKVDim;
        const uint4* sk = reinterpret_cast<const uint4*>(lb.k_bf16 + s_off);
        const uint4* sv = reinterpret_cast<const uint4*>(lb.v_bf16 + s_off);
        uint4* dk       = reinterpret_cast<uint4*>(lb.k_bf16 + d_off);
        uint4* dv       = reinterpret_cast<uint4*>(lb.v_bf16 + d_off);
        for (size_t i = tx; i < total_u4; i += blockDim.x) {
            dk[i] = __ldg(sk + i);
            dv[i] = __ldg(sv + i);
        }
    }

    const int n_grp = n_tok >> 2;
    const size_t idx_u4 = (size_t)n_grp * kIdxHeadDim * sizeof(__nv_bfloat16) / 16;
    const size_t si_off = (size_t)src_pid * kQsaPageGroups * kIdxHeadDim;
    const size_t di_off = (size_t)dst_pid * kQsaPageGroups * kIdxHeadDim;
    const uint4* si = reinterpret_cast<const uint4*>(lb.idx_comp + si_off);
    uint4* di       = reinterpret_cast<uint4*>(lb.idx_comp + di_off);
    for (size_t i = tx; i < idx_u4; i += blockDim.x) {
        di[i] = __ldg(si + i);
    }
}

__global__ void k_paged_kv_pack_unpack(const PagedKvPool::LayerBases* __restrict__ layers,
                                       int qi,
                                       KvDType kv_dtype,
                                       const int32_t* __restrict__ page_table,
                                       int pos,
                                       int p_beg,
                                       int p_cnt,
                                       void* __restrict__ flat_buf,
                                       bool is_unpack) {
    const PagedKvPool::LayerBases& lb = layers[qi];
    const int lp = (int)blockIdx.x;
    if (lp >= p_cnt) return;
    const int p = p_beg + lp;
    const int n_pages = (pos + kQsaPageTokens - 1) >> kQsaPageShift;
    if (p >= n_pages) return;
    const int pid = __ldg(page_table + p);
    const int n_tok = min(kQsaPageTokens, pos - p * kQsaPageTokens);
    const int chunk_toks = min(p_cnt * kQsaPageTokens, pos - p_beg * kQsaPageTokens);
    const int tx = (int)threadIdx.x;

    uint8_t* fbase = static_cast<uint8_t*>(flat_buf);
    auto a256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };

    if (kv_dtype == KvDType::FP8) {
        const size_t kv_tot  = a256((size_t)chunk_toks * kQsaKVDim);
        const size_t sc_tot  = a256((size_t)chunk_toks * kQsaKVHeads * sizeof(__half));
        uint8_t* fk = fbase;
        uint8_t* fv = fbase + kv_tot;
        __half* fks = reinterpret_cast<__half*>(fbase + kv_tot * 2);
        __half* fvs = reinterpret_cast<__half*>(fbase + kv_tot * 2 + sc_tot);
        __nv_bfloat16* fidx = reinterpret_cast<__nv_bfloat16*>(fbase + kv_tot * 2 + sc_tot * 2);

        const size_t pg_kv_off = (size_t)pid * kQsaPageTokens * kQsaKVDim;
        const size_t fl_kv_off = (size_t)lp * kQsaPageTokens * kQsaKVDim;
        const size_t u4_kv = (size_t)n_tok * kQsaKVDim / 16;
        uint4* pk = reinterpret_cast<uint4*>(lb.k_fp8 + pg_kv_off);
        uint4* pv = reinterpret_cast<uint4*>(lb.v_fp8 + pg_kv_off);
        uint4* dk = reinterpret_cast<uint4*>(fk + fl_kv_off);
        uint4* dv = reinterpret_cast<uint4*>(fv + fl_kv_off);
        for (size_t i = tx; i < u4_kv; i += blockDim.x) {
            if (is_unpack) { pk[i] = __ldg(dk + i); pv[i] = __ldg(dv + i); }
            else           { dk[i] = __ldg(pk + i); dv[i] = __ldg(pv + i); }
        }
        const int n_sc = n_tok * kQsaKVHeads;
        const size_t pg_sc_off = (size_t)pid * kQsaPageTokens * kQsaKVHeads;
        const size_t fl_sc_off = (size_t)lp * kQsaPageTokens * kQsaKVHeads;
        for (int i = tx; i < n_sc; i += blockDim.x) {
            if (is_unpack) {
                lb.k_scale[pg_sc_off + i] = fks[fl_sc_off + i];
                lb.v_scale[pg_sc_off + i] = fvs[fl_sc_off + i];
            } else {
                fks[fl_sc_off + i] = lb.k_scale[pg_sc_off + i];
                fvs[fl_sc_off + i] = lb.v_scale[pg_sc_off + i];
            }
        }
        const int n_comp_pg = min(kQsaPageGroups, max(0, (pos >> 2) - p * kQsaPageGroups));
        const size_t u4_idx = (size_t)n_comp_pg * kIdxHeadDim * sizeof(__nv_bfloat16) / 16;
        uint4* pidx = reinterpret_cast<uint4*>(lb.idx_comp + (size_t)pid * kQsaPageGroups * kIdxHeadDim);
        uint4* didx = reinterpret_cast<uint4*>(fidx + (size_t)lp * kQsaPageGroups * kIdxHeadDim);
        for (size_t i = tx; i < u4_idx; i += blockDim.x) {
            if (is_unpack) pidx[i] = __ldg(didx + i);
            else           didx[i] = __ldg(pidx + i);
        }
    } else {
        const size_t kv_tot = a256((size_t)chunk_toks * kQsaKVDim * sizeof(__nv_bfloat16));
        __nv_bfloat16* fk   = reinterpret_cast<__nv_bfloat16*>(fbase);
        __nv_bfloat16* fv   = reinterpret_cast<__nv_bfloat16*>(fbase + kv_tot);
        __nv_bfloat16* fidx = reinterpret_cast<__nv_bfloat16*>(fbase + kv_tot * 2);

        const size_t pg_kv_off = (size_t)pid * kQsaPageTokens * kQsaKVDim;
        const size_t fl_kv_off = (size_t)lp * kQsaPageTokens * kQsaKVDim;
        const size_t u4_kv = (size_t)n_tok * kQsaKVDim * sizeof(__nv_bfloat16) / 16;
        uint4* pk = reinterpret_cast<uint4*>(lb.k_bf16 + pg_kv_off);
        uint4* pv = reinterpret_cast<uint4*>(lb.v_bf16 + pg_kv_off);
        uint4* dk = reinterpret_cast<uint4*>(fk + fl_kv_off);
        uint4* dv = reinterpret_cast<uint4*>(fv + fl_kv_off);
        for (size_t i = tx; i < u4_kv; i += blockDim.x) {
            if (is_unpack) { pk[i] = __ldg(dk + i); pv[i] = __ldg(dv + i); }
            else           { dk[i] = __ldg(pk + i); dv[i] = __ldg(pv + i); }
        }
        const int n_comp_pg = min(kQsaPageGroups, max(0, (pos >> 2) - p * kQsaPageGroups));
        const size_t u4_idx = (size_t)n_comp_pg * kIdxHeadDim * sizeof(__nv_bfloat16) / 16;
        uint4* pidx = reinterpret_cast<uint4*>(lb.idx_comp + (size_t)pid * kQsaPageGroups * kIdxHeadDim);
        uint4* didx = reinterpret_cast<uint4*>(fidx + (size_t)lp * kQsaPageGroups * kIdxHeadDim);
        for (size_t i = tx; i < u4_idx; i += blockDim.x) {
            if (is_unpack) pidx[i] = __ldg(didx + i);
            else           didx[i] = __ldg(pidx + i);
        }
    }
}

} // namespace

PagedKvPool::~PagedKvPool() {
    shutdown();
}

void PagedKvPool::shutdown() {
    clear_radix();
    d_layers_.free();
    pool_buf_.free();
    free_pages_.clear();
    refcnt_.clear();
    nodes_.clear();
    free_nodes_.clear();
    total_pages_ = 0;
    bytes_per_page_ = 0;
    live_radix_nodes_ = 0;
}

bool PagedKvPool::init(int total_pages, KvDType kv_dtype) {
    shutdown();
    if (total_pages < 16) return false;
    kv_dtype_    = kv_dtype;
    total_pages_ = total_pages;

    const size_t kv_pg_elems  = (size_t)kQsaPageTokens * kQsaKVDim;
    const size_t sc_pg_elems  = (size_t)kQsaPageTokens * kQsaKVHeads;
    const size_t idx_pg_elems = (size_t)kQsaPageGroups * kIdxHeadDim;

    size_t per_layer = 0;
    if (kv_dtype_ == KvDType::FP8) {
        per_layer += align256((size_t)total_pages * kv_pg_elems * 1); // k_fp8
        per_layer += align256((size_t)total_pages * kv_pg_elems * 1); // v_fp8
        per_layer += align256((size_t)total_pages * sc_pg_elems * 2); // k_scale
        per_layer += align256((size_t)total_pages * sc_pg_elems * 2); // v_scale
    } else {
        per_layer += align256((size_t)total_pages * kv_pg_elems * 2); // k_bf16
        per_layer += align256((size_t)total_pages * kv_pg_elems * 2); // v_bf16
    }
    per_layer += align256((size_t)total_pages * idx_pg_elems * 2);    // idx_comp

    const size_t total_bytes = per_layer * kQsaLayers;
    bytes_per_page_ = (total_bytes + (size_t)total_pages - 1) / (size_t)total_pages;

    cudaError_t err = cudaMalloc(&pool_buf_.ptr, total_bytes);
    if (err != cudaSuccess || !pool_buf_.ptr) {
        pool_buf_.ptr = nullptr;
        pool_buf_.bytes = 0;
        total_pages_ = 0;
        return false;
    }
    pool_buf_.bytes = total_bytes;
    CUDA_CHECK(cudaMemset(pool_buf_.ptr, 0, total_bytes));

    uint8_t* base = pool_buf_.as<uint8_t>();
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        uint8_t* p = base + (size_t)qi * per_layer;
        LayerBases& lb = layers_[qi];
        lb = LayerBases{};
        if (kv_dtype_ == KvDType::FP8) {
            lb.k_fp8   = p; p += align256((size_t)total_pages * kv_pg_elems);
            lb.v_fp8   = p; p += align256((size_t)total_pages * kv_pg_elems);
            lb.k_scale = reinterpret_cast<__half*>(p); p += align256((size_t)total_pages * sc_pg_elems * 2);
            lb.v_scale = reinterpret_cast<__half*>(p); p += align256((size_t)total_pages * sc_pg_elems * 2);
        } else {
            lb.k_bf16  = reinterpret_cast<__nv_bfloat16*>(p); p += align256((size_t)total_pages * kv_pg_elems * 2);
            lb.v_bf16  = reinterpret_cast<__nv_bfloat16*>(p); p += align256((size_t)total_pages * kv_pg_elems * 2);
        }
        lb.idx_comp = reinterpret_cast<__nv_bfloat16*>(p);
    }

    d_layers_.alloc(sizeof(layers_));
    CUDA_CHECK(cudaMemcpy(d_layers_.ptr, layers_, sizeof(layers_), cudaMemcpyHostToDevice));

    refcnt_.assign(total_pages_, 0);
    free_pages_.resize(total_pages_);
    for (int i = 0; i < total_pages_; ++i) {
        free_pages_[i] = total_pages_ - 1 - i; // LIFO pop -> yields 0, 1, 2... first
    }

    nodes_.clear();
    nodes_.resize(1);
    nodes_[0].alive = true; // Root
    free_nodes_.clear();
    live_radix_nodes_ = 0;
    return true;
}

void PagedKvPool::bind_slot_cache(QsaLayerCache qc[kQsaLayers], const int32_t* d_page_table) const {
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        QsaLayerCache& c = qc[qi];
        c.kv_dtype       = kv_dtype_;
        c.max_ctx        = total_pages_ * kQsaPageTokens;
        c.k_fp8          = layers_[qi].k_fp8;
        c.v_fp8          = layers_[qi].v_fp8;
        c.k_scale        = layers_[qi].k_scale;
        c.v_scale        = layers_[qi].v_scale;
        c.k_bf16         = layers_[qi].k_bf16;
        c.v_bf16         = layers_[qi].v_bf16;
        c.idx_k_comp     = layers_[qi].idx_comp;
        c.kv_page_table  = d_page_table;
    }
}

void PagedKvPool::retain_pages(const std::vector<int32_t>& pages) {
    for (int32_t pid : pages) {
        if (pid >= 0 && pid < total_pages_) ++refcnt_[pid];
    }
}

void PagedKvPool::release_pages(std::vector<int32_t>& pages) {
    for (int32_t pid : pages) {
        if (pid >= 0 && pid < total_pages_ && refcnt_[pid] > 0) {
            if (--refcnt_[pid] == 0) {
                free_pages_.push_back(pid);
            }
        }
    }
    pages.clear();
}

void PagedKvPool::touch_morris_lfu(RadixNode& node) {
    node.lru_seq = ++lru_clock_;
    if (node.morris_lfu == 255) return;
    const uint8_t shift = node.morris_lfu >> 4;
    if (shift == 0) {
        ++node.morris_lfu;
        return;
    }
    rng_state_ ^= rng_state_ << 13;
    rng_state_ ^= rng_state_ >> 7;
    rng_state_ ^= rng_state_ << 17;
    if ((rng_state_ & ((1ULL << shift) - 1ULL)) == 0ULL) {
        ++node.morris_lfu;
    }
}

bool PagedKvPool::evict_one_radix_leaf() {
    int best_id = -1;
    uint8_t best_lfu = 255;
    uint64_t best_lru = UINT64_MAX;
    for (size_t i = 1; i < nodes_.size(); ++i) {
        const RadixNode& n = nodes_[i];
        if (!n.alive || !n.children.empty()) continue;
        // Prefer leaves whose pages actually become immediately freeable (refcnt == 1)
        const bool freeable = (n.pages[0] >= 0 && refcnt_[n.pages[0]] == 1) ||
                              (n.pages[1] >= 0 && refcnt_[n.pages[1]] == 1);
        if (!freeable) continue;
        if (n.morris_lfu < best_lfu || (n.morris_lfu == best_lfu && n.lru_seq < best_lru)) {
            best_lfu = n.morris_lfu;
            best_lru = n.lru_seq;
            best_id  = (int)i;
        }
    }
    // Second pass: if no unpinned leaf is freeable directly, still evict coldest leaf to expose ancestors
    if (best_id < 0) {
        for (size_t i = 1; i < nodes_.size(); ++i) {
            const RadixNode& n = nodes_[i];
            if (!n.alive || !n.children.empty()) continue;
            if (n.morris_lfu < best_lfu || (n.morris_lfu == best_lfu && n.lru_seq < best_lru)) {
                best_lfu = n.morris_lfu;
                best_lru = n.lru_seq;
                best_id  = (int)i;
            }
        }
    }
    if (best_id < 0) return false;

    RadixNode& vic = nodes_[best_id];
    const int par_id = vic.parent;
    if (par_id >= 0 && par_id < (int)nodes_.size()) {
        auto& ch = nodes_[par_id].children;
        ch.erase(std::remove(ch.begin(), ch.end(), best_id), ch.end());
    }
    for (int k = 0; k < kRadixBlockPages; ++k) {
        int32_t pid = vic.pages[k];
        if (pid >= 0 && pid < total_pages_ && refcnt_[pid] > 0) {
            if (--refcnt_[pid] == 0) free_pages_.push_back(pid);
        }
        vic.pages[k] = -1;
    }
    vic.alive = false;
    vic.children.clear();
    free_nodes_.push_back(best_id);
    --live_radix_nodes_;
    return true;
}

int PagedKvPool::alloc_page(cudaStream_t stream) {
    while (free_pages_.empty()) {
        if (!evict_one_radix_leaf()) {
            (void)stream;
            return -1;
        }
    }
    int pid = free_pages_.back();
    free_pages_.pop_back();
    refcnt_[pid] = 1;
    return pid;
}

bool PagedKvPool::ensure_writable(std::vector<int32_t>& slot_pages,
                                  GpuBuf& d_page_table,
                                  int write_pos,
                                  int needed_pos,
                                  cudaStream_t stream) {
    if (!enabled() || needed_pos <= 0) return true;
    const int needed_pages = (needed_pos + kQsaPageTokens - 1) >> kQsaPageShift;
    const int ro_pages     = (write_pos > 0) ? (write_pos >> kQsaPageShift) : 0;
    const int tail_toks    = write_pos & (kQsaPageTokens - 1);

    int first_dirty = needed_pages;
    if ((int)slot_pages.size() < needed_pages) {
        first_dirty = (int)slot_pages.size();
        slot_pages.resize(needed_pages, -1);
    } else if ((int)slot_pages.size() > needed_pages) {
        for (int p = needed_pages; p < (int)slot_pages.size(); ++p) {
            int32_t pid = slot_pages[p];
            if (pid >= 0 && refcnt_[pid] > 0 && --refcnt_[pid] == 0) {
                free_pages_.push_back(pid);
            }
        }
        slot_pages.resize(needed_pages);
    }

    // Backfill any unallocated pages < ro_pages (e.g. synthetic jumps in --profile)
    for (int p = 0; p < ro_pages && p < needed_pages; ++p) {
        if (slot_pages[p] < 0) {
            int np = alloc_page(stream);
            if (np < 0) return false;
            slot_pages[p] = np;
            first_dirty = std::min(first_dirty, p);
        }
    }

    // Check writable pages [ro_pages .. needed_pages - 1]
    for (int p = ro_pages; p < needed_pages; ++p) {
        int32_t cur = slot_pages[p];
        if (p == ro_pages && tail_toks > 0 && cur >= 0) {
            if (refcnt_[cur] > 1) {
                int np = alloc_page(stream);
                if (np < 0) return false;
                k_paged_kv_cow_page<<<kQsaLayers, 256, 0, stream>>>(
                    d_layers_.as<LayerBases>(), kv_dtype_, cur, np, tail_toks);
                if (--refcnt_[cur] == 0) free_pages_.push_back(cur);
                slot_pages[p] = np;
                first_dirty = std::min(first_dirty, p);
            }
        } else {
            if (cur < 0) {
                int np = alloc_page(stream);
                if (np < 0) return false;
                slot_pages[p] = np;
                first_dirty = std::min(first_dirty, p);
            } else if (refcnt_[cur] > 1) {
                // Exclusively rebind page strictly beyond write_pos (0 tokens preserved!)
                if (--refcnt_[cur] == 0) free_pages_.push_back(cur);
                int np = alloc_page(stream);
                if (np < 0) return false;
                slot_pages[p] = np;
                first_dirty = std::min(first_dirty, p);
            }
        }
    }

    if (first_dirty < needed_pages && d_page_table.ptr != nullptr) {
        const size_t n_up = (size_t)(needed_pages - first_dirty);
        CUDA_CHECK(cudaMemcpyAsync(d_page_table.as<int32_t>() + first_dirty,
                                   slot_pages.data() + first_dirty,
                                   n_up * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
    return true;
}

void PagedKvPool::clone_pages(std::vector<int32_t>& dst_pages,
                              GpuBuf& d_dst_page_table,
                              const std::vector<int32_t>& src_pages,
                              int pos,
                              cudaStream_t stream) {
    release_pages(dst_pages);
    const int n_pages = std::min((int)src_pages.size(), (pos + kQsaPageTokens - 1) >> kQsaPageShift);
    if (n_pages <= 0) return;
    dst_pages.assign(src_pages.begin(), src_pages.begin() + n_pages);
    retain_pages(dst_pages);
    if (d_dst_page_table.ptr != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_dst_page_table.ptr, dst_pages.data(),
                                   (size_t)n_pages * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
}

void PagedKvPool::insert_radix_prefix(const int32_t* tokens, int len, const std::vector<int32_t>& slot_pages) {
    if (!enabled() || !tokens || len < kRadixBlockTokens) return;
    const int n_blocks = std::min(len / kRadixBlockTokens, (int)slot_pages.size() / kRadixBlockPages);
    int cur = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const int32_t* blk_toks = tokens + (size_t)b * kRadixBlockTokens;
        const uint64_t h = hash_radix_block(blk_toks, kRadixBlockTokens);
        int found = -1;
        for (int cid : nodes_[cur].children) {
            if (nodes_[cid].hash64 == h &&
                std::memcmp(nodes_[cid].tokens.data(), blk_toks, sizeof(int32_t) * kRadixBlockTokens) == 0) {
                found = cid;
                break;
            }
        }
        if (found >= 0) {
            touch_morris_lfu(nodes_[found]);
            cur = found;
        } else {
            const int32_t p0 = slot_pages[b * 2 + 0];
            const int32_t p1 = slot_pages[b * 2 + 1];
            if (p0 < 0 || p1 < 0 || p0 >= total_pages_ || p1 >= total_pages_) break;
            int nid = -1;
            if (!free_nodes_.empty()) {
                nid = free_nodes_.back();
                free_nodes_.pop_back();
            } else {
                nid = (int)nodes_.size();
                nodes_.emplace_back();
            }
            RadixNode& nd = nodes_[nid];
            nd.alive      = true;
            nd.parent     = cur;
            nd.hash64     = h;
            std::memcpy(nd.tokens.data(), blk_toks, sizeof(int32_t) * kRadixBlockTokens);
            nd.pages[0]   = p0;
            nd.pages[1]   = p1;
            ++refcnt_[p0];
            ++refcnt_[p1];
            nd.morris_lfu = 1;
            nd.lru_seq    = ++lru_clock_;
            nd.children.clear();
            nodes_[cur].children.push_back(nid);
            ++live_radix_nodes_;
            cur = nid;
        }
    }
}

int PagedKvPool::match_radix_prefix(const int32_t* tokens,
                                    int max_len,
                                    std::vector<int32_t>* bind_pages_out,
                                    GpuBuf* d_bind_pt_out,
                                    cudaStream_t stream) {
    if (!enabled() || !tokens || max_len < kRadixBlockTokens) return 0;
    const int n_blocks = max_len / kRadixBlockTokens;
    std::vector<int32_t> matched_pages;
    if (bind_pages_out) matched_pages.reserve((size_t)n_blocks * 2);

    int cur = 0;
    int matched_toks = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const int32_t* blk_toks = tokens + (size_t)b * kRadixBlockTokens;
        const uint64_t h = hash_radix_block(blk_toks, kRadixBlockTokens);
        int found = -1;
        for (int cid : nodes_[cur].children) {
            if (nodes_[cid].hash64 == h &&
                std::memcmp(nodes_[cid].tokens.data(), blk_toks, sizeof(int32_t) * kRadixBlockTokens) == 0) {
                found = cid;
                break;
            }
        }
        if (found < 0) break;
        touch_morris_lfu(nodes_[found]);
        if (bind_pages_out) {
            matched_pages.push_back(nodes_[found].pages[0]);
            matched_pages.push_back(nodes_[found].pages[1]);
        }
        matched_toks += kRadixBlockTokens;
        cur = found;
    }

    if (bind_pages_out && matched_toks > 0) {
        release_pages(*bind_pages_out);
        *bind_pages_out = std::move(matched_pages);
        retain_pages(*bind_pages_out);
        if (d_bind_pt_out && d_bind_pt_out->ptr) {
            CUDA_CHECK(cudaMemcpyAsync(d_bind_pt_out->ptr, bind_pages_out->data(),
                                       bind_pages_out->size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
        }
    }
    return matched_toks;
}

void PagedKvPool::clear_radix() {
    for (size_t i = 1; i < nodes_.size(); ++i) {
        if (!nodes_[i].alive) continue;
        for (int k = 0; k < kRadixBlockPages; ++k) {
            int32_t pid = nodes_[i].pages[k];
            if (pid >= 0 && pid < total_pages_ && refcnt_[pid] > 0) {
                if (--refcnt_[pid] == 0) free_pages_.push_back(pid);
            }
            nodes_[i].pages[k] = -1;
        }
        nodes_[i].alive = false;
        nodes_[i].children.clear();
    }
    if (!nodes_.empty()) nodes_[0].children.clear();
    free_nodes_.clear();
    for (size_t i = 1; i < nodes_.size(); ++i) free_nodes_.push_back((int)i);
    live_radix_nodes_ = 0;
}

size_t PagedKvPool::flat_chunk_bytes(int pos, int p_beg, int p_cnt) const {
    if (pos <= 0 || p_cnt <= 0) return 0;
    const int beg_tok = p_beg * kQsaPageTokens;
    if (beg_tok >= pos) return 0;
    const int chunk_toks = std::min(p_cnt * kQsaPageTokens, pos - beg_tok);
    const int total_comp = pos >> 2;
    const int beg_comp   = p_beg * kQsaPageGroups;
    const int n_comp     = std::max(0, std::min(p_cnt * kQsaPageGroups, total_comp - beg_comp));
    size_t sz = 0;
    if (kv_dtype_ == KvDType::FP8) {
        sz += align256((size_t)chunk_toks * kQsaKVDim) * 2;
        sz += align256((size_t)chunk_toks * kQsaKVHeads * sizeof(__half)) * 2;
    } else {
        sz += align256((size_t)chunk_toks * kQsaKVDim * sizeof(__nv_bfloat16)) * 2;
    }
    sz += align256((size_t)n_comp * kIdxHeadDim * sizeof(__nv_bfloat16));
    return sz;
}

size_t PagedKvPool::flat_layer_bytes(int pos) const {
    const int n_pages = (pos + kQsaPageTokens - 1) >> kQsaPageShift;
    return flat_chunk_bytes(pos, 0, n_pages);
}

int PagedKvPool::max_chunk_pages(size_t flat_bytes) const {
    const size_t per_pg = (kv_dtype_ == KvDType::FP8)
        ? ((size_t)kQsaPageTokens * (kQsaKVDim * 2 + kQsaKVHeads * 4) + (size_t)kQsaPageGroups * kIdxHeadDim * 2 + 1280)
        : ((size_t)kQsaPageTokens * (kQsaKVDim * 4) + (size_t)kQsaPageGroups * kIdxHeadDim * 2 + 1280);
    return std::max(1, (int)(flat_bytes / per_pg));
}

void PagedKvPool::pack_layer_to_flat(int qi, const int32_t* d_page_table, int pos,
                                     void* flat_dst, size_t flat_bytes, cudaStream_t stream,
                                     int p_beg, int p_cnt) const {
    if (!enabled() || !d_page_table || !flat_dst || pos <= 0 || qi < 0 || qi >= kQsaLayers) return;
    const int n_pages = (pos + kQsaPageTokens - 1) >> kQsaPageShift;
    if (p_beg < 0 || p_beg >= n_pages) return;
    const int cnt = (p_cnt < 0) ? (n_pages - p_beg) : std::min(p_cnt, n_pages - p_beg);
    if (cnt <= 0 || flat_bytes < flat_chunk_bytes(pos, p_beg, cnt)) return;
    k_paged_kv_pack_unpack<<<cnt, 256, 0, stream>>>(
        d_layers_.as<LayerBases>(), qi, kv_dtype_, d_page_table, pos, p_beg, cnt, flat_dst, false);
}

void PagedKvPool::unpack_layer_from_flat(int qi, const int32_t* d_page_table, int pos,
                                         const void* flat_src, size_t flat_bytes, cudaStream_t stream,
                                         int p_beg, int p_cnt) const {
    if (!enabled() || !d_page_table || !flat_src || pos <= 0 || qi < 0 || qi >= kQsaLayers) return;
    const int n_pages = (pos + kQsaPageTokens - 1) >> kQsaPageShift;
    if (p_beg < 0 || p_beg >= n_pages) return;
    const int cnt = (p_cnt < 0) ? (n_pages - p_beg) : std::min(p_cnt, n_pages - p_beg);
    if (cnt <= 0 || flat_bytes < flat_chunk_bytes(pos, p_beg, cnt)) return;
    k_paged_kv_pack_unpack<<<cnt, 256, 0, stream>>>(
        d_layers_.as<LayerBases>(), qi, kv_dtype_, d_page_table, pos, p_beg, cnt, const_cast<void*>(flat_src), true);
}

} // namespace pico
