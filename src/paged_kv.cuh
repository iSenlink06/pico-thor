#pragma once
// Unified 64-Token Paged QSA KV Pool + 128-Token Radix Prefix Tree + Morris 8-Bit LFU Eviction.
// - Replaces static [max_slots x max_ctx] contiguous QSA allocation so up to 8 concurrent slots
//   dynamically share ~1.2M-1.5M tokens of QSA KV + Indexer K inside a single fragmentation-free pool.
// - Zero-copy prefix sharing across concurrent slots & checkpoints via per-page refcounting + CoW.

#include "common.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pico {

class PagedKvPool {
public:
    PagedKvPool() = default;
    ~PagedKvPool();
    PagedKvPool(const PagedKvPool&) = delete;
    PagedKvPool& operator=(const PagedKvPool&) = delete;

    // Allocate single contiguous GPU pool sized for `total_pages` (64 tokens each across 10 QSA layers).
    bool init(int total_pages, KvDType kv_dtype);
    void shutdown();

    bool    enabled()     const { return total_pages_ > 0 && pool_buf_.ptr != nullptr; }
    int     total_pages() const { return total_pages_; }
    int     free_pages()  const { return (int)free_pages_.size(); }
    int     radix_nodes() const { return live_radix_nodes_; }
    size_t  pool_bytes()  const { return pool_buf_.bytes; }
    size_t  bytes_per_page() const { return bytes_per_page_; }
    KvDType kv_dtype()    const { return kv_dtype_; }

    // Populate base pointers in `qc[0..kQsaLayers-1]` and bind static device page table pointer.
    void bind_slot_cache(QsaLayerCache qc[kQsaLayers], const int32_t* d_page_table) const;

    // Retain / release refcounts on physical pages (e.g. held by slots or PrefixCheckpoints).
    void retain_pages(const std::vector<int32_t>& pages);
    void release_pages(std::vector<int32_t>& pages);

    // Ensure `slot_pages` has exclusive writable pages covering `[write_pos, needed_pos)`.
    // - Pages `< (write_pos >> 6)` remain read-only shared (0-copy!).
    // - If `(write_pos & 63) != 0` and the partial tail page is shared (`refcnt > 1`), CoW-copies
    //   only the `(write_pos & 63)` valid tokens across all 10 QSA layers onto a fresh page.
    // - Allocates any missing pages (evicting idle Radix leaves via Morris LFU if pool is tight).
    // - Uploads dirty tail of `slot_pages` to `d_page_table` asynchronously on `stream`.
    bool ensure_writable(std::vector<int32_t>& slot_pages,
                         GpuBuf& d_page_table,
                         int write_pos,
                         int needed_pos,
                         cudaStream_t stream);

    // Replace `dst_pages` with a 0-copy clone of `src_pages` covering `pos` tokens (`(pos + 63) >> 6` pages),
    // retaining refcounts and uploading `d_dst_page_table`.
    void clone_pages(std::vector<int32_t>& dst_pages,
                     GpuBuf& d_dst_page_table,
                     const std::vector<int32_t>& src_pages,
                     int pos,
                     cudaStream_t stream);

    // Register all complete 128-token (2-page) chunks in `[0 .. (len & ~127))` into the Radix tree.
    // Safe to call repeatedly on checkpoints/commits; updates Morris 8-bit LFU & LRU.
    void insert_radix_prefix(const int32_t* tokens, int len, const std::vector<int32_t>& slot_pages);

    // Check if an aligned `128 * k` prefix from `tokens[0..aligned_len)` is STILL wholly resident in
    // the Radix tree (not evicted). If `bind_out != nullptr` and matched >= 128, binds those pages 0-copy!
    int match_radix_prefix(const int32_t* tokens,
                           int max_len,
                           std::vector<int32_t>* bind_pages_out = nullptr,
                           GpuBuf* d_bind_pt_out = nullptr,
                           cudaStream_t stream = 0);

    void clear_radix();

    // Pack/unpack ONE QSA layer [0..pos) between paged pool and a flat contiguous GPU staging buffer
    // (for --kv-ram-cache-gb backup/restore without thousands of small cudaMemcpy calls).
    void pack_layer_to_flat(int qi, const int32_t* d_page_table, int pos,
                            void* flat_dst, size_t flat_bytes, cudaStream_t stream,
                            int p_beg = 0, int p_cnt = -1) const;
    void unpack_layer_from_flat(int qi, const int32_t* d_page_table, int pos,
                                const void* flat_src, size_t flat_bytes, cudaStream_t stream,
                                int p_beg = 0, int p_cnt = -1) const;
    size_t flat_layer_bytes(int pos) const;
    size_t flat_chunk_bytes(int pos, int p_beg, int p_cnt) const;
    int    max_chunk_pages(size_t flat_bytes) const;

    // Raw per-layer pool bases (for packing/inspection).
    struct LayerBases {
        uint8_t*       k_fp8    = nullptr;
        uint8_t*       v_fp8    = nullptr;
        __half*        k_scale  = nullptr;
        __half*        v_scale  = nullptr;
        __nv_bfloat16* k_bf16   = nullptr;
        __nv_bfloat16* v_bf16   = nullptr;
        __nv_bfloat16* idx_comp = nullptr;
    };
    const LayerBases& layer(int qi) const { return layers_[qi]; }

private:
    static constexpr int kRadixBlockTokens = 128; // 2 pages of 64 tokens
    static constexpr int kRadixBlockPages  = 2;

    struct RadixNode {
        bool                 alive = false;
        int                  parent = -1;
        uint64_t             hash64 = 0;
        std::array<int32_t, kRadixBlockTokens> tokens{};
        int32_t              pages[kRadixBlockPages] = {-1, -1};
        uint8_t              morris_lfu = 1;
        uint64_t             lru_seq = 0;
        std::vector<int>     children;
    };

    int  alloc_page(cudaStream_t stream);
    bool evict_one_radix_leaf();
    void touch_morris_lfu(RadixNode& node);

    static size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

    int        total_pages_      = 0;
    size_t     bytes_per_page_   = 0;
    KvDType    kv_dtype_         = KvDType::FP8;
    GpuBuf     pool_buf_;
    LayerBases layers_[kQsaLayers];

    // Device mirror of LayerBases[kQsaLayers] for 1-launch CoW across all 10 layers
    GpuBuf     d_layers_;

    std::vector<int32_t> free_pages_;
    std::vector<int32_t> refcnt_;

    // Arena-allocated Radix tree (root = node 0, unused placeholder with parent=-1)
    std::vector<RadixNode> nodes_;
    std::vector<int>       free_nodes_;
    int                    live_radix_nodes_ = 0;
    uint64_t               lru_clock_ = 1;
    uint64_t               rng_state_ = 0x9e3779b97f4a7c15ull;
};

} // namespace pico
