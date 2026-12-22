#pragma once
// Dual-Thor 2.5GbE PP=2 Persistent Low-Latency TCP RPC Transport (TCP_NODELAY + 16 MiB Socket Buffers)

#include "common.cuh"

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

namespace pico {

constexpr uint32_t kPpMagic = 0x50333850u; // "P38P"

enum class PpCmd : uint32_t {
    HANDSHAKE    = 1,
    SLOT_OP      = 2,
    FWD_SINGLE   = 3,
    FWD_BATCH    = 4,
    COMMIT_BATCH = 5,
    FWD_VARLEN   = 6,
    L2_OP        = 7,
    SHUTDOWN     = 99,
};

enum class PpSlotSubOp : uint32_t {
    RESET_SLOT       = 1,
    CLEAR_ALL_CACHES = 2,
    SAVE_CKPT        = 3,
    RESTORE_CKPT     = 4,
    CLONE_CKPT       = 5,
    FLUSH_GDN_DEFER  = 6,
};

enum class PpL2SubOp : uint32_t {
    INIT         = 1,
    SAVE_EVICTED = 2,
    RESTORE      = 3,
    CLEAR        = 4,
    SHUTDOWN_L2  = 5,
};

struct PpMsgHdr {
    uint32_t magic = kPpMagic;
    uint32_t cmd   = 0;
};

struct PpHandshakeReq {
    int32_t max_slots   = 0;
    int32_t max_context = 0;
    int32_t kv_dtype    = 0; // 0=FP8, 1=BF16
    int32_t split_layer = 24;
};

struct PpHandshakeAck {
    uint32_t magic = kPpMagic;
    int32_t  ok    = 0;
    int32_t  layer_begin = 0;
    int32_t  layer_end   = 24;
};

struct PpSlotOpPkt {
    uint32_t sub_op        = 0;
    int32_t  slot_id       = 0;
    int32_t  src_slot_id   = 0;
    int32_t  ckpt_idx      = 0;
    int32_t  pos           = 0;
    int32_t  is_sticky_sys = 0;
    int32_t  prev_tok0     = kEosTokenId;
    int32_t  prev_tok1     = kEosTokenId;
    int32_t  mrope_delta   = 0;
};

struct PpL2OpPkt {
    uint32_t sub_op          = 0;
    int32_t  slot_id         = 0;
    int32_t  ck_idx          = 0;
    int32_t  min_tokens      = 0;
    int32_t  kv_dtype        = 0;
    int32_t  pos             = 0;
    uint64_t ram_cache_bytes = 0;
    uint64_t pin_hash        = 0;
    uint64_t full_hash64     = 0;
};

struct PpFwdSingleReq {
    int32_t slot_id       = 0;
    int32_t T             = 0;
    int32_t pos_start     = 0;
    int32_t update_state  = 0;
    int32_t capture_aux   = 0;
    int32_t aux_start     = 0;
    int32_t prev_tok0     = kEosTokenId;
    int32_t prev_tok1     = kEosTokenId;
    int32_t mrope_delta   = 0;
    int32_t has_mrope_pos = 0; // if 1: followed by 3 * T int32_t (T, H, W positions for [pos_start..pos_start+T))
    int32_t n_vis_spans   = 0; // followed by n_vis_spans * (PpVisSpanHdr + BF16 data)
    int32_t save_anchor_ckpt = -1; // if >= 0: inline GPU-only anchor checkpoint right after this sub-chunk (0 pipeline drain!)
    // Followed immediately by:
    //   1) int32_t tokens[T]
    //   2) if has_mrope_pos: int32_t mrope_pos3_slice[3 * T]
    //   3) for each vis span: PpVisSpanHdr + uint16_t emb[n_toks * kHidden]
};

struct PpVisSpanHdr {
    int32_t local_off = 0; // token offset inside [0..T)
    int32_t n_toks    = 0; // merged visual tokens in this span
};

struct PpFwdBatchReq {
    int32_t B            = 0;
    int32_t blk          = 0;
    int32_t is_tree      = 0;
    int32_t update_state = 0;
    int32_t defer_gdn    = 0;
    int32_t capture_aux  = 0;
    int32_t slot_ids[kMaxSlots]       = {};
    int32_t pos_start[kMaxSlots]      = {};
    int32_t rope_delta[kMaxSlots]     = {};
    int32_t gdn_pending[kMaxSlots]    = {};
    int32_t prev_tokens[kMaxSlots][2] = {};
    int8_t  tree_parent[kMaxSlots][kMaxTreeNodes] = {};
    uint8_t tree_depth[kMaxSlots][kMaxTreeNodes]  = {};
    // Followed immediately by int32_t tokens_flat[B * blk]
};

struct PpCommitBatchReq {
    int32_t B          = 0;
    int32_t verify_blk = 0;
    int32_t is_tree    = 0;
    int32_t slot_ids[kMaxSlots]   = {};
    int32_t pos_starts[kMaxSlots] = {};
    int32_t n_commits[kMaxSlots]  = {};
    uint8_t commit_paths[kMaxSlots][kMaxTreeNodes] = {};
};

struct PpVarlenPfWire {
    int32_t slot_id       = -1;
    int32_t tok_off       = 0;
    int32_t len           = 0;
    int32_t pos_start     = 0;
    int32_t need_aux      = 0;
    int32_t aux_sub_beg   = 0;
    int32_t aux_out_off   = 0;
    int32_t prev_tok0     = kEosTokenId;
    int32_t prev_tok1     = kEosTokenId;
    int32_t mrope_delta   = 0;
    int32_t has_mrope_pos = 0;
    int32_t n_vis_spans   = 0;
};

struct PpFwdVarlenReq {
    int32_t B_dec            = 0;
    int32_t blk_dec          = 0;
    int32_t dec_update_state = 0;
    int32_t dec_is_tree      = 0;
    int32_t n_pf             = 0;
    int32_t T_tot            = 0;
    int32_t total_aux_rows   = 0;
    int32_t dec_slot_ids[kMaxSlots]       = {};
    int32_t dec_pos_start[kMaxSlots]      = {};
    int32_t dec_rope_delta[kMaxSlots]     = {};
    int32_t dec_gdn_pending[kMaxSlots]    = {};
    int32_t dec_prev_tokens[kMaxSlots][2] = {};
    int8_t  dec_tree_parent[kMaxSlots][kMaxTreeNodes] = {};
    uint8_t dec_tree_depth[kMaxSlots][kMaxTreeNodes]  = {};
    PpVarlenPfWire pf[kMaxSlots] = {};
    // Followed immediately by:
    //   1) int32_t all_tokens[T_tot]
    //   2) for each pf[i]:
    //        if has_mrope_pos: int32_t mrope_slice[3 * pf[i].len]
    //        for each vis_span: PpVisSpanHdr + uint16_t emb[n_toks * kHidden]
};

inline void pp_tune_socket(int fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef TCP_QUICKACK
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    int buf_sz = 16 * 1024 * 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
}

inline bool pp_write_full(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t rem = len;
    while (rem > 0) {
        ssize_t w = ::send(fd, p, rem,
#ifdef MSG_NOSIGNAL
                           MSG_NOSIGNAL
#else
                           0
#endif
        );
        if (w > 0) {
            p   += (size_t)w;
            rem -= (size_t)w;
        } else if (w < 0 && errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

inline bool pp_read_full(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t rem = len;
    while (rem > 0) {
        ssize_t r = ::recv(fd, p, rem, MSG_WAITALL);
        if (r > 0) {
            p   += (size_t)r;
            rem -= (size_t)r;
        } else if (r == 0) {
            return false;
        } else if (errno == EINTR) {
            continue;
        } else {
            return false;
        }
    }
#ifdef TCP_QUICKACK
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
    return true;
}

inline int pp_connect_retry(const std::string& host, int port, int timeout_sec, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    int attempt = 0;
    while (true) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            err = std::string("pp socket() failed: ") + std::strerror(errno);
            return -1;
        }
        pp_tune_socket(fd);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons((uint16_t)port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            err = "invalid Stage A IPv4 address: " + host;
            return -1;
        }
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            pp_tune_socket(fd);
            return fd;
        }
        int saved_err = errno;
        ::close(fd);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= (double)timeout_sec) {
            err = "failed connecting to Stage A " + host + ":" + std::to_string(port) +
                  " after " + std::to_string(timeout_sec) + "s: " + std::strerror(saved_err);
            return -1;
        }
        if (attempt == 0 || (attempt % 20) == 0) {
            fprintf(stderr, "[pp-stage-b] Waiting for Stage A at %s:%d (%s)...\n",
                    host.c_str(), port, std::strerror(saved_err));
        }
        ++attempt;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
}

inline int pp_listen_tcp(const std::string& bind_host, int port, std::string& err) {
    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        err = std::string("pp listen socket() failed: ") + std::strerror(errno);
        return -1;
    }
    int one = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (bind_host.empty() || bind_host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1) {
        ::close(sfd);
        err = "invalid bind IPv4 address: " + bind_host;
        return -1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        err = "pp bind(" + bind_host + ":" + std::to_string(port) + ") failed: " + std::strerror(errno);
        ::close(sfd);
        return -1;
    }
    if (::listen(sfd, 4) < 0) {
        err = std::string("pp listen() failed: ") + std::strerror(errno);
        ::close(sfd);
        return -1;
    }
    return sfd;
}

} // namespace pico
