#pragma once

// LLAMA_MOE_PREWARM table, written by tools/moe/hotness.py (docs/les/hip-expert-slots.md).
//
// One line per layer from 0 with expert ids, most used first, separated by commas or blanks.
// '#' starts a comment; empty and comment-only lines do not count as layers. hotness.py also
// writes each layer's use counts into the line's comment:
//
//   3,17,5  # L0 uses=400 counts=120,80,40
//
// `counts` holds the uses of each listed id, `uses` all routed uses of the layer in the profile
// (more than the sum of the counts when --top dropped ids). Builds before the counts stop at the
// '#', so they read the same ids from a table with counts. Only the per-layer VRAM split
// (LLAMA_MOE_VRAM_LAYER_SPLIT) uses the counts.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct les_prewarm_layer {
    std::vector<int32_t>  ids;    // ids in [0, n_expert), table order
    std::vector<uint64_t> counts; // uses of each id, or empty when the line has no valid counts
    uint64_t              uses = 0;
};

// Parses one table line; returns false for a line that is not a layer (empty or comment only).
inline bool les_parse_prewarm_line(const char * p, int32_t n_expert, les_prewarm_layer & out) {
    out = les_prewarm_layer();
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') {
        return false;
    }
    // Ids: the format older builds read (prewarm_init before the counts).
    std::vector<uint8_t> valid;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') {
            ++p;
        }
        if (!*p || *p == '\n' || *p == '\r' || *p == '#') {
            break;
        }
        char * end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) {
            ++p;
            continue;
        }
        valid.push_back(v >= 0 && v < n_expert);
        if (valid.back()) {
            out.ids.push_back((int32_t) v);
        }
        p = end;
    }
    if (*p != '#') {
        return true;
    }
    // Counts in the comment: one per id token, including ids outside the model's range.
    const char * comment = p;
    std::vector<uint64_t> counts;
    bool counts_ok = false;
    if (const char * c = std::strstr(comment, "counts=")) {
        c += 7;
        counts_ok = true;
        while (*c >= '0' && *c <= '9') {
            char * end = nullptr;
            counts.push_back(std::strtoull(c, &end, 10));
            c = end;
            if (*c != ',') {
                break;
            }
            ++c;
        }
        counts_ok = counts.size() == valid.size() && (*c == '\0' || *c == ' ' || *c == '\t' || *c == '\r' || *c == '\n');
    }
    if (!counts_ok) {
        return true;
    }
    uint64_t sum = 0;
    for (size_t i = 0; i < valid.size(); ++i) {
        sum += counts[i];
        if (valid[i]) {
            out.counts.push_back(counts[i]);
        }
    }
    out.uses = sum;
    if (const char * u = std::strstr(comment, "uses=")) {
        out.uses = std::max<uint64_t>(sum, std::strtoull(u + 5, nullptr, 10));
    }
    return true;
}

// Reads up to `max_layers` layer lines. Returns false when the file cannot be opened.
inline bool les_read_prewarm_table(const char * path, size_t max_layers, int32_t n_expert,
                                   std::vector<les_prewarm_layer> & out) {
    out.clear();
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return false;
    }
    std::string line;
    les_prewarm_layer layer;
    while (out.size() < max_layers && std::getline(input, line)) {
        if (les_parse_prewarm_line(line.c_str(), n_expert, layer)) {
            out.push_back(std::move(layer));
        }
    }
    return true;
}
