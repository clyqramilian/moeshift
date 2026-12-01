#include "substring-constraint.h"

#include "common.h"
#include "log.h"

#include "ggml.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>

//
// common_substring_index: suffix automaton with per-state edge lists
//

common_substring_index::common_substring_index(std::string_view text) {
    len.reserve(2 * text.size() + 1);
    link.reserve(2 * text.size() + 1);
    head.reserve(2 * text.size() + 1);
    edges.reserve(3 * text.size() + 1);

    add_state(0);
    int32_t last = ROOT;
    for (const char ch : text) {
        const uint8_t c = (uint8_t) ch;
        const int32_t cur = add_state(len[last] + 1);
        int32_t p = last;
        while (p != NONE && next(p, c) == NONE) {
            set_edge(p, c, cur);
            p = link[p];
        }
        if (p == NONE) {
            link[cur] = ROOT;
        } else {
            const int32_t q = next(p, c);
            if (len[p] + 1 == len[q]) {
                link[cur] = q;
            } else {
                const int32_t clone = add_state(len[p] + 1);
                for (int32_t e = head[q]; e != NONE; e = edges[e].next) {
                    const edge copy = edges[e]; // set_edge may reallocate edges
                    set_edge(clone, copy.c, copy.to);
                }
                link[clone] = link[q];
                while (p != NONE && next(p, c) == q) {
                    set_edge(p, c, clone);
                    p = link[p];
                }
                link[q]   = clone;
                link[cur] = clone;
            }
        }
        last = cur;
    }
}

int32_t common_substring_index::add_state(int32_t length) {
    len.push_back(length);
    link.push_back(NONE);
    head.push_back(NONE);
    return (int32_t) len.size() - 1;
}

void common_substring_index::set_edge(int32_t state, uint8_t c, int32_t to) {
    for (int32_t e = head[state]; e != NONE; e = edges[e].next) {
        if (edges[e].c == c) {
            edges[e].to = to;
            return;
        }
    }
    edges.push_back({to, head[state], c});
    head[state] = (int32_t) edges.size() - 1;
}

int32_t common_substring_index::next(int32_t state, uint8_t c) const {
    for (int32_t e = head[state]; e != NONE; e = edges[e].next) {
        if (edges[e].c == c) {
            return edges[e].to;
        }
    }
    return NONE;
}

bool common_substring_index::contains(std::string_view s) const {
    int32_t state = ROOT;
    for (const char ch : s) {
        state = next(state, (uint8_t) ch);
        if (state == NONE) {
            return false;
        }
    }
    return true;
}

bool common_substring_index::can_append(int32_t state, uint32_t lo, uint32_t hi) const {
    return lo <= hi && can_append_utf8(state, 0, 0, 0, lo, hi);
}

// depth-first over the edges of the automaton, keeping only byte prefixes of
// UTF-8 sequences that can still encode a code point in [lo, hi]
bool common_substring_index::can_append_utf8(int32_t state, int depth, int length, uint32_t acc, uint32_t lo, uint32_t hi) const {
    static const uint32_t min_cp[5] = { 0, 0, 0x80, 0x800, 0x10000 };
    static const uint32_t max_cp[5] = { 0, 0x7F, 0x7FF, 0xFFFF, 0x10FFFF };
    if (depth > 0 && depth == length) {
        return true;
    }
    for (int32_t e = head[state]; e != NONE; e = edges[e].next) {
        const uint8_t c = edges[e].c;
        int len = length;
        uint32_t a;
        if (depth == 0) {
            if      (c < 0x80)           { len = 1; a = c; }
            else if ((c & 0xE0) == 0xC0) { len = 2; a = c & 0x1F; }
            else if ((c & 0xF0) == 0xE0) { len = 3; a = c & 0x0F; }
            else if ((c & 0xF8) == 0xF0) { len = 4; a = c & 0x07; }
            else continue;
        } else {
            if ((c & 0xC0) != 0x80) continue;
            a = (acc << 6) | (c & 0x3F);
        }
        const int rest = 6 * (len - depth - 1);
        const uint32_t cp_lo = std::max(a << rest, min_cp[len]);
        const uint32_t cp_hi = std::min((a << rest) | ((1u << rest) - 1), max_cp[len]);
        if (std::max(cp_lo, lo) <= std::min(cp_hi, hi) && can_append_utf8(edges[e].to, depth + 1, len, a, lo, hi)) {
            return true;
        }
    }
    return false;
}

//
// common_substring_tracker
//

static constexpr std::string_view XML_CLOSE = "</parameter>";
static constexpr size_t SCAN_LIMIT = 16384; // bytes of a call kept while looking for the arguments
static constexpr size_t SCAN_KEEP  = 1024;

static bool is_space(uint8_t c) {
    return std::isspace(c) != 0;
}

static int hex_value(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static std::string_view trim_space(std::string_view s) {
    while (!s.empty() && is_space((uint8_t) s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space((uint8_t) s.back()))  s.remove_suffix(1);
    return s;
}

// Position after the opening quote of the value of "key": "..." in buf, or npos
// when there is none yet. Keys inside JSON strings (escaped quotes) are ignored.
static size_t find_json_value(const std::string & buf, const std::string & key) {
    const std::string quoted = "\"" + key + "\"";
    for (size_t pos = buf.find(quoted); pos != std::string::npos; pos = buf.find(quoted, pos + 1)) {
        if (pos > 0 && buf[pos - 1] == '\\') {
            continue;
        }
        size_t i = pos + quoted.size();
        while (i < buf.size() && is_space((uint8_t) buf[i])) i++;
        if (i < buf.size() && buf[i] == ':') {
            i++;
            while (i < buf.size() && is_space((uint8_t) buf[i])) i++;
            if (i < buf.size() && buf[i] == '"') {
                return i + 1;
            }
        }
    }
    return std::string::npos;
}

// End (exclusive, after the closing quote) of a JSON string whose content starts at begin, or npos
static size_t find_json_string_end(const std::string & buf, size_t begin) {
    for (size_t i = begin; i < buf.size(); i++) {
        if (buf[i] == '\\') {
            i++;
        } else if (buf[i] == '"') {
            return i + 1;
        }
    }
    return std::string::npos;
}

common_substring_tracker::common_substring_tracker(std::shared_ptr<const common_substring_constraint_params> params)
    : params(std::move(params)) {}

const std::string * common_substring_tracker::find_file(const std::string & p) const {
    const auto & files = params->files;
    auto it = files.find(p);
    if (it != files.end()) {
        return &it->first;
    }
    std::string rel = p;
    while (rel.rfind("./", 0) == 0) {
        rel.erase(0, 2);
    }
    if (rel.empty() || rel[0] == '/') {
        return nullptr;
    }
    // a relative path matches the one file whose path ends with "/<path>"
    const std::string suffix = "/" + rel;
    const std::string * match = nullptr;
    for (const auto & [key, contents] : files) {
        if (key.size() > suffix.size() && key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0) {
            if (match) {
                return nullptr; // ambiguous
            }
            match = &key;
        }
    }
    return match;
}

void common_substring_tracker::abandon() {
    if (mode != MODE_SCAN) {
        LOG_WRN("substring-constraint: no allowed token, leaving \"%s\" of %s unconstrained\n",
                params->text_arg.c_str(), path.c_str());
    }
    mode    = MODE_SCAN;
    pending = false;
    buf.clear();
}

const common_substring_index * common_substring_tracker::index_for(const std::string & p) {
    auto it = indexes.find(p);
    if (it == indexes.end()) {
        const int64_t t_start = ggml_time_us();
        const auto & contents = params->files.at(p);
        it = indexes.emplace(p, std::make_shared<common_substring_index>(contents)).first;
        LOG_DBG("substring-constraint: indexed %s (%zu bytes) in %.2f ms\n",
                p.c_str(), contents.size(), (ggml_time_us() - t_start) / 1000.0);
    }
    return it->second.get();
}

common_substring_tracker::value_state common_substring_tracker::start_value(mode_t m, const common_substring_index * index) {
    value_state v;
    v.mode    = m;
    v.index   = index;
    v.hyps[0] = { common_substring_index::ROOT, PH_TEXT, 0 };
    v.n_hyps  = 1;
    return v;
}

void common_substring_tracker::scan() {
    static const char * openers[] = { "<function=", "<tool_call>", "\"name\"" };

    while (mode == MODE_SCAN) {
        // a new call forgets the file of the previous one
        size_t opener_end = std::string::npos;
        for (const char * o : openers) {
            const size_t pos = buf.rfind(o);
            if (pos != std::string::npos) {
                const size_t end = pos + strlen(o);
                if (opener_end == std::string::npos || end > opener_end) {
                    opener_end = end;
                }
            }
        }
        if (opener_end != std::string::npos) {
            buf.erase(0, opener_end);
            have_path = false;
            path.clear();
        }

        const std::string xml_path = "<parameter=" + params->path_arg + ">";
        const std::string xml_text = "<parameter=" + params->text_arg + ">";

        if (!have_path) {
            size_t end = std::string::npos;
            std::string value_str;
            const size_t xml_pos = buf.find(xml_path);
            if (xml_pos != std::string::npos) {
                const size_t begin = xml_pos + xml_path.size();
                const size_t close = buf.find(XML_CLOSE, begin);
                if (close != std::string::npos) {
                    value_str = std::string(trim_space(std::string_view(buf).substr(begin, close - begin)));
                    end = close + XML_CLOSE.size();
                }
            } else {
                const size_t begin = find_json_value(buf, params->path_arg);
                if (begin != std::string::npos) {
                    const size_t str_end = find_json_string_end(buf, begin);
                    if (str_end != std::string::npos) {
                        const auto parsed = nlohmann::json::parse(buf.substr(begin - 1, str_end - begin + 1), nullptr, false);
                        if (parsed.is_string()) {
                            value_str = parsed.get<std::string>();
                        }
                        end = str_end;
                    }
                }
            }
            if (end != std::string::npos) {
                const std::string * file = find_file(value_str);
                path = file ? *file : std::string();
                have_path = true;
                buf.erase(0, end);
                if (!file) {
                    LOG_DBG("substring-constraint: no contents for path \"%s\"\n", value_str.c_str());
                }
                continue;
            }
        }

        size_t value_begin = std::string::npos;
        mode_t value_mode  = MODE_SCAN;
        const size_t xml_pos = buf.find(xml_text);
        if (xml_pos != std::string::npos) {
            value_begin = xml_pos + xml_text.size();
            value_mode  = MODE_XML;
        } else {
            value_begin = find_json_value(buf, params->text_arg);
            value_mode  = MODE_JSON;
        }
        if (value_begin != std::string::npos) {
            const std::string rest = buf.substr(value_begin);
            buf.clear();
            if (have_path && !path.empty()) {
                mode  = value_mode;
                value = start_value(value_mode, index_for(path));
                LOG_DBG("substring-constraint: constraining \"%s\" to %s\n", params->text_arg.c_str(), path.c_str());
                consume(rest); // scans again if the value closes within rest
                return;
            }
            // file unknown (not sent, or the text argument came first): leave the value unconstrained
            buf = rest;
            have_path = false;
            path.clear();
            // skip past the marker so it is not found again
            break;
        }

        if (buf.size() > SCAN_LIMIT) {
            buf.erase(0, buf.size() - SCAN_KEEP);
        }
        break;
    }
}

void common_substring_tracker::accept(std::string_view piece) {
    consume(piece);
    update_pending();
}

void common_substring_tracker::consume(std::string_view piece) {
    if (mode == MODE_SCAN) {
        buf.append(piece);
        scan();
        return;
    }

    for (size_t i = 0; i < piece.size(); i++) {
        const uint8_t c = (uint8_t) piece[i];
        const bool ok = mode == MODE_XML ? feed_byte_xml(value, c) : feed_byte_json(value, c);
        if (!ok) {
            // only reachable when the constraint was bypassed (e.g. a value that
            // started inside the token that completed the argument name)
            LOG_DBG("substring-constraint: \"%s\" left %s, unconstrained from here\n",
                    params->text_arg.c_str(), path.c_str());
            mode = MODE_SCAN;
            buf.clear();
            return;
        }
        if (value.done) {
            completed++;
            LOG_DBG("substring-constraint: \"%s\" closed as a substring of %s\n", params->text_arg.c_str(), path.c_str());
            mode = MODE_SCAN;
            buf.assign(piece.substr(i + 1));
            scan();
            return;
        }
    }
}

// Is buf at a partial "<parameter=NAME>" or "\"NAME\" :" of a call whose file is known?
// Then a single token can complete the name and start the value, before the
// value is constrained, so allows() checks those pieces against a new value.
void common_substring_tracker::update_pending() {
    pending = false;
    if (mode != MODE_SCAN || !have_path || path.empty() || buf.empty()) {
        return;
    }
    auto ends_with_prefix = [&](const std::string & marker, size_t max_len) {
        for (size_t k = std::min(max_len, buf.size()); k > 0; k--) {
            if (buf.compare(buf.size() - k, k, marker, 0, k) == 0) {
                return true;
            }
        }
        return false;
    };
    const std::string xml  = "<parameter=" + params->text_arg + ">";
    const std::string json = "\"" + params->text_arg + "\"";
    pending = ends_with_prefix(xml, xml.size() - 1) || ends_with_prefix(json, json.size());
    if (!pending) {
        // "NAME" followed by whitespace and at most a colon
        const size_t pos = buf.rfind(json);
        if (pos != std::string::npos) {
            size_t i = pos + json.size();
            while (i < buf.size() && is_space((uint8_t) buf[i])) i++;
            if (i < buf.size() && buf[i] == ':') i++;
            while (i < buf.size() && is_space((uint8_t) buf[i])) i++;
            pending = i == buf.size();
        }
    }
    if (pending) {
        index_for(path);
        pending_tail = buf.substr(buf.size() - std::min<size_t>(buf.size(), xml.size() + 64));
    }
}

bool common_substring_tracker::allows(std::string_view piece) const {
    if (mode == MODE_SCAN) {
        if (!pending) {
            return true;
        }
        const std::string s = pending_tail + std::string(piece);
        const std::string xml = "<parameter=" + params->text_arg + ">";
        mode_t m = MODE_XML;
        size_t begin = s.find(xml);
        if (begin != std::string::npos) {
            begin += xml.size();
        } else {
            m     = MODE_JSON;
            begin = find_json_value(s, params->text_arg);
        }
        if (begin == std::string::npos) {
            return true; // the name is not complete yet
        }
        value_state v = start_value(m, indexes.at(path).get());
        return feed(v, std::string_view(s).substr(begin));
    }
    if (piece.empty()) {
        return false;
    }
    value_state v = value;
    return feed(v, piece);
}

bool common_substring_tracker::feed(value_state & v, std::string_view bytes) {
    for (const char ch : bytes) {
        if (v.done) {
            return true; // the rest of the token is outside the value
        }
        const bool ok = v.mode == MODE_XML ? feed_byte_xml(v, (uint8_t) ch) : feed_byte_json(v, (uint8_t) ch);
        if (!ok) {
            return false;
        }
    }
    return true;
}

// XML parameter values: the parser drops one leading and one trailing whitespace
// character and ends the value at </parameter>. The hypotheses track whether the
// last bytes are still text, the optional trailing whitespace or the closing tag.
bool common_substring_tracker::feed_byte_xml(value_state & v, uint8_t c) {
    if (!v.started) {
        v.started = true;
        if (is_space(c)) {
            return true;
        }
    }

    hyp out[4];
    uint8_t n = 0;
    int close_pos = -1;
    for (uint8_t i = 0; i < v.n_hyps; i++) {
        const hyp & h = v.hyps[i];
        switch (h.phase) {
            case PH_TEXT:
            {
                const int32_t s = v.index->next(h.state, c);
                if (s != common_substring_index::NONE) {
                    out[n++] = { s, PH_TEXT, 0 };
                }
                if (is_space(c)) {
                    out[n++] = { h.state, PH_TRAIL_WS, 0 };
                }
                if (c == (uint8_t) XML_CLOSE[0]) {
                    close_pos = 1;
                }
                break;
            }
            case PH_TRAIL_WS:
                if (c == (uint8_t) XML_CLOSE[0]) {
                    close_pos = 1;
                }
                break;
            case PH_CLOSE:
                if (c == (uint8_t) XML_CLOSE[h.pos]) {
                    if (h.pos + 1u == XML_CLOSE.size()) {
                        v.done = true;
                        return true;
                    }
                    close_pos = std::max(close_pos, h.pos + 1);
                }
                break;
        }
    }
    if (close_pos > 0) {
        out[n++] = { common_substring_index::NONE, PH_CLOSE, (uint8_t) close_pos };
    }
    for (uint8_t i = 0; i < n; i++) {
        v.hyps[i] = out[i];
    }
    v.n_hyps = n;
    return n > 0;
}

bool common_substring_tracker::feed_text_byte(value_state & v, uint8_t c) {
    const int32_t s = v.index->next(v.hyps[0].state, c);
    if (s == common_substring_index::NONE) {
        return false;
    }
    v.hyps[0].state = s;
    return true;
}

// Can the escape in progress still decode to text that continues the value?
// Without this a model could start e.g. a surrogate pair that no character
// of the file completes, and no token would be allowed afterwards.
bool common_substring_tracker::escape_feasible(const value_state & v) {
    const auto * index = v.index;
    const int32_t state = v.hyps[0].state;
    const uint32_t span = v.jdec == J_HEX || v.jdec == J_LOW_HEX ? (1u << (4 * (4 - v.n_hex))) - 1 : 0xFFFF;
    const uint32_t lo   = v.jdec == J_HEX || v.jdec == J_LOW_HEX ? v.cp << (4 * (4 - v.n_hex)) : 0;
    switch (v.jdec) {
        case J_NORMAL:
            return true;
        case J_ESC:
            for (const uint8_t c : { '"', '\\', '/', '\b', '\f', '\n', '\r', '\t' }) {
                if (index->next(state, c) != common_substring_index::NONE) {
                    return true;
                }
            }
            [[fallthrough]];
        case J_HEX:
        {
            // a BMP character, or a high surrogate starting a supplementary one
            const uint32_t hi = lo + span;
            if (index->can_append(state, lo, std::min(hi, 0xD7FFu)) || index->can_append(state, std::max(lo, 0xE000u), hi)) {
                return true;
            }
            const uint32_t h_lo = std::max(lo, 0xD800u);
            const uint32_t h_hi = std::min(hi, 0xDBFFu);
            return h_lo <= h_hi && index->can_append(state, 0x10000 + ((h_lo - 0xD800) << 10), 0x10000 + ((h_hi - 0xD800) << 10) + 0x3FF);
        }
        case J_LOW_BSLASH:
        case J_LOW_U:
        case J_LOW_HEX:
        {
            uint32_t l_lo = std::max(lo, 0xDC00u);
            uint32_t l_hi = std::min(lo + span, 0xDFFFu);
            if (v.jdec != J_LOW_HEX) {
                l_lo = 0xDC00;
                l_hi = 0xDFFF;
            }
            const uint32_t base = 0x10000 + ((v.high - 0xD800) << 10);
            return l_lo <= l_hi && index->can_append(state, base + (l_lo - 0xDC00), base + (l_hi - 0xDC00));
        }
    }
    return false;
}

// JSON string values: decode escapes, end at the closing quote
bool common_substring_tracker::feed_byte_json(value_state & v, uint8_t c) {
    return decode_byte_json(v, c) && escape_feasible(v);
}

bool common_substring_tracker::decode_byte_json(value_state & v, uint8_t c) {
    auto emit = [&](uint32_t cp) {
        char out[4];
        size_t n;
        if (cp < 0x80) {
            out[0] = (char) cp; n = 1;
        } else if (cp < 0x800) {
            out[0] = (char) (0xC0 | (cp >> 6));
            out[1] = (char) (0x80 | (cp & 0x3F)); n = 2;
        } else if (cp < 0x10000) {
            out[0] = (char) (0xE0 | (cp >> 12));
            out[1] = (char) (0x80 | ((cp >> 6) & 0x3F));
            out[2] = (char) (0x80 | (cp & 0x3F)); n = 3;
        } else {
            out[0] = (char) (0xF0 | (cp >> 18));
            out[1] = (char) (0x80 | ((cp >> 12) & 0x3F));
            out[2] = (char) (0x80 | ((cp >> 6) & 0x3F));
            out[3] = (char) (0x80 | (cp & 0x3F)); n = 4;
        }
        for (size_t i = 0; i < n; i++) {
            if (!feed_text_byte(v, (uint8_t) out[i])) {
                return false;
            }
        }
        return true;
    };

    switch (v.jdec) {
        case J_NORMAL:
            if (c == '"') {
                v.done = true;
                return true;
            }
            if (c == '\\') {
                v.jdec = J_ESC;
                return true;
            }
            return feed_text_byte(v, c);
        case J_ESC:
        {
            v.jdec = J_NORMAL;
            switch (c) {
                case '"':  return feed_text_byte(v, '"');
                case '\\': return feed_text_byte(v, '\\');
                case '/':  return feed_text_byte(v, '/');
                case 'b':  return feed_text_byte(v, '\b');
                case 'f':  return feed_text_byte(v, '\f');
                case 'n':  return feed_text_byte(v, '\n');
                case 'r':  return feed_text_byte(v, '\r');
                case 't':  return feed_text_byte(v, '\t');
                case 'u':  v.jdec = J_HEX; v.n_hex = 0; v.cp = 0; return true;
                default:   return false;
            }
        }
        case J_HEX:
        case J_LOW_HEX:
        {
            const int d = hex_value(c);
            if (d < 0) {
                return false;
            }
            v.cp = (v.cp << 4) | (uint32_t) d;
            if (++v.n_hex < 4) {
                return true;
            }
            const bool low = v.cp >= 0xDC00 && v.cp <= 0xDFFF;
            if (v.jdec == J_LOW_HEX) {
                if (!low) {
                    return false;
                }
                v.jdec = J_NORMAL;
                return emit(0x10000 + ((v.high - 0xD800) << 10) + (v.cp - 0xDC00));
            }
            if (v.cp >= 0xD800 && v.cp <= 0xDBFF) {
                v.high = v.cp;
                v.jdec = J_LOW_BSLASH;
                return true;
            }
            if (low) {
                return false;
            }
            v.jdec = J_NORMAL;
            return emit(v.cp);
        }
        case J_LOW_BSLASH:
            if (c != '\\') {
                return false;
            }
            v.jdec = J_LOW_U;
            return true;
        case J_LOW_U:
            if (c != 'u') {
                return false;
            }
            v.jdec = J_LOW_HEX; v.n_hex = 0; v.cp = 0;
            return true;
    }
    return false;
}

//
// llama_sampler wrapper
//

struct common_substring_pieces {
    std::vector<std::string> piece; // token id -> text, special tokens rendered
};

struct common_substring_constraint_ctx {
    const llama_vocab * vocab;
    std::shared_ptr<const common_substring_constraint_params> params;
    common_substring_tracker tracker;
    std::shared_ptr<const common_substring_pieces> pieces; // built on first activation

    const std::string & piece(llama_token id) {
        if (!pieces) {
            const int64_t t_start = ggml_time_us();
            auto p = std::make_shared<common_substring_pieces>();
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            p->piece.resize(n_vocab);
            for (llama_token t = 0; t < n_vocab; t++) {
                p->piece[t] = common_token_to_piece(vocab, t, true);
            }
            pieces = std::move(p);
            LOG_DBG("substring-constraint: token pieces in %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        }
        static const std::string empty;
        return id >= 0 && (size_t) id < pieces->piece.size() ? pieces->piece[id] : empty;
    }
};

static const char * common_substring_constraint_name(const struct llama_sampler * /*smpl*/) {
    return "substring-constraint";
}

static void common_substring_constraint_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (common_substring_constraint_ctx *) smpl->ctx;
    if (ctx->pieces) {
        ctx->tracker.accept(ctx->piece(token));
    } else {
        ctx->tracker.accept(common_token_to_piece(ctx->vocab, token, true));
    }
}

static void common_substring_constraint_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (common_substring_constraint_ctx *) smpl->ctx;
    if (!ctx->tracker.needs_check()) {
        return;
    }

    // a piece is allowed only if its first byte is: check each first byte once
    bool first_ok[256];
    for (int b = 0; b < 256; b++) {
        const char c = (char) b;
        first_ok[b] = ctx->tracker.allows(std::string_view(&c, 1));
    }

    std::vector<uint8_t> keep(cur_p->size, 0);
    size_t n_keep = 0;
    for (size_t i = 0; i < cur_p->size; i++) {
        if (cur_p->data[i].logit == -INFINITY) {
            continue;
        }
        const std::string & p = ctx->piece(cur_p->data[i].id);
        if (!p.empty() && first_ok[(uint8_t) p[0]] && ctx->tracker.allows(p)) {
            keep[i] = 1;
            n_keep++;
        }
    }
    if (n_keep == 0) {
        ctx->tracker.abandon(); // fail open rather than stall the request
        return;
    }
    for (size_t i = 0; i < cur_p->size; i++) {
        if (!keep[i]) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
}

static void common_substring_constraint_reset(struct llama_sampler * smpl) {
    auto * ctx = (common_substring_constraint_ctx *) smpl->ctx;
    ctx->tracker = common_substring_tracker(ctx->params);
}

static struct llama_sampler * common_substring_constraint_clone(const struct llama_sampler * smpl);

static void common_substring_constraint_free(struct llama_sampler * smpl) {
    delete (common_substring_constraint_ctx *) smpl->ctx;
}

static struct llama_sampler_i common_substring_constraint_i = {
    /* .name              = */ common_substring_constraint_name,
    /* .accept            = */ common_substring_constraint_accept,
    /* .apply             = */ common_substring_constraint_apply,
    /* .reset             = */ common_substring_constraint_reset,
    /* .clone             = */ common_substring_constraint_clone,
    /* .free              = */ common_substring_constraint_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static struct llama_sampler * common_substring_constraint_clone(const struct llama_sampler * smpl) {
    const auto * ctx = (const common_substring_constraint_ctx *) smpl->ctx;
    return llama_sampler_init(&common_substring_constraint_i, new common_substring_constraint_ctx(*ctx));
}

struct llama_sampler * common_substring_constraint_init(
        const struct llama_vocab * vocab,
        std::shared_ptr<const common_substring_constraint_params> params) {
    common_substring_tracker tracker(params);
    return llama_sampler_init(&common_substring_constraint_i, new common_substring_constraint_ctx {
        /* .vocab   = */ vocab,
        /* .params  = */ std::move(params),
        /* .tracker = */ std::move(tracker),
        /* .pieces  = */ nullptr,
    });
}

bool common_substring_constraint_allows(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = (common_substring_constraint_ctx *) smpl->ctx;
    return !ctx->tracker.needs_check() || ctx->tracker.allows(ctx->piece(token));
}
