#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct GPT2BPE {
    static constexpr int EOS = 50256;
    std::string_view raw[50257];
    uint16_t byte_id[256]{};
    const unsigned char *types = nullptr;
    std::unordered_map<unsigned, int> merge;

    void init(const unsigned char *p) {
        types = p;
        p += 0x110000;
        for (int i = 0; i <= EOS; ++i) {
            int n = *p++;
            raw[i] = std::string_view(reinterpret_cast<const char *>(p), n);
            if (n == 1) byte_id[*p] = uint16_t(i);
            p += n;
        }
        merge.reserve(65536);
        for (int i = 0; i < 50000; ++i, p += 4) {
            unsigned pair = 0;
            std::memcpy(&pair, p, 4);
            merge[pair] = 256 + i;
        }
    }

    void piece(std::string_view s, std::vector<int> &out) const {
        size_t a = out.size();
        for (unsigned char c : s) out.push_back(byte_id[c]);
        for (;;) {
            int best = EOS;
            size_t k = a;
            for (size_t j = a; j + 1 < out.size(); ++j) {
                auto it = merge.find(unsigned(out[j]) + (unsigned(out[j + 1]) << 16));
                if (it != merge.end() && it->second < best) {
                    best = it->second;
                    k = j;
                }
            }
            if (best == EOS) return;
            out[k] = best;
            out.erase(out.begin() + long(k + 1));
        }
    }

    static int cp(std::string_view s, size_t &i) {
        unsigned c = static_cast<unsigned char>(s[i++]);
        if (c < 128) return int(c);
        int n = (c >= 240 ? 3 : c >= 224 ? 2 : 1);
        c &= 127u >> (n + 1);
        for (; n-- > 0;) {
            if (i == s.size() || (s[i] & 192) != 128)
                throw std::runtime_error("invalid utf-8");
            c = c * 64 + (s[i++] & 63);
        }
        if (c >= 0x110000) throw std::runtime_error("invalid utf-8");
        return int(c);
    }

    std::vector<int> encode(std::string_view s) const {
        std::vector<int> out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size();) {
            if (s.substr(i, 13) == "<|endoftext|>") {
                out.push_back(EOS);
                i += 13;
                continue;
            }
            if (s[i] == '\'') {
                int n = 0;
                for (std::string_view y : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})
                    if (s.substr(i, y.size()) == y) n = int(y.size());
                if (n) {
                    piece(s.substr(i, size_t(n)), out);
                    i += size_t(n);
                    continue;
                }
            }
            size_t j = i;
            int c = cp(s, j);
            int g = types[c];
            if (c == 32 && j < s.size() && s.substr(j, 13) != "<|endoftext|>") {
                size_t k = j;
                int h = types[cp(s, k)];
                if (h != 3) {
                    g = h;
                    j = k;
                }
            }
            size_t prev = i;
            while (j < s.size() && s.substr(j, 13) != "<|endoftext|>") {
                size_t k = j;
                if (types[cp(s, k)] != g) break;
                prev = j;
                j = k;
            }
            if (g == 3 && j < s.size() && prev > i && s.substr(j, 13) != "<|endoftext|>")
                j = prev;
            piece(s.substr(i, j - i), out);
            i = j;
        }
        return out;
    }

    std::string decode(const std::vector<int> &ids) const {
        std::string s;
        for (int id : ids)
            if (id >= 0 && id < EOS) s.append(raw[id]);
        return s;
    }
};
