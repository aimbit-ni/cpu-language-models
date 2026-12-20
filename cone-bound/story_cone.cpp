// Standalone verifier and story generator for exact Cone-Bound LM-head pruning on Apple Silicon CPU.
//
// Compares full 50,257-row FP32 output projection ("ref") against exact geometric Cone-Bound + INT8
// residual-norm pruning ("cone") on the same unmodified GPT-Neo weights (TinyStories 1M, 3M, 8M, 33M).

#include "bpe.hpp"
#include "cone_head.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;

static uint64_t now_ns() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count());
}

struct Header {
    char magic[8];
    uint32_t V, D, L, T;
    uint64_t bpe_offset;
    char reserved[32];
};
static_assert(sizeof(Header) == 64, "Header must be 64 bytes");

static const char *BENCH_PROMPTS[24] = {
    "Once upon a time there was a little fox who",
    "A girl called Lucy had a new red kite. She took it to the park and",
    "One day, a little boy went to the zoo with his dad. He was very excited to see",
    "Jack had two apples. His friend had none, so Jack",
    "Lily found a small key under the old oak tree. She wondered what",
    "Tom wanted to bake a cake for his mom, so he went into the kitchen and",
    "There was a tiny bird that was afraid to fly. Every morning it looked down from",
    "Mia had a yellow umbrella. When the rain started falling, she",
    "Sam built a tall tower out of wooden blocks, but his puppy",
    "In a quiet pond lived a green frog named Hop. One sunny afternoon,",
    "Anna lost her favorite blue mitten in the snow. Her brother helped her",
    "Ben loved listening to his grandfather's stories about boats. One evening,",
    "A curious kitten climbed onto the windowsill and watched",
    "Emma planted three sunflower seeds in a small pot. Every day she",
    "Leo had a shiny red drum, and whenever he played it,",
    "Near the forest lived a kind rabbit who shared carrots with",
    "Max found a smooth white stone on the beach and put it",
    "Sara drew a big purple dragon on paper, and her teacher",
    "When the lights went out during the storm, little Tim",
    "Two squirrels raced up the pine tree to see who could reach",
    "Nora packed a sandwich and an apple for her picnic in",
    "A little train chugged up the steep hill, trying hard to",
    "Oliver saw a butterfly land right on his nose and",
    "Before bedtime, Clara brushed her teeth and asked her dad to",
};

static uint32_t hash_prompt(std::string_view s) {
    uint32_t h = 20261214u;
    for (unsigned char c : s) h = h * 16777619u ^ c;
    return h ? h : 1u;
}

static int sample_top12(const GPT2BPE &tok, TopKChoice<12> a, unsigned &seed,
                        const std::vector<int> &out, int start, float stop) {
    int n = int(out.size());
    auto last = tok.raw[out.back()];
    if (last.find_first_of(".!?\n") == std::string_view::npos)
        stop = -1e9f;
    else
        stop += std::min(6.f, .18f * std::max(n - start - 5, 0));
    if (last.find_first_of(".!?") != std::string_view::npos) {
        for (int i = 0; i < 12; ++i)
            if (a.ids[i] >= 0 && tok.raw[a.ids[i]] == "\n")
                a.values[i] += std::min(4.5f, .16f * std::max(n - start - 18, 0));
    }
    for (int i = 0; i < 12; ++i)
        if (a.ids[i] == GPT2BPE::EOS) a.values[i] = -1e8f;
    for (int j = 1; j < n; ++j) {
        if (out[j - 1] != out[n - 1]) continue;
        float cost = 1.05f;
        if (j > 1 && out[j - 2] == out[n - 2]) cost += 3.f;
        for (int i = 0; i < 12; ++i)
            if (a.ids[i] == out[j]) a.values[i] -= cost;
    }
    int worst = int(std::min_element(a.values, a.values + 12) - a.values);
    if (a.values[worst] < stop) {
        a.values[worst] = stop;
        a.ids[worst] = GPT2BPE::EOS;
    }
    float high = *std::max_element(a.values, a.values + 12);
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    float p[12], z = 0.f;
    for (int i = 0; i < 12; ++i) {
        p[i] = std::exp((a.values[i] - high) / .65f);
        z += p[i];
    }
    float target = float(seed >> 8) * 0x1p-24f * z;
    for (int i = 0; i < 12; ++i)
        if ((target -= p[i]) <= 0.f) return a.ids[i];
    return a.ids[11];
}

template <int D, int L>
struct TinyStoriesModel {
    static constexpr int V = 50257;
    static constexpr int T = 2048;
    static constexpr int H = D / 16;

    struct LayerWeights {
        float ln1_g[D], ln1_b[D], ln2_g[D], ln2_b[D];
        float qkv[3 * D * D];
        float out_w[D * D], out_b[D];
        float fc_w[4 * D * D], fc_b[4 * D];
        float proj_w[D * 4 * D], proj_b[D];
    };

    struct WeightsLayout {
        float emb[V * D];
        float pos[T * D];
        LayerWeights layers[L];
        float lnf_g[D], lnf_b[D];
    };

    struct LayerKV {
        alignas(64) float kv[T * 2 * D];

        void attend(const float *q, float *r, int pos, int first) {
            std::memcpy(kv + size_t(pos) * 2 * D, q + D, 2 * D * sizeof(float));
            for (int h = 0; h < D; h += H) {
                float scores[T], m = -1e30f;
                for (int i = first; i <= pos; ++i) {
                    float a = 0.f;
                    for (int j = 0; j < H; ++j)
                        a += q[h + j] * kv[size_t(i) * 2 * D + h + j];
                    scores[i] = a;
                    m = std::max(m, a);
                }
                float sum = 0.f;
                float acc[H]{};
                for (int i = first; i <= pos; ++i) {
                    float a = std::exp(scores[i] - m);
                    sum += a;
                    const float *v = kv + size_t(i) * 2 * D + D + h;
                    for (int j = 0; j < H; ++j) acc[j] += a * v[j];
                }
                float inv = 1.f / sum;
                for (int j = 0; j < H; ++j) r[h + j] = acc[j] * inv;
            }
        }
    };

    const WeightsLayout &w;
    const GPT2BPE &tok;
    ConeBoundedHead<V, D> cone;
    std::unique_ptr<LayerKV[]> kv;

    TinyStoriesModel(const WeightsLayout &weights, const GPT2BPE &bpe)
        : w(weights), tok(bpe), cone(weights.emb, weights.lnf_b), kv(new LayerKV[L]) {}

    static void layernorm(const float *x, float *y, const float *g, const float *b) {
        float32x4_t s = {}, t = {};
        for (int i = 0; i < D; i += 4) {
            auto u = vld1q_f32(x + i);
            s += u;
            t = vfmaq_f32(t, u, u);
        }
        float mean = vaddvq_f32(s) * (1.f / D);
        float inv = 1.f / std::sqrt(vaddvq_f32(t) * (1.f / D) - mean * mean + 1e-5f);
        for (int i = 0; i < D; i += 4)
            vst1q_f32(y + i, vfmaq_f32(vld1q_f32(b + i), (vld1q_f32(x + i) - mean) * inv,
                                       vld1q_f32(g + i)));
    }

    template <int OUT, int IN>
    static void linear(const float *mat, const float *x, float *y, const float *bias) {
        for (int i = 0; i < OUT; ++i)
            y[i] = neon_dot_f32(mat + size_t(i) * IN, x, IN) + (bias ? bias[i] : 0.f);
    }

    void forward_hidden(int id, int pos, float *out_normed) {
        alignas(64) float x[D], y[D], q[3 * D], r[D], m[4 * D];
        const float *e = w.emb + size_t(id) * D;
        const float *p = w.pos + size_t(pos) * D;
        for (int j = 0; j < D; ++j) x[j] = e[j] + p[j];

        for (int l = 0; l < L; ++l) {
            const auto &b = w.layers[l];
            layernorm(x, y, b.ln1_g, b.ln1_b);
            linear<3 * D, D>(b.qkv, y, q, nullptr);
            int first = (l & 1) ? std::max(0, pos - 255) : 0;
            kv[l].attend(q, r, pos, first);
            linear<D, D>(b.out_w, r, y, b.out_b);
            for (int i = 0; i < D; ++i) x[i] += y[i];

            layernorm(x, y, b.ln2_g, b.ln2_b);
            linear<4 * D, D>(b.fc_w, y, m, b.fc_b);
            for (int i = 0; i < 4 * D; ++i) {
                float u = m[i];
                m[i] = .5f * u * (1.f + std::tanh(.7978845608f * u * (1.f + .044715f * u * u)));
            }
            linear<D, 4 * D>(b.proj_w, m, y, b.proj_b);
            for (int i = 0; i < D; ++i) x[i] += y[i];
        }
        if (out_normed) layernorm(x, out_normed, w.lnf_g, w.lnf_b);
    }

    void full_top12(const float *y, TopKChoice<12> &c) const {
        c.clear();
        for (int i = 0; i < V; ++i)
            c.insert(i, neon_dot_f32(w.emb + size_t(i) * D, y, D));
    }

    double full_nll(const float *y, int target) const {
        float mx = -1e30f;
        std::vector<float> logits(V);
        for (int i = 0; i < V; ++i) {
            float v = neon_dot_f32(w.emb + size_t(i) * D, y, D);
            logits[i] = v;
            mx = std::max(mx, v);
        }
        double sum = 0.0;
        for (int i = 0; i < V; ++i) sum += std::exp(double(logits[i] - mx));
        return double(mx) + std::log(sum) - double(logits[target]);
    }

    std::vector<int> generate(std::string_view prompt, bool use_cone, int max_new,
                              uint64_t &head_ns, uint64_t &body_ns) {
        auto ids = tok.encode(prompt);
        if (ids.empty()) ids.push_back(GPT2BPE::EOS);
        int start = int(ids.size());
        unsigned seed = hash_prompt(prompt);
        alignas(64) float y[D];
        for (int pos = 0; pos + 1 < int(ids.size()); ++pos) {
            uint64_t t0 = now_ns();
            forward_hidden(ids[pos], pos, nullptr);
            body_ns += now_ns() - t0;
        }
        while (int(ids.size()) - start < max_new && int(ids.size()) < T) {
            int pos = int(ids.size()) - 1;
            uint64_t t0 = now_ns();
            forward_hidden(ids.back(), pos, y);
            uint64_t t1 = now_ns();
            body_ns += t1 - t0;

            TopKChoice<12> ch;
            ch.clear();
            float eos_score = neon_dot_f32(w.emb + size_t(GPT2BPE::EOS) * D, y, D);
            if (use_cone) cone.choose(y, ch, 1.0f);
            else full_top12(y, ch);
            head_ns += now_ns() - t1;

            int next = sample_top12(tok, ch, seed, ids, start, eos_score);
            if (next == GPT2BPE::EOS) break;
            ids.push_back(next);
        }
        return std::vector<int>(ids.begin() + start, ids.end());
    }

    int verify_panel(const std::string &u32_path, const std::string &off_path) {
        std::ifstream fu(u32_path, std::ios::binary);
        std::ifstream fo(off_path, std::ios::binary);
        if (!fu || !fo) {
            std::cerr << "missing panel files: " << u32_path << " / " << off_path << "\n";
            return 1;
        }
        fu.seekg(0, std::ios::end);
        size_t nb_u = size_t(fu.tellg());
        fu.seekg(0);
        std::vector<uint32_t> u32(nb_u / 4);
        fu.read(reinterpret_cast<char *>(u32.data()), long(nb_u));

        fo.clear();
        fo.seekg(0, std::ios::end);
        size_t nb_o = size_t(fo.tellg());
        fo.seekg(0);
        std::vector<uint64_t> offsets(nb_o / 8);
        fo.read(reinterpret_cast<char *>(offsets.data()), long(nb_o));

        cone.reset_counters();
        uint64_t positions = 0, matched_slots = 0, total_slots = 0;
        uint64_t ref_head_ns = 0, cone_head_ns = 0;
        double total_nll = 0.0;
        alignas(64) float y[D];

        size_t n_stories = offsets.size() - 1;
        for (size_t s = 0; s < n_stories; ++s) {
            uint64_t beg = offsets[s], end = offsets[s + 1];
            int len = std::min<int>(int(end - beg), T);
            for (int pos = 0; pos + 1 < len; ++pos) {
                uint32_t raw_in = u32[beg + size_t(pos)];
                uint32_t raw_tgt = u32[beg + size_t(pos + 1)];
                int in_id = (raw_in >= 2) ? int(raw_in - 2) : GPT2BPE::EOS;
                int tgt_id = (raw_tgt >= 2) ? int(raw_tgt - 2) : GPT2BPE::EOS;

                forward_hidden(in_id, pos, y);
                total_nll += full_nll(y, tgt_id);

                TopKChoice<12> ref_c, cone_c;
                uint64_t t0 = now_ns();
                full_top12(y, ref_c);
                uint64_t t1 = now_ns();
                cone_c.clear();
                cone.choose(y, cone_c, 1.0f);
                uint64_t t2 = now_ns();

                ref_head_ns += t1 - t0;
                cone_head_ns += t2 - t1;
                ++positions;
                for (int k = 0; k < 12; ++k) {
                    ++total_slots;
                    if (ref_c.ids[k] == cone_c.ids[k] &&
                        std::abs(ref_c.values[k] - cone_c.values[k]) <= 1e-5f)
                        ++matched_slots;
                }
            }
        }

        double mean_compact = double(cone.compact_tested) / double(positions);
        double mean_full = double(cone.full_checked) / double(positions);
        double skip_pct = 100.0 * (1.0 - mean_full / double(V));
        std::cout << std::fixed << std::setprecision(4)
                  << "Panel verification (D=" << D << ", L=" << L << ", stories=" << n_stories
                  << ", positions=" << positions << ")\n"
                  << "  loss_nats_per_token : " << (total_nll / double(positions)) << "\n"
                  << "  exact_top12_slots   : " << matched_slots << " / " << total_slots << " ("
                  << std::setprecision(3) << (100.0 * double(matched_slots) / double(total_slots)) << "%)\n"
                  << std::setprecision(1)
                  << "  compact_i8_tested   : " << mean_compact << " / " << V << "\n"
                  << "  full_fp32_checked   : " << mean_full << " / " << V << " (" << std::setprecision(2)
                  << skip_pct << "% full rows skipped)\n"
                  << "  lm_head_us_per_tok  : ref=" << (double(ref_head_ns) / 1000.0 / double(positions))
                  << " us  cone=" << (double(cone_head_ns) / 1000.0 / double(positions)) << " us  ("
                  << (double(ref_head_ns) / double(cone_head_ns)) << "x faster head)\n";
        return matched_slots == total_slots ? 0 : 1;
    }

    int run_bench(int rounds) {
        // Warmup
        uint64_t dummy_h = 0, dummy_b = 0;
        generate(BENCH_PROMPTS[0], false, 64, dummy_h, dummy_b);
        generate(BENCH_PROMPTS[0], true, 64, dummy_h, dummy_b);

        cone.reset_counters();
        std::vector<std::vector<int>> ref_outs(24), cone_outs(24);
        uint64_t ref_total_ns = 0, cone_total_ns = 0;
        uint64_t ref_head_ns = 0, cone_head_ns = 0, ref_body_ns = 0, cone_body_ns = 0;
        size_t ref_tokens = 0, cone_tokens = 0;

        for (int r = 0; r < rounds; ++r) {
            for (int i = 0; i < 24; ++i) {
                uint64_t t0 = now_ns();
                auto out_r = generate(BENCH_PROMPTS[i], false, 160, ref_head_ns, ref_body_ns);
                ref_total_ns += now_ns() - t0;
                ref_tokens += out_r.size();
                if (r == 0) ref_outs[i] = std::move(out_r);

                uint64_t t1 = now_ns();
                auto out_c = generate(BENCH_PROMPTS[i], true, 160, cone_head_ns, cone_body_ns);
                cone_total_ns += now_ns() - t1;
                cone_tokens += out_c.size();
                if (r == 0) cone_outs[i] = std::move(out_c);
            }
        }

        int identical = 0;
        for (int i = 0; i < 24; ++i)
            if (ref_outs[i] == cone_outs[i]) ++identical;

        double ref_tps = double(ref_tokens) / (double(ref_total_ns) * 1e-9);
        double cone_tps = double(cone_tokens) / (double(cone_total_ns) * 1e-9);
        double mean_full = double(cone.full_checked) / double(std::max<uint64_t>(1, cone.steps));

        std::cout << std::fixed << std::setprecision(1)
                  << "Generation benchmark (D=" << D << ", L=" << L << ", 24 stories x " << rounds
                  << " rounds, 1 CPU thread)\n"
                  << "  identical_stories   : " << identical << " / 24\n"
                  << "  full_fp32_checked   : " << mean_full << " / " << V << " rows/step\n"
                  << "  ref_e2e_tok_per_s   : " << ref_tps << "\n"
                  << "  cone_e2e_tok_per_s  : " << cone_tps << " (" << std::setprecision(2)
                  << (cone_tps / ref_tps) << "x E2E speedup)\n"
                  << "  lm_head_us_per_step : ref="
                  << (double(ref_head_ns) / 1000.0 / double(std::max<uint64_t>(1, cone.steps)))
                  << " us  cone="
                  << (double(cone_head_ns) / 1000.0 / double(std::max<uint64_t>(1, cone.steps)))
                  << " us (" << (double(ref_head_ns) / double(std::max<uint64_t>(1, cone_head_ns)))
                  << "x faster LM head)\n";
        return identical == 24 ? 0 : 1;
    }

    int run_prompt(std::string_view prompt) {
        cone.reset_counters();
        uint64_t h_ref = 0, b_ref = 0, h_cone = 0, b_cone = 0;
        auto ref_ids = generate(prompt, false, 160, h_ref, b_ref);
        uint64_t t0 = now_ns();
        auto cone_ids = generate(prompt, true, 160, h_cone, b_cone);
        uint64_t dt = now_ns() - t0;
        std::cout << prompt << tok.decode(cone_ids) << "\n\n"
                  << std::fixed << std::setprecision(1)
                  << "[" << cone_ids.size() << " tokens | " << (double(dt) * 1e-6) << " ms | "
                  << (double(cone_ids.size()) / (double(dt) * 1e-9))
                  << " tok/s | exact_match_vs_fp32=" << (ref_ids == cone_ids ? "YES" : "NO")
                  << " | mean_full_rows=" << (double(cone.full_checked) / double(std::max<uint64_t>(1, cone.steps)))
                  << "/50257]\n";
        return ref_ids == cone_ids ? 0 : 1;
    }
};

template <int D, int L>
static int dispatch_run(const unsigned char *base, const GPT2BPE &tok, const std::string &cmd,
                        const std::string &a1, const std::string &a2, int rounds) {
    using M = TinyStoriesModel<D, L>;
    const auto &w = *reinterpret_cast<const typename M::WeightsLayout *>(base + 64);
    M model(w, tok);
    if (cmd == "verify") return model.verify_panel(a1, a2);
    if (cmd == "bench") return model.run_bench(rounds);
    if (cmd == "prompt") return model.run_prompt(a1);
    std::cerr << "unknown command\n";
    return 1;
}

int main(int argc, char **argv) {
    std::string model_path = "models/tinystories-1m.tsbin";
    std::string cmd = "bench", arg1, arg2;
    int rounds = 3;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--verify" && i + 2 < argc) {
            cmd = "verify";
            arg1 = argv[++i];
            arg2 = argv[++i];
        } else if (a == "--bench") cmd = "bench";
        else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
        else if (a == "--prompt" && i + 1 < argc) {
            cmd = "prompt";
            arg1 = argv[++i];
        } else {
            std::cerr << "usage: story_cone [--model PATH] [--verify heldout.u32 heldout.offsets | --bench [--rounds R] | --prompt TEXT]\n";
            return 1;
        }
    }

    int fd = open(model_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::cerr << "cannot open " << model_path << " (run python3 export_tinystories.py first)\n";
        return 1;
    }
    struct stat st{};
    fstat(fd, &st);
    auto *base = static_cast<const unsigned char *>(
        mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (base == MAP_FAILED) {
        std::cerr << "mmap failed\n";
        return 1;
    }

    const auto &hdr = *reinterpret_cast<const Header *>(base);
    if (std::memcmp(hdr.magic, "TSCONE01", 8) != 0) {
        std::cerr << "invalid model header\n";
        return 1;
    }
    GPT2BPE tok;
    tok.init(base + hdr.bpe_offset);

    int rc = 1;
    if (hdr.D == 64 && hdr.L == 8) rc = dispatch_run<64, 8>(base, tok, cmd, arg1, arg2, rounds);
    else if (hdr.D == 128 && hdr.L == 8) rc = dispatch_run<128, 8>(base, tok, cmd, arg1, arg2, rounds);
    else if (hdr.D == 256 && hdr.L == 8) rc = dispatch_run<256, 8>(base, tok, cmd, arg1, arg2, rounds);
    else if (hdr.D == 768 && hdr.L == 4) rc = dispatch_run<768, 4>(base, tok, cmd, arg1, arg2, rounds);
    else std::cerr << "unsupported shape D=" << hdr.D << " L=" << hdr.L << "\n";

    munmap(const_cast<unsigned char *>(base), size_t(st.st_size));
    return rc;
}
