// capture.h - reader for the Stage 0 kvq capture format.
// See tools/kvq-codec-eval/CAPTURE_FORMAT.md and
// engine/src/inkling2/ink_kvq_dump.h (the writer).

#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace kvqcap {

enum RecordType : uint32_t {
    REC_META  = 1,
    REC_VISIT = 2,
    REC_ROW   = 3,
    REC_QACC  = 4,
    REC_GACC  = 5,
    REC_END   = 6,
};

// KvDtype values from engine/src/inkling2/ink_batch.h.
enum KvDtype : uint8_t { FP16 = 0, FP8_E4M3 = 1, K8V8 = 2, K8V4 = 3 };

struct Row {
    int pos = 0;
    uint8_t dtype = FP16;
    uint32_t kv_dim = 0;
    std::vector<uint8_t> k_raw, v_raw;
    std::vector<float> k_scale, v_scale;
    std::vector<float> q, rb, sink;
};

struct Visit {
    int index = -1;
    int layer = -1;
    int n_kv = 0, head_dim = 0, n_head = 0, hidden = 0, q_dim = 0;
    int d_rel = 0, rel_extent = 0;
    std::vector<float> wo;   // [hidden][q_dim]
    std::vector<float> rel;  // [d_rel][rel_extent]
    std::map<int, Row> rows;
};

struct QAcc {
    int n = 0;
    std::vector<double> v; // [n_kv][head_dim][head_dim]
};

struct GAcc {
    int n = 0;
    std::vector<double> v; // [q_dim], sum of sigmoid(gate)
};

struct Capture {
    std::map<std::string, std::string> meta;
    std::map<int, Visit> visits;
    std::map<int, std::map<int, QAcc>> qacc; // visit -> chunk -> acc
    std::map<int, std::map<int, GAcc>> gacc;
    uint64_t end_rows = 0, end_tokens = 0;
    int max_pos = -1;
};

class Reader {
public:
    bool open(const std::string & path, std::string & err);
    bool read(Capture & out, std::string & err);

private:
    FILE * f_ = nullptr;
    uint64_t pos_ = 0;
    std::string path_;
    bool read_exact(void * p, size_t n);
    bool skip(uint64_t n);
    bool u8(uint8_t & v);
    bool u16(uint16_t & v);
    bool u32(uint32_t & v);
    bool u64(uint64_t & v);
    bool f32(float & v);
    bool f64(double & v);
    bool pad();
};

bool dequant_row(uint8_t dtype, const uint8_t * raw, uint32_t raw_bytes,
                 const float * scales, uint32_t n_scales, int kv_dim,
                 std::vector<float> & out);
float fp8_e4m3_to_f32(uint8_t v);
float fp16_to_f32(uint16_t v);

} // namespace kvqcap
