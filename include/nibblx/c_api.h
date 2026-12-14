#ifndef NIBBLX_C_API_H
#define NIBBLX_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nibblx_engine nibblx_engine_t;

typedef struct nibblx_gen_metrics {
    int32_t prompt_tokens;
    int32_t generated_tokens;
    int32_t spec_drafted;
    int32_t spec_accepted;
    double  prefill_ms;
    double  decode_ms;
    double  peak_rss_mb;
} nibblx_gen_metrics_t;

const char* nibblx_version(void);

// Load .nblx model + optional .ntok tokenizer (pass NULL for byte fallback).
// Returns NULL on failure.
nibblx_engine_t* nibblx_engine_create(const char* model_path,
                                      const char* tokenizer_path,
                                      int32_t max_seq_len,
                                      int32_t num_threads);

// Generate text into caller-provided `out_buf` (null-terminated).
// Returns number of bytes written (excluding null terminator), or -1 on error.
int32_t nibblx_engine_generate(nibblx_engine_t* engine,
                               const char* prompt,
                               int32_t max_new_tokens,
                               int32_t chat_template,
                               int32_t shortlist_k,
                               int32_t speculate_k,
                               char* out_buf,
                               size_t out_buf_size,
                               nibblx_gen_metrics_t* out_metrics);

void nibblx_engine_destroy(nibblx_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif // NIBBLX_C_API_H
