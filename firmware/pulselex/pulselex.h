#pragma once
#ifdef __cplusplus
extern "C" {
#endif
void pl_encode_beat(const float *in, int lead, float *tok);
void pl_fuse_leads(const float *toks, int n_leads, float *out);
void pl_context(const float *tokens, const int *rpk, float *beat_emb, float *rec_emb);
#ifdef __cplusplus
}
#endif
