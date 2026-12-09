// Gemeinsame Helfer der C-Kerne: Normierung, schnelles exp, Aufteilung auf Kerne.
#pragma once
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifndef D
#define D 128   // Breite des Zustands, kommt aus ckern.py (Umgebungsvariable BREITE)
#endif

static inline float exp_s(float x) {   // relativer Fehler um 2e-5
  float z = x * 1.44269504f, i = floorf(z), f = z - i;
  float p = 1.0f + f * (0.693147181f + f * (0.240226507f + f * (0.0555041087f + f * (0.00961812911f + f * (0.00133335581f + f * 0.000154035304f)))));
  union { int32_t i; float f; } u = { ((int32_t)i + 127) << 23 };
  return u.f * p;
}
static inline float32x4_t exp_v(float32x4_t x) {   // dasselbe für vier Zahlen <= 0 (kleiner als -80 zählt als -80), relativer Fehler 3e-6
  float32x4_t z = vmulq_n_f32(vmaxq_f32(x, vdupq_n_f32(-80)), 1.44269504f), i = vrndnq_f32(z), f = vsubq_f32(z, i);
  float32x4_t p = vfmaq_f32(vdupq_n_f32(0.0559178375f), f, vdupq_n_f32(0.00957008014f));
  p = vfmaq_f32(vdupq_n_f32(0.240247451f), f, p); p = vfmaq_f32(vdupq_n_f32(0.693121818f), f, p); p = vfmaq_f32(vdupq_n_f32(0.999999261f), f, p);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(i), 23)));
}
static inline float clampf(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static inline float dsig(float u) { float t = 1 / (1 + 0.125f * u * u); return 0.25f * t * t; }   // Glocke: Lernsignal nur nahe der Schwelle, wie glocke() in ckern.py
static inline float dot(const float *x, const float *y, long n) { float s = 0; for (long i = 0; i < n; i++) s += x[i] * y[i]; return s; }

// n = x / Effektivwert(x)
static inline float norm_vor(const float *restrict x, float *restrict n) {
  float s = 1.0f / sqrtf(dot(x, x, D) / D + 1e-5f);
  for (int i = 0; i < D; i++) n[i] = x[i] * s;
  return s;
}
static inline void norm_rueck(const float *restrict n, float s, const float *restrict gn, float *restrict gx) {
  float a = dot(gn, n, D) / D;
  for (int i = 0; i < D; i++) gx[i] += s * (gn[i] - a * n[i]);
}

// Verteilt B Sequenzen auf P Stücke. Jedes Stück hat seinen eigenen Platz für Parameter-Ableitungen.
static inline void teile(long P, long B, void (^f)(long p, long b0, long b1)) {
  if (P <= 1) { f(0, 0, B); return; }
  dispatch_apply(P, DISPATCH_APPLY_AUTO, ^(size_t p) { f(p, B * p / P, B * (p + 1) / P); });
}

// Arbeitsspeicher (n floats), den jeder Thread behält, statt ihn bei jedem Aufruf neu anzufordern. Inhalt ist nach dem Aufruf wertlos.
static inline float *arbeit(long n) {
  static _Thread_local float *p; static _Thread_local long hat;
  if (n > hat) { free(p); p = malloc(n * 4); hat = n; }
  return p;
}
