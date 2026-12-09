// Matrizen in halber Genauigkeit (16 Bit) auf der Matrix-Einheit der M1-CPU. Accelerate rechnet dort nur mit 32 Bit, mit 16 Bit schafft ein Befehl viermal so viele Multiplikationen (32 x 32 statt 16 x 16).
// Die Befehle sind nicht offiziell beschrieben (github.com/corsix/amx). Sie laufen nur auf Apple-Chips. Rechenfehler je Produkt rund 0,15 %, geprüft in netz/test_offen.py.
// Zwischen amx_an und amx_aus darf kein Accelerate-Aufruf stehen.
#pragma once
#include <arm_neon.h>
#include <stdint.h>
typedef __fp16 f16;
#define AMX_OP(op, r) __asm__ volatile(".word (0x201000 + (" #op " << 5) + 0%0 - ((0%0 >> 4) * 6))" :: "r"((uint64_t)(r)) : "memory")
static inline void amx_an(void) { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 0)" ::: "memory"); }
static inline void amx_aus(void) { __asm__ volatile("nop\nnop\nnop\n.word (0x201000 + (17 << 5) + 1)" ::: "memory"); }
#define AMX_X(p) AMX_OP(0, (uint64_t)(p))
#define AMX_Y(p) AMX_OP(1, (uint64_t)(p))
#define AMX_Y2(p) AMX_OP(1, (uint64_t)(p) | 1ull << 62)                 // 128 Byte auf einmal, Adresse muss durch 128 teilbar sein
#define AMX_ABLEGEN(p, zeile) AMX_OP(5, (uint64_t)(p) | (uint64_t)(zeile) << 56)
#define AMX_MAL(kachel, y, neu) AMX_OP(15, (uint64_t)(kachel) << 20 | (uint64_t)(y) | (uint64_t)(neu) << 27)   // Kachel (32 x 32) += y x', neu: vorher leeren

// c (z x s) = Summe über k < K von a[k][.] mal b[k][.]. a: K Zeilen zu z Zahlen (Abstand la), b: K Zeilen zu s Zahlen (Abstand lb). z und s Vielfache von 32, a an 128 Byte ausgerichtet und la ein Vielfaches von 64
static inline void hmal(long z, long s, long K, const f16 *a, long la, const f16 *b, long lb, f16 *c, long lc) {
  long i = 0;
  for (; i + 64 <= z; i += 64) for (long j = 0; j < s; j += 32) {
    for (long k = 0; k < K; k++) { AMX_Y2(a + k * la + i); AMX_X(b + k * lb + j); AMX_MAL(0, 0, k == 0); AMX_MAL(1, 64, k == 0); }
    for (long r = 0; r < 32; r++) { AMX_ABLEGEN(c + (i + r) * lc + j, 2 * r); AMX_ABLEGEN(c + (i + 32 + r) * lc + j, 2 * r + 1); }
  }
  for (; i < z; i += 32) for (long j = 0; j < s; j += 32) {
    for (long k = 0; k < K; k++) { AMX_Y(a + k * la + i); AMX_X(b + k * lb + j); AMX_MAL(0, 0, k == 0); }
    for (long r = 0; r < 32; r++) AMX_ABLEGEN(c + (i + r) * lc + j, 2 * r);
  }
}
static inline void h_runter(long n, const float *a, float f, f16 *b) { for (long i = 0; i < n; i += 8) vst1q_f16(b + i, vcvt_high_f16_f32(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(a + i), f)), vmulq_n_f32(vld1q_f32(a + i + 4), f))); }
static inline void h_dazu(long n, const f16 *a, float f, float *b) {     // b += f * a
  for (long i = 0; i < n; i += 8) { float16x8_t x = vld1q_f16(a + i); vst1q_f32(b + i, vfmaq_n_f32(vld1q_f32(b + i), vcvt_f32_f16(vget_low_f16(x)), f)); vst1q_f32(b + i + 4, vfmaq_n_f32(vld1q_f32(b + i + 4), vcvt_high_f32_f16(x), f)); }
}
static inline void h_dreh8(const f16 *a, long la, f16 *b, long lb) {
  float16x8_t r[8], s[8], t[8];
  for (int i = 0; i < 8; i++) r[i] = vld1q_f16(a + i * la);
  for (int i = 0; i < 4; i++) { s[2 * i] = vtrn1q_f16(r[2 * i], r[2 * i + 1]); s[2 * i + 1] = vtrn2q_f16(r[2 * i], r[2 * i + 1]); }
#define F32(x) vreinterpretq_f32_f16(x)
#define F64(x) vreinterpretq_f64_f16(x)
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
    t[4 * i + j] = vreinterpretq_f16_f32(vtrn1q_f32(F32(s[4 * i + j]), F32(s[4 * i + j + 2])));
    t[4 * i + j + 2] = vreinterpretq_f16_f32(vtrn2q_f32(F32(s[4 * i + j]), F32(s[4 * i + j + 2])));
  }
  for (int j = 0; j < 4; j++) { vst1q_f16(b + j * lb, vreinterpretq_f16_f64(vtrn1q_f64(F64(t[j]), F64(t[j + 4])))); vst1q_f16(b + (j + 4) * lb, vreinterpretq_f16_f64(vtrn2q_f64(F64(t[j]), F64(t[j + 4])))); }
#undef F32
#undef F64
}
static inline void h_dreh(long z, long s, const f16 *a, long la, f16 *b, long lb) { for (long i = 0; i < z; i += 8) for (long j = 0; j < s; j += 8) h_dreh8(a + i * la + j, la, b + j * lb + i, lb); }   // b (s x z) = a' (z x s), beide Seiten Vielfache von 8
