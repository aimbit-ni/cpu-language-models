// ATTENTION / KONTEXT, Merkmale: billige feste Vektoren (D Zahlen) aus dem Token und seinen Vorgängern. Danach wählen und rechnen die Blöcke (netz/reaktor.c), die selbst nur einen Vektor je Token sehen.
// Nichts davon wird gelernt: Nachschlagen, Verschieben, ein laufendes Mittel. tafel: V x D, Vektoren der Tokens nach Hauptachsen sortiert, die ersten Zahlen sagen am meisten.
#include "../cgemeinsam.h"
#include "merkmale.h"
long mer_arten(void) { return M_ZAHL; }

// Eine Sequenz. n: normierte Endzustände, aus: T x D
void mer_rechne(long art, long T, const uint16_t *tok, const float *tafel, const float *n, float *aus) {
  static const int BREIT[2][3] = {{D / 2, D / 2, 0}, {D * 7 / 16, D * 5 / 16, D / 4}};
  if (art == M_PAAR || art == M_DREI) for (long t = 0; t < T; t++) {
    float *a = aus + t * D; memset(a, 0, D * 4);
    for (int v = 0, o = 0; v < 3; o += BREIT[art - M_PAAR][v++]) if (t >= v) memcpy(a + o, tafel + (long)tok[t - v] * D, BREIT[art - M_PAAR][v] * 4);
    a[D - 1] = 1;                                           // Konstante, damit ein Block auch einfach verschieben kann
  }
  if (art == M_TOKEN || art == M_TOKEN1) for (long t = 0; t < T; t++) { long v = t - (art - M_TOKEN); memcpy(aus + t * D, tafel + (long)tok[v < 0 ? 0 : v] * D, D * 4); }
  if (art == M_VOR || art == M_VOR2) { long v = art == M_VOR ? 1 : 2, z = v < T ? v : T; memset(aus, 0, z * D * 4); memcpy(aus + z * D, n, (T - z) * D * 4); }
  if (art == M_ZUFALL) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (long t = 0; t < T; t++) { h = (h ^ tok[t]) * 0xD6E8FEB86659FD93ull; h ^= h >> 32; uint64_t q = h; for (int d = 0; d < D; d++) { q ^= q << 13; q ^= q >> 7; q ^= q << 17; aus[t * D + d] = q >> 40 & 1 ? 1 : -1; } }
  }
  if (art == M_LANG) {
    float m[D] = {0}, g = 0;
    for (long t = 0; t < T; t++) {
      g = 0.97f * g + 0.03f;
      for (int d = 0; d < D; d++) m[d] = 0.97f * m[d] + 0.03f * n[t * D + d];
      float s = 1 / sqrtf(dot(m, m, D) / D + 1e-5f);
      for (int d = 0; d < D; d++) aus[t * D + d] = s * m[d];
    }
  }
}
void mer_alle(long P, long art, long B, long T, const uint16_t *tok, const float *tafel, const float *n, float *aus) {
  teile(P, B, ^(long p, long von, long bis) { for (long b = von; b < bis; b++) mer_rechne(art, T, tok + b * T, tafel, n + b * T * D, aus + b * T * D); });
}
