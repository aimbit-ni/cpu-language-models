// Merkmale des Kontexts (attention/merkmale.c): feste Vektoren, nach denen Blöcke gewählt werden und mit denen sie rechnen
#pragma once
#include <stdint.h>
enum { M_ZUSTAND, M_PAAR, M_DREI, M_LANG, M_VOR, M_TOKEN, M_TOKEN1, M_VOR2, M_ZUFALL, M_ZAHL };   // Endzustand selbst (wird nicht gerechnet), letzte 2 Tokens, letzte 3 Tokens, laufendes Mittel der Zustände, Zustand davor, letztes Token, Token davor, Zustand zwei davor, Zufall (nur für Gegenproben: aus allen Tokens bisher gewürfelt, ohne Sinn)
long mer_arten(void);
void mer_rechne(long art, long T, const uint16_t *tok, const float *tafel, const float *n, float *aus);   // eine Sequenz, n: normierte Endzustände, aus: T x D
