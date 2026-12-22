/* CRC, TS 38.212 5.1. Byte-wise tables, MSB first. */
#include "nr5g/nr5g.h"

static const struct { uint32_t poly; int len; } crc_def[] = {
    [NR5G_CRC24A] = {0x864CFB, 24}, [NR5G_CRC24B] = {0x800063, 24},
    [NR5G_CRC24C] = {0xB2B117, 24}, [NR5G_CRC16]  = {0x1021, 16},
    [NR5G_CRC11]  = {0x621, 11},    [NR5G_CRC6]   = {0x21, 6},
};

/* Tables hold the CRC left-aligned in 32 bits. */
static uint32_t crc_tab[6][256];
static int crc_ready;

static void crc_init(void)
{
    for (int t = 0; t < 6; t++) {
        uint32_t p = crc_def[t].poly << (32 - crc_def[t].len);
        for (int b = 0; b < 256; b++) {
            uint32_t r = (uint32_t)b << 24;
            for (int i = 0; i < 8; i++)
                r = (r & 0x80000000u) ? (r << 1) ^ p : r << 1;
            crc_tab[t][b] = r;
        }
    }
    crc_ready = 1;
}

int nr5g_crc_len(enum nr5g_crc_type t) { return crc_def[t].len; }

static uint32_t crc_bytes(int t, uint32_t r, const uint8_t *p, size_t n)
{
    const uint32_t *tab = crc_tab[t];
    for (size_t i = 0; i < n; i++)
        r = (r << 8) ^ tab[(r >> 24) ^ p[i]];
    return r;
}

uint32_t nr5g_crc_packed(enum nr5g_crc_type t, const uint8_t *bytes, size_t n)
{
    if (!crc_ready)
        crc_init();
    return crc_bytes(t, 0, bytes, n) >> (32 - crc_def[t].len);
}

uint32_t nr5g_crc(enum nr5g_crc_type t, const uint8_t *bits, size_t n)
{
    if (!crc_ready)
        crc_init();
    uint32_t p = crc_def[t].poly << (32 - crc_def[t].len), r = 0;
    size_t lead = n & 7, i = 0;
    for (; i < lead; i++)
        r = ((r ^ ((uint32_t)bits[i] << 31)) & 0x80000000u) ? (r << 1) ^ p : r << 1;
    uint8_t buf[256];
    while (i < n) {
        size_t nb = (n - i) / 8;
        if (nb > sizeof buf)
            nb = sizeof buf;
        nr5g_pack(bits + i, buf, nb * 8);
        r = crc_bytes(t, r, buf, nb);
        i += nb * 8;
    }
    return r >> (32 - crc_def[t].len);
}

int nr5g_crc_attach(enum nr5g_crc_type t, uint8_t *bits, size_t n)
{
    int L = crc_def[t].len;
    uint32_t c = nr5g_crc(t, bits, n);
    for (int i = 0; i < L; i++)
        bits[n + i] = (c >> (L - 1 - i)) & 1;
    return L;
}
