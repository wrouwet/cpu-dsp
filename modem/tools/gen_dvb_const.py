#!/usr/bin/env python3
"""Generate the DVB-S2/S2X constellation tables (modem/src/dvb_const.c)
from the text of the standards.

    gen_dvb_const.py s2.txt s2.bbox.html s2x.txt > modem/src/dvb_const.c

s2.txt / s2x.txt: `pdftotext -layout` of ETSI EN 302 307-1 V1.4.1 and
EN 302 307-2 V1.3.1; s2.bbox.html: `pdftotext -bbox-layout` of part 1.

EN 302 307-1 defines QPSK, 8PSK, 16APSK and 32APSK only through figures
9-12. Their labels are read from the figure: every label is placed next to
its point, so sorting the labels of one ring by angle and matching them to
the ring's uniform angle grid (best cyclic shift, checked to leave every
label within half a grid step and to beat any other shift clearly) recovers the label of every point. Ring
membership comes from the label's distance to the figure centre.

EN 302 307-2 gives its constellations as tables (labels with radius and
angle per quadrant, or explicit coordinates) plus ring-ratio tables; both
are parsed from the text.

All constellations are normalised to unit average energy (the "E = 1"
option of EN 302 307-1 5.4.3/5.4.4; for 128APSK over the 128 points).
Points are listed in label order, label = bits MSB first (the first bit of
the symbol in the FECFRAME is the MSB).
"""
import math
import re
import sys
from fractions import Fraction


def num(s):
    return float(s.replace(',', '.'))


def lines_after(text, title, n):
    i = text.index(title)
    return text[i:].split('\n')[:n]


# ---------------------------------------------------------------- part 1

def s2_figure_labels(bbox_html):
    """Return {bits: {label: angle_rad}} with ring index for 8PSK, 16APSK, 32APSK."""
    pages = bbox_html.split('<page ')
    out = {}
    # ring layouts: list of (count, first angle) from inner to outer ring
    layouts = {3: [(8, 0.0)], 4: [(4, math.pi / 4), (12, math.pi / 12)],
               5: [(4, math.pi / 4), (12, math.pi / 12), (16, 0.0)]}
    for p in pages:
        for n in (3, 4, 5):
            ws = re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" '
                            r'yMax="([\d.]+)">([01]{%d})</word>' % n, p)
            if len(ws) != 2 ** n or len({w[4] for w in ws}) != 2 ** n:
                continue
            pts = [((float(a) + float(c)) / 2, (float(b) + float(d)) / 2, l) for a, b, c, d, l in ws]
            cx = sum(q[0] for q in pts) / len(pts)
            cy = sum(q[1] for q in pts) / len(pts)
            polar = sorted((math.hypot(x - cx, y - cy), math.atan2(-(y - cy), x - cx) % (2 * math.pi), l)
                           for x, y, l in pts)
            res = {}
            k = 0
            for ring, (cnt, a0) in enumerate(layouts[n]):
                lab = sorted(polar[k:k + cnt], key=lambda t: t[1])
                k += cnt
                step = 2 * math.pi / cnt
                grid = [(a0 + i * step) % (2 * math.pi) for i in range(cnt)]
                cand = []
                for sh in range(cnt):
                    err = []
                    for i, (_, a, _) in enumerate(lab):
                        g = grid[(i + sh) % cnt]
                        e = (a - g + math.pi) % (2 * math.pi) - math.pi
                        err.append(e)
                    cand.append((max(abs(e) for e in err), sh))
                cand.sort()
                m, sh = cand[0]
                # unambiguous: every label within half a grid step of its
                # point, and any other shift is off by much more
                assert m < step / 2 and cand[1][0] > 1.5 * m, (n, ring, cand[:2], step)
                for i, (_, a, l) in enumerate(lab):
                    res[l] = (ring, grid[(i + sh) % cnt])
            out[n] = res
    assert set(out) == {3, 4, 5}, out.keys()
    return out


def s2_ratio_tables(s2):
    t9 = {}
    for l in lines_after(s2, 'Table 9: Optimum constellation radius ratio', 12):
        m = re.match(r'\s*(\d+/\d+)\s+[\d,]+\s+([\d,]+)\s*$', l)
        if m:
            t9[m.group(1)] = num(m.group(2))
    t10 = {}
    for l in lines_after(s2, 'Table 10: optimum constellation radius ratios', 12):
        m = re.match(r'\s*(\d+/\d+)\s+[\d,]+\s+([\d,]+)\s+([\d,]+)\s*$', l)
        if m:
            t10[m.group(1)] = (num(m.group(2)), num(m.group(3)))
    assert len(t9) == 6 and len(t10) == 5, (t9, t10)
    return t9, t10


# ---------------------------------------------------------------- part 2

def frac(s):
    s = s.strip()
    if '/' in s:
        a, b = s.split('/')
        return Fraction(int(a), int(b))
    return Fraction(int(s))


def quad_table(lines, nbits):
    """Rows 'label Rk f00 f01 f10 f11' (phi/pi for p=q=0; p=0,q=1; p=1,q=0; p=q=1)."""
    rows = []
    for l in lines:
        m = re.match(r'\s*([01pq]{%d})\s+R(\d)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$' % nbits, l)
        if m:
            rows.append((m.group(1), int(m.group(2)), [frac(m.group(i)) for i in range(3, 7)]))
    return rows


def expand_quad(rows, radii):
    pts = {}
    for lab, r, ph in rows:
        for (p, q), f in zip(((0, 0), (0, 1), (1, 0), (1, 1)), ph):
            l = lab.replace('p', str(p)).replace('q', str(q))
            a = float(f) * math.pi
            pts[l] = (radii[r - 1] * math.cos(a), radii[r - 1] * math.sin(a))
    return pts


def ratio_rows(lines, ncols):
    out = {}
    for l in lines:
        m = re.match(r'\s*(\d+/\d+)\s+[\d,]+' + r'\s+([\d,]+)' * ncols + r'\s*$', l)
        if m:
            out[m.group(1)] = [num(m.group(i + 2)) for i in range(ncols)]
    return out


def explicit_rows(s2x, title, nbits, n):
    i = s2x.index(title)
    pat = re.compile(r'^\s*([01]{%d})\s+(-?[\d,]+) ([+-]) ([\d,]+)i\s+(-?[\d,]+) ([+-]) ([\d,]+)i\s*$' % nbits, re.M)
    rows = pat.findall(s2x, i)[:n]
    assert len(rows) == n, (title, len(rows))
    a, b = {}, {}
    for r in rows:
        sgn1 = -1 if r[2] == '-' else 1
        sgn2 = -1 if r[5] == '-' else 1
        a[r[0]] = (num(r[1]), sgn1 * num(r[3]))
        b[r[0]] = (num(r[4]), sgn2 * num(r[6]))
    return a, b


def normalise(pts, nbits):
    labs = [format(i, '0%db' % nbits) for i in range(2 ** nbits)]
    assert set(pts) == set(labs), sorted(set(labs) ^ set(pts))[:4]
    e = sum(x * x + y * y for x, y in pts.values()) / len(pts)
    s = 1 / math.sqrt(e)
    v = [(pts[l][0] * s, pts[l][1] * s) for l in labs]
    # distinct points (256APSK 20/30 has pairs only 2e-4 apart, e.g. 00001100/00001101)
    for i in range(len(v)):
        for j in range(i):
            assert math.hypot(v[i][0] - v[j][0], v[i][1] - v[j][1]) > 1e-4, (i, j)
    return v


def build(s2, bbox, s2x):
    C = []  # (name, frames, nbits, points)
    fig = s2_figure_labels(bbox)
    t9, t10 = s2_ratio_tables(s2)

    # QPSK: figure 9 (I = MSB, Q = LSB; 00 at pi/4, 10 at 3pi/4).
    q = {'00': (1, 1), '01': (1, -1), '10': (-1, 1), '11': (-1, -1)}
    C.append(('QPSK', 7, 2, normalise(q, 2)))
    C.append(('8PSK', 3, 3, normalise({l: (math.cos(a), math.sin(a)) for l, (r, a) in fig[3].items()}, 3)))
    for rate, g in sorted(t9.items(), key=lambda t: Fraction(t[0])):
        rad = [1.0, g]
        C.append(('16APSK ' + rate, 3, 4, normalise(
            {l: (rad[r] * math.cos(a), rad[r] * math.sin(a)) for l, (r, a) in fig[4].items()}, 4)))
    for rate, (g1, g2) in sorted(t10.items(), key=lambda t: Fraction(t[0])):
        rad = [1.0, g1, g2]
        C.append(('32APSK ' + rate, 3, 5, normalise(
            {l: (rad[r] * math.cos(a), rad[r] * math.sin(a)) for l, (r, a) in fig[5].items()}, 5)))

    # 2+4+2APSK (Tables 10a/10b): label pXY, angle phi/pi for p=0 and p=1.
    L = lines_after(s2x, 'Table 10a: Constellation and label definition for 2+4+2APSK', 12)
    rows = []
    for l in L:
        m = re.match(r'\s*p([01]{2})\s+R(\d)\s+(1(?: [+-] [\d,]+)?)\s+(-?[\d,]+)\s*$', l)
        if m:
            e = m.group(3).replace(' ', '')
            f0 = 1 + (num(e[2:]) if e[1:2] == '+' else -num(e[2:]) if e[1:2] == '-' else 0)
            rows.append((m.group(1), int(m.group(2)), f0, num(m.group(4))))
    assert len(rows) == 4, rows
    rr = ratio_rows(lines_after(s2x, 'Table 10b: Optimum Constellation Radius Ratios for 2+4+2APSK', 8), 2)
    assert len(rr) == 2
    for rate, (g1, g2) in rr.items():
        rad = [1.0, g1, g2]
        pts = {}
        for lab, r, f0, f1 in rows:
            for p, f in ((0, f0), (1, f1)):
                pts[str(p) + lab] = (rad[r - 1] * math.cos(f * math.pi), rad[r - 1] * math.sin(f * math.pi))
        C.append(('2+4+2APSK ' + rate, 1, 3, normalise(pts, 3)))

    # 4+12APSK: S2 labels, ratios from Tables 11a (normal) and 11b (short).
    def apsk412(g):
        rad = [1.0, g]
        return normalise({l: (rad[r] * math.cos(a), rad[r] * math.sin(a)) for l, (r, a) in fig[4].items()}, 4)
    na = ratio_rows(lines_after(s2x, 'Table 11a: Optimum Constellation Radius Ratio', 16), 1)
    sb = ratio_rows(lines_after(s2x, 'Table 11b: Optimum Constellation Radius Ratio', 14), 1)
    assert len(na) == 8 and len(sb) == 5, (na, sb)
    for rate in sorted(set(na) | set(sb), key=Fraction):
        if rate in na and rate in sb and na[rate] == sb[rate]:
            C.append(('4+12APSK ' + rate, 3, 4, apsk412(na[rate][0])))
        else:
            if rate in na:
                C.append(('4+12APSK ' + rate, 1, 4, apsk412(na[rate][0])))
            if rate in sb:
                C.append(('4+12APSK ' + rate, 2, 4, apsk412(sb[rate][0])))

    # 8+8APSK (Tables 11c/11d and 11e).
    rows = quad_table(lines_after(s2x, 'Table 11c: Constellation and label definition for 8+8APSK', 12), 4)
    assert len(rows) == 4
    rr = ratio_rows(lines_after(s2x, 'Table 11d: Optimum Constellation Radius Ratio for 8+8APSK', 12), 1)
    assert len(rr) == 3, rr
    for rate, (g,) in sorted(rr.items(), key=lambda t: Fraction(t[0])):
        C.append(('8+8APSK ' + rate, 1, 4, normalise(expand_quad(rows, [1.0, g]), 4)))
    a, b = explicit_rows(s2x, 'Table 11e: Constellation and label definition for 8+8APSK', 4, 16)
    C.append(('8+8APSK 18/30', 1, 4, normalise(a, 4)))
    C.append(('8+8APSK 20/30', 1, 4, normalise(b, 4)))

    # 4+12+16rbAPSK (Tables 12a, 12b, 12c).
    rows = quad_table(lines_after(s2x, 'Table 12c: Constellation and label definition for 4+12+16rbAPSK', 14), 5)
    assert len(rows) == 8
    ra = ratio_rows(lines_after(s2x, 'Table 12a: Optimum Constellation Radius Ratio', 6), 2)
    rb = ratio_rows(lines_after(s2x, 'Table 12b: Optimum Constellation Radius Ratio', 7), 2)
    assert len(ra) == 1 and len(rb) == 2, (ra, rb)
    for rate, (g1, g2) in ra.items():
        C.append(('4+12+16rbAPSK ' + rate, 1, 5, normalise(expand_quad(rows, [1.0, g1, g2]), 5)))
    for rate, (g1, g2) in sorted(rb.items(), key=lambda t: Fraction(t[0])):
        C.append(('4+12+16rbAPSK ' + rate, 2, 5, normalise(expand_quad(rows, [1.0, g1, g2]), 5)))

    # 4+8+4+16APSK (Tables 12d, 12e).
    rows = quad_table(lines_after(s2x, 'Table 12d: Constellation and label definition for 4+8+4+16APSK', 14), 5)
    assert len(rows) == 8
    rr = ratio_rows(lines_after(s2x, 'Table 12e: Optimum Constellation Radius Ratios for 4+8+4+16APSK', 9), 3)
    assert len(rr) == 3
    for rate, g in sorted(rr.items(), key=lambda t: Fraction(t[0])):
        C.append(('4+8+4+16APSK ' + rate, 1, 5, normalise(expand_quad(rows, [1.0] + g), 5)))

    # 64APSK (Tables 13a-13f).
    for tl, tr, name in (('Table 13a:', 'Table 13b:', '16+16+16+16APSK'),
                         ('Table 13c:', 'Table 13d:', '8+16+20+20APSK'),
                         ('Table 13e:', 'Table 13f:', '4+12+20+28APSK')):
        rows = quad_table(lines_after(s2x, tl + ' Constellation and label definition', 24), 6)
        assert len(rows) == 16, (name, len(rows))
        rr = ratio_rows(lines_after(s2x, tr + ' Optimum Constellation Radius Ratios', 10), 3)
        assert rr, name
        for rate, g in sorted(rr.items(), key=lambda t: Fraction(t[0])):
            C.append((name + ' ' + rate, 1, 6, normalise(expand_quad(rows, [1.0] + g), 6)))

    # 128APSK (Tables 14a, 14b).
    rows = quad_table(lines_after(s2x, 'Table 14b: Constellation and label definition for 128APSK', 40), 7)
    assert len(rows) == 32, len(rows)
    rr = ratio_rows(lines_after(s2x, 'Table 14a: Optimum Constellation Radius Ratios for 128APSK', 9), 5)
    assert len(rr) == 2, rr
    for rate, g in sorted(rr.items(), key=lambda t: Fraction(t[0])):
        C.append(('128APSK ' + rate, 1, 7, normalise(expand_quad(rows, [1.0] + g), 7)))

    # 256APSK (Tables 15a-15c: rings x angles; 15d: explicit points).
    ring = {}
    for l in lines_after(s2x, 'Table 15b: Constellation and label definition for 256APSK', 14):
        m = re.match(r'\s*([01]{3})qpaaa\s+R(\d)\s*$', l)
        if m:
            ring[m.group(1)] = int(m.group(2))
    ang = {}
    for l in lines_after(s2x, 'Table 15c: Constellation and label definition for 256APSK', 14):
        m = re.match(r'\s*rrrqp([01]{3})\s+φ\d = (\d+)π/32\s', l)
        if m:
            ang[m.group(1)] = int(m.group(2)) * math.pi / 32
    assert len(ring) == 8 and len(ang) == 8, (ring, ang)
    rr = ratio_rows(lines_after(s2x, 'Table 15a: Optimum Constellation Radius Ratios for 256APSK', 10), 7)
    assert len(rr) == 4, rr
    for rate, g in sorted(rr.items(), key=lambda t: Fraction(t[0])):
        rad = [1.0] + g
        pts = {}
        for r3, ri in ring.items():
            for a3, phi in ang.items():
                for q in (0, 1):
                    for p in (0, 1):
                        a = phi
                        if q:
                            a = -a
                        if p:
                            a = math.pi - a
                        l = r3 + str(q) + str(p) + a3
                        pts[l] = (rad[ri - 1] * math.cos(a), rad[ri - 1] * math.sin(a))
        C.append(('256APSK ' + rate, 1, 8, normalise(pts, 8)))
    a, b = explicit_rows(s2x, 'Table 15d: Optimum Constellation for 256APSK', 8, 256)
    C.append(('256APSK 20/30', 1, 8, normalise(a, 8)))
    C.append(('256APSK 22/30', 1, 8, normalise(b, 8)))
    return C


def fold_info(pts, nb):
    """Rotation and quadrant symmetry used by the demapper (see modem_internal.h)."""
    M = len(pts)
    best = None
    for rot in (0.0, -math.pi / 8):
        c, s_ = math.cos(rot), math.sin(rot)
        r = [(x * c - y * s_, x * s_ + y * c) for x, y in pts]
        pb = qb = -1
        for i in range(nb):
            bit = 1 << (nb - 1 - i)
            if all(abs(r[l ^ bit][0] + r[l][0]) < 1e-6 and abs(r[l ^ bit][1] - r[l][1]) < 1e-6 for l in range(M)):
                pb = i
            if all(abs(r[l ^ bit][0] - r[l][0]) < 1e-6 and abs(r[l ^ bit][1] + r[l][1]) < 1e-6 for l in range(M)):
                qb = i
        if pb >= 0 and qb >= 0 and min(min(abs(x), abs(y)) for x, y in r) > 1e-3:
            best = (rot, r, pb, qb)
            break
    if best is None:
        return 0.0, list(pts), -1, -1, 0, 0, list(range(M))
    rot, r, pb, qb = best
    q1 = [l for l in range(M) if r[l][0] > 0 and r[l][1] > 0]
    assert len(q1) == M // 4
    p0 = (q1[0] >> (nb - 1 - pb)) & 1
    q0 = (q1[0] >> (nb - 1 - qb)) & 1
    assert all(((l >> (nb - 1 - pb)) & 1) == p0 and ((l >> (nb - 1 - qb)) & 1) == q0 for l in q1)
    def compact(l):
        k = 0
        for i in range(nb):
            if i not in (pb, qb):
                k = 2 * k + ((l >> (nb - 1 - i)) & 1)
        return k
    order = sorted(q1, key=compact)
    assert [compact(l) for l in order] == list(range(M // 4))
    return rot, r, pb, qb, p0, q0, order


def q13(v):
    return max(-32768, min(32767, int(round(v * 8192))))


def emit_mod(o, cname, name, kind, nb, m, frames, pts, rot=0.0, r=None, pb=-1, qb=-1, p0=0, q0=0, order=None):
    M = len(pts)
    if r is None:
        r = pts
    if order is None:
        order = list(range(M))
    o.write('static const float %s_p[%d] = {\n' % (cname, 2 * M))
    for j in range(0, M, 4):
        o.write('   ' + ''.join(' %.9ff, %.9ff,' % p for p in pts[j:j + 4]) + '\n')
    o.write('};\nstatic const int16_t %s_p16[%d] = {\n' % (cname, 2 * M))
    for j in range(0, M, 8):
        o.write('   ' + ''.join(' %d, %d,' % (q13(x), q13(y)) for x, y in pts[j:j + 8]) + '\n')
    o.write('};\n')
    base = 'NULL'
    base16 = 'NULL'
    if kind == 'MODK_APSK':
        # 8 values per point (one q register): see modem_internal.h
        o.write('static const float %s_b[%d] = {\n' % (cname, 8 * len(order)))
        for l in order:
            x, y = r[l]
            o.write('    %.9ff, %.9ff, %.9ff, %.9ff, %.9ff, %.9ff, %.9ff, 0.0f,\n'
                    % (x, y, x * x + y * y, -2 * x, -2 * y, 4 * x, 4 * y))
        o.write('};\nstatic const int16_t %s_b16[%d] = {\n' % (cname, 8 * len(order)))
        for l in order:
            x, y = r[l]
            v = (int(round(x * 8192)), int(round(y * 8192)), int(round((x * x + y * y) * 1024)))
            assert max(abs(t) for t in v) < 16384  # 2x must fit int16 too
            o.write('    %d, %d, %d, %d, %d, 0, 0, 0,\n' % (v + (2 * v[0], 2 * v[1])))
        o.write('};\n')
        base, base16 = cname + '_b', cname + '_b16'
    return ('{"%s", %s, %d, %d, %d, %d, %d, %d, %d, %d, %.9ff, %.9ff, %s_p, %s_p16, %s, %s}'
            % (name, kind, nb, m, frames, pb, qb, p0, q0, len(order), math.cos(rot), math.sin(rot),
               cname, cname, base, base16))


def main():
    s2 = open(sys.argv[1], encoding='utf-8').read()
    bbox = open(sys.argv[2], encoding='utf-8').read()
    s2x = open(sys.argv[3], encoding='utf-8').read()
    C = build(s2, bbox, s2x)
    o = sys.stdout
    o.write('/* Generated by modem/tools/gen_dvb_const.py from ETSI EN 302 307-1 V1.4.1\n'
            ' * (figures 9-12, tables 9-10) and EN 302 307-2 V1.3.1 (tables 10a-15d).\n'
            ' * Do not edit. Points in label order (label = bits MSB first), unit\n'
            ' * average energy. frames: bit 0 normal, bit 1 short, bit 2 medium. */\n'
            '#include <stddef.h>\n#include "modem_internal.h"\n\n')
    ent = []
    for i, (name, fr, nb, pts) in enumerate(C):
        if name == 'QPSK':
            continue  # same as the 3GPP QPSK (dsp_nr_mods)
        o.write('/* %s */\n' % name)
        rot, r, pb, qb, p0, q0, order = fold_info(pts, nb)
        ent.append(emit_mod(o, 'c%d' % i, name, 'MODK_APSK', nb, 0, fr, pts, rot, r, pb, qb, p0, q0, order))
    o.write('\nconst struct dsp_mod dsp_dvb_mods[] = {\n')
    for e in ent:
        o.write('    %s,\n' % e)
    o.write('};\nconst int dsp_dvb_nmods = %d;\n' % len(ent))


if __name__ == '__main__':
    main()
