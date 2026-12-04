#!/usr/bin/env python3
"""
greybeard_strikes.py - merge Greybeard's per-size TTFs into ONE font per style
that carries an embedded bitmap strike (EBLC/EBDT) for every pixel size.

Result: a single font (e.g. "Greybeard Multi") that is pixel-perfect at every
size Greybeard ships (11-18 and 22 px) instead of needing one font per size.
At sizes with no strike, FreeType falls back to the scaled outlines.

Usage:
    pip install fonttools freetype-py
    python3 greybeard_strikes.py Greybeard-*.ttf
    python3 greybeard_strikes.py --outdir out --family "Greybeard Multi" Greybeard-*.ttf

Input files must be named like  Greybeard-16px.ttf, Greybeard-16px-Bold.ttf,
Greybeard-15px-Italic.ttf, Greybeard-15px-BoldItalic.ttf  (the NNpx part gives
the strike size; the optional suffix is the style). Files are grouped by style,
and one output font is written per style.
"""
import argparse
import collections
import os
import re
import struct
import sys

import freetype
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables.DefaultTable import DefaultTable

NAME_RE = re.compile(r"-(\d+)px(?:-([A-Za-z]+))?$")
RENDER_FLAGS = (
    freetype.FT_LOAD_RENDER
    | freetype.FT_LOAD_TARGET_MONO
    | freetype.FT_LOAD_NO_HINTING
    | freetype.FT_LOAD_NO_BITMAP
)


def clamp8(v):
    return max(-128, min(127, int(v)))


def parse_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = NAME_RE.search(stem)
    if not m:
        raise SystemExit(
            f"Can't read size/style from '{path}' (expected e.g. Greybeard-16px-Bold.ttf)"
        )
    return int(m.group(1)), (m.group(2) or "Regular")


def glyph_map(base, other):
    """For each glyph id of `base`, the matching glyph id in `other` (or None).
    Matches by Unicode where the base glyph has a codepoint, else by glyph name."""
    base_order = base.getGlyphOrder()
    other_order = other.getGlyphOrder()
    other_id = {n: i for i, n in enumerate(other_order)}
    other_cmap = other.getBestCmap()
    rev = {}
    for cp, name in sorted(base.getBestCmap().items(), reverse=True):
        rev[name] = cp  # ends up holding the lowest codepoint for each glyph
    out = []
    for name in base_order:
        cp = rev.get(name)
        if cp is not None and cp in other_cmap:
            out.append(other_id[other_cmap[cp]])
        elif name in other_id:
            out.append(other_id[name])
        else:
            out.append(None)
    return out


def render_strike(base, path, ppem):
    """Rasterise every glyph of the size-specific font at exactly `ppem` px.
    Returns (glyph_blobs, line_metrics, missing_count)."""
    other = TTFont(path)
    upem = other["head"].unitsPerEm
    hmtx = other["hmtx"].metrics
    order = other.getGlyphOrder()
    mapping = glyph_map(base, other)

    face = freetype.Face(path)
    face.set_pixel_sizes(0, ppem)

    blobs = []
    missing = 0
    min_sb = min_adv_sb = 127
    max_bbl = min_abl = 0
    first_ink = True
    width_max = 0

    for gid in mapping:
        if gid is None:
            blobs.append(None)  # no bitmap for this glyph in this strike
            missing += 1
            continue
        adv = int(round(hmtx[order[gid]][0] * ppem / upem))
        face.load_glyph(gid, RENDER_FLAGS)
        g = face.glyph
        bm = g.bitmap
        w, h = bm.width, bm.rows
        if w and h and bm.pixel_mode != freetype.FT_PIXEL_MODE_MONO:
            raise SystemExit("Unexpected non-monochrome bitmap from FreeType")
        left, top = g.bitmap_left, g.bitmap_top
        if not (w and h):
            left = top = 0
            w = h = 0
        data = pack_rows(bm) if (w and h) else b""
        if not (0 <= h < 256 and 0 <= w < 256 and 0 <= adv < 256):
            raise SystemExit(f"Glyph too large for a small-metrics strike at {ppem}px")
        blobs.append(struct.pack(">BBbbB", h, w, clamp8(left), clamp8(top), adv) + data)
        width_max = max(width_max, adv)
        if w and h:
            min_sb = min(min_sb, left)
            min_adv_sb = min(min_adv_sb, adv - left - w)
            max_bbl = max(max_bbl, top) if not first_ink else top
            min_abl = min(min_abl, top - h) if not first_ink else top - h
            first_ink = False

    hhea = other["hhea"]
    metrics = dict(
        ascender=int(round(hhea.ascent * ppem / upem)),
        descender=int(round(hhea.descent * ppem / upem)),
        width_max=width_max,
        min_origin_sb=min_sb,
        min_advance_sb=min_adv_sb,
        max_before_bl=max_bbl,
        min_after_bl=min_abl,
    )
    return blobs, metrics, missing


def sbit_line_metrics(m):
    # ascender, descender, widthMax, caretSlopeNum, caretSlopeDen, caretOffset,
    # minOriginSB, minAdvanceSB, maxBeforeBL, minAfterBL, pad1, pad2
    return struct.pack(
        ">bbBbbbbbbbbb",
        clamp8(m["ascender"]),
        clamp8(m["descender"]),
        m["width_max"],
        1,
        0,
        0,
        clamp8(m["min_origin_sb"]),
        clamp8(m["min_advance_sb"]),
        clamp8(m["max_before_bl"]),
        clamp8(m["min_after_bl"]),
        0,
        0,
    )


def build_eblc_ebdt(strikes, n_glyphs):
    """strikes: list of dicts with ppem, blobs (one per glyph id or None), metrics."""
    ebdt = bytearray(struct.pack(">HH", 2, 0))
    prepared = []
    for s in strikes:
        data_off = len(ebdt)
        offsets, pos = [], 0
        for blob in s["blobs"]:
            offsets.append(pos)
            if blob is not None:
                ebdt += blob
                pos += len(blob)
        offsets.append(pos)
        prepared.append((s, data_off, offsets))

    eblc = bytearray(struct.pack(">HHI", 2, 0, len(strikes)))
    header_end = 8 + 48 * len(strikes)
    cur = header_end
    size_tables = bytearray()
    index_blobs = bytearray()
    for s, data_off, offsets in prepared:
        sub_len = 8 + 4 * len(offsets)
        tables_size = 8 + sub_len  # one array entry + one index subtable
        lm = sbit_line_metrics(s["metrics"])
        size_tables += struct.pack(">IIII", cur, tables_size, 1, 0)
        size_tables += lm + lm  # horizontal + (unused) vertical metrics
        size_tables += struct.pack(
            ">HHBBBB", 0, n_glyphs - 1, s["ppem"], s["ppem"], 1, 1
        )
        # IndexSubTableArray: one entry covering every glyph id
        index_blobs += struct.pack(">HHI", 0, n_glyphs - 1, 8)
        # IndexSubTable format 1 (4-byte offsets), image format 1 (small metrics, byte-aligned)
        index_blobs += struct.pack(">HHI", 1, 1, data_off)
        index_blobs += struct.pack(f">{len(offsets)}I", *offsets)
        cur += tables_size
    eblc += size_tables + index_blobs
    return bytes(eblc), bytes(ebdt)


def set_table(font, tag, data):
    t = DefaultTable(tag)
    t.data = data
    font[tag] = t


def rename(font, family, ps_family):
    for rec in font["name"].names:
        old = str(rec)
        if rec.nameID == 1:
            rec.string = family
        elif rec.nameID == 4:
            sub = [str(r) for r in font["name"].names if r.nameID == 2]
            sub = sub[0] if sub else "Regular"
            rec.string = family if sub in ("Medium", "Regular") else f"{family} {sub}"
        elif rec.nameID == 6:
            style = old.split("px", 1)[-1] or "Regular"
            rec.string = f"{ps_family}-{style}"
        elif rec.nameID == 3:
            rec.string = f"{ps_family}-strikes;{old}"


def pack_rows(bm):
    """Bitmap rows with row padding stripped, so different pitches compare equal."""
    rowbytes = (bm.width + 7) // 8
    pitch = abs(bm.pitch)
    buf = bytes(bm.buffer)
    return b"".join(buf[r * pitch : r * pitch + rowbytes] for r in range(bm.rows))


def verify(out_path, src_by_size, ppems):
    """Re-open the finished font with FreeType and check strikes really are used
    and match the original per-size fonts pixel for pixel."""
    ok = True
    face = freetype.Face(out_path)
    probe = [ord(c) for c in "A g@{}~|#%0Oo"]
    for ppem in ppems:
        face.set_pixel_sizes(0, ppem)
        ref = freetype.Face(src_by_size[ppem])
        ref.set_pixel_sizes(0, ppem)
        bad = 0
        for cp in probe:
            gi = face.get_char_index(cp)
            ri = ref.get_char_index(cp)
            if not gi or not ri:
                continue
            face.load_glyph(gi, freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_TARGET_MONO)
            if face.glyph.format != freetype.FT_GLYPH_FORMAT_BITMAP:
                bad += 1
                continue
            a = face.glyph.bitmap
            ref.load_glyph(ri, RENDER_FLAGS)
            b = ref.glyph.bitmap
            same = (
                (a.width, a.rows) == (b.width, b.rows)
                and face.glyph.bitmap_left == ref.glyph.bitmap_left
                and face.glyph.bitmap_top == ref.glyph.bitmap_top
                and pack_rows(a) == pack_rows(b)
            )
            bad += 0 if same else 1
        status = "ok" if bad == 0 else f"{bad} MISMATCH"
        ok &= bad == 0
        print(f"      verify {ppem:>2}px: {status}")
    return ok


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("fonts", nargs="+", help="Greybeard-NNpx[-Style].ttf files")
    ap.add_argument("--outdir", default="greybeard-strikes")
    ap.add_argument(
        "--family", default="Greybeard Multi", help="family name of the merged font"
    )
    ap.add_argument(
        "--base-size",
        type=int,
        default=None,
        help="size whose outlines are used for non-strike sizes (default: largest)",
    )
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    groups = collections.defaultdict(dict)
    for p in args.fonts:
        size, style = parse_name(p)
        groups[style][size] = p

    os.makedirs(args.outdir, exist_ok=True)
    ps_family = args.family.replace(" ", "")
    all_ok = True

    for style, by_size in sorted(groups.items()):
        sizes = sorted(by_size)
        base_size = args.base_size if args.base_size in by_size else sizes[-1]
        print(f"[{style}] sizes {sizes}, outlines from {base_size}px")
        base = TTFont(by_size[base_size])
        n_glyphs = len(base.getGlyphOrder())

        strikes = []
        for size in sizes:
            blobs, metrics, missing = render_strike(base, by_size[size], size)
            note = f" ({missing} glyphs absent in this size)" if missing else ""
            print(f"    {size:>2}px: {n_glyphs - missing} bitmaps{note}")
            strikes.append(dict(ppem=size, blobs=blobs, metrics=metrics))

        eblc, ebdt = build_eblc_ebdt(strikes, n_glyphs)
        set_table(base, "EBLC", eblc)
        set_table(base, "EBDT", ebdt)
        rename(base, args.family, ps_family)

        out = os.path.join(args.outdir, f"{ps_family}-{style}.ttf")
        base.save(out)
        print(f"    wrote {out} ({os.path.getsize(out) // 1024} KiB)")
        if not args.no_verify:
            all_ok &= verify(out, by_size, sizes)

    print("done." if all_ok else "done, but verification found problems.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
