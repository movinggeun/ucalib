"""Printable checkerboard PDF: two A4 sheets cut and joined into an A3-size board, plus a set with a deliberate print
aspect-ratio error for print-error experiments.

Default board: 10x9 inner corners (11x10 squares), 27 mm squares -> 297 x 270 mm. The two sheets are placed in portrait
side by side (420 x 297). The seam runs through the middle of the central column (6th square), so the corners are
13.5 mm away from it. Each sheet carries a cut line at the board centre line (20 mm inside the sheet edge to avoid the
printer margin); cut along it, butt the two cut edges and tape them on the back. A 200 mm scale bar (10 mm ticks) in
the margin verifies the print scale. Print at actual size (100 %).

Set B (print error): x scaled by (1+ex) and y by (1+ey) about the board centre. ex = +1 %, ey = -1 % gives the aspect
scale difference alpha = 2 ex = 0.02 of Eq. (5) of the paper and shear gamma = 0 (isotropic scale is unobservable).
Usage: python make_board_pdf.py <output folder>
"""
import os
import sys

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

NX, NY = 10, 9            # inner corners (CLI --board 10x9)
SQ = 27.0                 # square size [mm]
W_PAGE, H_PAGE = 210.0, 297.0
CUT_FROM_EDGE = 20.0      # cut line 20 mm inside the seam-side sheet edge (avoids the unprintable margin)
BAR_LEN = 200.0           # scale bar length [mm]


def draw_half(c, side, ex, ey, label):
    """side: 'L' or 'R'. The board centre lies on the cut line; only that half is drawn (the rest is clipped)."""
    ncol, nrow = NX + 1, NY + 1
    bw, bh = ncol * SQ * (1 + ex), nrow * SQ * (1 + ey)       # stretched board size
    cut_x = (W_PAGE - CUT_FROM_EDGE) if side == "L" else CUT_FROM_EDGE
    cx, cy = cut_x, H_PAGE / 2.0                               # board centre on the cut line, vertically centred
    x0, y0 = cx - bw / 2.0, cy - bh / 2.0

    c.saveState()
    p = c.beginPath()                                          # clip to this side of the cut line
    if side == "L":
        p.rect(0, 0, cut_x * mm, H_PAGE * mm)
    else:
        p.rect(cut_x * mm, 0, (W_PAGE - cut_x) * mm, H_PAGE * mm)
    c.clipPath(p, stroke=0, fill=0)
    c.setFillColorRGB(0, 0, 0)
    for i in range(nrow):
        for j in range(ncol):
            if (i + j) % 2 == 0:                               # top-left square black (PDF y runs upward, so i is flipped)
                ii = nrow - 1 - i
                c.rect((x0 + j * SQ * (1 + ex)) * mm, (y0 + ii * SQ * (1 + ey)) * mm, SQ * (1 + ex) * mm, SQ * (1 + ey) * mm, stroke=0, fill=1)
    c.restoreState()

    # cut line (dashed) and alignment ticks
    c.setLineWidth(0.3)
    c.setDash(3, 2)
    c.line(cut_x * mm, 3 * mm, cut_x * mm, (H_PAGE - 3) * mm)
    c.setDash()
    for yy in (10.5, H_PAGE - 10.5):                           # alignment ticks across the cut line in the top/bottom margins
        c.line((cut_x - 5) * mm, yy * mm, (cut_x + 5) * mm, yy * mm)
    c.setFont("Helvetica", 7)
    tx = (cut_x + 4.5) if side == "L" else (cut_x - 4.5)        # the note goes in the strip that is cut off
    c.saveState()
    c.translate(tx * mm, (H_PAGE / 2.0) * mm)
    c.rotate(90)
    c.drawCentredString(0, 0, "CUT along the dashed line; butt the two cut edges and tape them on the back (this strip is discarded)")
    c.restoreState()

    # scale bar in the margin (200 mm vertical, 10 mm ticks) and the instructions
    bar_x = 14.0 if side == "L" else W_PAGE - 14.0
    by0 = (H_PAGE - BAR_LEN) / 2.0
    c.setLineWidth(0.4)
    c.line(bar_x * mm, by0 * mm, bar_x * mm, (by0 + BAR_LEN) * mm)
    for k in range(0, int(BAR_LEN / 10) + 1):
        L = 4.0 if k % 5 == 0 else 2.0
        c.line((bar_x - L / 2) * mm, (by0 + 10 * k) * mm, (bar_x + L / 2) * mm, (by0 + 10 * k) * mm)
    c.setFont("Helvetica", 7)
    c.saveState()
    c.translate((bar_x + (4.5 if side == "L" else -4.5)) * mm, (H_PAGE / 2.0) * mm)
    c.rotate(90)
    c.drawCentredString(0, 0, f"scale check: this bar must measure {BAR_LEN:.1f} mm when printed at 100 % (actual size)")
    c.restoreState()

    c.setFont("Helvetica-Bold", 9)
    c.saveState()
    c.translate((6.0 if side == "L" else W_PAGE - 6.0) * mm, (H_PAGE / 2.0) * mm)
    c.rotate(90)
    c.drawCentredString(0, 0, label + ("   |   sheet 1 of 2 (LEFT half)" if side == "L" else "   |   sheet 2 of 2 (RIGHT half)"))
    c.restoreState()
    c.setFont("Helvetica", 7)
    c.drawCentredString((W_PAGE / 2.0) * mm, (H_PAGE - 6.5) * mm, "TOP - keep this edge up on both sheets.  Print at 100 % (actual size): no 'fit to page', no scaling.")
    c.drawCentredString((W_PAGE / 2.0) * mm, 5.0 * mm,
                        f"{NX}x{NY} inner corners ({ncol}x{nrow} squares), square {SQ:.2f} mm, board {ncol * SQ:.0f} x {nrow * SQ:.0f} mm"
                        + (" - Set A (nominal)" if ex == 0 and ey == 0 else f" - Set B: x scale {1 + ex:.3f}, y scale {1 + ey:.3f}"))


def make(path, ex, ey, label):
    c = canvas.Canvas(path, pagesize=A4)
    c.setTitle(label)
    draw_half(c, "L", ex, ey, label)
    c.showPage()
    draw_half(c, "R", ex, ey, label)
    c.showPage()
    c.save()


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "boards"
    os.makedirs(out, exist_ok=True)
    make(f"{out}/checkerboard_10x9_27mm_setA_nominal.pdf", 0.0, 0.0, "Set A: nominal 27.00 mm squares")
    EX, EY = 0.01, -0.01
    make(f"{out}/checkerboard_10x9_27mm_setB_aspect.pdf", EX, EY, f"Set B: print-error test, x {1 + EX:.3f}, y {1 + EY:.3f} (aspect alpha = {2 * EX:.3f}, shear 0)")
    # designed displacement of set B: Eq. (5) alpha = 2 ex, gamma = 0; RMS in-plane displacement over the corner grid [mm]
    jj, ii = np.meshgrid(np.arange(NX), np.arange(NY))
    xy = np.stack([jj.ravel() * SQ, ii.ravel() * SQ], 1)
    d = xy - xy.mean(0)
    disp = np.stack([EX * d[:, 0], EY * d[:, 1]], 1)
    print(f"set B: alpha = {2 * EX:.4f}, gamma = 0; corner displacement RMS {np.sqrt(np.mean(np.sum(disp ** 2, 1))):.2f} mm, max {np.linalg.norm(disp, axis=1).max():.2f} mm")
    print("written to", out)
