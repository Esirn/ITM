#!/usr/bin/env python3
"""Eight uniformly spaced native SVG poses for every published source and method."""
from pathlib import Path
from html import escape
import numpy as np

from itm.models.mdm_correction import artifact, read
from run_expanded_canonical_training import ROOT, write

CHAINS = [[0,2,5,8,11],[0,1,4,7,10],[0,3,6,9,12,15],[9,14,17,19,21],[9,13,16,18,20]]
COLORS = ["#70818c","#146f90","#dc8040","#7a56a8","#28885e"]


def render():
    root = ROOT/"outputs/itm_rework/analysis"
    total = 0
    for folder in sorted(root.glob("head32-*-20261014-v1")):
        manifest = read(folder/"step.json")
        dest = folder/"snapshots"
        dest.mkdir(exist_ok=False)
        for case in manifest["cases"]:
            data = read(folder/(case["motion_id"]+".json"))
            indices = np.rint(np.linspace(0,data["frames"]-1,8)).astype(int)
            projected = []
            for panel in data["panels"]:
                p = np.asarray(panel["motion"],dtype=np.float64)
                local = p-p[:,0:1]
                projected.append(np.stack([local[:,:,0]*np.cos(-.7)-local[:,:,2]*np.sin(-.7),p[:,:,1]],axis=-1))
            lo_y = min(0.,min(p[:,:,1].min() for p in projected))
            hi_y = max(p[:,:,1].max() for p in projected)
            span_x = max(1.2,max(np.ptp(p[:,:,0]) for p in projected))
            scale = min(110/span_x,112/max(hi_y-lo_y+.15,1.))
            cell_w,cell_h,label_w = 132,154,156
            width,height = label_w+8*cell_w+20,70+len(projected)*cell_h+32
            pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="#fff"/>',
                f'<title>{escape(data["caption"])}</title>',
                f'<text x="16" y="24" font-size="16" font-family="sans-serif">{case["motion_id"]} · {manifest["title"]}</text>',
                '<text x="16" y="46" font-size="12" font-family="sans-serif" fill="#536777">Uniform original times; common scale; each root XZ centered; world Y and floor retained. No fitting.</text>']
            for row,(panel,p) in enumerate(zip(data["panels"],projected)):
                color = COLORS[row%len(COLORS)]
                y0 = 64+row*cell_h
                pieces.append(f'<text x="12" y="{y0+55}" font-size="13" font-family="sans-serif" fill="{color}">{escape(panel["label"])}</text>')
                for col,index in enumerate(indices):
                    left = label_w+col*cell_w
                    floor = y0+130+lo_y*scale
                    def point(j):
                        return (left+cell_w/2+p[index,j,0]*scale,y0+130-(p[index,j,1]-lo_y)*scale)
                    pieces.append(f'<rect x="{left+2}" y="{y0}" width="{cell_w-4}" height="142" fill="#f7fafc"/>')
                    pieces.append(f'<path d="M {left+8} {floor:.3f} H {left+cell_w-8}" stroke="#bdcad2"/>')
                    for chain in CHAINS:
                        coords = " ".join(f'{x:.3f},{y:.3f}' for x,y in (point(j) for j in chain))
                        pieces.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
                    x,y = point(15)
                    pieces.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="2.8" fill="#e5962c"/>')
                    pieces.append(f'<text x="{left+cell_w/2}" y="{y0+153}" text-anchor="middle" font-size="11" font-family="sans-serif">{data["timestamps"][index]:.2f} s</text>')
            pieces.append('</svg>')
            (dest/(case["motion_id"]+".svg")).write_text("\n".join(pieces)+"\n",encoding="utf-8")
            total += 1
        write(folder/"snapshot_index.json",dict(sources=32,uniform_poses_per_method=8,
            renderer=artifact(Path(__file__)),assets=[artifact(p) for p in sorted(dest.glob("*.svg"))],
            scope="All sources, no best-sample selection, fixed camera and shared per-source scale."))
    print(dict(source_sheets=total,pose_panels=total*5*8,model_forwards=0))


if __name__=="__main__":
    render()
