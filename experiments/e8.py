"""E8. Hold the three adjacent transforms fixed and change the reference plane."""
from dataclasses import asdict

import numpy as np

from src.blending import blend_images
from src.chaining import chain_homographies, transform_corners
from src.outputs import save_json, save_png, table
from src.pipeline import Settings, run_pipeline
from src.warping import warp_image
from visualization.preview_reference import inverse_overlay, preview_geometry


def measure(shapes, pairwise, ref):
    """Measure the full projected support, before any choice of display bounds."""
    G = chain_homographies(pairwise, reference_index=ref)
    if len(shapes) != len(G):
        raise ValueError("Need one shape per frame")
    canvas, metrics = preview_geometry(shapes, G)
    bounded = not any(m["crosses_infinity"] for m in metrics)
    for shape, H, m in zip(shapes, G, metrics, strict=True):
        h, w = shape
        m["original_area"] = (w-1)*(h-1)
        m["projected_area"] = None
        m["corners_xy"] = None
        m["zero_x_at_midrow"] = None
        if m["crosses_infinity"]:
            a, b, c = H[2]
            if a != 0:
                x = -(b*(h//2)+c)/a
                if 0 <= x <= w-1:
                    m["zero_x_at_midrow"] = float(x)
        else:
            m["corners_xy"] = transform_corners(shape, H).tolist()
            m["projected_area"] = m["original_area"] * m["area_ratio"]
    return dict(reference=ref, bounded=bounded,
                full_canvas_wh=[canvas.width,canvas.height] if bounded else None,
                to_reference=G.tolist(), frames=metrics), canvas


def view_transform(record, canvas, middle, shape):
    """Only the illustration is clipped. Show both panels at one pixel scale."""
    if record["bounded"]:
        return canvas.width, canvas.height, canvas.translation
    if not middle:
        raise ValueError("Need a finite middle canvas for the preview")
    w, h = middle
    # Align the reference's left edge with x=0 and center it vertically.
    T = np.array([[1.,0.,0.],[0.,1.,(h-shape[0])//2],[0.,0.,1.]])
    return w, h, T


def render(images, record, view, band_width):
    w, h, T = view
    if w*h > 30_000_000:
        raise ValueError("Display exceeds the Set 1 rendering budget")
    layers, masks = [], []
    for i, (im, G, m) in enumerate(zip(images, record["to_reference"], record["frames"], strict=True)):
        H = T @ G
        if m["crosses_infinity"]:
            # Sample only the branch containing the original image center.
            rgba = np.zeros((h,w,4),np.uint8)
            labels = np.zeros((h,w),np.int32)
            inverse_overlay(im,H,rgba,labels,i)
            layer, valid = rgba[:,:,:3], labels != 0
            del labels
        else:
            layer, valid = warp_image(im,H,(h,w),"inverse","bilinear")
        layers.append(layer)
        masks.append(valid)
    pano, valid = blend_images(layers, masks, band_width)
    record["display"] = dict(clipped=not record["bounded"], size_wh=[w,h],
                             translation=T.tolist(),
                             valid_pixels_per_layer=[int(m.sum()) for m in masks])
    return np.dstack((pano, valid.astype(np.uint8)*255))


def summary_row(record):
    first, last = record["frames"][0], record["frames"][-1]
    w, h = record["full_canvas_wh"] or (None,None)
    return dict(reference=record["reference"], first_ratio=first["area_ratio"],
                last_ratio=last["area_ratio"], canvas_width=w, canvas_height=h,
                status="finite" if record["bounded"] else "unbounded")


def run_e8(root, frames, images):
    from visualization.e8 import draw_results
    if len(images) != 4 or [r["src_frame"] for r in frames] != [4,128,252,314]:
        raise ValueError("E8 expects the standard four Set 1 frames")
    cfg = Settings(band_width=50)
    run = run_pipeline(images, "sift", until="ransac", settings=cfg)
    if run.failure:
        raise ValueError(run.failure)
    pairwise = np.stack([p.H for p in run.pairs])
    shapes = [im.shape[:2] for im in images]
    out = root/"results/experiments/E8"
    for name in ("figures","tables","panoramas"):
        (out/name).mkdir(parents=True, exist_ok=True)
    save_json(out/"config.json",dict(command="python main.py --experiment E8",
              dataset="set1", frames=frames, detector="sift", descriptor="V0",
              settings=asdict(cfg), pairwise_H=pairwise.tolist(), reference_indices=[0,1],
              middle_rule="left of the two central frames",
              area_ratio="projected polygon / ((width-1)*(height-1))",
              unbounded="null full canvas and affected area when denominator crosses zero",
              display="same pixel scale, 50 px linear blend; clipped view is for illustration only"))
    measurements = [measure(shapes,pairwise,r) for r in (0,1)]
    middle = measurements[1][0]["full_canvas_wh"]
    records, panels, rows = [], [], []
    for record, canvas in measurements:
        ref = record["reference"]
        view = view_transform(record,canvas,middle,shapes[ref])
        panel = render(images, record, view, cfg.band_width)
        suffix = "full" if record["bounded"] else "clipped"
        save_png(out/f"panoramas/ref_{ref:03}_{suffix}.png",panel)
        panels.append(panel)
        records.append(record)
        rows.append(summary_row(record))
        print(rows[-1],flush=True)
    save_json(out/"geometry.json",records)
    table(out/"tables/summary.csv"," ".join(rows[0]),(r.values() for r in rows))
    table(out/"tables/frames.csv",
          "reference frame status original_area projected_area area_ratio d_TL d_TR d_BR d_BL mid_y zero_x",
          ([r["reference"],m["frame"],"unbounded" if m["crosses_infinity"] else "finite",
            m["original_area"],m["projected_area"],m["area_ratio"],*m["denominator_corners"],
            shapes[m["frame"]][0]//2,m["zero_x_at_midrow"]] for r in records for m in r["frames"]))
    draw_results(out,rows,panels,images[-1],records[0])
    print(f"E8 output: {out}")
