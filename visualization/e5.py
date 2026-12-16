"""E5 report. Only unassigned pixels inside the projected frame are marked red."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from src.outputs import save_json

INK = "#142f43"
RED = (232, 40, 54)
# Stone joint on the final Set 1 frame, in the frame_001 reference canvas.
CROP = (2888, 850, 120, 84)


def display_crop(inside):
    x, y, w, h = CROP
    cut = inside[y:y+h, x:x+w]
    if cut.shape == (h, w) and cut.all():
        return CROP
    # A changed input can move the joint. Find an interior patch for display only.
    for size in (120, 60, 30, 10):
        h = int(.7*size)
        for top in range(0, inside.shape[0]-h+1, h):
            for left in range(0, inside.shape[1]-size+1, size):
                if inside[top:top+h, left:left+size].all():
                    return left, top, size, h
    raise ValueError("No interior patch for E5 figure")


def draw_table(path, rows):
    fig = Figure(figsize=(11.2,2.02), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,5)
    ax.axhspan(4,5,color=INK)
    for y in [0,2]:
        ax.axhspan(y,y+1,color="#edf4f6")
    keys = [k for k in rows[0] if k.startswith("frame_")]
    labels = ["Warping", "Method", *[k[-3:] for k in keys], "Total holes", "Rate"]
    positions = [.014,.148,*np.linspace(.365,.726,len(keys)),.87,.988]
    lines = [[r["direction"].title(),r["method"].title(),*[f"{r[k]:,}" for k in keys],
              f"{r['total_holes']:,}",f"{r['hole_fraction']:.2%}"] for r in rows]
    for i, cells in enumerate([labels]+lines):
        for j, (x, cell) in enumerate(zip(positions,cells,strict=True)):
            ax.text(x,4.5-i,cell,va="center",ha="left" if j<2 else "right",fontsize=12,
                    color=INK if i else "white",weight="bold" if not i or j==len(keys)+2 else "normal")
    ax.axhline(0,color=INK,lw=2)
    fig.savefig(path,dpi=320)


def plot_crops(path, panels, frame, ncols):
    nrows = len(panels)//ncols
    fig = Figure(figsize=(2.68*ncols,2.30*nrows+.32),facecolor="white")
    for i, ((direction,method), rgb) in enumerate(panels.items()):
        r,c = divmod(i,ncols)
        ax = fig.add_axes([(.04+c*2.68)/(2.68*ncols),
                           (.06+2.30*(nrows-r-1))/(2.30*nrows+.32),
                           2.60/(2.68*ncols),1.82/(2.30*nrows+.32)])
        ax.set_axis_off()
        ax.imshow(rgb,interpolation="nearest")
        ax.set_title(f"{direction.title()} + {method.title()}",fontsize=11,weight="bold",
                     pad=5,color=INK)
    fig.text(.015,.994,f"Frame {frame:03}   /   Same crop",color=INK,fontsize=10,va="top")
    fig.text(.985,.994,"Red pixels = holes",color="#b61e32",fontsize=10,weight="bold",
             ha="right",va="top")
    fig.savefig(path,dpi=360,bbox_inches="tight",pad_inches=.04)


def draw_results(out, summary, examples, inside, frame):
    figdir = out/"figures"
    draw_table(out/"tables/report.png", summary)
    x,y,w,h = display_crop(inside)
    sl = np.s_[y:y+h, x:x+w]
    panels, counts = {}, {}
    for mode,(bgr,holes) in examples.items():
        pixels = bgr[sl][:,:,::-1].copy()
        pixels[holes[sl]] = RED
        panels[mode] = pixels
        counts["_".join(mode)] = int(holes[sl].sum())
    save_json(figdir/"crop.json", dict(frame=frame, canvas_x=x, canvas_y=y, width=w, height=h,
                                      hole_rgb=RED, crop_holes=counts))
    plot_crops(figdir/"comparison.png", panels, frame, 4)
    plot_crops(figdir/"comparison_2x2.png", panels, frame, 2)

    # Context for checking the location of the illustration in canvas coordinates.
    fig = Figure(figsize=(8,4.7))
    ax = fig.add_axes([0,0,1,1])
    ax.set_axis_off()
    rgb = examples["inverse","bilinear"][0][:,:,::-1].copy()
    rgb[~inside] = [241,245,247]
    ax.imshow(rgb)
    yy,xx = np.nonzero(inside)
    ax.set_xlim(xx.min()-10,xx.max()+10)
    ax.set_ylim(yy.max()+10,yy.min()-10)
    for col,lw in [("white",3.8),("#c72537",2)]:
        ax.add_patch(Rectangle((x-.5,y-.5),w,h,edgecolor=col,lw=lw,fill=False))
    fig.savefig(figdir/"location.png",dpi=180,bbox_inches="tight",pad_inches=.03)
