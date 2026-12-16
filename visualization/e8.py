"""E8 report figures. Finite viewports never stand in for unbounded measurements."""
from matplotlib.figure import Figure
import numpy as np

INK = "#142f43"
TEAL = "#006b70"
RED = "#a9371d"


def draw_table(path,rows):
    fig = Figure(figsize=(11,1.28), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,3)
    ax.axhspan(2,3,color=INK)
    ax.axhspan(0,1,color="#edf4f6")
    lines = [["Reference", "Area ratio (000)", "Area ratio (003)", "Full canvas (px)"]]
    def ratio(v):
        return "Unbounded" if v is None else f"{v:.2f}×"
    for r in rows:
        ref = r["reference"]
        size = (f"{r['canvas_width']} × {r['canvas_height']}"
                if r["status"]=="finite" else "Unbounded")
        lines.append([f"{'First' if ref == 0 else 'Middle'} ({ref:03})",
                      ratio(r["first_ratio"]),ratio(r["last_ratio"]),size])
    for i,line in enumerate(lines):
        for j,(x,value) in enumerate(zip([.02,.44,.71,.98],line)):
            ax.text(x,2.5-i,value,ha="left" if j==0 else "right",va="center",fontsize=13.5,
                    color=("white" if i==0 else RED if value=="Unbounded" else INK),
                    weight="bold" if i==0 else "normal")
    ax.axhline(0,color=INK,lw=2)
    fig.savefig(path,dpi=300)


def comparison(path,panels,rows,stacked):
    width = 8.2 if stacked else 12
    ratio = panels[0].shape[0]/panels[0].shape[1]
    pw = width-.12 if stacked else width/2-.20
    ph = pw*ratio
    height = (ph+.45)*(2 if stacked else 1)
    fig = Figure(figsize=(width,height),facecolor="white")
    for i,(panel,row) in enumerate(zip(panels,rows)):
        left = .06 if stacked else .1+i*width/2
        bottom = .05+((1-i)*(ph+.45) if stacked else 0)
        top = (bottom+ph+.18)/height
        clipped = row["status"]=="unbounded"
        name = "(a)  First frame  ·  000" if i==0 else "(b)  Middle frame  ·  001"
        fig.text(left/width,top,name,ha="left",va="center",color=INK,weight="bold",fontsize=13)
        fig.text((left+pw)/width,top,"Clipped preview" if clipped else "Full panorama",
                 ha="right",va="center",color=RED if clipped else TEAL,fontsize=12,weight="bold")
        ax = fig.add_axes([left/width,bottom/height,pw/width,ph/height])
        ax.set_facecolor("#192735")
        ax.imshow(panel[:,:,[2,1,0,3]],interpolation="antialiased")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(path,dpi=300)


def denominator(path,image,record):
    if not record["frames"][-1]["crosses_infinity"]:
        return
    h,w = image.shape[:2]
    a,b,c = record["to_reference"][-1][2]
    fig = Figure(figsize=(8.4,5.18),facecolor="white")
    ax = fig.add_axes([.015,.02,.97,.89])
    ax.imshow(image[:,:,::-1])
    if a:
        y = np.array([0,h-1])
        x = -(b*y+c)/a
    else:
        y,x = [-c/b]*2,[0,w-1]
    ax.plot(x,y,lw=4.2,color="white")
    ax.plot(x,y,lw=2.2,color="#dc3416")
    ax.set(xlim=(-.5,w-.5),ylim=(h-.5,-.5))
    ax.set_axis_off()
    ax.set_title("Frame 003  ·  Reference 000",loc="left",color=INK,fontsize=13,weight="bold",pad=9)
    ax.set_title("Projection denominator = 0",loc="right",color=RED,fontsize=11,pad=9)
    fig.savefig(path,dpi=225)


def draw_results(out,rows,panels,last_image,first_record):
    draw_table(out/"tables/report.png",rows)
    comparison(out/"figures/comparison.png",panels,rows,False)
    comparison(out/"figures/stacked.png",panels,rows,True)
    denominator(out/"figures/denominator.png",last_image,first_record)
