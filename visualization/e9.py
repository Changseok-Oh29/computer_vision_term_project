"""Set 2 diagnostics from unmodified warped layers and the actual final panorama."""
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
import numpy as np

INK = "#142f43"
GREEN = "#00e6cf"
ORANGE = "#ffae36"


def draw_table(path, rows):
    fig = Figure(figsize=(11,2.0),facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,5)
    ax.axhspan(4,5,color=INK)
    for y in (0,2):
        ax.axhspan(y,y+1,color="#edf4f6")
    lines = [["Frame pair","Opening","Inlier ratio","A   Front MAE","B   Interior MAE"]]
    for r in rows:
        lines.append([f"{r['left']:03}–{r['right']:03}",str(r["opening"]),
                      f"{r['inlier_ratio']:.1%}",f"{r['front_mae']:.2f}",f"{r['inside_mae']:.2f}"])
    for i,values in enumerate(lines):
        for j,(x,value) in enumerate(zip([.018,.287,.482,.72,.98],values)):
            ax.text(x,4.5-i,value,ha="left" if j==0 else "right",va="center",
                    fontsize=13,color=INK if i else "white",weight="bold" if not i else "normal")
    ax.axhline(0,color=INK,lw=2)
    fig.savefig(path,dpi=300)


def outline(ax, x, y, w, h, color, tag, label_pos):
    box = Rectangle((x-.5,y-.5),w,h,fill=False,lw=1.5,edgecolor=color)
    box.set_path_effects([pe.Stroke(linewidth=2.8,foreground=INK),pe.Normal()])
    ax.add_patch(box)
    ax.text(*label_pos,tag,ha="center",va="center",fontsize=10.5,weight="bold",
            color=INK,bbox=dict(boxstyle="round,pad=.15",facecolor=color,edgecolor=INK))


def comparison(path, result, rows, overview):
    fig = Figure(figsize=(10.8,5.75 if overview else 3.16),facecolor="white")
    if overview:
        ax = fig.add_axes([.008,.559,.984,.432])
        ax.imshow(np.dstack((result.panorama[...,::-1],result.valid.astype(np.uint8)*255)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(INK)
        for row in (rows[0],rows[1],rows[-1]):
            x,y = row["x"],row["front_y"]
            color = ORANGE if row["opening"]==1 else "white"
            outline(ax,x-75,y-32,330,350,color,str(row["opening"]),(x+90,y-115))
    row = rows[0]
    x,y = row["x"],row["front_y"]
    views = [result.warped[1],result.warped[2],result.panorama]
    labels = ["Warped 001","Warped 002","Final panorama"]
    for j,(im,label) in enumerate(zip(views,labels)):
        crop = im[y-30:y+330,x-145:x+325,::-1]
        ax = fig.add_axes([.008+.333*j,.012,.318,.458 if overview else .84])
        ax.imshow(crop,interpolation="nearest")
        ax.set_title(label,fontsize=12.5,weight="bold",color=INK,pad=5)
        ax.set_axis_off()
        for k,(tag,color) in enumerate([("A",GREEN),("B",ORANGE)]):
            yy = 30+k*(row["inside_y"]-y)
            outline(ax,145,yy,row["width"],row["height"],color,tag,(119,yy+45))
    fig.savefig(path,dpi=275)


def all_regions(path,result,rows):
    fig = Figure(figsize=(10.8,9.3),facecolor="white")
    for i,row in enumerate(rows):
        x,y = row["x"],row["front_y"]
        for j,im in enumerate([result.warped[row["left"]],result.warped[row["right"]],result.panorama]):
            ax = fig.add_axes([.07+.31*j,.012+.237*(3-i),.302,.228])
            ax.imshow(im[y-22:y+275,x-138:x+318,::-1],interpolation="nearest")
            ax.set_axis_off()
            if i==0:
                ax.set_title(["Earlier frame","Later frame","Final panorama"][j],color=INK,weight="bold")
            if j==0:
                ax.text(-.095,.5,f"{row['left']:03}–{row['right']:03}",transform=ax.transAxes,
                        ha="center",va="center",rotation=90,color=INK,weight="bold",fontsize=12)
            for k,(tag,color) in enumerate([("A",GREEN),("B",ORANGE)]):
                yy = 22+k*(row["inside_y"]-y)
                outline(ax,138,yy,row["width"],row["height"],color,tag,(115,yy+45))
    fig.savefig(path,dpi=210)


def draw_results(out,result,rows):
    draw_table(out/"tables/report.png", rows)
    comparison(out/"figures/comparison.png",result,rows,True)
    comparison(out/"figures/closeup.png",result,rows,False)
    all_regions(out/"figures/regions.png",result,rows)
