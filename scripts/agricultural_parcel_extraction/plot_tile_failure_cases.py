#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Redraw two fixed tile failures and export the comparison and geometric evidence.

Example: python plot_tile_failure_cases.py --datasets /path/to/datasets --results /path/to/topoagri
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely import line_merge
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

GT, PRED, FOCUS = "#ff66c9", "#48f0f3", "#ffae42"


def load(path):
    return json.loads(path.read_bytes())


def polygons(annotations):
    items = {}
    for i, a in enumerate(annotations):
        rings = [np.reshape(r, (-1, 2)) for r in a["segmentation"]]
        p = Polygon(rings[0], rings[1:])
        if p.is_valid and p.area:
            items[a.get("id", i)] = p
    return items


class Tile:
    def __init__(self, base, run, name, edges):
        self.name, self.run = name, run
        data = load(base / "whole_Json" / (name + ".json"))
        im, = data["images"]
        self.width, self.height = im["width"], im["height"]
        image_dir = "whole_test" if base.name == "AI4SmallFarms" else "whole_tif"
        self.photo = base / image_dir / Path(im["file_name"]).name
        if self.photo.is_file():
            with rasterio.open(self.photo) as src:
                if src.shape != (self.height, self.width):
                    raise ValueError(f"Image/catalog size mismatch: {self.photo}")
        self.gt = polygons(data["annotations"])
        pred = load(run / "pred" / (name + ".json"))
        self.pred = polygons(pred if isinstance(pred, list) else pred["annotations"])
        self.edges = edges


def lines(g):
    if g.geom_type in ("LineString", "LinearRing"):
        yield g
    elif hasattr(g, "geoms"):
        for part in g.geoms:
            yield from lines(part)


def viewport(point, span, tile):
    # Keep the overview and its zoom at the same aspect ratio.
    w = min(span, tile.width, tile.height*1.35)
    h = w/1.35
    x = float(np.clip(point.x-w/2,0,tile.width-w))
    y = float(np.clip(point.y-h/2,0,tile.height-h))
    return (x,y,x+w,y+h)


def pair_case(tile, choice):
    e,g,ids,edge,center,why = choice
    x,y,X,Y = unary_union([*g,*(tile.pred[i] for i in ids)]).bounds
    span = 1.24*max(X-x,(Y-y)*1.35)
    return dict(tile=tile, gt=[e["gt_id_i"],e["gt_id_j"]], pred=ids, edge=e, why=why,
                overview=viewport(Point((x+X)/2,(y+Y)/2),span,tile),
                zoom=viewport(center,min(span*.52,max(48,edge.length*.75)),tile))


def stroke(ax, geom, color, width, dashed=False):
    for line in lines(geom):
        ax.plot(*line.xy,color=color,lw=width,ls=(0,(3,1.8)) if dashed else "-",solid_capstyle="round")


def panel(ax,case,col):
    t = case["tile"]
    x,y,X,Y = bounds = case["zoom" if col==2 else "overview"]
    frame = box(*bounds)
    if t.photo.is_file():
        with rasterio.open(t.photo) as src:
            a,b,c,d = math.floor(x),math.floor(y),math.ceil(X),math.ceil(Y)
            im = src.read([1,2,3] if src.count>=3 else [1],window=Window(a,b,c-a,d-b))
            ax.imshow(np.moveaxis(im,0,-1).squeeze(),extent=(a,c,d,b),cmap="gray",vmin=0,vmax=255,
                      interpolation="nearest",origin="upper")
    for is_gt,items,ids,color in [(False,t.pred,case["pred"],PRED),(True,t.gt,case["gt"],GT)]:
        if (is_gt and col==1) or (not is_gt and col==0): continue
        for selected,width in [(False,.45),(True,1.05)]:
            boundaries=[p.boundary for i,p in items.items() if (i in ids)==selected and p.intersects(frame)]
            network=line_merge(unary_union(boundaries).intersection(frame))
            stroke(ax,network,color,width,is_gt)
        vertices = sorted({(u,v) for i in ids for ring in [items[i].exterior,*items[i].interiors]
                           for u,v in ring.coords[:-1] if x<=u<=X and y<=v<=Y})
        if vertices:
            ax.plot(*np.array(vertices).T,ls="none",marker="o",ms=2.8,
                    mec="#572340" if is_gt else "#164950",mfc=color,mew=.5,zorder=6)
    if col<2:
        a,b,c,d = case["zoom"]
        ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,edgecolor=FOCUS,lw=1))
        if (c-a)/(X-x)<.08:
            ax.annotate("",xy=(c,b),xytext=(c+.15*(X-x),b-.22*(Y-y)),
                        arrowprops=dict(arrowstyle="->",color=FOCUS,lw=1.2))
    # Pixel ruler uses the same coordinate system as the vector geometry.
    bar = max(v for v in (.25,.5,1,2,5,10,20,50,100,200) if v <= .27*(X-x))
    bx,by = x+.055*(X-x),Y-.065*(Y-y)
    ax.plot([bx,bx+bar],[by,by],color="black",lw=3)
    ax.plot([bx,bx+bar],[by,by],color="white",lw=1.3)
    ax.text(bx,by-.033*(Y-y),f"{bar:g} px",fontsize=7,color="white",
            bbox=dict(facecolor="#202020",alpha=.72,pad=1,edgecolor="none"))
    ax.set(xlim=(x,X),ylim=(Y,y),aspect="equal"); ax.axis("off")


def main():
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets",type=Path,required=True)
    parser.add_argument("--results",type=Path,default=Path("outputs/topoagri"))
    parser.add_argument("--output",type=Path,default=Path("outputs/topoagri/failure_cases"))
    args=parser.parse_args()
    cases=[]
    for ds,model,leaf,name,gids,pids in [
            ("iFLYTEK","iflytek","*_float","CGSG_18",(122,123),[48]),
            ("AI4SmallFarms","ai4smallfarms","float_replay","16_cambodia",(5014,5018),[5607,5611])]:
        path,=args.results.glob(f"{model}_M5/**/{leaf}/strict_ser/per_edge.jsonl")
        with path.open() as stream:
            e, = (r for line in stream if (r:=json.loads(line))["tile"] == name
                  and (r["gt_id_i"],r["gt_id_j"]) == gids)
        t=Tile(args.datasets/ds,path.parents[1],name,[e])
        g=[t.gt[i] for i in gids]
        edge=g[0].boundary.intersection(g[1].boundary)
        center=max(lines(line_merge(edge)),key=lambda s:s.length).interpolate(.5,normalized=True)
        if len(pids)==1:
            pred=t.pred[pids[0]]
            fractions=[pred.intersection(q).area/q.area for q in g]
            union=g[0].union(g[1])
            interior=edge.difference(pred.boundary.buffer(2)).intersection(pred)
            why=f"One prediction covers {fractions[0]:.1%} and {fractions[1]:.1%} of the two GT parcels; IoU with their union is {pred.intersection(union).area/pred.union(union).area:.3f}. {interior.length:.2f} px of their divider lies inside it and farther than 2 px from its boundary."
        else:
            shared=t.pred[pids[0]].boundary.intersection(t.pred[pids[1]].boundary)
            why=f"The matched predictions share {shared.length:.2f} px. At the close-up center the GT divider is {center.distance(shared):.2f} px away."
        cases.append(pair_case(t,(e,g,pids,edge,center,why)))
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"svg.fonttype":"none"})
    titles=["Merged adjacent parcels","Displaced shared boundary"]
    headers=["Aerial image + GT","Aerial image + prediction","Failure close-up"]
    def render(indices,filename):
        combined=len(indices)>1
        height=4.34 if combined else 2.35
        fig=plt.figure(figsize=(7.55,height))
        axes=fig.subplots(len(indices),3,squeeze=False,gridspec_kw=dict(
            left=.018,right=.982,bottom=(.15 if combined else .225),top=(.945 if combined else .903),
            wspace=.06,hspace=.22))
        for row,i in enumerate(indices):
            for col,ax in enumerate(axes[row]):
                panel(ax,cases[i],col)
            left,right=axes[row,0].get_position(),axes[row,-1].get_position()
            label_y=right.y0-.044/height
            fig.text((left.x0+right.x1)/2,label_y,f"({'ab'[i]})  {titles[i]}",
                     ha="center",va="top",weight="bold",fontsize=9)
            ds="iFLYTEK" if i==0 else "AI4SmallFarms"
            fig.text(right.x1,label_y,f"{ds} / {cases[i]['tile'].name}",
                     ha="right",va="top",fontsize=7.5,color="#404851")
        for h,ax in zip(headers,axes[0]):
            pos=ax.get_position()
            fig.text((pos.x0+pos.x1)/2,pos.y1+.038/height,h,ha="center",va="bottom",fontsize=9,weight="bold")
        handles=[Line2D([],[],color=GT,ls="--",marker="o",ms=3,mec="#572340",mew=.5,label="GT boundary and vertices"),
                 Line2D([],[],color=PRED,marker="o",ms=3,mec="#164950",mew=.5,label="Prediction boundary and vertices"),
                 Rectangle((0,0),1,1,fill=False,ec=FOCUS,label="Zoom window")]
        fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.018),
                   ncol=3,frameon=False,fontsize=8,handlelength=2.1,columnspacing=1.6)
        for ext in (("pdf","svg","png") if combined else ("png",)):
            fig.savefig(out/f"{filename}.{ext}",dpi=300 if combined else 600)
        plt.close(fig)

    render([0,1],"failure_cases")
    for i,tag in enumerate("AB"):
        render([i],"case_"+tag)
    report=["# Representative failure cases","",
            "Coordinates are whole-tile pixels, x right and y down. Windows below are (left, top, right, bottom). Prediction IDs follow the Strict SER convention (annotation ID, or zero-based source index).",
            "A and B are illustrative selections from the first imagery-backed tile with qualifying geometry, not prevalence estimates. Screening uses 30–260 px GT dividers, interior parcels, and compact overview windows. A ranks by union IoU times the smaller parcel coverage; B ranks by shared-length similarity times the missed fraction.", ""]
    for i,c in enumerate(cases):
        t=c["tile"]; tag="AB"[i]; ds="iFLYTEK" if i==0 else "AI4SmallFarms"
        e=c["edge"]
        info=(f"GT edge {e['gt_id_i']}–{e['gt_id_j']}; assigned predictions {e['pred_id_i']}, {e['pred_id_j']}; both matched = {e['both_matched']}; GT {e['gt_length']:.4f} px, predicted common length {e['pred_shared_length']} px, recalled {e['recalled_length']:.4f} px ({e['recalled_length']/e['gt_length']:.2%}); reason: {e['failure_reason']}.")
        report.extend([f"## {tag}. {titles[i]}","",f"{ds}, {t.name}. GT IDs {c['gt']}; prediction IDs {c['pred']}.",
                       f"Overview {np.round(c['overview'],3).tolist()}; close-up {np.round(c['zoom'],3).tolist()}.",
                       info,c["why"],f"Image: `{t.photo}`"+("" if t.photo.exists() else " (missing; white background)"),
                       f"Prediction and diagnostic root: `{t.run}`.",""])
    report.append("Reproduce from repository root with `python scripts/agricultural_parcel_extraction/plot_tile_failure_cases.py --datasets D:/PhD_works/datasets/4.1`.")
    (out/"failure_cases_report.md").write_text("\n\n".join(filter(None,report))+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
