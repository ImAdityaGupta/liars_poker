"""Plot opening and first-response action mass from the saved analysis JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


KINDS = ["RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads", "CALL"]
COLORS = {"RankHigh":"#5694d0", "Pair":"#53b0a4", "TwoPair":"#e7b45f",
          "Trips":"#d88d70", "FullHouse":"#ac83c6", "Quads":"#8198ad",
          "CALL":"#d26985"}
LABELS = {"RankHigh":"Rank high", "Pair":"Pair", "TwoPair":"Two pair",
          "Trips":"Trips", "FullHouse":"Full house", "Quads":"Quads",
          "CALL":"Call"}


def stacked(ax, row_labels, rows, title):
    positions = np.arange(len(rows))
    left = np.zeros(len(rows))
    for kind in KINDS:
        values = np.asarray([row.get(kind,0.0)*100 for row in rows])
        ax.barh(positions, values, left=left, color=COLORS[kind],
                label=LABELS[kind], height=.62, edgecolor="white", linewidth=.5)
        for y, x, width in zip(positions,left,values):
            if width >= 5:
                ax.text(x+width/2,y,f"{width:.1f}",ha="center",va="center",
                        fontsize=9,color="#10202c",fontweight="bold")
        left += values
    ax.set_yticks(positions,row_labels)
    ax.invert_yaxis()
    ax.set_xlim(0,100)
    ax.set_xlabel("Probability mass (%)")
    ax.set_title(title,loc="left",fontweight="bold")
    ax.grid(axis="x",alpha=.15)
    ax.set_axisbelow(True)
    for spine in ("top","right","left"):
        ax.spines[spine].set_visible(False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    d=json.loads(args.data.read_text(encoding="utf-8"))
    opening=[{k:v["B"] for k,v in d["opening_mass_by_kind"].items()},
             {k:v["P22"] for k,v in d["opening_mass_by_kind"].items()}]
    response=[]
    labels=[]
    for opp in ("B","J"):
        x=d["opponents"][opp]
        mass=x["panel_game_mass"]
        for policy in ("B","P1"):
            response.append({k:v/mass for k,v in
                             x["family_mass_per_all_games"][policy].items()})
            labels.append(f"{policy if policy=='B' else 'Resolved'} vs {opp}")
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(12.5,7.8),height_ratios=[1,1.4])
    stacked(ax1,["B opening","P22 opening"],opening,
            "P1 opening claim  ·  weighted over dealt P1 hands")
    stacked(ax2,labels,response,
            "P1 response  ·  conditional on reaching one of the 100 resolved roots")
    handles,legends=ax2.get_legend_handles_labels()
    fig.legend(handles,legends,loc="lower center",ncol=7,bbox_to_anchor=(.5,.005),
               frameon=False)
    fig.suptitle("Where P22 and the first-response resolver move action mass",
                 fontsize=16,fontweight="bold",x=.08,ha="left")
    fig.text(.08,.075,"Opening and response bars have different denominators."
             " Response actions outside the 100 roots still use B.",fontsize=9,color="#53606c")
    fig.subplots_adjust(left=.19,right=.98,top=.88,bottom=.18,hspace=.55)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.18)
    print(args.output)


if __name__=="__main__":
    main()
