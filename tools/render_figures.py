"""Regenerate the README's self-contained SVG diagrams; Python standard library."""
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/images"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, TEAL, AMBER, INK, GRAY = "#2563eb", "#0d9488", "#b45309", "#172b46", "#63758b"


class Figure:
    def __init__(self, title, height, subtitle=""):
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}" role="img">',
                      f'<title>{escape(title)}</title>',
                      '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="#63758b"/></marker></defs>',
                      f'<rect width="1100" height="{height}" fill="#ffffff"/>']
        self.text(30, 37, title, 25, INK, bold=True)
        if subtitle:
            self.text(30, 64, subtitle, 15, GRAY)

    def text(self, x, y, value, size=17, color=INK, bold=False, anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def rect(self, x, y, w, h, fill, radius=8):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}"/>')

    def card(self, x, y, w, h, title, lines=(), fill="#eff6ff", color=BLUE):
        self.rect(x,y,w,h,fill)
        self.text(x+16,y+30,title,19,color,True)
        for i,line in enumerate(lines):
            self.text(x+16,y+57+i*23,line,16)

    def arrow(self, x1, y1, x2, y2):
        self.parts.append(f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="{GRAY}" stroke-width="2" marker-end="url(#arrow)"/>')

    def save(self, name):
        (OUT/name).write_text("\n".join(self.parts+["</svg>"])+"\n",encoding="utf-8",newline="\n")


f=Figure("Bucket membership controls the available parallel work",420,
         "Example structure: reduced-depth Kimi, 9 layers / 14 routed experts")
f.text(30,105,"Original layer-oriented recipe",18,bold=True)
for i,(title,sub,expert) in enumerate([("B0","D[0]",False),("B1","D[1,2]",False),("B2","E[1,2]",True),
                                     ("B3","D[3,4]",False),("B4","E[3,4]",True),("B5","D[5,6]",False),
                                     ("B6","E[5,6]",True),("B7","D[7,8]",False),("B8","E[7,8]",True)]):
    f.card(30+i*117,122,108,88,title,[sub],fill="#e7f6f3" if expert else "#eff6ff",color=TEAL if expert else BLUE)
f.text(30,245,"Policy: cross-layer membership, compatible redistribution domains",18,bold=True)
for i in range(4):
    f.card(30+i*266,262,250,92,f"Bucket {i}",["Redistributed tasks", "+ fixed-rank Local work"])
f.text(30,390,"D = non-routed parameters; E = routed experts. Layer labels do not constrain the policy.",16,GRAY)
f.save("composition.svg")

f=Figure("Two levels: first-fit buckets, greedy trial load",430,
         "No NS matrix is split by the bucket policy; estimated owners are not runtime owners")
f.card(30,95,290,105,"1. Ordered parameters",["Sort by largest legal task","Descending; stable name tie-break"])
f.arrow(323,147,362,147)
f.card(370,95,330,105,"2. Try B0, B1, ...",["Add the whole parameter","Revisit earlier buckets first"])
f.arrow(703,147,742,147)
f.card(750,95,320,105,"3. Estimate the trial bucket",["Tasks: largest cost first","Next task → least-loaded rank"])
f.arrow(910,204,910,247)
f.card(750,255,320,135,"4. Peak ≤ capacity?",["Yes: retain membership","No: try the next bucket","No fit: create a new bucket"])
f.card(30,255,650,135,"After composition",["Place Local vectors by communication-weighted quota.",
       "Run native FlexShard for actual owners and the final score.",
       "Execute the selected recipe using the existing runtime."],fill="#e7f6f3",color=TEAL)
f.arrow(746,323,687,323)
f.save("two-level-greedy.svg")

f=Figure("Backfill fills idle rank capacity without raising the peak",460,
         "Two ranks; reference K = 3; total cost = 480; fixed average A = 80")
names=[("B0",[(100,"R1"),(90,"R2")],100),
       ("B1",[(80,"R3"),(70,"R4")],80),("B2",[(60,"R5"),(50,"R6")],80)]
for i,(name,vals,cap) in enumerate(names):
    x=30+i*360
    f.text(x,110,name,21,bold=True)
    f.text(x,137,f"Accepted peak / capacity: {cap}",15,GRAY)
    for r,(cost,p) in enumerate(vals):
        f.text(x,180+r*55,f"Rank {r}",15)
        f.rect(x+65,157+r*55,cost*2.35,34,BLUE)
        f.text(x+75,180+r*55,f"{p}: {cost}",15,"#ffffff")
f.arrow(565,292,190,292)
f.text(580,298,"R8 = 10 revisits B0 and fills rank 1",18,TEAL,True)
f.rect(95+90*2.35,212,10*2.35,34,TEAL)
f.rect(815+50*2.35,212,20*2.35,34,TEAL)
f.text(750,270,"R7 = 20 fills B2 rank 1",15,TEAL)
f.text(30,350,"Final estimated R-only loads",18,bold=True)
for i,value in enumerate(("[100, 100]","[80, 70]","[60, 70]")):
    f.card(30+i*360,366,320,65,value,fill="#e7f6f3",color=TEAL)
f.save("backfill.svg")

f=Figure("Local placement uses the peak of a summed rank vector",390,
         "Whole parameters change bucket membership; their storage and execution ranks stay fixed")
f.card(30,95,320,110,"Frozen communication weights",["B0 : B1 : B2 = 60 : 30 : 10","Local total rank peak T = 60"])
f.card(390,95,320,110,"Local target quotas",["Q0 = 36; Q1 = 18; Q2 = 6","Allocate by incremental excess"])
f.arrow(355,150,384,150)
f.card(750,95,320,110,"Stable decision",["Minimum new quota excess","Tie → lowest bucket index"])
f.arrow(715,150,744,150)
f.card(30,235,660,115,"Complementary shards",["L1 [40, 0] + L2 [0, 40] = [40, 40]",
       "Both fit B0's existing peak: 40 → 40, not 40 → 80."],fill="#e7f6f3",color=TEAL)
f.card(720,235,350,115,"Example outcome",["B0 Local = [40, 40]","B1 Local = [20, 20]; B2 = [0, 0]"])
f.save("local.svg")

f=Figure("The runtime keeps dependency and buffer-reuse boundaries",360,
         "Conceptual dependency diagram; widths do not represent measured durations")
f.text(30,128,"Transfer",18,bold=True)
f.text(30,228,"Compute",18,bold=True)
f.card(160,95,255,65,"A: input all-to-all",fill="#eff6ff")
f.card(160,195,255,65,"L: Local NS + update",fill="#e7f6f3",color=TEAL)
f.card(500,195,255,65,"N: redistributed NS",fill="#eff6ff")
f.card(830,95,235,65,"R: return + update",fill="#fff4e5",color=AMBER)
f.arrow(420,128,495,220)
f.arrow(420,228,493,228)
f.arrow(760,228,825,128)
f.text(456,165,"input ready",15,GRAY)
f.text(790,195,"NS done",15,GRAY)
f.text(30,305,"A may overlap L. Neighboring input/return may overlap compute when queue order permits.",17)
f.text(30,333,"A reused transport slot must wait for its prior return/update to finish. Local-only buckets bound prefetch.",16,GRAY)
f.save("pipeline.svg")

with (ROOT/"results/measured.csv").open(newline="",encoding="utf-8") as src:
    rows=list(csv.DictReader(src))
f=Figure("Measured Muon time reduction — all twelve configurations",675,
         "8 × Ascend 910B3; optimizer-only; positive = faster; negative = slower")
origin=465; scale=24
for tick in (-5,0,5,10,15):
    x=origin+tick*scale
    f.parts.append(f'<path d="M{x},93 L{x},596" stroke="#e2e8f0"/>')
    f.text(x,623,f"{tick}%",15,GRAY,anchor="middle")
family={"kimi":"Kimi-K3","qwen-moe":"Qwen3-MoE","llama-dense":"Llama3","deepseek":"DeepSeek-V4"}
for i,r in enumerate(rows):
    y=105+i*41
    label=f"{family[r['family']]} · {r['layers']} layers"
    if int(r["experts"]):label+=f" / {r['experts']} experts"
    f.text(30,y+18,label,16)
    value=float(r["reduction_percent"])
    width=abs(value)*scale
    f.rect(origin-width if value<0 else origin,y,width,25,AMBER if value<0 else TEAL,3)
    f.text(origin+max(value,0)*scale+12,y+19,f"{value:.2f}%",16,AMBER if value<0 else TEAL,True)
f.text(30,660,"Median of steps 9–15: per-step slowest-rank Muon device-event time. CPU offload disabled.",15,GRAY)
f.save("measured.svg")

with (ROOT/"results/kimi-bucket-ns.csv").open(newline="",encoding="utf-8") as src:
    rows=list(csv.DictReader(src))
f=Figure("Kimi-K3: bucket-by-rank NS kernel time",970,
         "9 layers / 14 routed experts · paired profile, mean of steps 6–7 · milliseconds")
for variant,y0,count,title in [("baseline",115,9,"Original: 9 buckets"),
                              ("candidate",630,4,"Policy: 4 buckets")]:
    f.text(30,y0,title,20,bold=True)
    for rank in range(8):f.text(250+rank*104,y0+31,f"Rank {rank}",14,GRAY,anchor="middle")
    totals={part:[0.]*8 for part in ("Local","Redistributed")}
    for bucket in range(count):
        matching=[r for r in rows if r["variant"]==variant and int(r["bucket"])==bucket]
        y=y0+43+bucket*34
        f.text(30,y+23,f"B{bucket}",16)
        for r in matching:
            for rank in range(8):totals[r["part"]][rank]+=float(r[f"rank{rank}"])
        for rank in range(8):
            value=sum(float(r[f"rank{rank}"]) for r in matching)
            alpha=min(value/400,1)
            color=f"rgb({int(240-190*alpha)},{int(246-135*alpha)},{int(255-30*alpha)})"
            f.rect(201+rank*104,y,98,30,color,3)
            f.text(250+rank*104,y+21,f"{value:.1f}",14,"#ffffff" if alpha>.65 else INK,anchor="middle")
    for i,(part,values) in enumerate([*totals.items(),("All",list(map(sum,zip(*totals.values()))))]):
        y=y0+43+count*34+10+i*29
        f.text(30,y+20,f"Total {part}",15,TEAL if part=="Local" else INK,True)
        for rank,value in enumerate(values):
            f.text(250+rank*104,y+20,f"{value:.1f}",14,anchor="middle",bold=part=="All")
f.text(30,955,"Cells: Local + redistributed NS. Full per-bucket split is published in results/kimi-bucket-ns.csv.",15,GRAY)
f.save("kimi-heatmap.svg")
print(f"Rendered {len(list(OUT.glob('*.svg')))} English SVG figures.")
