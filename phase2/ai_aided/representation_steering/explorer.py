"""Export a self-contained case browser. Only the retrieved training rows are embedded."""
import html
import json

from instrumentation import HERE


def write_explorer(records, background, variance, initial_row):
    path = HERE / "neighbor_explorer.html"
    # Escape all expression text while constructing cards, and escape '<' in JSON scripts.
    cards = []
    for record in records:
        def e(key):
            return html.escape(str(record[key]))

        sections = []
        for method, hits in record["neighbors"].items():
            items = []
            for hit in hits:
                agreement = "same function" if hit["correct_neighbor"] else hit["verdict"]
                items.append(f'<li><code>{html.escape(hit["src"])}</code><br>'
                             f'Target <code>{html.escape(hit["trg"])}</code><br>'
                             f'Train row {hit["row"]} · cosine {hit["score"]:.4f} · {agreement}</li>')
            sections.append(f'<section><h2>{html.escape(method)}</h2><ol>{"".join(items)}</ol></section>')
        body = (f'<h1>Test row {e("row")}</h1><p>{e("probe")} · {e("outcome")}</p>'
                f'<dl><dt>Original</dt><dd>{e("src")}</dd><dt>Original prediction</dt><dd>{e("pred")}</dd>'
                f'<dt>Rewrite</dt><dd>{e("new_src")}</dd><dt>Expected</dt><dd>{e("new_trg")}</dd>'
                f'<dt>Greedy prediction</dt><dd>{e("new_pred")}</dd></dl>'
                f'<main>{"".join(sections)}</main>')
        cards.append(dict(row=record["row"],probe=record["probe"],outcome=record["outcome"],
                          points=record["points"],body=body))
    data = dict(cards=cards, background=background.round(4).tolist(),
                variance=variance.tolist(), initial=initial_row)
    payload = json.dumps(data, ensure_ascii=True).replace("<", r"\u003c")
    path.write_text(PAGE.replace("RECORD_JSON",payload),encoding="utf8")
    return path


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeuReduce · training neighbors</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;color:#172e41;background:#f6f8fa;
max-width:1120px;margin:2rem auto;padding:0 1rem}header{border-bottom:2px solid #3d6676}
label{display:inline-block;margin:0 1rem .7rem 0}select{display:block;font:inherit;max-width:100%}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:1rem}
section,dl{background:white;border:1px solid #d7dfe3;padding:1rem}h1,h2{line-height:1.2}
h2{font-size:1.15rem}dt{color:#52616b;font-size:.85rem}dd{margin:0 0 .45rem}li{margin:1rem 0}
dd,code{font-family:ui-monospace,monospace;overflow-wrap:anywhere}
canvas{display:block;width:100%;height:320px;background:white;cursor:crosshair}
.mapkey{font-size:.9rem}.mapkey b{margin-right:.8rem}
</style><header><h1>Training neighbors of a held-out rewrite</h1>
<p>Inspect the three closest training inputs under each measure. Agreement compares the training
target with the expected rewritten function. Each method ranks by its own cosine score.</p>
<label>Rewrite<select id="probe"></select></label><label>Transition<select id="outcome"></select></label>
<label>Test row<select id="rows"></select></label></header>
<h2>Where did the rewrite move?</h2><p id="axes"></p>
<canvas id="map" aria-label="Training PCA projection. Select a test row using the menu or the plot."></canvas>
<p class="mapkey"><b style="color:#086a70">● Original</b><b style="color:#b84828">× Rewrite</b>
<b style="color:#6843a0">■ Encoder neighbor</b><b style="color:#9c7312">▲ Character neighbor</b>
Open circles select other rewrites. Gray dots show training context.</p>
<article id="card" aria-live="polite"></article>
<script type="application/json" id="data">RECORD_JSON</script><script>
const bundle=JSON.parse(document.querySelector('#data').textContent);
const data=bundle.cards;
const byId=id=>document.getElementById(id);
const canvas=byId('map'), ctx=canvas.getContext('2d');
const all=bundle.background.concat(data.flatMap(d=>d.points));
const bounds=[0,1].map(j=>[Math.min(...all.map(p=>p[j])),Math.max(...all.map(p=>p[j]))]);
let plotted=[];
byId('axes').textContent='Click a rewrite to inspect it. Horizontal PC1 and vertical PC2 explain '+
  bundle.variance.map(x=>(100*x).toFixed(1)+'%').join(' and ')+' of training-sample variance.';
function draw(d){
 const w=canvas.clientWidth,h=canvas.clientHeight,scale=window.devicePixelRatio||1;
 canvas.width=w*scale;canvas.height=h*scale;ctx.setTransform(scale,0,0,scale,0,0);
 const unit=Math.min((w-36)/(bounds[0][1]-bounds[0][0]),(h-28)/(bounds[1][1]-bounds[1][0]));
 const px=p=>[w/2+(p[0]-(bounds[0][0]+bounds[0][1])/2)*unit,
               h/2-(p[1]-(bounds[1][0]+bounds[1][1])/2)*unit];
 for(const p of bundle.background){const [x,y]=px(p);ctx.fillStyle='#b9c2cb80';ctx.fillRect(x,y,2,2)}
 plotted=Array.from(byId('rows').options,o=>({index:o.value,point:px(data[o.value].points[1])}));
 for(const {point:[x,y]} of plotted){ctx.beginPath();ctx.arc(x,y,3,0,2*Math.PI);ctx.strokeStyle='#67788788';ctx.stroke()}
 const points=d.points.map(px);
 ctx.beginPath();ctx.moveTo(...points[0]);ctx.lineTo(...points[1]);ctx.strokeStyle='#293847';ctx.stroke();
 ['●','×','■','▲'].forEach((s,i)=>{ctx.fillStyle=['#086a70','#b84828','#6843a0','#9c7312'][i];
 ctx.font='bold 22px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(s,...points[i])});
}
for(const key of ['probe','outcome']){
 const field=byId(key);field.add(new Option('All',''));
 for(const value of new Set(data.map(d=>d[key])))field.add(new Option(value,value));
 field.onchange=filter;
}
function show(){const d=data[Number(byId('rows').value)];byId('card').innerHTML=d.body;draw(d)}
function filter(){const rows=byId('rows');rows.replaceChildren();
 data.forEach((d,i)=>{if(['probe','outcome'].every(k=>!byId(k).value||byId(k).value===d[k]))
 rows.add(new Option(d.row,i))});show()}
byId('rows').onchange=show;filter();byId('rows').value=data.findIndex(d=>d.row===bundle.initial);show();
canvas.onclick=e=>{const rect=canvas.getBoundingClientRect(),x=e.clientX-rect.left,y=e.clientY-rect.top;
 let best=12,chosen=null;for(const p of plotted){const dist=Math.hypot(p.point[0]-x,p.point[1]-y);
 if(dist<best){best=dist;chosen=p.index}}if(chosen!==null){byId('rows').value=chosen;show()}};
window.addEventListener('resize',show);
</script></html>"""
