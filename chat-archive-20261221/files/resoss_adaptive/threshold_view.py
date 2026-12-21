"""Create a self-contained HTML viewer of the 99 descriptive settings."""
import csv,json
from pathlib import Path
base=Path(__file__).resolve().parent
def generate():
    with (base/'results'/'threshold_scan.csv').open(encoding='utf8')as f:rows=list(csv.DictReader(f))
    v={}
    for a in rows:
        key=a['group']+'-'+a['name']
        col=v.setdefault(key,[])
        assert len(col)+1==int(a['t'])
        x=[float(a[k])for k in ('worse','better','damage','net','accuracy','ref_accuracy')]
        assert abs(x[4]-x[5]-x[1]+x[0])<1.e-12
        col.append(x)
    assert len(v)==36 and all(len(x)==99 for x in v.values())
    html="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>决策代价与阈值</title>
<style>
*{box-sizing:border-box}body{font:16px/1.6 "Microsoft YaHei",system-ui,sans-serif;color:#152842;background:#f4f7fa;margin:0}
main{margin:auto;max-width:1050px;padding:32px 20px} h1{font-size:clamp(24px,4vw,37px);margin:8px 0}h2{font-size:19px;margin:0 0 14px}p{color:#455b72;margin:8px 0 15px}small{color:#086b65;font-weight:bold;letter-spacing:1px}
section{background:white;border:1px solid #dee7ef;padding:22px;margin:17px 0;border-radius:12px}
.sel{display:flex;gap:20px;align-items:center;flex-wrap:wrap}label{font-weight:bold}select,button{font:inherit;padding:6px;border:1px solid #c0d2dd;color:#153149;background:white;border-radius:5px;cursor:pointer}button:hover{background:#e2f7f5}input{width:100%;accent-color:#087e78;cursor:pointer}
.t{overflow:auto}table{width:100%;font-size:15px;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}th,td{padding:11px 9px;text-align:right;border-bottom:1px solid #dae3ef}th{background:#f5f8fc}td:first-child,th:first-child{text-align:left;font-weight:bold}
#note{color:#054d4a;font-weight:bold;background:#ebf7f5;padding:12px 14px;border-radius:7px}#mark{color:#076d67}#chart{width:100%;display:block} .label{display:inline-block;margin-right:21px;font-size:14px;font-weight:bold} .foot{font-size:14px}
@media(max-width:630px){section{padding:13px}main{padding:18px 9px} .sel{gap:10px}th,td{padding:8px 6px}.label{font-size:13px}}
</style><main><small>随机平均与机器学习　/　连续工况 C　/　探索性分析</small>
<h1>改变决策阈值，会多犯多少错？</h1>
<p>每次观测有两个候选。把第二个候选的后验概率与阈值比较，超过阈值就选它。每种近似方法平均求解 21 个角度，与完整 321 类预测器比较。对错由模拟真值判定。</p>
<section><div class="sel">
<label>工况 <select id="group"><option value="main">四组等权</option><option value="drop_C2">剔除 C2</option><option value="C1">C1 短时三阶强共钟</option><option value="C2">C2 长时三阶强共钟</option><option value="C3">C3 长时二阶强共钟</option><option value="C4">C4 长时三阶弱共钟</option></select></label>
<label>选点 <select id="kind"><option value="hybrid">混合</option><option value="tilt">非均匀</option></select></label>
<label>决策阈值 <output id="mark"></output></label>
<button data-t="50">等代价</button><button data-t="75">3 比 1</button><button data-t="90">9 比 1</button></div>
<input type="range" min="1" max="99" value="50" id="threshold" aria-label="决策阈值的百分数">
<div id="note" aria-live="polite"></div></section>
<section><h2>相对完整预测器的决策变化</h2><div class="t">
<table><thead><tr><th>分配方式</th><th>改错</th><th>纠正</th><th>总损害</th><th>每次改错损害</th><th>净增成本</th><th>正确率</th></tr></thead><tbody id="rates"></tbody></table></div>
<p class="foot">改错、纠正、总损害、净增成本均折算到每万次判断。净增成本扣除了纠正带来的节约，负值表示成本减少。没有改错时，条件均值用空线表示。稀少事件按平均值显示，分数次数不代表实际样本数。</p></section>
<section><h2>99 个固定阈值下，每万次判断中改错的次数</h2><div id="labels"></div><svg viewBox="0 0 910 248" role="img" aria-label="各阈值下改错频率的折线图，共用纵轴" id="chart"></svg>
<p class="foot">横轴是决策阈值，竖线为当前选择。各点相隔 0.01，连线只供阅读。这里没有在测试集上寻找最佳阈值。实际使用时应由错误成本预先决定阈值。</p></section>
<p class="foot">同一批 C 组模拟，共 20 个独立轮次，每组每轮 512 次判断。网络结果为五个初值分别部署再平均。均匀阈值积分和这里的 99 个固定点不同。该图展示样本均值，不给显著性结论。所有数据已内嵌。</p></main>
<script>
const db=PLACEHOLDER;
const el=id=>document.getElementById(id);
const pol=['field','real','tree'],txt=['场差网络','单终点网络','场差树'],colors=['#007870','#bf492a','#5463b6'];
const fmt=n=>(Math.abs(n)<.00005?0:n).toFixed(4);
function draw(){
 const i=+el('threshold').value-1,t=(i+1)/100;
 const series=pol.map(n=>db[el('group').value+'-'+n+'_'+el('kind').value]);
 el('mark').textContent=t.toFixed(2);
 el('note').textContent='误选第二个的代价为 '+t.toFixed(2)+'，漏选的代价为 '+(1-t).toFixed(2)+'。完整预测器正确率为 '+(100*series[0][i][5]).toFixed(4)+'%。';
 el('rates').innerHTML=series.map((line,j)=>{
  let [w,b,h,net,acc]=line[i];
  let scores=[fmt(1e4*w),fmt(1e4*b),fmt(1e4*h),w?fmt(h/w):'—',fmt(1e4*net),fmt(acc*100)+'%'];
  return '<tr><td style="color:'+colors[j]+'">'+txt[j]+'</td>'+scores.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
 }).join('');
 el('labels').innerHTML=txt.map((x,j)=>'<span class="label" style="color:'+colors[j]+'">● '+x+'</span>').join('');
 let top=Math.max(1,Math.ceil(1e4*Math.max(...series.flat().map(x=>x[0]))));
 const X=j=>52+832*j/98,Y=z=>208-184*z*1e4/top;
 const line=(x,y,a,b,c)=>'<path d="M'+x+' '+y+'L'+a+' '+b+'" stroke="'+c+'"/>';
 const text=(x,y,z)=>'<text x="'+x+'" y="'+y+'" font-size="15" fill="#475d75" text-anchor="middle">'+z+'</text>';
 let h='';
 for(let n=0;n<=4;n++){let y=208-46*n;h+=line(52,y,884,y,'#d8e3ed')+text(23,y+5,+(n*top/4).toFixed(2));}
 for(let j of [0,9,19,29,39,49,59,69,79,89,98])h+=text(X(j),235,((j+1)/100).toFixed(2));
 h+=line(X(i),18,X(i),214,'#4c657c');
 series.forEach((s,j)=>{h+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2" points="'+s.map((r,k)=>X(k)+','+Y(r[0])).join(' ')+'"/><circle cx="'+X(i)+'" cy="'+Y(s[i][0])+'" r="4" fill="'+colors[j]+'"/>';});
 el('chart').innerHTML=h;
}
for(let id of ['threshold','kind','group'])el(id).addEventListener('input',draw);
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{el('threshold').value=b.dataset.t;draw()});
draw();
</script></html>"""
    (base/'threshold_view.html').write_text(html.replace('PLACEHOLDER',json.dumps(v,separators=(',',':'),allow_nan=False)),encoding='utf8')
if __name__=='__main__':generate()
