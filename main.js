(function(){
"use strict";
var D=window.DEMO,M=window.MAP,NS="http://www.w3.org/2000/svg";
var COL={m:"#B58750",c:"#6A8BAF",r:"#84B291",neg:"#B85C4C"};
function el(t,a,p){var e=document.createElementNS(NS,t);for(var k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function short(s,n){s=s.replace(/\s*\(\d{4}\)$/,"").replace(/^Star Wars: Episode \w+ - /,"").replace(/ \(a\.k\.a\..*\)$/,"").replace(/^(.*), (The|A|An)$/,"$2 $1").replace(/^(.*), (The|A|An) /,"$2 $1 ");return s.length>n?s.slice(0,n-1)+"\u2026":s}
function fmt(x){return (x>=0?"+":"\u2212")+Math.abs(x).toFixed(2)}
function pct(x){return Math.round(Math.abs(x)*100)+"%"}

/* ---------- demo ---------- */
var cur=0,sel=null,pick=document.getElementById("pick");
D.users.forEach(function(u,i){var b=document.createElement("button");b.textContent=u.label;b.setAttribute("aria-pressed",i==0);b.onclick=function(){cur=i;sel=null;[].forEach.call(pick.children,function(c,j){c.setAttribute("aria-pressed",j==i)});draw()};pick.appendChild(b)});

function draw(){
  var u=D.users[cur],box=document.getElementById("svgbox");box.innerHTML="";
  var W=Math.max(300,Math.min(box.clientWidth||900,1100)),mob=W<600,fs=mob?10:14;
  var nw=mob?W*.265:W*.22,H=mob?400:380,nh=mob?44:46,n=short.length&&0;
  var svg=el("svg",{viewBox:"0 0 "+W+" "+(H+30),role:"img","aria-label":"Movies, concepts and recommendation for "+u.label},box);
  var xs=[0,(W-nw)/2,W-nw];
  [["Movies","m"],["Concepts","c"],["Recommendation","r"]].forEach(function(h,i){var t=el("text",{x:i==2&&mob?W:xs[i]+nw/2,y:14,"text-anchor":i==2&&mob?"end":"middle","font-size":mob?10:12,"font-weight":700,fill:COL[h[1]],"letter-spacing":".06em"},svg);t.textContent=h[0].toUpperCase()});
  function ys(k){var g=(H-20-k*nh)/(k+1),r=[];for(var i=0;i<k;i++)r.push(30+g*(i+1)+nh*i+nh/2);return r}
  var fy=ys(u.films.length),cy=ys(u.concepts.length),ry=[30+(H-30)/2];
  var maxFC=0,maxCR=0;u.fc.forEach(function(r){r.forEach(function(v){maxFC=Math.max(maxFC,Math.abs(v))})});u.cr.forEach(function(v){maxCR=Math.max(maxCR,Math.abs(v))});
  var wmax=mob?16:22,links=[],lg=el("g",{},svg),ng=el("g",{},svg);
  function link(x1,y1,x2,y2,v,mx,key,meta){
    var w=Math.max(1.5,Math.abs(v)/mx*wmax),mid=(x1+x2)/2;
    var p=el("path",{d:"M"+x1+" "+y1+"C"+mid+" "+y1+" "+mid+" "+y2+" "+x2+" "+y2,stroke:v<0?COL.neg:key[0]=="f"?COL.m:COL.c,"stroke-width":w,"stroke-opacity":.55,"class":"link"},lg);
    p.style.cursor="pointer";var o={p:p,a:key[1],b:key[2],meta:meta};links.push(o);return o}
  u.films.forEach(function(f,i){u.concepts.forEach(function(c,j){var v=u.fc[i][j];
    link(xs[0]+nw,fy[i],xs[1],cy[j],v,maxFC,["f","f"+i,"c"+j],{txt:short(f.name,40)+" \u2192 "+c.id+" "+c.genre+": "+(v>=0?"":"opposite sign, ")+pct(v)+" of the concept "+(v>=0?"goes away when this movie is deleted":"changes (negative) when this movie is deleted")})})});
  u.concepts.forEach(function(c,j){link(xs[1]+nw,cy[j],xs[2],ry[0],u.cr[j],maxCR,["c","c"+j,"r"],{txt:c.id+" "+c.genre+" \u2192 "+short(u.target,40)+": adds "+fmt(u.cr[j])+" to its score"})});
  var nodes=[];
  function node(x,y,col,l1,l2,id,tip){
    var g=el("g",{"class":"node",tabindex:0,role:"button","aria-label":tip},ng);
    el("rect",{x:x,y:y-nh/2,width:nw,height:nh,rx:9,fill:col,"fill-opacity":.18,stroke:col,"stroke-width":2},g);
    var t=el("text",{x:x+nw/2,y:y-(l2?3:-4),"text-anchor":"middle","font-size":fs,"font-weight":600,fill:"#253439"},g);t.textContent=l1;
    if(l2){var t2=el("text",{x:x+nw/2,y:y+14,"text-anchor":"middle","font-size":fs-2,fill:"#5d6a6d"},g);t2.textContent=l2}
    g.onmouseenter=function(){if(!sel)hl(id,tip)};g.onmouseleave=function(){if(!sel)hl(null)};
    g.onclick=function(e){e.stopPropagation();if(sel==id){sel=null;hl(null)}else{sel=id;hl(id,tip)}};
    g.onkeydown=function(e){if(e.key=="Enter"||e.key==" "){e.preventDefault();g.onclick(e)}};
    nodes.push({id:id,g:g});return g}
  var lim=mob?12:22;
  u.films.forEach(function(f,i){node(xs[0],fy[i],COL.m,short(f.name,lim),"Shapley "+fmt(f.shap),"f"+i,short(f.name,60)+": Shapley "+fmt(f.shap)+" (how much this movie pushes the top pick)")});
  u.concepts.forEach(function(c,j){var extra=c.note?" "+c.note:"";node(xs[1],cy[j],COL.c,(mob?c.id.replace("L","L").replace(" F"," F")+" "+short(c.genre,9):c.id+" \u00b7 "+c.genre),"adds "+fmt(u.cr[j]),"c"+j,c.id+" ("+c.genre+"): adds "+fmt(u.cr[j])+" to the score of "+short(u.target,40)+". "+c.genre+" is the top pick for "+Math.round(c.all*100)+"% of all users."+extra)});
  node(xs[2],ry[0],COL.r,short(u.target,lim),"score "+u.score.toFixed(2),"r","Top pick: "+short(u.target,60)+", score "+u.score.toFixed(2)+". Total of the shown concepts: "+fmt(u.cr.reduce(function(a,b){return a+b},0))+".");
  var tip=document.getElementById("tip");
  function hl(id,msg){
    links.forEach(function(l){l.p.classList.toggle("dim",!!id&&!(id=="r"||l.a==id||l.b==id))});
    nodes.forEach(function(n){var on=!id||n.id==id||id=="r"||links.some(function(l){return !l.p.classList.contains("dim")&&(l.a==n.id||l.b==n.id)});n.g.style.opacity=on?1:.25});
    tip.innerHTML=msg?msg:"<span>Hover or tap a node or a link.</span>"}
  links.forEach(function(l){l.p.onmouseenter=function(){if(!sel){hl(null);l.p.classList.remove("dim");tip.textContent=l.meta.txt}};l.p.onmouseleave=function(){if(!sel)hl(null)};l.p.onclick=function(e){e.stopPropagation();tip.textContent=l.meta.txt}});
  svg.onclick=function(){sel=null;hl(null)};
  /* steering + caption */
  var s=document.getElementById("steer");s.innerHTML="";
  if(u.steer){var st=u.steer;
    [["Before",st.before],["After: turn up "+st.genre+" (concept "+st.concept+", x"+st.strength+")",st.after]].forEach(function(c){
      var d=document.createElement("div");d.className="card";d.innerHTML="<h4>"+c[0]+"</h4><ol>"+c[1].map(function(r){return "<li"+(r[1]?' class="hit"':"")+">"+short(r[0],48)+(r[1]?" ("+st.genre+")":"")+"</li>"}).join("")+"</ol>";s.appendChild(d)})}
  document.getElementById("cap").textContent=u.cap+" Top 3 of the model: "+u.top3.map(function(t){return short(t[0],36)+" "+t[1].toFixed(2)}).join(", ")+". Delete "+short(u.films[0].name,30)+": top pick "+(u.keep?"stays ":"changes ")+"("+u.score.toFixed(2)+" \u2192 "+u.score_del.toFixed(2)+").";
}
draw();var rt;window.addEventListener("resize",function(){clearTimeout(rt);rt=setTimeout(function(){sel=null;draw()},150)});

/* ---------- tests ---------- */
var T=[["Movies","Which movies drive the top pick? Delete 3, does it flip?",[["Shapley (our movie layer)",85.3,"us"],["SPINRec",87.2,"ot"],["random",39.5,"rd"]]],
["Repair","Delete the key movie, put back 16 nodes: score recovered",[["ours",41.2,"us"],["sparse autoencoder",39.3,"ot"],["neurons",37.4,"ot"],["random parts",12.8,"rd"]]],
["Switch off","Switch off 5 concepts: does the top pick change?",[["ours",35.9,"us"],["neurons",29.4,"ot"],["random",14.2,"rd"],["supervised genre direction",63.7,"ot"]]],
["Names","Can a judge tell high from low contexts from the name? (1 seed)",[["ours",75.7,"us"],["RecSAE",69.5,"ot"],["shuffled names",50,"rd"]]]];
var tb=document.getElementById("tests");
T.forEach(function(t){var d=document.createElement("div");d.className="test";
 d.innerHTML="<div><h4>"+t[0]+"</h4></div><div><div class='cap' style='margin:0 0 4px'>"+t[1]+"</div>"+t[2].map(function(b){return "<div class='bar "+b[2]+"'><em>"+b[0]+"</em><div><i style='width:"+b[1]+"%'></i></div><b>"+Math.round(b[1])+"</b></div>"}).join("")+(t[0]=="Names"?"<div class='coin'>shuffled = coin flip (50)</div>":"")+"</div>";tb.appendChild(d)});

/* ---------- map ---------- */
(function(){
 var box=document.getElementById("mapbox"),tp=document.getElementById("maptip");
 var W=860,H=480,L=70,R=30,Tp=20,B=70,x0=66,x1=80,y0=5,y1=46;
 var svg=el("svg",{viewBox:"0 0 "+W+" "+H,role:"img","aria-label":"Map of methods"},box);
 function X(v){return L+(v-x0)/(x1-x0)*(W-L-R)}function Y(v){return H-B-(v-y0)/(y1-y0)*(H-B-Tp)}
 var ax=el("path",{d:"M"+L+" "+Tp+"V"+(H-B)+"H"+(W-R),stroke:"#7C898B",fill:"none","stroke-width":2},svg);
 var a=el("text",{x:(L+W-R)/2,y:H-22,"text-anchor":"middle","font-size":15,"font-weight":600,fill:COL.m},svg);a.textContent="matches human labels (concept AUC, %)";
 var b=el("text",{transform:"rotate(-90)",x:-(Tp+H-B)/2,y:20,"text-anchor":"middle","font-size":15,"font-weight":600,fill:"#42658B"},svg);b.textContent="true to the model (score recovery, %)";
 [68,72,76,80].forEach(function(v){var t=el("text",{x:X(v),y:H-B+18,"text-anchor":"middle","font-size":12,fill:"#7C898B"},svg);t.textContent=v});
 [10,20,30,40].forEach(function(v){var t=el("text",{x:L-8,y:Y(v)+4,"text-anchor":"end","font-size":12,fill:"#7C898B"},svg);t.textContent=v});
 el("line",{x1:L,x2:W-R,y1:Y(M.random.y),y2:Y(M.random.y),stroke:COL.neg,"stroke-dasharray":"4 4"},svg);
 el("line",{x1:X(M.random.x),x2:X(M.random.x),y1:Tp,y2:H-B,stroke:COL.neg,"stroke-dasharray":"4 4"},svg);
 var rl=el("text",{x:W-R,y:Y(M.random.y)-6,"text-anchor":"end","font-size":12,fill:COL.neg},svg);rl.textContent="random parts";var rv=el("text",{x:X(M.random.x)+6,y:Tp+12,"font-size":12,fill:COL.neg},svg);rv.textContent="random direction";
 var P=[["tc","Ours",COL.c,16,1],["neurons","Neurons",COL.m,14,1],["saestd","Sparse autoencoder (std)","#7C898B",9,0],["sae","Sparse autoencoder","#7C898B",9,0],["pca","PCA","#7C898B",9,0],["recsae","RecSAE","#7C898B",9,1],["random","Random direction",COL.neg,7,0]];
 P.forEach(function(p){var d=M[p[0]],cx=X(d.x),cy=Y(d.y);
  var c=el("circle",{cx:cx,cy:cy,r:p[3],fill:p[2],"fill-opacity":.85,tabindex:0,style:"cursor:pointer"},svg);
  if(p[4]){var t=el("text",{x:cx,y:cy-p[3]-6,"text-anchor":"middle","font-size":14,"font-weight":700,fill:p[2]},svg);t.textContent=p[1]}
  function show(e){var r=box.getBoundingClientRect();tp.style.display="block";tp.textContent=p[1]+": labels "+d.x.toFixed(0)+" \u00b7 model "+d.y.toFixed(0);var q=c.getBoundingClientRect();tp.style.left=(q.left-r.left+q.width/2+12)+"px";tp.style.top=(q.top-r.top-34)+"px"}
  c.onmouseenter=show;c.onfocus=show;c.onclick=show;c.onmouseleave=c.onblur=function(){tp.style.display="none"}});
 var lx=L+8,l=M.loo,ly=Y(l.y);
 var r=el("rect",{x:L+2,y:Tp,width:70,height:H-B-Tp,fill:"#EAE6DF"},svg);svg.insertBefore(r,ax);
 var lc=el("circle",{cx:L+37,cy:ly,r:9,fill:"#7C898B",tabindex:0,style:"cursor:pointer"},svg);
 var lt=el("text",{x:L+37,y:ly-16,"text-anchor":"middle","font-size":12,"font-weight":700,fill:"#7C898B"},svg);lt.textContent="TRACE-like";
 var nt=el("text",{x:L+37,y:H-B-8,"text-anchor":"middle","font-size":11,fill:"#7C898B"},svg);nt.textContent="no concepts";
 lc.onmouseenter=function(){var q=lc.getBoundingClientRect(),r=box.getBoundingClientRect();tp.style.display="block";tp.textContent="Leave-one-out (TRACE-like): model "+l.y.toFixed(0);tp.style.left=(q.left-r.left+20)+"px";tp.style.top=(q.top-r.top-34)+"px"};lc.onmouseleave=function(){tp.style.display="none"};
})();
})();
