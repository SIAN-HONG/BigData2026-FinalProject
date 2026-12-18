(function(){
"use strict";
var D=window.DEMO,M=window.MAP,NS="http://www.w3.org/2000/svg";
var COL={m:"#B58750",c:"#6A8BAF",r:"#84B291",neg:"#B85C4C"},HDR={m:"#8F6634",c:"#42658B",r:"#47725A"};
function el(t,a,p){var e=document.createElementNS(NS,t);for(var k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function short(s,n){s=s.replace(/\s*\(\d{4}\)$/,"").replace(/^Star Wars: Episode \w+ - /,"").replace(/ \(a\.k\.a\..*\)$/,"").replace(/^(.*), (The|A|An)$/,"$2 $1").replace(/^(.*), (The|A|An) /,"$2 $1 ");return s.length>n?s.slice(0,n-1)+"\u2026":s}
function fmt(x){return (x>=0?"+":"\u2212")+Math.abs(x).toFixed(2)}
function cid(c){return c.id.split(" ")[1]}
function pct(x){return Math.round(Math.abs(x)*100)+"%"}

/* ---------- demo ---------- */
var cur=0,sel=null,pick=document.getElementById("pick");
D.users.forEach(function(u,i){var b=document.createElement("button");b.textContent=u.label;b.setAttribute("aria-pressed",i==0);b.onclick=function(){cur=i;sel=null;[].forEach.call(pick.children,function(c,j){c.setAttribute("aria-pressed",j==i)});draw()};pick.appendChild(b)});

function draw(){
  var u=D.users[cur],box=document.getElementById("svgbox");box.innerHTML="";
  var W=Math.max(300,Math.min(box.clientWidth||900,1100)),mob=W<600,fs=mob?10:14;
  var nw=mob?W*.265:W*.22,H=mob?400:380,nh=mob?44:46;
  var svg=el("svg",{viewBox:"0 0 "+W+" "+(H+30),role:"group","aria-label":"Movies, concepts and recommendation for "+u.label},box);
  var xs=[0,(W-nw)/2,W-nw];
  [["Movies","m"],["Concepts","c"],["Recommendation","r"]].forEach(function(h,i){var t=el("text",{x:i==2&&mob?W:xs[i]+nw/2,y:14,"text-anchor":i==2&&mob?"end":"middle","font-size":mob?10:12,"font-weight":700,fill:HDR[h[1]],"letter-spacing":".06em"},svg);t.textContent=h[0].toUpperCase()});
  function ys(k){var g=(H-20-k*nh)/(k+1),r=[];for(var i=0;i<k;i++)r.push(30+g*(i+1)+nh*i+nh/2);return r}
  var fy=ys(u.films.length),cy=ys(u.concepts.length),ry=[30+(H-30)/2];
  var maxFC=0,maxCR=0;u.fc.forEach(function(r){r.forEach(function(v){maxFC=Math.max(maxFC,Math.abs(v))})});u.cr.forEach(function(v){maxCR=Math.max(maxCR,Math.abs(v))});
  var wmax=mob?16:22,links=[],lg=el("g",{},svg),ng=el("g",{},svg);
  function link(x1,y1,x2,y2,v,mx,key,meta){
    var w=Math.max(1.5,Math.abs(v)/mx*wmax),mid=(x1+x2)/2;
    var p=el("path",{d:"M"+x1+" "+y1+"C"+mid+" "+y1+" "+mid+" "+y2+" "+x2+" "+y2,stroke:v<0?COL.neg:key[0]=="f"?COL.m:COL.c,"stroke-width":w,"stroke-opacity":.55,"class":"link"},lg);
    p.style.cursor="pointer";var o={p:p,a:key[1],b:key[2],meta:meta};links.push(o);return o}
  u.films.forEach(function(f,i){u.concepts.forEach(function(c,j){var v=u.fc[i][j];
    link(xs[0]+nw,fy[i],xs[1],cy[j],v,maxFC,["f","f"+i,"c"+j],{txt:short(f.name,40)+" \u2192 "+c.category+" "+cid(c)+": "+(v>=0?"drops ":"gets ")+pct(v)+(v>=0?"":" stronger")+" when only this movie is removed"})})});
  u.concepts.forEach(function(c,j){link(xs[1]+nw,cy[j],xs[2],ry[0],u.cr[j],maxCR,["c","c"+j,"r"],{txt:c.category+" "+cid(c)+" \u2192 "+short(u.target,40)+": adds "+fmt(u.cr[j])+" to its score"})});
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
  u.films.forEach(function(f,i){node(xs[0],fy[i],COL.m,short(f.name,lim),"credit "+fmt(f.shap),"f"+i,short(f.name,60)+": credit "+fmt(f.shap)+" (Shapley value: this movie's fair share of the score)")});
  u.concepts.forEach(function(c,j){var extra=c.note?" "+c.note:"";node(xs[1],cy[j],COL.c,short(c.category,mob?9:16)+" "+cid(c),"pushes "+fmt(u.cr[j]),"c"+j,"Concept "+cid(c)+" (layer "+c.id[1]+", mostly "+c.category+"): adds "+fmt(u.cr[j])+" to the score of "+short(u.target,40)+". "+c.category+" is the top pick for "+Math.round(c.all*100)+"% of all users."+extra)});
  node(xs[2],ry[0],COL.r,short(u.target,lim),"score "+u.score.toFixed(2),"r","Top pick: "+short(u.target,60)+", score "+u.score.toFixed(2)+". Total of the shown concepts: "+fmt(u.cr.reduce(function(a,b){return a+b},0))+".");
  var tip=document.getElementById("tip"),c0=u.concepts[0],first="Strongest concept: "+c0.category+" "+cid(c0)+", adds "+fmt(u.cr[0])+" to the score of "+short(u.target,40)+"."+(c0.note?" "+c0.note:"");
  function hl(id,msg){
    links.forEach(function(l){l.p.classList.toggle("dim",!!id&&!(id=="r"||l.a==id||l.b==id))});
    nodes.forEach(function(n){var on=!id||n.id==id||id=="r"||links.some(function(l){return !l.p.classList.contains("dim")&&(l.a==n.id||l.b==n.id)});n.g.style.opacity=on?1:.25});
    tip.textContent=msg||first}
  tip.textContent=first;
  links.forEach(function(l){l.p.onmouseenter=function(){if(!sel){hl(null);l.p.classList.remove("dim");tip.textContent=l.meta.txt}};l.p.onmouseleave=function(){if(!sel)hl(null)};l.p.onclick=function(e){e.stopPropagation();tip.textContent=l.meta.txt}});
  svg.onclick=function(){sel=null;hl(null)};
  /* steering + caption */
  var s=document.getElementById("steer");s.innerHTML="";
  if(u.steer){var st=u.steer,n=function(l){return l.filter(function(r){return r[1]}).length},same=n(st.after)<=n(st.before);
    if(same){var q=document.createElement("div");q.className="card wide";q.textContent="Turn up "+st.category+" ("+cid({id:st.concept})+") for this user: no extra "+st.category+" movie enters the top 5. It does not work for everyone. On average, turning a concept up moves its category from 6% to 8% of the top 10.";s.appendChild(q)}else
    [["Before",st.before],["After: turn up "+st.category+" ("+cid({id:st.concept})+") to "+st.strength+"\u00d7 its usual peak",st.after]].forEach(function(c){
      var d=document.createElement("div");d.className="card";d.innerHTML="<h3>"+c[0]+"</h3><ol>"+c[1].map(function(r){return "<li"+(r[1]?' class="hit"':"")+">"+short(r[0],48)+(r[1]?" ("+st.category+")":"")+"</li>"}).join("")+"</ol>";s.appendChild(d)})}
  document.getElementById("cap").textContent=u.cap+" Top 3 of the model: "+u.top3.map(function(t){return short(t[0],36)+" "+t[1].toFixed(2)}).join(", ")+". Delete "+short(u.films[0].name,30)+": top pick "+(u.keep?"stays ":"changes ")+"("+u.score.toFixed(2)+" \u2192 "+u.score_del.toFixed(2)+").";
}
draw();

/* ---------- map of methods (Figure 3) ---------- */
function map(){
  var box=document.getElementById("mapbox");box.innerHTML="";
  var tp=document.createElement("div");tp.id="maptip";box.appendChild(tp);
  var W=Math.max(300,Math.min(box.clientWidth,820)),mob=W<560,fs=mob?11.5:14,H=mob?330:430;
  var S=mob?40:56,SW=mob?50:104,L=S+SW+(mob?10:16),R=10,Tp=14,B=52,x0=67,x1=80,y1=46,G="#6B7478",INK="#222";
  var svg=el("svg",{viewBox:"0 0 "+W+" "+H,role:"group","aria-label":"Map of methods"},box);
  function X(v){return L+(v-x0)/(x1-x0)*(W-L-R)}function Y(v){return H-B-v/y1*(H-B-Tp)}
  function text(x,y,s,a){a=a||{};a.x=x;a.y=y;a["font-size"]=a["font-size"]||fs;a.fill=a.fill||INK;a["text-anchor"]=a["text-anchor"]||"middle";el("text",a,svg).textContent=s}
  [10,20,30,40].forEach(function(v){el("path",{d:"M"+S+" "+Y(v)+"h"+SW+"M"+L+" "+Y(v)+"H"+(W-R),stroke:"#E3E6E8"},svg);text(S-7,Y(v)+4,v,{"text-anchor":"end","font-size":fs-1})});
  text(S-7,Y(0)+4,0,{"text-anchor":"end","font-size":fs-1});
  [68,70,72,74,76,78,80].forEach(function(v){el("path",{d:"M"+X(v)+" "+(H-B)+"v4",stroke:INK},svg);text(X(v),H-B+18,v,{"font-size":fs-1})});
  el("path",{d:"M"+L+" "+Y(M.random.y)+"H"+(W-R)+"M"+X(M.random.x)+" "+Tp+"V"+(H-B),stroke:G,"stroke-dasharray":"4 4"},svg);
  el("path",{d:"M"+S+" "+Tp+"V"+(H-B)+"h"+SW+"M"+L+" "+Tp+"V"+(H-B)+"H"+(W-R),stroke:INK,fill:"none"},svg);
  text((L+W-R)/2,H-8,"Category match (concept AUC, %)");
  text(S+SW/2,H-B+18,mob?"none":"no concepts",{"font-size":fs-1});
  text(-(Tp+H-B)/2,mob?11:15,"Score repaired (%)",{transform:"rotate(-90)"});
  text(W-R,Y(M.random.y)-6,"random parts",{"text-anchor":"end",fill:G,"font-size":fs-1});
  text(X(M.random.x)+6,Y(3),"random direction",{"text-anchor":"start",fill:G,"font-size":fs-1});
  /* key, name, fixed x, colour, radius, label offset x, y, anchor */
  [["sae","SAE",0,G,5,-9,4,"end"],["saestd",mob?"SAE-std":"SAE (standard)",0,G,5,0,20],["pca","PCA",0,G,5,0,20],["recsae","RecSAE",0,G,5,0,20],["loo","TRACE-like",S+SW/2,G,5,0,-11],["neurons","Neurons",0,INK,6,0,-12],["tc","Ours",0,"#2F5F8A",7,0,-12]].forEach(function(p){
    var d=M[p[0]],cx=p[2]||X(d.x),cy=Y(d.y),ours=p[0]=="tc";
    var msg=p[1]+": "+(d.x?"category match "+d.x.toFixed(0)+"%, ":"")+"repair "+d.y.toFixed(0)+"%";
    if(p[0]=="loo")msg="Leave-one-out (TRACE-like): repair "+d.y.toFixed(0)+"%";
    text(cx+p[5],cy+p[6],p[1],{"text-anchor":p[7]||"middle",fill:p[3],"font-size":mob&&p[0]=="loo"?9.5:fs,"font-weight":ours?700:400,stroke:"#fff","stroke-width":3,"paint-order":"stroke"});
    var c=el("circle",{cx:cx,cy:cy,r:p[4],fill:p[3],tabindex:0,role:"img","aria-label":msg,style:"cursor:pointer"},svg);
    c.onmouseenter=c.onfocus=c.onclick=function(){tp.style.display="block";tp.textContent=msg;var r=box.getBoundingClientRect(),q=c.getBoundingClientRect();tp.style.left=Math.max(0,Math.min(q.left-r.left+14,r.width-tp.offsetWidth))+"px";tp.style.top=(q.top-r.top-34)+"px"};
    c.onmouseleave=c.onblur=function(){tp.style.display="none"}});
}
map();

/* redraw only when the width changes: phones fire resize on scroll */
var rt,vw=window.innerWidth;
window.addEventListener("resize",function(){if(window.innerWidth==vw)return;vw=window.innerWidth;clearTimeout(rt);rt=setTimeout(function(){sel=null;draw();map()},150)});
if(!matchMedia("(prefers-reduced-motion: reduce)").matches){var pl=document.getElementById("teaser").play();if(pl)pl.catch(function(){})}
})();
