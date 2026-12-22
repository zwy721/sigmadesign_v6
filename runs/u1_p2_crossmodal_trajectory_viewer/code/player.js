'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('dataset').textContent);
const shapes={
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M8.6 9a3.4 3.4 0 1 1 5 3l-1.6 1v1m0 3h.01',
  fit:'M8 4H4v4m12-4h4v4m0 8v4h-4M4 16v4h4M9 12h6m-3-3v6',
  structure:'m12 2 9 5v10l-9 5-9-5V7zM7 9l5-3m5 3v6M7 15l5 3',
  grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  layers:'m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5',
  ref:'M16 9A7 7 0 1 1 2 9a7 7 0 1 1 14 0zm6 6a7 7 0 1 1-14 0 7 7 0 1 1 14 0z',
  pulse:'M2 12h5l3-8 4 16 3-8h5',plus:'M5 12h14M12 5v14',minus:'M5 12h14',
  start:'M5 5v14M19 5 9 12l10 7z',end:'M19 5v14M5 5l10 7-10 7z',
  back:'M16 5 9 12l7 7',next:'m8 5 7 7-7 7',play:'M6 3v18l14-9z',pause:'M6 4h4v16H6zM14 4h4v16h-4z',
  close:'M6 6l12 12M18 6 6 18',swap:'M4 8h16l-4-4m4 12H4l4 4',
  pointer:'M5 3l15 10-7 1-3 7zM18 3l-3 3M12 2v2m9 5h-3',
  chain:'M3 16Q2 5 7 6t5 7 5 5 4-10M1 16h4m14-8h4',
  ncaa:'M2 16Q5 5 9 13t7 1 6-6M9 13l2-6M14 5a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0z',
  loop:'m8 3 8 1 5 5-1 7-5 5-8-1-4-6 1-7zM17 5l3-2M4 16l-2 3',
  macro:'m10 2 6 2 1 4 5 3-3 6-5 4-8-2-4-7 3-6zM17 8l4-4M5 6 3 3M6 19l-2 3M19 17l3 2'
};
const icon=(n)=>`<svg class="ic" aria-hidden="true" viewBox="0 0 24 24" fill="${['play','pause'].includes(n)?'currentColor':'none'}" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${shapes[n]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach(b=>{b.insertAdjacentHTML('afterbegin',icon(b.dataset.icon));if(b.title)b.setAttribute('aria-label',b.title)});
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),fmt=(x,n=3)=>x==null?'—':x.toFixed(n);
const colors=['#007d70','#2171b4','#8453b5','#bf6a21','#b04969'];
const tabMeta=['严格双未见','8 aa','2 × SEP','侧链内酰胺','头尾成环'];
$('tabs').innerHTML=data.map((a,i)=>`<button class="tab" style="--tone:${colors[i]};--light:${colors[i]}13"><em>${icon(['structure','chain','ncaa','loop','macro'][i])}</em><span><strong>${a.id}</strong><small>${a.title}</small></span><span class="badge">${tabMeta[i]}</span></button>`).join('');
let ci=-1,c,f,m,idx=0,mode=0,playing=false,rate=1,last=0,pin=-1,hover=-1,chart=0;
let pan2=[0,0],scale2=1,pan3=[0,0],scale3=1,rot,sceneDirty=true,hitList=[];
const opts={pocket:true,ref:false,phys:true,cpk:false};
const on=(el,yes)=>{el.classList.toggle('on',yes);el.setAttribute('aria-pressed',yes?'true':'false')};
const active=()=>hover>=0?hover:pin;
const paint=()=>{sceneDirty=true};
const timeText=t=>t==null?'—':t<1e-6?'1e−9':t.toFixed(t<.01?6:4);
const phaseAt=()=>!c.pep&&idx===28?'换核接受':f.phase;
function reset2(){pan2=[0,0];scale2=1;move2()}
function move2(){const img=$('paper').firstElementChild;if(img)img.style.transform=`translate(${pan2[0]}px,${pan2[1]}px) scale(${scale2})`}
function reset3(){pan3=[0,0];scale3=1;rot=c.camera.map(v=>v.slice());c.pep?spin(.12,-.23):spin(-.22,-.67);paint()}
function toggleMode(q){
  mode=q;on($('map'),!q);on($('pieces'),q===1);
  $('cards').hidden=!q;$('mapArea').hidden=!!q;
  if(mode&&pin>=0)showCard(pin);
}
function showCard(g){
  const node=$('cards').children[g];if(!node)return;
  const panel=$('cards'),yy=node.offsetTop;
  if(yy<panel.scrollTop||yy+node.offsetHeight>panel.scrollTop+panel.clientHeight)
    panel.scrollTop=yy-(panel.clientHeight-node.offsetHeight)/2;
}
const hit=q=>q.hit?'<i class="hit">词表命中</i>':'<i class="miss">未命中</i>';
function changeModel(){
  $('count').textContent=m.cards.length;
  $('paper').innerHTML=m.svg;
  $('cards').innerHTML=m.cards.map(q=>`<button class="card" data-f="${q.id}" style="--c:${q.color}"><b><span>F${q.id}</span>${q.role}</b>${q.svg}<code>${q.sm}</code><small>${q.n} 原子 ${hit(q)}</small></button>`).join('');
  $('cards').scrollTop=0;
  const labels=c.pep?[['#eb4358','φ / ψ 断口'],['#2678fa','Cα–Cβ · 保 3 端口 · 终态 '+c.frames[c.frames.length-1].flip+' 翻转'],['#99dfcf','酰胺平面不切',1],['#79718d','侧链切口'],...(m.closure.length?[['#df9c05','指定闭环边']]:[])]:
        [['#009768','当前连接'],['#f18328','刷新换端口'],['#9945db','D2 挂接'],['#53c7b2','编辑位点 F0',1]];
  $('legend').innerHTML=labels.map(x=>`<span><i class="${x[2]?'block':''}" style="--c:${x[0]}"></i>${x[1]}</span>`).join('');
  reset2();
}
function changed(){
  const prev=c.frames[idx-1];
  return f.refresh&&prev&&prev.links?.length>0&&JSON.stringify(prev.links)!==JSON.stringify(f.links);
}
function annotate(){
  const p=m.uv;
  let overlay='';
  if(c.pep&&m.closure.length){
    const [a,b]=m.closure[0],x=(p[a][0]+p[b][0])/2,y=(p[a][1]+p[b][1])/2;
    overlay+='<circle cx="'+x+'" cy="'+y+'" r="23" stroke="#b77b00" fill="#ffdc461e" stroke-width="3.5" stroke-dasharray="8 5"/>';
  }
  if(!c.pep){
    for(const [a,b] of f.links){
      const color=changed()?'#e46c12':'#00976e';
      overlay+=`<path class="dynamic" d="M${p[a].join(' ')}L${p[b].join(' ')}" stroke="${color}" stroke-width="8" stroke-dasharray="14 11"/>`;
      for(const j of [a,b])overlay+=`<circle cx="${p[j][0]}" cy="${p[j][1]}" r="10" stroke="white" stroke-width="3" fill="${color}"/>`;
    }
    if(idx===27||idx===28)for(let i=0;i<p.length;i++)if(m.fid[i]===c.edit.index)
      overlay+=`<circle cx="${p[i][0]}" cy="${p[i][1]}" r="11" stroke="#006d5f" stroke-width="3.5" fill="none"/>`;
    if(f.v===2)for(const [i,j,order,kind] of m.bonds)if(kind==='deco'){
      const [x,y]=p[Math.max(i,j)];
      overlay+=`<circle cx="${x}" cy="${y}" r="48" stroke="#aa54e6" stroke-width="5" fill="none" stroke-dasharray="7 7"/>`;
    }
  }
  $('paper').querySelector('.live').innerHTML=overlay;
  $('chip2').textContent=c.pep?(m.closure.length?`闭环 F${m.fid[m.closure[0][0]]}–F${m.fid[m.closure[0][1]]}  ·  ${fmt(f.seam)} Å`:
    `B+ 切分  ·  ${m.bonds.filter(b=>b[3]&&b[3]!=='amide').length} 处切口`):
    (idx===0?'BagHead · 裸核提议':f.v===2?'D2 · 新增 2 × Cl':idx===27?'旧核 #1498 · 待编辑':f.v===1?'换核接受 · #1498 → #49':
      (f.refresh?'刷新连接':'保持连接')+' · '+f.links.map(v=>v.join('–')).join(' / '));
}
function focus(g,sticky=false,from3=false){
  if(sticky){pin=pin===g?-1:g;hover=-1}
  else hover=g;
  if(from3&&mode&&g>=0)showCard(g);
  inspect();paint();
}
function inspect(){
  const g=active(),box=$('inspector'),q=m.cards[g];
  const targets=$('chemical').querySelectorAll('.halo,.card');
  for(const el of targets){
    const match=Number(el.dataset.f)===g;
    el.classList.toggle('hot',match);el.classList.toggle('cold',!!q&&!match);
    if(el.classList.contains('card'))el.setAttribute('aria-pressed',String(match));
  }
  $('toast').hidden=!q;
  if(q){
    const n=f.clash.filter(p=>m.fid[p[0]]===g).length;
    const desc=f.x.length?(n?`软碰撞 ${n} 对`:'无软碰撞'):'待放置';
    box.innerHTML=`<span class="sample" style="background:${q.color}"></span><div class="focus"><strong>F${g} · ${q.role} · ${q.detail} · ${q.n} 原子</strong><code>${q.sm}</code></div>${hit(q)}<span class="${n?'warn':'hit'}">${desc}</span>`;
    $('toast').innerHTML=`<b style="color:${q.color}">F${g}</b> · ${q.role} · ${q.n} 原子 · ${q.sm} · ${desc}${pin===g?' · 已锁定':''}`;
  }else{
    let title=c.pep?`${m.cards.length} 个刚体 · ${m.z.length} 个重原子 · ${m.cards.filter(a=>a.hit).length} 个命中词表`:
        (!idx?'自提袋 [1498, 1] · 首提成树可行':f.v===2?'换核 #1498 → #49 · D2 挂接 2 枚氯':f.v===1?'编辑 F0 · #1498 → #49':'自提袋 [1498, 1] · 两个裸核');
    let sub='悬停片段联动两视图，单击锁定。';
    if(!c.pep&&idx>=27&&idx<49)sub=`编辑风险 ${fmt(c.edit.before)} → ${fmt(c.edit.after)}，阈值 0.75。回拨 11 步，精修 9 步。`;
    if(!c.pep&&idx===0)sub=`${c.proposal.layout_total} 种布局 · 搜索 ${c.proposal.nodes} 个节点 · 仅输入蛋白口袋`;
    box.innerHTML=icon('pointer')+`<div><strong>${title}</strong>${sub}</div>`;
  }
}


// Orthographic world-to-view rotation. Playback selects whole frames, never tweened coordinates.
const canvas=$('scene'),ctx=canvas.getContext('2d',{alpha:true});
const cpk={6:'#a4b5c8',7:'#398bff',8:'#ff5363',9:'#86ed88',15:'#ff914a',16:'#ffda4e',17:'#57db77'};
const sprites=new Map();
function shade(hex,k){
  const z=parseInt(hex.slice(1),16);
  return 'rgb('+[z>>16,(z>>8)&255,z&255].map(n=>Math.round(k>0?n+(255-n)*k:n*(1+k))).join(',')+')';
}
function sphere(color){
  if(sprites.has(color))return sprites.get(color);
  const v=document.createElement('canvas');v.width=v.height=100;
  const a=v.getContext('2d'),g=a.createRadialGradient(34,25,1,47,43,55);
  for(const [t,x] of [[0,.93],[.09,.57],[.25,.16],[.42,0],[.65,-.09],[.88,-.37],[.98,-.53],[1,-.34]])g.addColorStop(t,shade(color,x));
  a.fillStyle=g;a.beginPath();a.arc(50,50,49,0,2*Math.PI);a.fill();
  a.strokeStyle=shade(color,-.42);a.lineWidth=1.4;a.stroke();
  sprites.set(color,v);return v;
}
function dot(v,x){return v[0]*x[0]+v[1]*x[1]+v[2]*x[2]}
function spin(dx,dy){
  function turn(a,b,angle){
    const u=rot[a],v=rot[b],co=Math.cos(angle),si=Math.sin(angle);
    rot[a]=u.map((x,i)=>x*co+v[i]*si);rot[b]=v.map((x,i)=>x*co-u[i]*si);
  }
  turn(0,2,dx);turn(1,2,-dy);paint();
}
function line(a,b,color,w,alpha=1){
  ctx.globalAlpha=alpha;ctx.lineWidth=w;ctx.strokeStyle=color;ctx.beginPath();
  ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
}
function ball(p,r,color,alpha=1){
  ctx.globalAlpha=alpha;ctx.drawImage(sphere(color),p[0]-r,p[1]-r,2*r,2*r);
}
function tube(a,b,w,color,alpha){
  const dx=a[0]-b[0],dy=a[1]-b[1],s=w*.5/(Math.hypot(dx,dy)||1);
  if(w<2.2){line(a,b,color,w,alpha);return}
  const g=ctx.createLinearGradient(a[0]-dy*s,a[1]+dx*s,a[0]+dy*s,a[1]-dx*s);
  g.addColorStop(0,shade(color,-.42));g.addColorStop(.35,shade(color,.21));g.addColorStop(.53,color);g.addColorStop(1,shade(color,-.45));
  line(a,b,g,w,alpha);
}
const midpoint=(a,b)=>a.map((v,i)=>(v+b[i])*.5);
const ringColor=e=>e<=.2?`rgb(${Math.round(47+200*e/.2)},216,${Math.round(151-69*e/.2)})`:`rgb(255,${Math.round(207-135*clamp((e-.2)/1.6,0,1))},77)`;
function render(){
  sceneDirty=false;
  const W=canvas.clientWidth,H=canvas.clientHeight;if(!W||!H)return;
  const px=Math.min(window.devicePixelRatio||1,2);
  if(canvas.width!==Math.round(W*px)||canvas.height!==Math.round(H*px)){
    canvas.width=Math.round(W*px);canvas.height=Math.round(H*px);
  }
  ctx.setTransform(px,0,0,px,0,0);ctx.clearRect(0,0,W,H);ctx.lineCap='round';ctx.lineJoin='round';
  const target=f.x.length?f.x:c.frames[c.frames.length-1].x;
  const bounds=opts.ref&&c.pep?target.concat(c.ref):target;
  const projectAxes=c.camera.map(row=>bounds.map(x=>dot(row,x)));
  const dims=projectAxes.map(v=>Math.max(...v)-Math.min(...v));
  const mid=projectAxes.map(v=>(Math.max(...v)+Math.min(...v))/2);
  const centre=[0,1,2].map(i=>c.camera.reduce((v,a,j)=>v+mid[j]*a[i],0));
  // Prevent a long ligand rotated through the short axis from leaving the viewport.
  const span=rot.slice(0,2).map(axis=>Math.max(...bounds.map(v=>Math.abs(dot(axis,v)-dot(axis,centre)))));
  const sc=scale3*Math.min((W*.83)/(dims[0]+2.5),(H*.79)/(Math.max(dims[1],dims[2])+2.3),
                         W*.458/(span[0]+.5),H*.447/(span[1]+.5),H/9.9);
  const ox=W/2+pan3[0],oy=H*.505+pan3[1];
  function project(p){
    const v=[p[0]-centre[0],p[1]-centre[1],p[2]-centre[2]];
    return [ox+sc*dot(rot[0],v),oy-sc*dot(rot[1],v),dot(rot[2],v)];
  }
  const xyz=f.x.map(project),pk=c.pocket.x.map(project);
  const selected=active(),baseRad=clamp(sc*(c.pep?.325:.4),3,40),width=clamp(baseRad*.78,1.7,32);
  hitList=[];
  // Receptor covalent bonds, plus faint translucent contact envelopes.
  if(opts.pocket){
    const b=clamp(sc*.075,.7,3.3);
    for(const [i,j] of c.pocket.b){
      const a=pk[i],d=pk[j];line(a,d,'#9eb9d2',b,clamp(.23+(a[2]+d[2])*.005,.12,.33));
    }
    for(let i=0;i<pk.length;i++){
      const p=pk[i],z=c.pocket.z[i],tint=z===6?'#93b1ce':cpk[z]||'#85bace';
      if(p[0]<-sc*1.5||p[0]>W+sc*1.5||p[1]<-sc*1.5||p[1]>H+sc*1.5)continue;
      const r=sc*(z===6?1.45:1.32);
      ctx.globalAlpha=f.x.length?.037:.069;
      ctx.fillStyle=tint;ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fill();
      ball(p,clamp(sc*.145,1.35,7.8),tint,z===6?.42:.61);
    }
  }
  if(opts.ref&&c.pep){
    const ref=c.ref.map(project);
    for(const [i,j] of m.bonds)line(ref[i],ref[j],'#c7fcff',clamp(sc*.15,2,7),.52);
    for(const v of ref)ball(v,baseRad*.65,'#c2f9ff',.46);
  }
  const atomColor=i=>opts.cpk?(cpk[m.z[i]]||'#e2c880'):m.cards[m.fid[i]].color;
  if(f.x.length){
    const queue=[];
    const links=f.links||[];
    const ringMap=new Map(m.ring.map((a,i)=>[a.join('-'),i]));
    const edgeKey=(i,j)=>Math.min(i,j)+'-'+Math.max(i,j);
    const bonds=m.bonds.filter(b=>b[3]!=='link').concat(links.map(([i,j])=>[i,j,1,'link']));
    for(const [i,j,order,typ] of bonds){
      const a=xyz[i],b=xyz[j],mid=midpoint(a,b),ri=ringMap.get(edgeKey(i,j));
      const alpha=selected<0||m.fid[i]===selected||m.fid[j]===selected?1:.28;
      const diag=opts.phys&&ri!=null;
      const col=diag?ringColor(f.stretches[ri]):typ==='link'?(changed()?'#ff9f42':'#61efae'):typ==='deco'?'#cd8eff':null;
      const cut=['phi','psi','cb','side','gold'].includes(typ);
      const w=typ==='gold'&&opts.phys?width*1.26:width*(cut?.72:1);
      for(const [u,atom] of [[a,i],[b,j]]){
        const color=col||atomColor(atom);
        queue.push([Math.min(u[2]-.03,(u[2]+mid[2])*.5-.13),()=>{
          if((typ==='link'||cut&&Math.abs(a[2]-b[2])+Math.hypot(a[0]-b[0],a[1]-b[1])/sc>3.1)&&!diag){
            ctx.setLineDash([Math.max(3,w*.88),Math.max(3,w*.78)]);
            line(u,mid,color,Math.max(1.3,w*.45),.86*alpha);ctx.setLineDash([]);
          }else if(order===2){
            const dx=mid[0]-u[0],dy=mid[1]-u[1],len=Math.hypot(dx,dy)||1;
            for(const q of [-1,1]){
              const sx=q*w*.37*dy/len,sy=-q*w*.37*dx/len;
              tube([u[0]+sx,u[1]+sy],[mid[0]+sx,mid[1]+sy],w*.48,color,alpha);
            }
          }else tube(u,mid,w,color,alpha);
        }]);
      }
    }
    for(let i=0;i<xyz.length;i++){
      const p=xyz[i],gid=m.fid[i],el=m.z[i];
      const focus=selected===gid,alpha=selected<0||focus?1:.27;
      const radius=baseRad*([16,17,15].includes(el)?1.18:1)*(focus?1.13:1);
      queue.push([p[2],()=>{
        if(focus||!c.pep&&(idx===27||idx===28)&&gid===0){
          ctx.globalAlpha=.9;ctx.lineWidth=1.8;ctx.strokeStyle=focus?'#fff':'#72ffdd';
          ctx.beginPath();ctx.arc(p[0],p[1],radius+2,0,2*Math.PI);ctx.stroke();
        }
        ball(p,radius,atomColor(i),alpha);
        if(!c.pep&&el!==6&&radius>=9){
          ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#111d31';
          ctx.font='bold '+Math.max(10,Math.min(radius,16))+'px Arial';
          ctx.fillText(({8:'O',7:'N',17:'Cl'})[el]||'',p[0],p[1]+1);
        }
        hitList.push([p[0],p[1],radius,gid]);
      }]);
    }
    queue.sort((a,b)=>a[0]-b[0]);for(const cmd of queue)cmd[1]();
    if(opts.phys){
      for(const [i,j] of f.clash){
        line(xyz[i],pk[j],'#ff4658',f.clash.length>30?1.4:2.5,f.clash.length>30?.57:.97);
        if(!opts.pocket)ball(pk[j],2.4,'#ff8492');
      }
      if(m.closure.length){
        const [i,j]=m.closure[0],a=xyz[i],b=xyz[j],p=midpoint(a,b);
        ctx.setLineDash([4,4]);line(a,b,'#ffcf54',2.5,.95);ctx.setLineDash([]);
        const x=clamp(p[0]+35,45,W-85),y=clamp(p[1]-35,55,H-40);
        line(p,[x,y],'#ffcf54',1.15,.9);
        ctx.globalAlpha=.94;ctx.fillStyle='#18283a';ctx.fillRect(x-38,y-11,76,22);
        ctx.strokeStyle='#f3c757';ctx.lineWidth=1;ctx.strokeRect(x-38,y-11,76,22);
        ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#ffe595';ctx.font='bold 12px monospace';
        ctx.fillText(fmt(f.seam)+' Å',x,y);
      }
    }
  }
  // Orientation triad and calibrated orthographic scale.
  const origin=[39,H-35];ctx.font='bold 10px monospace';ctx.textAlign='center';ctx.textBaseline='middle';
  ['#ff8891','#79e9a9','#82bbff'].forEach((color,j)=>{
    const x=rot[0][j],y=-rot[1][j];line(origin,[39+19*x,H-35+19*y],color,1.7,.95);
    ctx.fillStyle=color;ctx.fillText('XYZ'[j],39+26*x,H-35+26*y);
  });
  const unit=[.1,.2,.5,1,2,5,10,20,50].filter(x=>sc*x<=Math.min(86,.18*W)).pop()||.1;
  const bar=W-23;
  line([bar-sc*unit,54],[bar,54],'#a9bcd1',1.25,.92);
  for(const x of [bar-sc*unit,bar])line([x,51],[x,57],'#a9bcd1',1,.92);
  ctx.fillStyle='#b3c7dc';ctx.textAlign='right';ctx.font='11px monospace';ctx.fillText(unit+' Å',bar,67);
  ctx.globalAlpha=1;
}

const number=(name,value,unit='',color='',title='')=>`<div class="num ${color}" title="${title}"><label>${name}</label><b>${value}</b><small>${unit||'&nbsp;'}</small></div>`;
const signal=(x)=>x?'bad':'good';
function dashboard(){
  const n=f.clash.length,valid=f.x.length>0;
  const metric=number('软碰撞',valid?n:'—','对 · 0.75×',valid?signal(n):'','配体与蛋白重原子对');
  const e85=number('E85',fmt(f.e85,f.e85>99?1:3),'Å²');
  let cells='';
  if(c.pep){
    cells=number('RMSD',fmt(f.rmsd),'Å · 未对齐','good')+metric+e85+
      number('ΔCN',f.cn<.0001?f.cn.toExponential(1):fmt(f.cn,4),'Å · 平均绝差')+
      number('ω 偏面',fmt(f.omega,2),'度 · 均值')+
      number('Cα 翻转',f.flip+' / '+c.centers,'中心数',signal(f.flip));
    if(m.ring.length)cells+=number('闭环边长',fmt(f.seam),'Å · 源 '+fmt(c.refCut[0]))+
        number('闭环误差',fmt(f.err,4),'Å · 指定边',signal(f.err>=.2))+
        number('全环最差',fmt(f.worst,4),'Å · '+m.ring.length+' 切口',signal(f.worst>=.2));
  }else{
    cells=number('当前连边',f.links.length,f.refresh?(changed()?'端点变化':'模型刷新'):'裸核之间','good')+metric+
      number('硬碰撞',valid?f.hardP+f.hardL:'—',valid?'蛋白 '+f.hardP+' · 内部 '+f.hardL:'对',valid?signal(f.hardP+f.hardL):'')+e85;
    for(const k of ['score','min','dock','QED','SA']){
      cells+=number(k[0].toUpperCase()+k.slice(1),fmt(c.scores[k]),k===k.toLowerCase()?'终态 kcal/mol':'终态','',k===k.toLowerCase()?'Vina 1.2.5 计算代理值':'终态属性');
    }
  }
  $('numbers').innerHTML=cells;
  const series=c.pep?[['RMSD · Å','rmsd'],['E85 · Å²','e85'],['ω 偏面 · °','omega'],['Cα 翻转','flip'],['软碰撞 · 对','clash'],['ΔCN · Å','cn']]:
       [['E85 · Å²','e85'],['软碰撞 · 对','clash'],['硬碰撞 · 对','hard'],['最近蛋白 · Å','near']];
  if(m.ring.length)series.splice(1,0,['全环最差 · Å','worst'],['闭环误差 · Å','err'],['闭环边长 · Å','seam']);
  const [title,key]=series[chart%series.length];
  const vals=c.frames.map(a=>!a.x.length?null:key==='clash'?a.clash.length:key==='hard'?a.hardP+a.hardL:a[key]);
  const mx=Math.max(...vals)||1,xx=i=>3+214*i/(vals.length-1),yy=v=>38-33*v/mx;
  const points=vals.flatMap((v,i)=>v==null?[]:[xx(i)+','+yy(v)]);
  const px=xx(idx),py=yy(vals[idx]);
  $('trendTitle').innerHTML=title+' '+icon('swap');
  $('trend').innerHTML=`<svg viewBox="0 0 220 42" preserveAspectRatio="none" aria-label="${title}"><defs><linearGradient id="wash" x2="0" y2="1"><stop stop-color="#0ab49a" stop-opacity=".29"/><stop offset="1" stop-color="#0ab49a" stop-opacity=".02"/></linearGradient></defs><path d="M3 38H217M3 21H217M3 4H217" fill="none" stroke="#dce8ed" stroke-dasharray="3 4"/><polygon points="${xx(c.pep?0:1)},38 ${points.join(' ')} 217,38" fill="url(#wash)"/><polyline stroke="#008f80" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" fill="none" points="${points.join(' ')}"/><path d="M${px} 1V40" stroke="#27435b" stroke-width="1.3"/>${vals[idx]!=null?`<circle fill="#00776d" stroke="white" stroke-width="1.6" cx="${px}" cy="${py}" r="4"/>`:''}</svg>`;
  $('trend').title=title+' · '+(vals[idx]==null?'—':fmt(vals[idx],4))+' · 峰值 '+fmt(Math.max(...vals));
}
function sceneInfo(){
  $('sceneName').textContent=phaseAt()+'  ·  '+(c.pep?c.id:!idx?'BagHead':f.v===2?'2 × Cl':f.v===1?'新核 #49':'原核 #1498');
  $('sceneMeta').textContent=(f.k==null?'':`k ${f.k}/17    ·    `)+'t '+timeText(f.t);
  $('corner').innerHTML=`<b>${f.x.length}</b> 重原子  ·  <b>${f.x.length?m.cards.length:0}</b> 刚体`;
  $('empty').hidden=idx!==0||c.pep;
  if(!$('empty').hidden)$('empty').innerHTML='<strong>BagHead 自提袋</strong><br>裸核 #1498 ＋ #1<br>首提可行 · 66 种布局';
  $('hint3').textContent=opts.cpk?'C 灰 · N 蓝 · O 红 · P 橙 · S 黄 · Cl 绿':'拖动旋转 · 滚轮缩放 · Shift 平移';
  const notices=[];
  if(opts.ref&&c.pep)notices.push('<span style="color:#c9faff">参考叠合</span>');
  if(opts.phys&&f.clash.length)notices.push('<span style="color:#ff909a">软碰撞 '+f.clash.length+' 对</span>');
  if(opts.phys&&m.ring.length)notices.push('<span style="color:#ffcf6d">闭环</span> · <span style="color:#69ecb3">环切口</span>');
  if(!c.pep&&f.x.length)notices.push(f.links.map(v=>'连接 '+v.join('–')).join(' '));
  $('diag').innerHTML=notices.join('　');
  $('context').textContent=c.pep?`P2 · Bplus_NoInter · EMA 1200 · 原种子 ${c.seed} · ${c.src} · 训练例回放，无 A3 外力`:
    'U1 · C_U1_A3_D2 · 种子 14317 · 严格双未见 · Vina 仅为终态计算代理指标';
  for(const key in opts)on($(key),opts[key]);
  on($('frag'),!opts.cpk);$('ref').hidden=!c.pep;
}
function display(i){
  idx=clamp(i,0,c.frames.length-1);
  f=c.frames[idx];
  if(m!==c.models[f.v]){
    m=c.models[f.v];hover=-1;
    if(pin>=m.cards.length)pin=-1;
    changeModel();
  }
  $('seek').value=idx;
  $('rail').style.setProperty('--p',(100*idx/(c.frames.length-1))+'%');
  $('pos').innerHTML=`<b>${String(idx+1).padStart(2,'0')}</b> / ${c.frames.length}`;
  $('back').disabled=$('start').disabled=idx===0;
  $('next').disabled=$('end').disabled=idx===c.frames.length-1;
  const phases=[...$('phases').children];
  phases.forEach((b,j)=>on(b,idx>=+b.dataset.k&&(!phases[j+1]||idx<+phases[j+1].dataset.k)));
  annotate();inspect();sceneInfo();dashboard();paint();
}
function choose(i){
  pause();ci=i;c=data[i];pin=hover=-1;chart=0;
  $('source').textContent=i?'P2 / B+':'U1 / OFFICIAL 100';
  [...$('tabs').children].forEach((b,j)=>on(b,j===i));
  $('seek').max=c.frames.length-1;
  opts.ref=false;opts.pocket=true;opts.cpk=false;opts.phys=true;
  const phases=c.pep?[[0,'k 0 · 先验'],[4,'k 4'],[8,'k 8'],[12,'k 12'],[17,'k 17 · 终态']]:
        [[0,'提袋'],[1,'主轨 17 步'],[19,'A3 · 9'],[28,'换核 · 11'],[40,'A3 · 9'],[49,'D2']];
  $('phases').innerHTML=phases.map(([k,label])=>`<button data-k="${k}" title="跳转到第 ${k+1} 帧">${label}</button>`).join('');
  for(const b of $('phases').children)b.onclick=()=>seek(+b.dataset.k);
  $('rail').innerHTML=c.frames.map((v,j)=>`<i style="left:${100*j/(c.frames.length-1)}%"></i>`).join('');
  display(c.frames.length-1);reset3();toggleMode(0);
}
function pause(){
  playing=false;$('play').innerHTML=icon('play');$('play').title='播放（空格）';$('play').setAttribute('aria-label','播放');
}
function seek(i){pause();display(i)}
function play(){
  if(playing){pause();return}
  if(idx===c.frames.length-1)display(0);
  playing=true;last=performance.now();$('play').innerHTML=icon('pause');$('play').title='暂停（空格）';$('play').setAttribute('aria-label','暂停');
}
function loop(now){
  if(playing&&now-last>=(c.pep?460:325)/rate){
    last=now;display(idx+1);
    if(idx===c.frames.length-1)pause();
  }
  if(sceneDirty)render();
  requestAnimationFrame(loop);
}
[...$('tabs').children].forEach((el,i)=>el.onclick=()=>choose(i));
$('play').onclick=play;
$('seek').oninput=e=>seek(+e.target.value);
$('back').onclick=()=>seek(idx-1);$('next').onclick=()=>seek(idx+1);
$('start').onclick=()=>seek(0);$('end').onclick=()=>seek(c.frames.length-1);
$('speed').onclick=()=>{rate=rate===2?.5:2*rate;$('speed').textContent=rate+'×'};
$('map').onclick=()=>toggleMode(0);$('pieces').onclick=()=>toggleMode(1);
$('trendTitle').onclick=()=>{chart++;dashboard()};
$('trend').onclick=e=>{
  const b=$('trend').getBoundingClientRect();
  seek(Math.round((e.clientX-b.left)/b.width*(c.frames.length-1)));
};
$('help').onclick=()=>{pause();$('guide').showModal()};$('close').onclick=()=>$('guide').close();
for(const key of ['pocket','ref','phys','frag','cpk'])$(key).onclick=()=>{
  if(key==='frag'||key==='cpk')opts.cpk=key==='cpk';else opts[key]=!opts[key];
  sceneInfo();paint();
};
window.addEventListener('keydown',e=>{
  if($('guide').open||e.altKey||e.metaKey||e.ctrlKey)return;
  if(e.code==='Space'){e.preventDefault();if(!e.repeat)play()}
  if(e.key==='Escape')focus(-1,true);
  if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){
    e.preventDefault();seek(e.key==='Home'?0:e.key==='End'?c.frames.length-1:idx+(e.key==='ArrowLeft'?-1:1));
  }
});

function zoom(three,factor,x=0,y=0){
  const old=three?scale3:scale2,n=clamp(old*factor,three?.3:.64,three?6:7),p=three?pan3:pan2;
  p[0]=x+(p[0]-x)*n/old;p[1]=y+(p[1]-y)*n/old;
  if(three){scale3=n;paint()}else{scale2=n;move2()}
}
function atPoint(el,x,y){
  if(el!==canvas){
    const node=document.elementFromPoint(x,y)?.closest('[data-f]');
    return node&&el.contains(node)?Number(node.dataset.f):-1;
  }
  const b=el.getBoundingClientRect();
  let best=Infinity,id=-1;
  for(let i=hitList.length-1;i>=0;i--){
    const [u,v,r,gid]=hitList[i],d=Math.hypot(u-x+b.left,v-y+b.top);
    if(d<=r)return gid;
    if(d<Math.max(10,r+4)&&d<best){best=d;id=gid}
  }
  return id;
}
function gestures(el){
  const three=el===canvas;
  const pts=new Map();
  let moved=false,start=[0,0];
  const gap=()=>{const [a,b]=Array.from(pts.values());return Math.hypot(a[0]-b[0],a[1]-b[1])};
  el.addEventListener('wheel',e=>{
    e.preventDefault();const b=el.getBoundingClientRect();
    zoom(three,Math.exp(-clamp(e.deltaY,-300,300)*.0017),e.clientX-b.left-b.width*.5,e.clientY-b.top-b.height*.5);
  },{passive:false});
  el.oncontextmenu=e=>e.preventDefault();
  el.ondblclick=()=>three?reset3():reset2();
  el.onpointerdown=e=>{
    el.setPointerCapture(e.pointerId);
    start=[e.clientX,e.clientY];pts.set(e.pointerId,start);moved=pts.size>1;
  };
  el.onpointermove=e=>{
    const x=e.clientX,y=e.clientY;
    if(!pts.has(e.pointerId)){
      const gid=atPoint(el,x,y);
      el.style.cursor=gid<0?'grab':'pointer';
      if(gid!==hover)focus(gid,false,three);
      return;
    }
    const [u,v]=pts.get(e.pointerId),oldGap=pts.size===2?gap():0;
    pts.set(e.pointerId,[x,y]);
    if(!moved&&Math.hypot(x-start[0],y-start[1])<3)return;
    moved=true;
    if(hover!==-1)focus(-1);
    if(oldGap>0){zoom(three,gap()/oldGap);return}
    if(three&&!e.shiftKey&&e.buttons===1)spin((x-u)*.009,(y-v)*.009);
    else{
      const p=three?pan3:pan2;p[0]+=x-u;p[1]+=y-v;
      if(three)paint();else move2();
    }
  };
  el.onpointerup=e=>{
    pts.delete(e.pointerId);
    if(!moved)focus(atPoint(el,e.clientX,e.clientY),true,three);
  };
  el.onpointercancel=e=>pts.delete(e.pointerId);
  el.onpointerleave=()=>{if(hover>=0)focus(-1)};
}
gestures(canvas);gestures($('paper'));
$('cards').onpointermove=e=>{
  const button=e.target.closest('.card'),g=button?+button.dataset.f:-1;
  if(g!==hover)focus(g);
};
$('cards').onpointerleave=()=>focus(-1);
$('cards').onclick=e=>{const b=e.target.closest('.card');if(b)focus(+b.dataset.f,true)};
for(const i of [2,3]){
  $('in'+i).onclick=()=>zoom(i===3,1.22);$('out'+i).onclick=()=>zoom(i===3,1/1.22);
}
$('fit3').onclick=reset3;$('fit2').onclick=reset2;
window.addEventListener('resize',paint);
if(window.ResizeObserver)new ResizeObserver(paint).observe(canvas);
choose(0);requestAnimationFrame(loop);
